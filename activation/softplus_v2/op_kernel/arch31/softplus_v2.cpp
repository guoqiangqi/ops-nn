/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softplus_v2_tiling_data.h"

namespace {
#if defined(__NPU_ARCH__)
constexpr uint32_t kTilingVersion = 1U;
constexpr uint32_t kDtypeFp16 = 0U;
constexpr uint32_t kDtypeFp32 = 1U;
constexpr uint32_t kBufferCount = 2U;
constexpr uint32_t kVectorElements = 64U;
constexpr uint32_t kFlagOverflowGuard = 1U;
constexpr uint32_t kFlagUnitBeta = 2U;

constexpr AscendC::Reg::CastTrait kF16ToF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait kF32ToF16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};
#endif

}  // namespace

#if defined(__NPU_ARCH__)
namespace softplus_v2_kernel {

template <typename T>
class SoftplusV2Kernel {
public:
    __aicore__ inline SoftplusV2Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, const softplus_v2_tiling::SoftplusV2TilingDataPod* tiling)
    {
        const uint64_t blockIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockNum = static_cast<uint64_t>(AscendC::GetBlockNum());
        if (blockNum == 0U || tiling->tileLength == 0U) {
            ownedElements_ = 0U;
            return;
        }
        const uint64_t begin = (tiling->totalLength * blockIdx) / blockNum;
        const uint64_t end = (tiling->totalLength * (blockIdx + 1U)) / blockNum;
        ownedElements_ = end - begin;
        tileElements_ = tiling->tileLength;
        beta_ = tiling->beta;
        threshold_ = tiling->threshold;
        invBeta_ = tiling->invBeta;
        overflowGuard_ = (tiling->flags & kFlagOverflowGuard) != 0U;
        unitBeta_ = (tiling->flags & kFlagUnitBeta) != 0U;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + begin, ownedElements_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + begin, ownedElements_);
        if (ownedElements_ == 0U) {
            return;
        }
        pipe_.InitBuffer(inputQueue_, kBufferCount, tileElements_ * sizeof(T));
        pipe_.InitBuffer(outputQueue_, kBufferCount, tileElements_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (ownedElements_ == 0U) {
            return;
        }
        const uint64_t tileCount = (ownedElements_ + tileElements_ - 1U) / tileElements_;
        for (uint64_t tile = 0U; tile < tileCount; ++tile) {
            const uint64_t offset = tile * tileElements_;
            const uint32_t validElements = static_cast<uint32_t>(
                (ownedElements_ - offset < tileElements_) ? (ownedElements_ - offset) : tileElements_);
            CopyIn(offset, validElements);
            if (unitBeta_) {
                if (overflowGuard_) {
                    Compute<true, true>(validElements);
                } else {
                    Compute<false, true>(validElements);
                }
            } else if (overflowGuard_) {
                Compute<true, false>(validElements);
            } else {
                Compute<false, false>(validElements);
            }
            CopyOut(offset, validElements);
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t validElements)
    {
        auto input = inputQueue_.template AllocTensor<T>();
        if (validElements == tileElements_) {
            AscendC::DataCopy(input, xGm_[offset], validElements);
        } else {
            const AscendC::DataCopyExtParams copy{
                1U, static_cast<uint32_t>(validElements * sizeof(T)), 0U, 0U, 0U};
            const AscendC::DataCopyPadExtParams<T> pad{
                false, 0U, 0U, static_cast<T>(0.0f)};
            AscendC::DataCopyPad(input, xGm_[offset], copy, pad);
        }
        inputQueue_.EnQue(input);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t validElements)
    {
        auto output = outputQueue_.template DeQue<T>();
        if (validElements == tileElements_) {
            AscendC::DataCopy(yGm_[offset], output, validElements);
        } else {
            const AscendC::DataCopyExtParams copy{
                1U, static_cast<uint32_t>(validElements * sizeof(T)), 0U, 0U, 0U};
            AscendC::DataCopyPad(yGm_[offset], output, copy);
        }
        outputQueue_.FreeTensor(output);
    }

    template <bool kOverflowGuard, bool kUnitBeta>
    __aicore__ inline void Compute(uint32_t validElements)
    {
        auto input = inputQueue_.template DeQue<T>();
        auto output = outputQueue_.template AllocTensor<T>();
        __ubuf__ T* src = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
        __ubuf__ T* dst = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        const uint32_t vectorCount = (validElements + kVectorElements - 1U) / kVectorElements;
        const float beta = beta_;
        const float threshold = threshold_;
        const float invBeta = invBeta_;

        __VEC_SCOPE__
        {
            for (uint16_t vectorIdx = 0U; vectorIdx < vectorCount; ++vectorIdx) {
                const uint32_t offset = vectorIdx * kVectorElements;
                // The queue allocation and host tiling round every tile to a
                // full FP32 register.  Compute the padded final register with
                // a full mask and let CopyOut trim it to validElements.  This
                // avoids the Arch31 partial-mask B32 pack hazard for one-lane
                // FP16 tails while preserving lane-independent semantics.
                uint32_t activeElements = kVectorElements;
                auto active = AscendC::Reg::UpdateMask<float>(activeElements);
                AscendC::Reg::RegTensor<float> xReg;
                if constexpr (std::is_same_v<T, half>) {
                    AscendC::Reg::RegTensor<half> packedInput;
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        packedInput, src + offset);
                    AscendC::Reg::Cast<float, half, kF16ToF32>(xReg, packedInput, active);
                } else {
                    AscendC::Reg::LoadAlign(xReg, src + offset);
                }

                // Faithful Arch31 migration of the arch35 high-performance route:
                // pre-mask the threshold branch, evaluate in FP32, compensate
                // log1p for u == 1, then restore the linear branch.
                AscendC::Reg::RegTensor<float> expReg;
                AscendC::Reg::RegTensor<float> workReg;
                AscendC::Reg::RegTensor<float> scratchReg;
                AscendC::Reg::RegTensor<float> constantReg;
                AscendC::Reg::RegTensor<float> resultReg;
                AscendC::Reg::MaskReg thresholdMask;
                AscendC::Reg::MaskReg specialMask;

                if constexpr (kUnitBeta) {
                    expReg = xReg;
                } else {
                    AscendC::Reg::Muls(expReg, xReg, beta, active);
                }
                AscendC::Reg::Duplicate(constantReg, threshold, active);
                AscendC::Reg::Compare<float, AscendC::CMPMODE::GT>(
                    thresholdMask, expReg, constantReg, active);
                AscendC::Reg::Duplicate(scratchReg, 0.0f, active);
                AscendC::Reg::Select(expReg, scratchReg, expReg, thresholdMask);
                AscendC::Reg::Exp(expReg, expReg, active);

                AscendC::Reg::Adds(workReg, expReg, 1.0f, active);
                AscendC::Reg::Duplicate(constantReg, 1.0f, active);
                AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(
                    specialMask, workReg, constantReg, active);
                AscendC::Reg::Adds(scratchReg, workReg, -1.0f, active);
                AscendC::Reg::Ln(workReg, workReg, active);
                AscendC::Reg::Div(scratchReg, expReg, scratchReg, active);
                AscendC::Reg::Mul(workReg, workReg, scratchReg, active);
                AscendC::Reg::Select(workReg, expReg, workReg, specialMask);

                if constexpr (kOverflowGuard) {
                    // If 1 + exp overflowed, the compensated ratio is inf/inf.
                    // Remember those lanes and restore the stable linear limit
                    // after applying invBeta.
                    AscendC::Reg::Adds(scratchReg, expReg, 1.0f, active);
                    AscendC::Reg::Duplicate(
                        constantReg, 1.0f / 0.0f, active);
                    AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(
                        specialMask, scratchReg, constantReg, active);
                }
                if constexpr (!kUnitBeta) {
                    AscendC::Reg::Muls(workReg, workReg, invBeta, active);
                }
                if constexpr (kOverflowGuard) {
                    AscendC::Reg::Select(workReg, xReg, workReg, specialMask);
                }
                AscendC::Reg::Select(resultReg, xReg, workReg, thresholdMask);

                if constexpr (std::is_same_v<T, half>) {
                    AscendC::Reg::RegTensor<half> packedOutput;
                    AscendC::Reg::Cast<half, float, kF32ToF16>(
                        packedOutput, resultReg, active);
                    AscendC::Reg::StoreAlign<half, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                        dst + offset, packedOutput, active);
                } else {
                    AscendC::Reg::StoreAlign(dst + offset, resultReg, active);
                }
            }
        }
        outputQueue_.EnQue(output);
        inputQueue_.FreeTensor(input);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufferCount> inputQueue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufferCount> outputQueue_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> yGm_;
    uint64_t ownedElements_ = 0U;
    uint32_t tileElements_ = 0U;
    float beta_ = 1.0f;
    float threshold_ = 20.0f;
    float invBeta_ = 1.0f;
    bool overflowGuard_ = true;
    bool unitBeta_ = false;
};

}  // namespace softplus_v2_kernel

extern "C" __global__ __aicore__ void softplus_v2(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(softplus_v2_tiling::SoftplusV2TilingDataPod);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA_WITH_STRUCT(
        softplus_v2_tiling::SoftplusV2TilingDataPod, tilingData, tiling);
    if (tilingData.version != kTilingVersion) {
        return;
    }
    if (tilingData.dtype == kDtypeFp16) {
        softplus_v2_kernel::SoftplusV2Kernel<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if (tilingData.dtype == kDtypeFp32) {
        softplus_v2_kernel::SoftplusV2Kernel<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
#else
extern "C" __global__ __aicore__ void softplus_v2(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)x;
    (void)y;
    (void)workspace;
    (void)tiling;
}
#endif
