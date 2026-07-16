/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef MUON_BMM_SCALE_ADD_VEC_COMPUTE_H_
#define MUON_BMM_SCALE_ADD_VEC_COMPUTE_H_

#include "kernel_operator.h"
#include "muon_bmm_scale_add_block.h"
#include "muon_bmm_scale_add_tiling_data.h"
#include "muon_bmm_scale_add_vf.h"

namespace MuonBmmScaleAdd::Arch35 {

template <typename T>
__aicore__ inline void MuonDataCopyPad2D(const AscendC::LocalTensor<T>& dst, const AscendC::GlobalTensor<T>& src,
                                         uint32_t blockCount, uint32_t blockLen, uint32_t dstInnerLength,
                                         uint32_t srcInnerLength)
{
    AscendC::DataCopyExtParams params;
    params.blockCount = blockCount;
    params.blockLen = blockLen * sizeof(T);
    params.srcStride = (srcInnerLength - blockLen) * sizeof(T);
    params.dstStride = (dstInnerLength - blockLen) * sizeof(T) / AscendC::ONE_BLK_SIZE;
    AscendC::DataCopyPadExtParams<T> padParams{};
    if (blockLen % (AscendC::ONE_BLK_SIZE / sizeof(T)) != 0) {
        padParams.isPad = true;
        padParams.rightPadding = ((blockLen + AscendC::ONE_BLK_SIZE / sizeof(T) - 1U) /
                                  (AscendC::ONE_BLK_SIZE / sizeof(T))) *
                                     (AscendC::ONE_BLK_SIZE / sizeof(T)) -
                                 blockLen;
        padParams.paddingValue = 0;
    }
    AscendC::DataCopyPad(dst, src, params, padParams);
}

template <typename T>
__aicore__ inline void MuonDataCopyPad2D(const AscendC::GlobalTensor<T>& dst, const AscendC::LocalTensor<T>& src,
                                         uint32_t blockCount, uint32_t blockLen, uint32_t srcInnerLength,
                                         uint32_t dstInnerLength)
{
    AscendC::DataCopyExtParams params;
    params.blockCount = blockCount;
    params.blockLen = blockLen * sizeof(T);
    const uint32_t blockElements = (blockLen + AscendC::ONE_BLK_SIZE / sizeof(T) - 1U) /
                                   (AscendC::ONE_BLK_SIZE / sizeof(T));
    params.srcStride = (srcInnerLength - blockElements * AscendC::ONE_BLK_SIZE / sizeof(T)) * sizeof(T) /
                       AscendC::ONE_BLK_SIZE;
    params.dstStride = (dstInnerLength - blockLen) * sizeof(T);
    AscendC::DataCopyPad(dst, src, params);
}

template <bool HAS_BETA>
class MuonBmmScaleAddVecCompute {
public:
    using Bf16 = bfloat16_t;

    __aicore__ inline void Init(__gm__ Bf16* bias, __gm__ Bf16* y, const MuonBmmScaleAddTilingData* tiling)
    {
        biasGm_.SetGlobalBuffer(bias);
        yGm_.SetGlobalBuffer(y);
        tiling_ = tiling;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(V_MTE2_EVENT);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(MTE3_V_EVENT);
    }

    __aicore__ inline void Compute(const MuonBmmScaleAddTask& task, uint32_t channel)
    {
        const uint32_t firstRows = (task.mSize + 1U) / 2U;
        const uint32_t rowOffset = channel == 0 ? 0U : firstRows;
        const uint32_t rows = channel == 0 ? firstRows : task.mSize - firstRows;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(MTE3_V_EVENT);
        if (rows == 0 || task.nSize == 0) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(MTE3_V_EVENT);
            return;
        }

        const uint64_t biasOffset = task.biasBase + static_cast<uint64_t>(rowOffset) * tiling_->n;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(V_MTE2_EVENT);
        MuonDataCopyPad2D(biasUb_, biasGm_[biasOffset], rows, task.nSize, tiling_->nTile, tiling_->n);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);

        const uint32_t elements = rows * tiling_->nTile;
        MuonBmmScaleAddEpilogue<HAS_BETA>(
            (__ubuf__ float*)accUb_.GetPhyAddr(), (__ubuf__ Bf16*)biasUb_.GetPhyAddr(),
            (__ubuf__ Bf16*)outUb_.GetPhyAddr(), elements, tiling_->alpha, tiling_->beta);

        // The VF has finished its final read of accUb_.  BasicBlock may now
        // publish ACC_CONSUMED before the independent MTE3 store begins.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(V_MTE2_EVENT);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT);
    }

    __aicore__ inline void Store(const MuonBmmScaleAddTask& task, uint32_t channel)
    {
        const uint32_t firstRows = (task.mSize + 1U) / 2U;
        const uint32_t rowOffset = channel == 0 ? 0U : firstRows;
        const uint32_t rows = channel == 0 ? firstRows : task.mSize - firstRows;
        if (rows == 0 || task.nSize == 0) {
            return;
        }

        const uint64_t yOffset = task.yBase + static_cast<uint64_t>(rowOffset) * tiling_->n;
        MuonDataCopyPad2D(yGm_[yOffset], outUb_, rows, task.nSize, tiling_->nTile, tiling_->n);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(MTE3_V_EVENT);
    }

    __aicore__ inline void End()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(MTE3_V_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(V_MTE2_EVENT);
    }

private:
    static_assert(128 * 1024 + 64 * 1024 + 64 * 1024 == 256 * 1024,
                  "AIV acc/bias/out layout must occupy exactly 256 KiB");
    static constexpr uint32_t V_MTE2_EVENT = 0;
    static constexpr uint32_t MTE2_V_EVENT = 1;
    static constexpr uint32_t V_MTE3_EVENT = 2;
    static constexpr uint32_t MTE3_V_EVENT = 3;

    const MuonBmmScaleAddTilingData* tiling_{nullptr};
    AscendC::GlobalTensor<Bf16> biasGm_;
    AscendC::GlobalTensor<Bf16> yGm_;
    // AIV local contract: acc [0,128K), bias [128K,192K), out [192K,256K).
    AscendC::LocalTensor<float> accUb_{AscendC::TPosition::VECIN, 0, 128 * 1024};
    AscendC::LocalTensor<Bf16> biasUb_{AscendC::TPosition::VECIN, 128 * 1024, 64 * 1024};
    AscendC::LocalTensor<Bf16> outUb_{AscendC::TPosition::VECIN, 192 * 1024, 64 * 1024};
};

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_VEC_COMPUTE_H_
