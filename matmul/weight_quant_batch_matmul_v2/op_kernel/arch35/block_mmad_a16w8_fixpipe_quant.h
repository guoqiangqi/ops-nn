/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_mmad_a16w8_fixpipe_quant.h
 * \brief A16W8 权重反量化 matmul 的 BlockMmad 实现（cmct 风格），配合 QuantBatchMatmulV3Scheduler 与
 *        WeightQuantBmmV2AswCubeKernel 使用。
 *        数据流：GM -> L1(Nd2Nz) -> L0(LoadData2D) -> Mmad -> L0C(int32) -> Fixpipe(随路反量化) -> GM。
 *        与 cmct BlockMmadA8W8FixpipeQuant 的差异：
 *        1. A(fp16/bf16) 与 W(int8/int4) 的 C0 不同，拆分为 C0_SIZE_A / C0_SIZE_W；
 *        2. L0C 固定 int32 累加；
 *        3. K 方向统一 kL1 = min(kAL1, kBL1) 单循环（ASW tiling 保证 kAL1/kBL1 互为整数倍）；
 *        4. scale/bias 使用 L1 单 buffer（host tiling 仅按单份预留空间），A/B 使用 L1 双 buffer；
 *        5. 支持 5102 定点架构的 fixShiftVal（shiftValue 来自 tiling）。
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "cmct/policy/dispatch_policy.h"
#include "cmct/utils/arch.h"
#include "cmct/utils/common_utils.h"
#include "cmct/utils/layout_utils.h"
#include "cmct/utils/quant_batch_matmul_constant.h"
#include "cmct/utils/tuple_utils.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

using namespace Cmct::Gemm;
using namespace Cmct::Gemm::QuantBatchMatmul;

namespace {
constexpr uint16_t A16W8_L1_BUFFER_FLAG_0 = 0;
constexpr uint16_t A16W8_L1_BUFFER_FLAG_1 = 1;
constexpr uint16_t A16W8_SCALE_L1_FLAG = 0;
constexpr uint16_t A16W8_BIAS_L1_FLAG = 4;
constexpr uint8_t A16W8_DEFAULT_SHIFT_VALUE = 42;
#if __NPU_ARCH__ == 5102
constexpr uint8_t FIX_SHIFT_VAL_LEN_A16W16 = 58;
#endif
} // namespace

template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class LayoutA_, class BType_,
          class LayoutB_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_, class ScaleType_,
          class Enable = void>
class BlockMmadA16W8FixpipeQuant {
    static_assert(AscendC::Std::always_false_v<DispatchPolicy_>, "Should not be here!");
};

template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class LayoutA_, class BType_,
          class LayoutB_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_, class ScaleType_>
class BlockMmadA16W8FixpipeQuant<
    DispatchPolicy_, L1TileShape_, L0TileShape_, AType_, LayoutA_, BType_, LayoutB_, CType_, LayoutC_, BiasType_,
    LayoutBias_, ScaleType_,
    AscendC::Std::enable_if_t<AscendC::Std::is_base_of_v<MatmulWithScale<>, DispatchPolicy_>>> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using BiasType = BiasType_;
    using X2ScaleType = ScaleType_;
    using LayoutA = LayoutA_;
    using LayoutB = LayoutB_;
    using LayoutC = LayoutC_;
    using L0CType = int32_t; // A16W8 累加固定为 int32
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using DispatchPolicy = DispatchPolicy_;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool transA = TagToTrans<LayoutA>::value;
    static constexpr bool transB = TagToTrans<LayoutB>::value;

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        GM_ADDR x1ScaleGmAddr{nullptr};
        GM_ADDR x2ScaleGmAddr{nullptr};
    };

    __aicore__ inline BlockMmadA16W8FixpipeQuant()
    {
        // 预设"资源空闲"flag，使首个WaitFlag直接通过
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_L1_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_L1_BUFFER_FLAG_1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_BIAS_L1_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(A16W8_SCALE_L1_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
        AscendC::SetMMLayoutTransform(true); // true means column first when fixpipe_l0c2out
    }

    __aicore__ inline ~BlockMmadA16W8FixpipeQuant()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_L1_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_L1_BUFFER_FLAG_1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_BIAS_L1_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(A16W8_SCALE_L1_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
        AscendC::SetMMLayoutTransform(false); // false means row first when fixpipe_l0c2out
    }

    __aicore__ inline void Init(const TupleShape& problemShape, const BlockShape& l0TileShape, const uint64_t& kAL1,
                                const uint64_t& kBL1, const uint64_t& l1BufferNum, QuantMode quantMode, bool isBias,
                                bool dbL0C, uint8_t shiftValue = A16W8_DEFAULT_SHIFT_VALUE)
    {
        (void)l1BufferNum; // L1布局固定为A/B双buffer，host tiling已保证depth>=2
        m_ = Get<IDX_M_IDX>(problemShape);
        n_ = Get<IDX_N_IDX>(problemShape);
        k_ = Get<IDX_K_IDX>(problemShape);
        baseM_ = Get<IDX_M_IDX>(l0TileShape);
        baseN_ = Get<IDX_N_IDX>(l0TileShape);
        baseK_ = Get<IDX_K_IDX>(l0TileShape);
        isBias_ = isBias;
        enableL0cPingPong_ = dbL0C;
        isPerChannel_ = (quantMode == QuantMode::PERCHANNEL_MODE);
        // ASW tiling保证kAL1/kBL1互为整数倍，取较小者统一A/B的K向进度
        kL1_ = Cmct::Gemm::Min(kAL1, kBL1);
        kL1Iter_ = Cmct::Gemm::CeilDiv(k_, kL1_);
        uint64_t aL1Bytes = static_cast<uint64_t>(baseM_) * kL1_ * sizeof(AType);
        uint64_t bL1Bytes = static_cast<uint64_t>(baseN_) * kL1_ * sizeof(BType);
        // L1布局：A0|A1|B0|B1|scale|bias，A/B双buffer，scale/bias单buffer（host仅按单份预留）
        aL1ByteOffset_[0] = 0;
        aL1ByteOffset_[1] = aL1Bytes;
        bL1ByteOffset_[0] = 2 * aL1Bytes;
        bL1ByteOffset_[1] = 2 * aL1Bytes + bL1Bytes;
        scaleL1ByteOffset_ = 2 * (aL1Bytes + bL1Bytes);
        biasL1ByteOffset_ =
            scaleL1ByteOffset_ + (isPerChannel_ ? static_cast<uint64_t>(baseN_) * sizeof(uint64_t) : 0);
#if __NPU_ARCH__ == 5102
        shiftValue_ = shiftValue;
#endif
    }

    template <typename T>
    __aicore__ inline void operator()(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                      T scaleGlobal, AscendC::GlobalTensor<BiasType> biasGlobal,
                                      AscendC::GlobalTensor<CType> cGlobal, BlockShape singleShape)
    {
        uint64_t curML1 = Get<IDX_M_IDX>(singleShape);
        uint64_t curNL1 = Get<IDX_N_IDX>(singleShape);
        uint64_t l0cOffset = (enableL0cPingPong_ ? (l0cPingPong_ & 1) : 0) * HALF_L0C_ELEMS;

        if constexpr (AscendC::IsSameType<T, AscendC::GlobalTensor<uint64_t>>::value) {
            CopyX2ScaleInL1(scaleGlobal, curNL1);
        } else if constexpr (AscendC::IsSameType<T, uint64_t>::value) {
            scalarScale_ = scaleGlobal;
        }
        if (isBias_) {
            CopyBiasInL1(biasGlobal, curNL1);
        }

        for (uint64_t l1Iter = 0; l1Iter < kL1Iter_; ++l1Iter) {
            uint64_t curKL1 = (l1Iter + 1 == kL1Iter_) ? (k_ - l1Iter * kL1_) : kL1_;
            uint16_t l1BufId = abL1LoopCnt_ & 1;
            // 1. GM -> L1，A/B双buffer
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            CopyAInL1(aGlobal, l1Iter * kL1_, curML1, curKL1, l1BufId);
            CopyBInL1(bGlobal, l1Iter * kL1_, curNL1, curKL1, l1BufId);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            // 2. L1 -> L0 -> Mmad，L0乒乓
            uint64_t kL0Iter = Cmct::Gemm::CeilDiv(curKL1, baseK_);
            for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
                uint64_t curKL0 = (iter1 + 1 == kL0Iter) ? (curKL1 - iter1 * baseK_) : baseK_;
                uint16_t l0BufId = l0PingPong_ & 0x1;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BufId);
                CopyInL0A(l1BufId, iter1 * baseK_, curML1, curKL1, curKL0, l0BufId);
                bool needBias = isBias_ && l1Iter == 0 && iter1 == 0;
                CopyBiasInBT(curNL1, needBias);
                CopyInL0B(l1BufId, iter1 * baseK_, curNL1, curKL1, curKL0, l0BufId);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BufId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BufId);
                bool isLastK = (l1Iter + 1 == kL1Iter_) && (iter1 + 1 == kL0Iter);
                MmadCompute(l0cOffset, l0BufId, curML1, curNL1, curKL0, needBias, l1Iter == 0 && iter1 == 0, isLastK);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BufId);
                l0PingPong_++;
            }
            // L1 buffer数据已全部读入L0，释放给下一轮MTE2
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            abL1LoopCnt_++;
        }

        // 3. L0C -> GM，fixpipe随路反量化
        AscendC::LocalTensor<L0CType> c1Local = c1Local_[l0cOffset];
        if constexpr (AscendC::IsSameType<T, uint64_t>::value || AscendC::IsSameType<CType, int32_t>::value) {
            CopyFixpipeScalar(cGlobal, c1Local, curML1, curNL1);
        } else {
            CopyFixpipeTensor(cGlobal, c1Local, curML1, curNL1);
            // scale已被fixpipe读取，释放L1空间
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(A16W8_SCALE_L1_FLAG);
        }
        if (enableL0cPingPong_) {
            l0cPingPong_++;
        }
    }

private:
    __aicore__ inline void CopyAInL1(const AscendC::GlobalTensor<AType>& aGlobal, uint64_t kGmOffset, uint64_t curML1,
                                     uint64_t curKL1, uint16_t l1BufId)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = transA ? curKL1 : curML1;
        uint64_t dDim = transA ? curML1 : curKL1;
        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = transA ? m_ : k_;
        nd2nzParams.dstNzC0Stride = Cmct::Gemm::CeilAlign(nDim, AscendC::BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        uint64_t gmOffset = transA ? kGmOffset * m_ : kGmOffset;
        AscendC::DataCopy(aL1Local_[aL1ByteOffset_[l1BufId] / sizeof(AType)], aGlobal[gmOffset], nd2nzParams);
    }

    __aicore__ inline void CopyBInL1(const AscendC::GlobalTensor<BType>& bGlobal, uint64_t kGmOffset, uint64_t curNL1,
                                     uint64_t curKL1, uint16_t l1BufId)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = transB ? curNL1 : curKL1;
        uint64_t dDim = transB ? curKL1 : curNL1;
        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = transB ? k_ : n_;
        nd2nzParams.dstNzC0Stride = Cmct::Gemm::CeilAlign(nDim, AscendC::BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        uint64_t gmOffset = transB ? kGmOffset : kGmOffset * n_;
        AscendC::DataCopy(bL1Local_[bL1ByteOffset_[l1BufId] / sizeof(BType)], bGlobal[gmOffset], nd2nzParams);
    }

    __aicore__ inline void CopyBiasInL1(const AscendC::GlobalTensor<BiasType>& biasGlobal, uint64_t curNL1)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_BIAS_L1_FLAG);
        AscendC::DataCopyPadParams padParams;
        // 单位为Byte
        AscendC::DataCopyParams biasParam{1, static_cast<uint16_t>(curNL1 * sizeof(BiasType)), 0, 0};
        AscendC::DataCopyPad(biasL1Local_[biasL1ByteOffset_ / sizeof(BiasType)], biasGlobal, biasParam, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(A16W8_BIAS_L1_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(A16W8_BIAS_L1_FLAG);
    }

    __aicore__ inline void CopyX2ScaleInL1(const AscendC::GlobalTensor<uint64_t>& scaleGlobal, uint64_t curNL1)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(A16W8_SCALE_L1_FLAG);
        AscendC::DataCopyPadParams padParams;
        AscendC::DataCopyParams scaleParam{1, static_cast<uint16_t>(curNL1 * sizeof(uint64_t)), 0, 0};
        AscendC::DataCopyPad(scaleL1Local_[scaleL1ByteOffset_ / sizeof(uint64_t)], scaleGlobal, scaleParam, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(A16W8_SCALE_L1_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(A16W8_SCALE_L1_FLAG);
    }

    __aicore__ inline void CopyInL0A(uint16_t l1BufId, uint64_t kL1Offset, uint64_t curML1, uint64_t curKL1,
                                     uint64_t curKL0, uint16_t l0BufId)
    {
        uint64_t mL1Align = Cmct::Gemm::CeilAlign(curML1, AscendC::BLOCK_CUBE);
        AscendC::LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        if constexpr (!transA) {
            // (M, K)
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE);
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curKL0, C0_SIZE_A);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            // (K, M)
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(curKL0, AscendC::BLOCK_CUBE);
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curML1, C0_SIZE_A);
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
            loadDataParams.dstStride = loadDataParams.kStep;
            loadDataParams.ifTranspose = true;
        }
        uint64_t aL1Offset = aL1ByteOffset_[l1BufId] / sizeof(AType) +
                             (transA ? kL1Offset * C0_SIZE_A : kL1Offset * mL1Align);
        AscendC::LoadData<AType>(l0aLocal_[l0BufId * HALF_L0A_ELEMS], aL1Local_[aL1Offset], loadDataParams);
    }

    __aicore__ inline void CopyInL0B(uint16_t l1BufId, uint64_t kL1Offset, uint64_t curNL1, uint64_t curKL1,
                                     uint64_t curKL0, uint16_t l0BufId)
    {
        uint64_t nL1Align = Cmct::Gemm::CeilAlign(curNL1, AscendC::BLOCK_CUBE);
        AscendC::LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        if constexpr (transB) {
            // (N, K)
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE);
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curKL0, C0_SIZE_W);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            // (K, N)，int8/int4非转置时kStep需按16分组再对齐到2
            loadDataParams.mStep = Cmct::Gemm::CeilDiv(curKL0, AscendC::BLOCK_CUBE);
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE) * 2; // div 8 then align to 2
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
            loadDataParams.dstStride = loadDataParams.kStep >> 1;
            loadDataParams.ifTranspose = true;
        }
        uint64_t bL1Offset = bL1ByteOffset_[l1BufId] / sizeof(BType) +
                             (transB ? kL1Offset * nL1Align : kL1Offset * C0_SIZE_W);
        AscendC::LoadData<BType>(l0bLocal_[l0BufId * HALF_L0B_ELEMS], bL1Local_[bL1Offset], loadDataParams);
    }

    __aicore__ inline void CopyBiasInBT(uint64_t curNL1, bool needBias)
    {
        if (!needBias) {
            return;
        }
        // s32场景要对齐到2，因此是align(n / biasC0, 16 / biasC0)
        uint64_t nL1Align = Cmct::Gemm::CeilAlign(curNL1, AscendC::BLOCK_CUBE);
        uint64_t btAlign = AscendC::BLOCK_CUBE / BIAS_C0;
        uint16_t burstLen = Cmct::Gemm::Align(nL1Align / BIAS_C0, btAlign);
        AscendC::DataCopyParams biasParam{1, burstLen, 0, 0};
#if __NPU_ARCH__ == 5102
        if constexpr (AscendC::IsSameType<BiasType, half>::value || AscendC::IsSameType<BiasType, bfloat16_t>::value ||  
                      AscendC::IsSameType<BiasType, float>::value) {
            biasParam.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;
        }
#endif
        AscendC::DataCopy(biasBt_, biasL1Local_[biasL1ByteOffset_ / sizeof(BiasType)], biasParam);
        // bias在L1上的空间随MTE1读完成即可释放
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(A16W8_BIAS_L1_FLAG);
    }

    __aicore__ inline void MmadCompute(uint64_t l0cOffset, uint16_t l0BufId, uint64_t curML1, uint64_t curNL1,
                                       uint64_t curKL0, bool needBias, bool isFirstK, bool isLastK)
    {
        AscendC::MmadParams mmadParams;
        mmadParams.m = curML1;
        mmadParams.n = curNL1;
        mmadParams.k = curKL0;
        mmadParams.disableGemv = true;
        mmadParams.unitFlag = isLastK ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION;
        mmadParams.cmatrixInitVal = (isFirstK && !needBias);
#if __NPU_ARCH__ == 5102
        if constexpr (AscendC::IsSameType<AType, half>::value) {
        mmadParams.fixShiftVal = shiftValue_;
        }
#endif
        if (needBias) {
            mmadParams.cmatrixSource = true;
            AscendC::Mmad(c1Local_[l0cOffset], l0aLocal_[l0BufId * HALF_L0A_ELEMS],
                          l0bLocal_[l0BufId * HALF_L0B_ELEMS], biasBt_, mmadParams);
        } else {
            mmadParams.cmatrixSource = false;
            AscendC::Mmad(c1Local_[l0cOffset], l0aLocal_[l0BufId * HALF_L0A_ELEMS],
                          l0bLocal_[l0BufId * HALF_L0B_ELEMS], mmadParams);
        }
    }

    __aicore__ inline void CopyFixpipeScalar(const AscendC::GlobalTensor<CType>& cGlobal,
                                             AscendC::LocalTensor<L0CType>& c1Local, uint64_t curML1, uint64_t curNL1)
    {
        AscendC::FixpipeParamsC310 fixpipeParams;
        fixpipeParams.nSize = curNL1;
        fixpipeParams.mSize = curML1;
        fixpipeParams.dstStride = n_;
        fixpipeParams.srcStride = Cmct::Gemm::Align(curML1, AscendC::BLOCK_CUBE);
        if constexpr (AscendC::IsSameType<CType, int8_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::REQ8;
        } else if constexpr (AscendC::IsSameType<CType, half>::value) {
            fixpipeParams.quantPre = QuantMode_t::DEQF16;
        } else if constexpr (AscendC::IsSameType<CType, bfloat16_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::QS322BF16_PRE;
        } else {
            fixpipeParams.quantPre = QuantMode_t::NoQuant;
        }
        fixpipeParams.deqScalar = scalarScale_;
        fixpipeParams.unitFlag = FINAL_ACCUMULATION;
        fixpipeParams.params = {1, 1, 1};
#if __NPU_ARCH__ == 5102
        if constexpr (AscendC::IsSameType<AType, half>::value && AscendC::IsSameType<CType, half>::value &&
                      AscendC::IsSameType<BType, half>::value) {
            fixpipeParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;
        }
#endif
        AscendC::Fixpipe(cGlobal, c1Local, fixpipeParams);
    }

    __aicore__ inline void CopyFixpipeTensor(const AscendC::GlobalTensor<CType>& cGlobal,
                                             AscendC::LocalTensor<L0CType>& c1Local, uint64_t curML1, uint64_t curNL1)
    {
        AscendC::FixpipeParamsC310 fixpipeParams;
        fixpipeParams.nSize = curNL1;
        fixpipeParams.mSize = curML1;
        fixpipeParams.dstStride = n_;
        fixpipeParams.srcStride = Cmct::Gemm::Align(curML1, AscendC::BLOCK_CUBE);
        if constexpr (AscendC::IsSameType<CType, int8_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::VREQ8;
        } else if constexpr (AscendC::IsSameType<CType, half>::value) {
            fixpipeParams.quantPre = QuantMode_t::VDEQF16;
        } else if constexpr (AscendC::IsSameType<CType, bfloat16_t>::value) {
            fixpipeParams.quantPre = QuantMode_t::VQS322BF16_PRE;
        } else {
            fixpipeParams.quantPre = QuantMode_t::NoQuant;
        }
        fixpipeParams.unitFlag = FINAL_ACCUMULATION;
        fixpipeParams.params = {1, 1, 1};
#if __NPU_ARCH__ == 5102
        if constexpr (AscendC::IsSameType<AType, half>::value && AscendC::IsSameType<CType, half>::value &&
                      AscendC::IsSameType<BType, half>::value) {
            fixpipeParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;
        }
#endif
        AscendC::Fixpipe(cGlobal, c1Local, scaleL1Local_[scaleL1ByteOffset_ / sizeof(uint64_t)], fixpipeParams);
    }

private:
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
    uint64_t kL1_{1};
    uint64_t kL1Iter_{0};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    bool isBias_{false};
    bool enableL0cPingPong_{false};
    bool isPerChannel_{false};
    uint64_t abL1LoopCnt_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
    uint64_t aL1ByteOffset_[2] = {0UL, 0UL};
    uint64_t bL1ByteOffset_[2] = {0UL, 0UL};
    uint64_t scaleL1ByteOffset_{0};
    uint64_t biasL1ByteOffset_{0};
    uint64_t scalarScale_{0};
#if __NPU_ARCH__ == 5102
    uint8_t shiftValue_{A16W8_DEFAULT_SHIFT_VALUE};
#endif

    constexpr static int32_t C0_SIZE_A = AscendC::AuxGetC0Size<AType>();
    constexpr static int32_t C0_SIZE_W = AscendC::AuxGetC0Size<BType>();
    constexpr static int32_t BIAS_C0 = AscendC::AuxGetC0Size<BiasType>();
    constexpr static uint64_t HALF_L0A_ELEMS = L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(AType);
    constexpr static uint64_t HALF_L0B_ELEMS = L0B_SIZE / DOUBLE_BUFFER_COUNT / sizeof(BType);
    constexpr static uint64_t HALF_L0C_ELEMS = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT / sizeof(L0CType);

    AscendC::LocalTensor<AType> l0aLocal_{AscendC::TPosition::A2, 0, L0A_SIZE};
    AscendC::LocalTensor<BType> l0bLocal_{AscendC::TPosition::B2, 0, L0B_SIZE};
    AscendC::LocalTensor<L0CType> c1Local_{AscendC::TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE};
    AscendC::LocalTensor<BiasType> biasBt_{AscendC::TPosition::C2, 0, BT_SIZE};
    AscendC::LocalTensor<AType> aL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<BType> bL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<BiasType> biasL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE / sizeof(BiasType)};
    AscendC::LocalTensor<uint64_t> scaleL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE / sizeof(uint64_t)};
};
} // namespace WeightQuantBatchMatmulV2::Arch35
