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
 * \file quant_batch_matmul_v3_pertoken_basic_api.h
 * \brief Per-token quant batch matmul using basic MM APIs and the pertoken-opt vector epilogue.
 */

#ifndef QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_API_H
#define QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_API_H

#include "quant_batch_matmul_v3_pertoken_opt.h"

namespace AscendC {

template <typename xType, typename wType, int fFormat, int wFormat, typename scaleType, typename yType, bool aTrans,
          bool bTrans>
class BmmDequantPertokenBasicApi
    : public BmmDequantPertokenOpt<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans> {
    using Base = BmmDequantPertokenOpt<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans>;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t C0_INT8 = 32;
    static constexpr uint32_t FRACTAL_ELEMENTS_INT8 = BLOCK_SIZE * C0_INT8;
    static constexpr uint32_t STRIDE_LIMIT = 65536;
    static constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
    static constexpr uint32_t L0AB_HALF_ELEMENTS = 32 * 1024;
    static constexpr uint32_t L0C_HALF_ELEMENTS = 16 * 1024;
    static constexpr uint32_t BIAS_BT_ELEMENTS = 256;
    static constexpr uint8_t UNIT_FLAG_NON_FINAL = 2;
    static constexpr uint8_t UNIT_FLAG_FINAL = 3;
    static constexpr uint16_t A_L1_EVENT = EVENT_ID0;
    static constexpr uint16_t B_L1_EVENT = EVENT_ID2;
    static constexpr uint16_t BIAS_L1_EVENT = EVENT_ID4;

public:
    __aicore__ inline BmmDequantPertokenBasicApi() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR y,
                                GM_ADDR workSpace, const QuantBatchMatmulV3TilingData* __restrict tilingData,
                                TPipe* tPipe)
    {
        static_assert(IsSameType<xType, int8_t>::value && IsSameType<wType, int8_t>::value,
                      "The pertoken basic-api template only supports int8 inputs.");
        static_assert(Base::aFormat == CubeFormat::ND, "The pertoken basic-api template only supports ND A.");
        static_assert((bTrans && Base::bFormat == CubeFormat::ND) || (!bTrans && Base::bFormat == CubeFormat::NZ),
                      "The pertoken basic-api template only supports transposed ND B or non-transposed NZ B.");
        static_assert(!aTrans, "The pertoken basic-api template does not support transposed A.");

        // Reuse all address calculation and vector-buffer initialization from pertoken-opt, but do not initialize
        // MatmulImpl. The cube path below is entirely composed from GM/L1/L0/Mmad/Fixpipe basic APIs.
        Base::template Init<false>(x1, x2, bias, scale, pertokenScale, y, workSpace, tilingData, tPipe);
        baseK_ = tilingData->matmulTiling.baseK;
        if ASCEND_IS_AIC {
            InitCubeBuffers();
            InitCubeEvents();
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t batchDim = DequantBmm::CeilDiv(Base::batch_, Base::singleCoreBatch_);
        uint32_t mDim = DequantBmm::CeilDiv(Base::m_, Base::singleCoreM_);
        uint32_t nDim = DequantBmm::CeilDiv(Base::n_, Base::singleCoreN_);
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        uint32_t divideBatchcoreNum = Base::usedCoreNum_ / batchDim;
        uint32_t mCoreIndx = (Base::blockIdx_ % divideBatchcoreNum) % mDim;
        uint32_t nCoreIndx = (Base::blockIdx_ % divideBatchcoreNum) / mDim;
        uint32_t batchCoreIndx = Base::blockIdx_ / divideBatchcoreNum;

        uint32_t gmUseBatch = Base::batch_ - batchCoreIndx * Base::singleCoreBatch_;
        uint32_t singleCoreBatchUpdate = gmUseBatch < Base::singleCoreBatch_ ? gmUseBatch : Base::singleCoreBatch_;
        uint32_t gmUseM = Base::m_ - mCoreIndx * Base::singleCoreM_;
        uint32_t singleCoreMUpdate = gmUseM < Base::singleCoreM_ ? gmUseM : Base::singleCoreM_;
        uint32_t gmUseN = Base::n_ - nCoreIndx * Base::singleCoreN_;
        uint32_t singleCoreNUpdate = gmUseN < Base::singleCoreN_ ? gmUseN : Base::singleCoreN_;

        uint32_t mLoops = DequantBmm::CeilDiv(singleCoreMUpdate, Base::baseM_);
        uint32_t nLoops = DequantBmm::CeilDiv(singleCoreNUpdate, Base::baseN_);
        for (uint32_t batchIdx = 0; batchIdx < singleCoreBatchUpdate; ++batchIdx) {
            Base::CalcOffset(batchIdx, batchCoreIndx, mCoreIndx, nCoreIndx);
            for (uint32_t mIdx = 0; mIdx < mLoops; ++mIdx) {
                uint32_t singleM = mIdx == mLoops - 1 ? singleCoreMUpdate - (mLoops - 1) * Base::baseM_ : Base::baseM_;
                Base::CalcMAxisOffset(mIdx, nLoops);
                if ASCEND_IS_AIV {
                    if (GetSubBlockIdx() == 0) {
                        Base::PertokenGm2Ub(singleM);
                    }
                }
                bool isNotFirst = batchIdx != 0 || mIdx != 0;
                bool isNotLast = mIdx != mLoops - 1 || batchIdx != singleCoreBatchUpdate - 1;
                MMDequantCompute(singleM, singleCoreNUpdate, isNotFirst, isNotLast);
            }
        }

        if ASCEND_IS_AIC {
            EndCubeEvents();
        }
        if ASCEND_IS_AIV {
            Base::vecQuePertokenScale_.FreeTensor(Base::pertokenScaleLocal_);
        }
    }

private:
    __aicore__ inline uint32_t Align16(uint32_t value) const
    {
        return (value + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
    }
    __aicore__ inline uint32_t Align32(uint32_t value) const { return (value + C0_INT8 - 1) / C0_INT8 * C0_INT8; }
    __aicore__ inline uint32_t Align256Bytes(uint32_t value) const { return (value + 255U) / 256U * 256U; }

    __aicore__ inline void InitCubeBuffers()
    {
        uint32_t aL1Bytes = Align256Bytes(Base::baseM_ * baseK_ * sizeof(xType));
        uint32_t bL1Bytes = Align256Bytes(Base::baseN_ * baseK_ * sizeof(wType));
        l1A_ = LocalTensor<xType>(TPosition::A1, 0, aL1Bytes / sizeof(xType));
        l1B_ = LocalTensor<wType>(TPosition::A1, aL1Bytes, bL1Bytes / sizeof(wType));
        l1Bias_ = LocalTensor<int32_t>(TPosition::A1, aL1Bytes + bL1Bytes, Base::baseN_);
        l0A_ = LocalTensor<xType>(TPosition::A2, 0, L0AB_HALF_ELEMENTS * DOUBLE_BUFFER_NUM);
        l0B_ = LocalTensor<wType>(TPosition::B2, 0, L0AB_HALF_ELEMENTS * DOUBLE_BUFFER_NUM);
        l0C_ = LocalTensor<int32_t>(TPosition::CO1, 0, L0C_HALF_ELEMENTS * DOUBLE_BUFFER_NUM);
    }

    __aicore__ inline void InitCubeEvents()
    {
        SetFlag<HardEvent::MTE1_MTE2>(A_L1_EVENT);
        SetFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT);
        SetFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        // Each half of L0C can be consumed by M only after its previous Fixpipe has completed.
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
    }

    __aicore__ inline void EndCubeEvents()
    {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(A_L1_EVENT);
        WaitFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT);
        WaitFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    }

    __aicore__ inline void CopyTileA(const GlobalTensor<xType>& src, uint32_t mActual, uint32_t mAlign,
                                     uint32_t kActual, uint32_t kAlign)
    {
        if (Base::m_ == 1 || mActual == 1) {
            DataCopy(l1A_, src, DataCopyParams(1, (mActual * kActual + C0_INT8 - 1) / C0_INT8, 0, 0));
        } else {
            CopyNdToNz(l1A_, src, mActual, mAlign, kActual, Base::k_);
        }
    }

    __aicore__ inline void CopyTileB(const GlobalTensor<wType>& src, uint32_t nActual, uint32_t nAlign,
                                     uint32_t kActual, uint32_t kAlign)
    {
        if constexpr (bTrans) {
            // transB maps the logical N x K tile directly to NZ in one Nd2Nz DataCopy whenever the hardware stride
            // is representable. This mirrors CMCT and avoids decomposing the common path into K instructions.
            CopyNdToNz(l1B_, src, nActual, nAlign, kActual, Base::k_);
        } else {
            // B[K, N] is already NZ: (n1, k1, k0, n0). Copy one K slice from every 32-column N block and pad the
            // L1 K stride from the NZ K alignment (16) to the int8 cube alignment (32).
            uint32_t kNzAlign = Align16(kActual);
            DataCopyExtParams copyParams;
            copyParams.blockCount = static_cast<uint16_t>(nAlign / C0_INT8);
            copyParams.blockLen = kNzAlign * C0_INT8;
            copyParams.srcStride = (Align16(Base::k_) - kNzAlign) * C0_INT8;
            copyParams.dstStride = kAlign - kNzAlign;
            DataCopyPadExtParams<uint8_t> padParams;
            DataCopyPad(l1B_.template ReinterpretCast<uint8_t>(), src.template ReinterpretCast<uint8_t>(), copyParams,
                        padParams);
        }
    }

    template <typename dataType>
    __aicore__ inline void CopyNdToNz(const LocalTensor<dataType>& dst, const GlobalTensor<dataType>& src,
                                      uint32_t rowActual, uint32_t rowAlign, uint32_t columnActual,
                                      uint32_t srcRowStride)
    {
        if (srcRowStride < STRIDE_LIMIT) {
            DataCopy(dst, src, Nd2NzParams(1, rowActual, columnActual, 0, srcRowStride, rowAlign, 1, 0));
            return;
        }
        for (uint32_t rowIdx = 0; rowIdx < rowActual; ++rowIdx) {
            DataCopy(dst[rowIdx * C0_INT8], src[rowIdx * srcRowStride],
                     Nd2NzParams(1, 1, columnActual, 0, 0, rowAlign, 0, 0));
        }
    }

    __aicore__ inline void LoadTileA(const LocalTensor<xType>& dst, uint32_t mActual, uint32_t mAlign, uint32_t kAlign)
    {
        if (Base::m_ == 1 || (mActual == 1 && !aTrans)) {
            LoadData(dst, l1A_, LoadData2dParams(0, kAlign / C0_INT8, 1, 0, 0, false, 0));
            return;
        }
        for (uint32_t mBlockIdx = 0; mBlockIdx < mAlign / BLOCK_SIZE; ++mBlockIdx) {
            LoadData(dst[mBlockIdx * kAlign / C0_INT8 * FRACTAL_ELEMENTS_INT8], l1A_[mBlockIdx * FRACTAL_ELEMENTS_INT8],
                     LoadData2dParams(0, static_cast<uint16_t>(kAlign / C0_INT8), mAlign / BLOCK_SIZE, 0, 0, false, 0));
        }
    }

    __aicore__ inline void LoadTileB(const LocalTensor<wType>& dst, uint32_t nAlign, uint32_t kAlign)
    {
        if constexpr (bTrans) {
            // For transposed B this emits exactly one non-transpose LoadData for the complete basic block.
            LoadData(
                dst, l1B_,
                LoadData2dParams(0, static_cast<uint16_t>(nAlign * kAlign / FRACTAL_ELEMENTS_INT8), 1, 0, 0, false, 0));
        } else {
            // Convert the NZ weight layout (n1, k1, k0, n0) to the L0B layout in one transposed LoadData, matching
            // CMCT's non-transposed weight-NZ path.
            LoadData2DParamsV2 params;
            params.mStep = kAlign / BLOCK_SIZE;
            params.kStep = nAlign / C0_INT8;
            params.srcStride = kAlign / BLOCK_SIZE;
            params.dstStride = nAlign / BLOCK_SIZE;
            params.ifTranspose = true;
            LoadData(dst, l1B_, params);
        }
    }

    __aicore__ inline void CopyBiasToBt(uint32_t nActual, uint32_t nAlign, uint32_t btOffset)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
        DataCopyParams gmToL1Params{1, static_cast<uint16_t>(nActual * sizeof(int32_t)), 0, 0};
        DataCopyPadParams padParams;
        DataCopyPad(l1Bias_, Base::biasGmInt32_[Base::offsetBias_], gmToL1Params, padParams);
        SetFlag<HardEvent::MTE2_MTE1>(BIAS_L1_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(BIAS_L1_EVENT);
        uint16_t burstLength = static_cast<uint16_t>(((nAlign / 8U) + 1U) / 2U * 2U);
        DataCopy(biasBt_[btOffset], l1Bias_, DataCopyParams{1, burstLength, 0, 0});
        SetFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
    }

    __aicore__ inline void BasicApiMMCompute(uint32_t singleM, uint32_t singleN)
    {
        uint32_t mAlign = Align16(singleM);
        uint32_t nAlign = bTrans ? Align16(singleN) : Align32(singleN);
        uint32_t kLoops = DequantBmm::CeilDiv(Base::singleCoreK_, baseK_);
        uint16_t l0cEvent = l0cPingPong_ & 1U;
        uint32_t l0cOffset = l0cEvent * L0C_HALF_ELEMENTS;
        uint32_t biasBtOffset = l0cEvent * Base::baseN_;
        bool withInt32Bias = Base::hasBias_ != 0U && Base::biasDtype_ == DT_INT32;

        WaitFlag<HardEvent::FIX_M>(l0cEvent);
        if (withInt32Bias) {
            CopyBiasToBt(singleN, nAlign, biasBtOffset);
        }

        for (uint32_t kIdx = 0; kIdx < kLoops; ++kIdx) {
            uint32_t kActual = kIdx == kLoops - 1 ? Base::singleCoreK_ - (kLoops - 1) * baseK_ : baseK_;
            uint32_t kAlign = Align32(kActual);
            uint64_t kOffset = static_cast<uint64_t>(kIdx) * baseK_;
            uint64_t aOffset = aTrans ? kOffset * Base::m_ : kOffset;
            uint64_t bOffset = bTrans ? kOffset : kOffset * C0_INT8;

            WaitFlag<HardEvent::MTE1_MTE2>(A_L1_EVENT);
            CopyTileA(Base::xGm_[Base::offsetA_ + aOffset], singleM, mAlign, kActual, kAlign);
            SetFlag<HardEvent::MTE2_MTE1>(A_L1_EVENT);
            WaitFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT);
            CopyTileB(Base::weightGm_[Base::offsetB_ + bOffset], singleN, nAlign, kActual, kAlign);
            SetFlag<HardEvent::MTE2_MTE1>(B_L1_EVENT);

            uint16_t l0Event = kIdx & 1U;
            LocalTensor<xType> l0ATile = l0A_[l0Event * L0AB_HALF_ELEMENTS];
            LocalTensor<wType> l0BTile = l0B_[l0Event * L0AB_HALF_ELEMENTS];
            WaitFlag<HardEvent::M_MTE1>(l0Event);
            WaitFlag<HardEvent::MTE2_MTE1>(A_L1_EVENT);
            LoadTileA(l0ATile, singleM, mAlign, kAlign);
            SetFlag<HardEvent::MTE1_MTE2>(A_L1_EVENT);
            WaitFlag<HardEvent::MTE2_MTE1>(B_L1_EVENT);
            LoadTileB(l0BTile, nAlign, kAlign);
            SetFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT);
            SetFlag<HardEvent::MTE1_M>(l0Event);
            WaitFlag<HardEvent::MTE1_M>(l0Event);

            bool firstK = kIdx == 0;
            MmadParams params;
            params.m = singleM;
            params.n = bTrans ? singleN : nAlign;
            params.k = kActual;
            params.disableGemv = true;
            params.unitFlag = kIdx == kLoops - 1 ? UNIT_FLAG_FINAL : UNIT_FLAG_NON_FINAL;
            params.cmatrixSource = firstK && withInt32Bias;
            params.cmatrixInitVal = firstK && !withInt32Bias;
            if (firstK && withInt32Bias) {
                Mmad(l0C_[l0cOffset], l0ATile, l0BTile, biasBt_[biasBtOffset], params);
            } else {
                Mmad(l0C_[l0cOffset], l0ATile, l0BTile, params);
            }
            SetFlag<HardEvent::M_MTE1>(l0Event);
        }

        SetFlag<HardEvent::M_FIX>(l0cEvent);
        WaitFlag<HardEvent::M_FIX>(l0cEvent);
        FixpipeParamsV220 fixpipeParams(singleN, singleM, mAlign, singleN, false);
        fixpipeParams.quantPre = QuantMode_t::NoQuant;
        fixpipeParams.unitFlag = UNIT_FLAG_FINAL;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(Base::mmOutGm_[Base::offsetC_], l0C_[l0cOffset], fixpipeParams);
        SetFlag<HardEvent::FIX_M>(l0cEvent);
        ++l0cPingPong_;
    }

    __aicore__ inline void MMDequantCompute(uint32_t singleM, uint32_t singleN, bool isNotFirstBatch,
                                            bool isNotLastBatch)
    {
        uint32_t fixpNTimes = DequantBmm::CeilDiv(singleN, Base::baseN_);
        uint32_t curAicN = Base::baseN_;
        uint32_t fixpNInnerTimes = 15;
        uint32_t fixpNOuterTimes = DequantBmm::CeilDiv(fixpNTimes, fixpNInnerTimes);
        uint32_t realFixpInnerIdx = 0;
        for (uint32_t fixpOuterIdx = 0; fixpOuterIdx < fixpNOuterTimes; ++fixpOuterIdx) {
            if ASCEND_IS_AIC {
                if (isNotFirstBatch || fixpOuterIdx > 0) {
                    WaitEvent(0x5);
                }
            }

            for (uint32_t fixpInnerIdx = 0; fixpInnerIdx < fixpNInnerTimes; ++fixpInnerIdx) {
                if (realFixpInnerIdx == fixpNTimes - 1) {
                    curAicN = singleN - Base::baseN_ * (fixpNTimes - 1);
                    fixpNInnerTimes = fixpInnerIdx;
                }
                Base::CalcNAxisOffset(realFixpInnerIdx);
                if ASCEND_IS_AIC {
                    BasicApiMMCompute(singleM, curAicN);
                    NotifyEvent<PIPE_FIX>(0x4);
                }

                if ASCEND_IS_AIV {
                    LocalTensor<float> broadcastFp32 = Base::broadcastFp32Tmp_.template Get<float>();
                    if (GetSubBlockIdx() == 0) {
                        Base::PreUbProcess(broadcastFp32, singleM, curAicN);
                    }
                    WaitEvent(0x4);
                    if (GetSubBlockIdx() == 0) {
                        Base::PostUbProcess(broadcastFp32, singleM, curAicN);
                    }
                }
                ++realFixpInnerIdx;
            }

            if ASCEND_IS_AIV {
                if (isNotLastBatch || fixpOuterIdx != fixpNOuterTimes - 1) {
                    NotifyEvent<PIPE_MTE2>(0x5);
                }
            }
        }
    }

private:
    LocalTensor<xType> l1A_;
    LocalTensor<wType> l1B_;
    LocalTensor<int32_t> l1Bias_;
    LocalTensor<xType> l0A_;
    LocalTensor<wType> l0B_;
    LocalTensor<int32_t> l0C_;
    LocalTensor<int32_t> biasBt_{TPosition::C2, 0, BIAS_BT_ELEMENTS};
    uint32_t baseK_{0};
    uint32_t l0cPingPong_{0};
};
} // namespace AscendC

#endif // QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_API_H
