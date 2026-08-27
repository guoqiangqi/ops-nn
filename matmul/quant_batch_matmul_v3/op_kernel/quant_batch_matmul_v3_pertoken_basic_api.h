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
#include "../../transpose_batch_mat_mul/op_kernel/utils/iterator.h"
#include "../../transpose_batch_mat_mul/op_kernel/utils/mem.h"

namespace AscendC {

template <typename xType, typename wType, int fFormat, int wFormat, typename scaleType, typename yType, bool aTrans,
          bool bTrans>
class BmmDequantPertokenBasicApi
    : public BmmDequantPertokenOpt<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans> {
    using Base = BmmDequantPertokenOpt<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans>;
    using OcBuffer = PpMatMulNS::OnChipBuffer<PpMatMulNS::ArchType::ASCEND_V220>;
    using CopyGmToL1 = PpMatMulNS::gm_to_l1<PpMatMulNS::ArchType::ASCEND_V220, xType, PpMatMulNS::DataFormat::ND,
                                            PpMatMulNS::DataFormat::NZ>;
    using CopyGmToL1Vector = PpMatMulNS::gm_to_l1<PpMatMulNS::ArchType::ASCEND_V220, xType, PpMatMulNS::DataFormat::ND,
                                                  PpMatMulNS::DataFormat::ND>;
    using LoadL1ToL0A = PpMatMulNS::l1_to_l0_a<PpMatMulNS::ArchType::ASCEND_V220, xType, aTrans,
                                               PpMatMulNS::DataFormat::ZN, PpMatMulNS::DataFormat::ZZ>;
    using LoadL1ToL0AVector = PpMatMulNS::l1_to_l0_a<PpMatMulNS::ArchType::ASCEND_V220, xType, false,
                                                     PpMatMulNS::DataFormat::VECTOR, PpMatMulNS::DataFormat::VECTOR>;
    using LoadL1ToL0B = PpMatMulNS::l1_to_l0_b<PpMatMulNS::ArchType::ASCEND_V220, wType, bTrans,
                                               PpMatMulNS::DataFormat::ZN, PpMatMulNS::DataFormat::NZ>;

    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t C0_INT8 = 32;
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
        static_assert(Base::aFormat == CubeFormat::ND && Base::bFormat == CubeFormat::ND,
                      "The pertoken basic-api template only supports ND inputs.");
        static_assert(!aTrans, "The pertoken basic-api template does not support transposed A.");
        static_assert(bTrans, "The pertoken basic-api template is enabled for transposed B only.");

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
        l1A_ = onChipBuffer_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_CB, xType>(0);
        l1B_ = onChipBuffer_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_CB, wType>(aL1Bytes);
        l1Bias_ = onChipBuffer_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_CB, int32_t>(aL1Bytes + bL1Bytes);
        l0A_ = onChipBuffer_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_L0A, xType>(0);
        l0B_ = onChipBuffer_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_L0B, wType>(0);
        l0C_ = onChipBuffer_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_L0C, int32_t>(0);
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
            CopyGmToL1Vector(l1A_, src, mActual, mAlign, Base::m_, kActual, kAlign, Base::k_);
        } else if constexpr (aTrans) {
            CopyGmToL1(l1A_, src, kActual, kAlign, Base::k_, mActual, mAlign, Base::m_);
        } else {
            CopyGmToL1(l1A_, src, mActual, mAlign, Base::m_, kActual, kAlign, Base::k_);
        }
    }

    __aicore__ inline void CopyTileB(const GlobalTensor<wType>& src, uint32_t nActual, uint32_t nAlign,
                                     uint32_t kActual, uint32_t kAlign)
    {
        // transB maps the logical N x K tile directly to NZ in one Nd2Nz DataCopy whenever the hardware stride is
        // representable. This mirrors CMCT and avoids decomposing the common B-transpose path into K instructions.
        CopyGmToL1(l1B_, src, nActual, nAlign, Base::n_, kActual, kAlign, Base::k_);
    }

    __aicore__ inline void LoadTileA(const LocalTensor<xType>& dst, uint32_t mActual, uint32_t mAlign, uint32_t kAlign)
    {
        if (Base::m_ == 1 || (mActual == 1 && !aTrans)) {
            LoadL1ToL0AVector(dst, l1A_, 0, kAlign / C0_INT8, 0, 1, 0, 0);
        } else if constexpr (aTrans) {
            LoadL1ToL0A(dst, l1A_, mAlign, kAlign, kAlign / BLOCK_SIZE, 1, kAlign / C0_INT8, 1);
        } else {
            LoadL1ToL0A(dst, l1A_, mAlign, kAlign, 1, mAlign / BLOCK_SIZE, kAlign / C0_INT8, 1);
        }
    }

    __aicore__ inline void LoadTileB(const LocalTensor<wType>& dst, uint32_t nAlign, uint32_t kAlign)
    {
        // For transposed B this specialization emits exactly one non-transpose LoadData for the complete basic block.
        LoadL1ToL0B(dst, l1B_, nAlign, kAlign, 1, nAlign / BLOCK_SIZE, 1, kAlign / C0_INT8);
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
        uint32_t nAlign = Align16(singleN);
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
            uint64_t bOffset = kOffset; // bTrans is required by this template.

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
            params.n = singleN;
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
    OcBuffer onChipBuffer_;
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
