/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_base_impl.h
 * \brief Base class implementation for quantized batch matmul v3 variants
 */
#ifndef QUANT_BATCH_MATMUL_V3_BASE_IMPL_H
#define QUANT_BATCH_MATMUL_V3_BASE_IMPL_H

#include "quant_batch_matmul_v3_base.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace AscendC {

template <typename xType, typename wType, int fFormat, int wFormat, typename scaleType, typename yType, bool aTrans, bool bTrans,
          typename Derived, typename MatmulType>
class QuantBatchMatmulV3BaseImpl {
public:
    __aicore__ inline QuantBatchMatmulV3BaseImpl() {}

protected:
    GlobalTensor<xType> xGm_;
    GlobalTensor<wType> weightGm_;
    GlobalTensor<int32_t> biasGmInt32_;
    GlobalTensor<bfloat16_t> biasGmBf16_;
    GlobalTensor<half> biasGmFp16_;
    GlobalTensor<float> biasGmFp32_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<scaleType> scaleGm_;

    TPipe *pipe_;

    TQue<QuePosition::VECIN, 1> vecQueSrc_;
    TQue<QuePosition::VECIN, 1> vecQueScale_;
    TQue<QuePosition::VECIN, 1> vecQueBias_;
    TBuf<TPosition::VECCALC> vecQueTmp_;
    TQue<QuePosition::VECOUT, 1> vecQueOut_;
    TBuf<TPosition::VECCALC> biasFp32Tmp_;
    TBuf<TPosition::VECCALC> outFp32Tmp_;

    uint32_t curBlockIdx_;
    uint32_t blockIdx_;

    uint32_t hasBias_;
    uint32_t biasDtype_ = 0;
    uint32_t biasDtypeSize_ = 0;
    scaleType scaleScalar_;
    uint64_t offsetA_;
    uint64_t offsetB_;
    uint64_t offsetC_;
    uint64_t offsetBias_;
    uint64_t offsetScale_;

    uint32_t isPerTensor_;
    uint32_t biasThreeDim_;
    uint32_t batch_;
    uint32_t batchA_;
    uint32_t batchB_;
    uint32_t singleCoreBatch_;
    uint32_t m_;
    uint32_t n_;
    uint32_t k_;
    uint32_t singleCoreM_;
    uint32_t singleCoreN_;
    uint32_t singleTimeM_;
    uint32_t singleTimeN_;
    uint32_t singleCoreK_;
    uint32_t usedCoreNum_;
    uint32_t baseM_;
    uint32_t baseN_;
    bool isMouter_;

    uint32_t ubCalcM_;
    uint32_t ubCalcN_;
    uint32_t ubTmpBuffer_;

    MatmulType mm;

    __aicore__ inline void InitTilingData(const QuantBatchMatmulV3TilingData *tilingData)
    {
        hasBias_ = tilingData->matmulTiling.isBias;
        isPerTensor_ = tilingData->params.isPerTensor;
        biasDtype_ = tilingData->params.biasDtype;
        if (biasDtype_ == DT_INT32 || biasDtype_ == DT_FLOAT) {
            biasDtypeSize_ = sizeof(int32_t);
        } else {
            biasDtypeSize_ = sizeof(half);
        }
        batchA_ = tilingData->params.batchA;
        batchB_ = tilingData->params.batchB;
        batch_ = tilingData->params.batchC;
        singleCoreBatch_ = tilingData->params.singleCoreBatch;
        biasThreeDim_ = tilingData->params.biasThreeDim;
        m_ = tilingData->matmulTiling.M;
        n_ = tilingData->matmulTiling.N;
        k_ = tilingData->matmulTiling.Ka;
        singleCoreM_ = tilingData->params.realSingleCoreM;
        singleCoreN_ = tilingData->params.realSingleCoreN;
        singleTimeM_ = tilingData->matmulTiling.singleCoreM;
        singleTimeN_ = tilingData->matmulTiling.singleCoreN;
        singleCoreK_ = tilingData->matmulTiling.singleCoreK;
        usedCoreNum_ = tilingData->matmulTiling.usedCoreNum;

        baseM_ = tilingData->matmulTiling.baseM;
        baseN_ = tilingData->matmulTiling.baseN;
        isMouter_ = tilingData->matmulTiling.iterateOrder == 0;
        ubCalcM_ = tilingData->params.ubCalcM;
        ubCalcN_ = tilingData->params.ubCalcN;
        ubTmpBuffer_ = tilingData->params.needUbBuffer;
    }

    __aicore__ inline void CalcOffset(uint32_t batchIndex, uint32_t batchCoreIndx, uint32_t mCoreIndx,
                                      uint32_t nCoreIndx)
    {
        static constexpr CubeFormat aFormat = DequantBmm::GetFormat(fFormat);
        static constexpr CubeFormat bFormat = DequantBmm::GetFormat(wFormat);

        uint64_t batchAOffset = static_cast<uint64_t>((batchCoreIndx * (singleCoreBatch_) + batchIndex) % batchA_);
        uint64_t batchBOffset = static_cast<uint64_t>((batchCoreIndx * (singleCoreBatch_) + batchIndex) % batchB_);
        uint64_t batchCOffset = static_cast<uint64_t>(batchCoreIndx * (singleCoreBatch_) + batchIndex);
        uint64_t mOffset = static_cast<uint64_t>(mCoreIndx * singleCoreM_);
        uint64_t nOffset = static_cast<uint64_t>(nCoreIndx * singleCoreN_);

        if constexpr (aFormat == CubeFormat::ND) {
            offsetA_ = (aTrans > 0) ? mOffset : mOffset * k_;
            offsetA_ = batchAOffset * static_cast<uint64_t>(k_ * m_) + offsetA_;
        } else if constexpr (aFormat == CubeFormat::NZ) {
            if constexpr (aTrans) {
                offsetA_ =
                    DequantBmm::Align(k_, BMM_BLOCK_NUM) * DequantBmm::Align(mOffset, K0_INT8) +
                    batchAOffset * DequantBmm::Align(k_, BMM_BLOCK_NUM) *
                        DequantBmm::Align(m_, K0_INT8);
            } else {
                offsetA_ = DequantBmm::Align(mOffset, BMM_BLOCK_NUM) * K0_INT8 +
                           batchAOffset * DequantBmm::Align(k_, K0_INT8) *
                               DequantBmm::Align(m_, BMM_BLOCK_NUM);
            }
        }

        if constexpr (bFormat == CubeFormat::ND) {
            offsetB_ = (bTrans > 0) ? nOffset * k_ : nOffset;
            offsetB_ = batchBOffset * static_cast<uint64_t>(k_ * n_) + offsetB_;
        } else if constexpr (bFormat == CubeFormat::NZ) {
            if constexpr (bTrans) {
                offsetB_ = DequantBmm::Align(nOffset, BMM_BLOCK_NUM) * K0_INT8 +
                           batchBOffset * DequantBmm::Align(n_, BMM_BLOCK_NUM) *
                               DequantBmm::Align(k_, K0_INT8);
            } else {
                offsetB_ =
                    DequantBmm::Align(nOffset, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM) +
                    batchBOffset * DequantBmm::Align(n_, K0_INT8) *
                        DequantBmm::Align(k_, BMM_BLOCK_NUM);
            }
        }

        offsetC_ = batchCOffset * static_cast<uint64_t>(m_ * n_) + mOffset * n_ + nOffset;

        offsetBias_ = nOffset;
        offsetScale_ = offsetBias_;
        if (biasThreeDim_) {
            offsetBias_ = batchCOffset * n_ + offsetBias_;
        }

        static_cast<Derived*>(this)->CalcOffsetImpl(batchIndex, batchCoreIndx, mCoreIndx, nCoreIndx,
                                                     batchCOffset, mOffset, nOffset);
    }

    __aicore__ inline void CalcMAxisOffset(uint32_t loopIdx, uint32_t nLoops)
    {
        static constexpr CubeFormat aFormat = DequantBmm::GetFormat(fFormat);
        static constexpr CubeFormat bFormat = DequantBmm::GetFormat(wFormat);

        if (loopIdx == 0) {
            return;
        }
        if constexpr (aFormat == CubeFormat::ND) {
            offsetA_ += (aTrans > 0) ? singleTimeM_ : singleTimeM_ * k_;
        } else if constexpr (aFormat == CubeFormat::NZ) {
            offsetA_ += (aTrans > 0) ? singleTimeM_ * k_ : singleTimeM_ * K0_INT8;
        }

        uint64_t nOffset = singleTimeN_ * (nLoops - 1);
        offsetC_ = offsetC_ - nOffset + singleTimeM_ * n_;
        if (nLoops > 1) {
            if constexpr (bFormat == CubeFormat::ND) {
                offsetB_ -= (bTrans > 0) ? nOffset * k_ : nOffset;
            } else if constexpr (bFormat == CubeFormat::NZ) {
                if constexpr (bTrans) {
                    offsetB_ -= DequantBmm::Align(nOffset, BMM_BLOCK_NUM) * K0_INT8;
                } else {
                    offsetB_ -=
                        DequantBmm::Align(nOffset, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM);
                }
            }
            offsetBias_ -= nOffset;
            offsetScale_ -= nOffset;
        }

        static_cast<Derived*>(this)->CalcMAxisOffsetImpl(loopIdx, nLoops);
    }

    __aicore__ inline void CalcNAxisOffset(uint32_t loopIdx)
    {
        static constexpr CubeFormat bFormat = DequantBmm::GetFormat(wFormat);

        if (loopIdx == 0) {
            return;
        }
        if constexpr (bFormat == CubeFormat::ND) {
            offsetB_ += (bTrans > 0) ? singleTimeN_ * k_ : singleTimeN_;
        } else if constexpr (bFormat == CubeFormat::NZ) {
            if constexpr (bTrans) {
                offsetB_ += DequantBmm::Align(singleTimeN_, BMM_BLOCK_NUM) * K0_INT8;
            } else {
                offsetB_ +=
                    DequantBmm::Align(singleTimeN_, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM);
            }
        }

        offsetC_ += singleTimeN_;
        offsetBias_ += singleTimeN_;
        offsetScale_ += singleTimeN_;
    }

    __aicore__ inline void BiasGm2Ub(LocalTensor<bfloat16_t> &oriBiasBf16, LocalTensor<half> &oriBiasFp16,
                                     LocalTensor<float> &oriBiasFp32, DataCopyPadParams padParams,
                                     uint64_t baseNOfffset, uint32_t curAivN)
    {
        DataCopyParams bias2UbParams{1, 0, 0, 0};
        bias2UbParams.blockLen = curAivN * biasDtypeSize_;
        uint64_t biasOffset = offsetBias_ + baseNOfffset;

        if (biasDtype_ == DT_BF16) {
            DataCopyPad(oriBiasBf16, biasGmBf16_[biasOffset], bias2UbParams, padParams);
        } else if (biasDtype_ == DT_FLOAT16) {
            DataCopyPad(oriBiasFp16, biasGmFp16_[biasOffset], bias2UbParams, padParams);
        } else if (biasDtype_ == DT_FLOAT) {
            DataCopyPad(oriBiasFp32, biasGmFp32_[biasOffset], bias2UbParams, padParams);
        }
    }

    __aicore__ inline void Bf16ScaleGm2Ub(LocalTensor<scaleType> &scaleLocal, GlobalTensor<scaleType> &scaleGm_,
                                          DataCopyPadParams padParams, uint64_t baseNOfffset, uint32_t curAivN)
    {
        DataCopyParams scale2UbParams{1, 0, 0, 0};
        scale2UbParams.blockLen = curAivN * sizeof(scaleType);
        uint64_t scaleOffset = offsetScale_ + baseNOfffset;
        DataCopyPad(scaleLocal, scaleGm_[scaleOffset], scale2UbParams, padParams);
    }

    __aicore__ inline void DequantMOuterSplit(uint32_t singleM, uint32_t singleN, uint32_t fixpMtimes,
                                              uint32_t fixpNtimes)
    {
        uint32_t curAicOuter = baseM_;
        uint32_t curAicInner = baseN_;
        for (uint32_t fixpOuterIdx = 0; fixpOuterIdx < fixpMtimes; ++fixpOuterIdx) {
            if (fixpOuterIdx == fixpMtimes - 1) {
                curAicOuter = singleM - baseM_ * (fixpMtimes - 1);
            }
            for (uint32_t fixpInnerIdx = 0; fixpInnerIdx < fixpNtimes; ++fixpInnerIdx) {
                if (fixpInnerIdx == fixpNtimes - 1) {
                    curAicInner = singleN - baseN_ * (fixpNtimes - 1);
                }
                auto mmOutGm = static_cast<Derived*>(this)->GetMmOutGm();
                static_cast<Derived*>(this)->DequantCompute(mmOutGm, static_cast<uint64_t>(fixpOuterIdx) * baseM_ * n_,
                                                           fixpInnerIdx * baseN_, curAicOuter, curAicInner);
            }
        }
    }

    __aicore__ inline void DequantNOuterSplit(uint32_t singleM, uint32_t singleN, uint32_t fixpMtimes,
                                              uint32_t fixpNtimes)
    {
        uint32_t curAicOuter = baseN_;
        uint32_t curAicInner = baseM_;
        for (uint32_t fixpOuterIdx = 0; fixpOuterIdx < fixpNtimes; ++fixpOuterIdx) {
            if (fixpOuterIdx == fixpNtimes - 1) {
                curAicOuter = singleN - baseN_ * (fixpNtimes - 1);
            }
            for (uint32_t fixpInnerIdx = 0; fixpInnerIdx < fixpMtimes; ++fixpInnerIdx) {
                if (fixpInnerIdx == fixpMtimes - 1) {
                    curAicInner = singleM - baseM_ * (fixpMtimes - 1);
                }
                auto mmOutGm = static_cast<Derived*>(this)->GetMmOutGm();
                static_cast<Derived*>(this)->DequantCompute(mmOutGm, static_cast<uint64_t>(fixpInnerIdx) * baseM_ * n_,
                                                           fixpOuterIdx * baseN_, curAicInner, curAicOuter);
            }
        }
    }

    __aicore__ inline void MMDequantCompute(uint32_t singleM, uint32_t singleN)
    {
        static_cast<Derived*>(this)->MMCompute(singleM, singleN);
        uint32_t fixpMtimes = DequantBmm::CeilDiv(singleM, baseM_);
        uint32_t fixpNTimes = DequantBmm::CeilDiv(singleN, baseN_);
        if (isMouter_) {
            DequantMOuterSplit(singleM, singleN, fixpMtimes, fixpNTimes);
        } else {
            DequantNOuterSplit(singleM, singleN, fixpMtimes, fixpNTimes);
        }

        static_cast<Derived*>(this)->MMEnd();
    }
};

}  // namespace AscendC

#endif  // QUANT_BATCH_MATMUL_V3_BASE_IMPL_H
