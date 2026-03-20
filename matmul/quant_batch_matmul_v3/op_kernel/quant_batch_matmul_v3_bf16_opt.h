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
 * \file quant_batch_matmul_v3_bf16_opt.h
 * \brief
 */
#ifndef QUANT_BATCH_MATMUL_V3_BF16_OPT_H
#define QUANT_BATCH_MATMUL_V3_BF16_OPT_H

#include "quant_batch_matmul_v3_base_impl.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace AscendC {

template <typename xType, typename wType, int fFormat, int wFormat, typename scaleType, typename yType, bool aTrans, bool bTrans,
          bool isAllAiv = false>
class BmmDequantBf16Opt : public QuantBatchMatmulV3BaseImpl<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans,
                                                              BmmDequantBf16Opt<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans, isAllAiv>,
                                                              matmul::MatmulImpl<typename matmul::MatmulType<TPosition::GM, DequantBmm::GetFormat(fFormat), xType, aTrans>,
                                                                               typename matmul::MatmulType<TPosition::GM, DequantBmm::GetFormat(wFormat), wType, bTrans>,
                                                                               typename matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>,
                                                                               typename matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>,
                                                                               MM_DEFAULT_MDL_CFG>> {
public:
    __aicore__ inline BmmDequantBf16Opt() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR y, GM_ADDR workSpace,
                                const QuantBatchMatmulV3TilingData *__restrict tilingData, TPipe *tPipe)
    {
        blockIdx_ = GetBlockIdx();
        blockIdx_ /= GetTaskRation();

        InitTilingData(tilingData);
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        mm.SetSubBlockIdx(0);
        mm.Init(&(tilingData->matmulTiling), tPipe);
        pipe_ = tPipe;

        if (isPerTensor_) {
            scaleScalar_ = *((__gm__ scaleType *)scale);
        }

        UpdateGlobalAddr(x1, x2, bias, scale, y, workSpace);

        pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(int32_t));
        pipe_->InitBuffer(vecQueTmp_, ubTmpBuffer_);
        pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(yType));
        if (biasDtype_ != DT_INT32) {
            pipe_->InitBuffer(biasFp32Tmp_, ubCalcN_ * sizeof(float));
            pipe_->InitBuffer(outFp32Tmp_, ubCalcM_ * ubCalcN_ * sizeof(float));
            pipe_->InitBuffer(vecQueBias_, BUFFER_NUM, ubCalcN_ * biasDtypeSize_);
        }
        if (!isPerTensor_) {
            pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, ubCalcN_ * sizeof(scaleType));
        }
    }

    __aicore__ inline void UpdateGlobalAddr(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR y,
                                            GM_ADDR workSpace)
    {
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        if (isPerTensor_) {
            scaleScalar_ = *((__gm__ scaleType *)scale);
        }
        xGm_.SetGlobalBuffer((__gm__ xType *)x1);
        weightGm_.SetGlobalBuffer((__gm__ wType *)x2);
        if (m_ <= baseM_) {
            weightGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (hasBias_ != 0U) {
            if (biasDtype_ == DT_BF16) {
                biasGmBf16_.SetGlobalBuffer((__gm__ bfloat16_t *)bias);
            } else if (biasDtype_ == DT_FLOAT16) {
                biasGmFp16_.SetGlobalBuffer((__gm__ half *)bias);
            } else if (biasDtype_ == DT_FLOAT) {
                biasGmFp32_.SetGlobalBuffer((__gm__ float *)bias);
            } else {
                biasGmInt32_.SetGlobalBuffer((__gm__ int32_t *)bias);
            }
        }

        yGm_.SetGlobalBuffer((__gm__ yType *)y);
        scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
        mmOutGm_.SetGlobalBuffer((__gm__ int32_t *)workSpace, batch_ * m_ * n_);
    }

    __aicore__ inline void Process()
    {
        uint32_t batchDim = DequantBmm::CeilDiv(batch_, singleCoreBatch_);
        uint32_t mDim = DequantBmm::CeilDiv(m_, singleCoreM_);
        uint32_t nDim = DequantBmm::CeilDiv(n_, singleCoreN_);
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }

        uint32_t divideBatchcoreNum = usedCoreNum_ / batchDim;

        uint32_t mCoreIndx = (blockIdx_ % divideBatchcoreNum) % mDim;
        uint32_t nCoreIndx = (blockIdx_ % divideBatchcoreNum) / mDim;
        uint32_t batchCoreIndx = blockIdx_ / divideBatchcoreNum;

        uint32_t gmUseBatch = batch_ - batchCoreIndx * singleCoreBatch_;
        uint32_t singleCoreBatchUpdate = gmUseBatch < singleCoreBatch_ ? gmUseBatch : singleCoreBatch_;
        uint32_t gmUseM = m_ - mCoreIndx * singleCoreM_;
        uint32_t singleCoreMUpdate = gmUseM < singleCoreM_ ? gmUseM : singleCoreM_;

        uint32_t gmUseN = n_ - nCoreIndx * singleCoreN_;
        uint32_t singleCoreNUpdate = gmUseN < singleCoreN_ ? gmUseN : singleCoreN_;

        mm.SetOrgShape(m_, n_, k_);
        uint32_t mLoops = DequantBmm::CeilDiv(singleCoreMUpdate, singleTimeM_);
        uint32_t nLoops = DequantBmm::CeilDiv(singleCoreNUpdate, singleTimeN_);
        for (uint32_t i = 0; i < singleCoreBatchUpdate; ++i) {
            CalcOffset(i, batchCoreIndx, mCoreIndx, nCoreIndx);
            for (uint32_t j = 0; j < mLoops; ++j) {
                uint32_t singleM = j == mLoops - 1 ? singleCoreMUpdate - (mLoops - 1) * singleTimeM_ : singleTimeM_;
                CalcMAxisOffset(j, nLoops);
                for (uint32_t k = 0; k < nLoops; ++k) {
                    uint32_t singleN = k == nLoops - 1 ? singleCoreNUpdate - (nLoops - 1) * singleTimeN_ : singleTimeN_;
                    CalcNAxisOffset(k);
                    MMDequantCompute(singleM, singleN);
                }
            }
        }
    }

protected:
    GlobalTensor<int32_t> mmOutGm_;
    uint64_t offsetBatchC_;

    __aicore__ inline void CalcOffsetImpl(uint32_t batchIndex, uint32_t batchCoreIndx, uint32_t mCoreIndx,
                                        uint32_t nCoreIndx, uint64_t batchCOffset, uint64_t mOffset, uint64_t nOffset)
    {
        offsetBatchC_ = batchCOffset;
    }

    __aicore__ inline void CalcMAxisOffsetImpl(uint32_t loopIdx, uint32_t nLoops)
    {
    }

    __aicore__ inline auto GetMmOutGm()
    {
        return mmOutGm_;
    }

    __aicore__ inline void MMCompute(uint32_t singleM, uint32_t singleN)
    {
        mm.SetSingleShape(singleM, singleN, singleCoreK_);
        mm.SetTensorA(xGm_[offsetA_], aTrans);
        mm.SetTensorB(weightGm_[offsetB_], bTrans);
        if (hasBias_ != 0 && biasDtype_ == DT_INT32) {
            mm.SetBias(biasGmInt32_[offsetBias_]);
        }
        mm.IterateAll(mmOutGm_[offsetC_], false);
    }

    __aicore__ inline void MMEnd()
    {
    }

    __aicore__ inline void BiasGm2Ub(LocalTensor<float> &dstLocalFp32, LocalTensor<float> &biasFp32,
                                     LocalTensor<bfloat16_t> &oriBiasBf16, LocalTensor<half> &oriBiasFp16,
                                     LocalTensor<float> &oriBiasFp32, DataCopyPadParams padParams,
                                     uint64_t baseNOfffset, uint32_t curAivN)
    {
        dstLocalFp32 = outFp32Tmp_.Get<float>();
        biasFp32 = biasFp32Tmp_.Get<float>();
        DataCopyParams bias2UbParams{1, 0, 0, 0};
        bias2UbParams.blockLen = curAivN * biasDtypeSize_;
        uint64_t biasOffset = offsetBias_ + baseNOfffset;

        if (biasDtype_ == DT_BF16) {
            oriBiasBf16 = vecQueBias_.AllocTensor<bfloat16_t>();
            DataCopyPad(oriBiasBf16, biasGmBf16_[biasOffset], bias2UbParams, padParams);
        } else if (biasDtype_ == DT_FLOAT16) {
            oriBiasFp16 = vecQueBias_.AllocTensor<half>();
            DataCopyPad(oriBiasFp16, biasGmFp16_[biasOffset], bias2UbParams, padParams);
        } else if (biasDtype_ == DT_FLOAT) {
            oriBiasFp32 = vecQueBias_.AllocTensor<float>();
            DataCopyPad(oriBiasFp32, biasGmFp32_[biasOffset], bias2UbParams, padParams);
        }
    }

    __aicore__ inline void CalBiasAdd(LocalTensor<float> &dstLocalFp32, LocalTensor<float> &biasFp32,
                                      LocalTensor<bfloat16_t> &oriBiasBf16, LocalTensor<half> &oriBiasFp16,
                                      LocalTensor<float> &oriBiasFp32, LocalTensor<yType> &dstLocal, uint32_t curAivN,
                                      uint32_t curAivM)
    {
        uint32_t computedAivN = DequantBmm::Align(curAivN, 8U);
        uint32_t ubResAlignedN = DequantBmm::Align(curAivN);
        AscendC::PipeBarrier<PIPE_V>();
        if (biasDtype_ == DT_BF16) {
            Cast(biasFp32, oriBiasBf16, RoundMode::CAST_NONE, ubResAlignedN);
            AscendC::PipeBarrier<PIPE_V>();
            vecQueBias_.FreeTensor(oriBiasBf16);
        } else if (biasDtype_ == DT_FLOAT16) {
            Cast(biasFp32, oriBiasFp16, RoundMode::CAST_NONE, ubResAlignedN);
            AscendC::PipeBarrier<PIPE_V>();
            vecQueBias_.FreeTensor(oriBiasFp16);
        } else if (biasDtype_ == DT_FLOAT) {
            biasFp32 = oriBiasFp32;
            AscendC::PipeBarrier<PIPE_V>();
            vecQueBias_.FreeTensor(oriBiasFp32);
        }

        LocalTensor<float> dstLocalFp32Pad;
        if (computedAivN != ubResAlignedN) {
            dstLocalFp32Pad = vecQueTmp_.Get<float>();
            for (uint32_t mIdx = 0; mIdx < curAivM; ++mIdx) {
                Add(dstLocalFp32Pad[mIdx * ubResAlignedN], dstLocalFp32[mIdx * computedAivN], biasFp32, computedAivN);
            }
        } else {
            for (uint32_t mIdx = 0; mIdx < curAivM; ++mIdx) {
                Add(dstLocalFp32[mIdx * ubResAlignedN], dstLocalFp32[mIdx * ubResAlignedN], biasFp32, ubResAlignedN);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (computedAivN != ubResAlignedN) {
            Cast(dstLocal, dstLocalFp32Pad, RoundMode::CAST_RINT, curAivM * ubResAlignedN);
        } else {
            Cast(dstLocal, dstLocalFp32, RoundMode::CAST_RINT, curAivM * ubResAlignedN);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DataCopyGm2Ub(LocalTensor<int32_t> &srcLocal, GlobalTensor<int32_t> &curMmOutGm,
                                         DataCopyParams &gm2UbParams, DataCopyPadParams &padParams,
                                         uint64_t curAicOffset)
    {
        if (gm2UbParams.srcStride > 65535) {
            uint64_t curAivOffset = 0;
            uint32_t mLoop = gm2UbParams.blockCount;
            gm2UbParams.blockCount = 1;
            gm2UbParams.srcStride = 0;
            for (uint32_t mIdx = 0; mIdx < mLoop; mIdx++) {
                DataCopyPad(srcLocal[curAivOffset], curMmOutGm[curAicOffset], gm2UbParams, padParams);
                curAicOffset += n_;
                curAivOffset += gm2UbParams.blockLen / sizeof(int32_t);
            }
            return;
        }
        DataCopyPad(srcLocal, curMmOutGm[curAicOffset], gm2UbParams, padParams);
    }

    __aicore__ inline void DequantCompute(GlobalTensor<int32_t> &curMmOutGm, uint64_t baseMOfffset,
                                          uint64_t baseNOfffset, uint32_t curAicM, uint32_t curAicN)
    {
        LocalTensor<float> dstLocalFp32;
        LocalTensor<float> biasFp32;
        LocalTensor<bfloat16_t> oriBiasBf16;
        LocalTensor<half> oriBiasFp16;
        LocalTensor<float> oriBiasFp32;
        uint32_t curAivM = ubCalcM_;
        uint32_t curAivN = curAicN;
        uint32_t mUbLoops = DequantBmm::CeilDiv(curAicM, ubCalcM_);
        DataCopyParams gm2UbParams{1, 0, 0, 0};
        DataCopyExtParams ub2GmParams{1, 0, 0, 0, 0};
        DataCopyPadParams padParams;
        DequantParams dequantParams;
        DequantBmm::CalcDequantParams(mUbLoops == 1 ? curAicM : ubCalcM_, curAicN, dequantParams);
        for (uint32_t mUbLoopIdx = 0; mUbLoopIdx < mUbLoops; ++mUbLoopIdx) {
            if (mUbLoopIdx == mUbLoops - 1) {
                curAivM = curAicM - ubCalcM_ * (mUbLoops - 1);
                DequantBmm::CalcDequantParams(curAivM, curAicN, dequantParams, mUbLoops != 1 && curAivM != ubCalcM_);
            }
            LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
            LocalTensor<yType> dstLocal = vecQueOut_.AllocTensor<yType>();
            LocalTensor<uint8_t> tmpLocal = vecQueTmp_.Get<uint8_t>();
            gm2UbParams.blockLen = curAivN * sizeof(int32_t);
            gm2UbParams.blockCount = curAivM;
            gm2UbParams.srcStride = (n_ - curAivN) * sizeof(int32_t);
            uint64_t curAicAivOffset = offsetC_ + baseMOfffset + baseNOfffset + mUbLoopIdx * ubCalcM_ * n_;
            DataCopyGm2Ub(srcLocal, curMmOutGm, gm2UbParams, padParams, curAicAivOffset);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (biasDtype_ != DT_INT32) {
                BiasGm2Ub(dstLocalFp32, biasFp32, oriBiasBf16, oriBiasFp16, oriBiasFp32, padParams, baseNOfffset,
                          curAicN);
            }
            if (isPerTensor_) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (biasDtype_ != DT_INT32) {
                    AscendDequant(dstLocalFp32, srcLocal, scaleScalar_, tmpLocal, dequantParams);
                } else {
                    AscendDequant(dstLocal, srcLocal, scaleScalar_, tmpLocal, dequantParams);
                }
            } else {
                LocalTensor<scaleType> scaleLocal = vecQueScale_.AllocTensor<scaleType>();
                Bf16ScaleGm2Ub(scaleLocal, scaleGm_, padParams, baseNOfffset, curAicN);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (biasDtype_ != DT_INT32) {
                    AscendDequant(dstLocalFp32, srcLocal, scaleLocal, tmpLocal, dequantParams);
                } else {
                    AscendDequant(dstLocal, srcLocal, scaleLocal, tmpLocal, dequantParams);
                }
                vecQueScale_.FreeTensor(scaleLocal);
            }
            if (biasDtype_ != DT_INT32) {
                CalBiasAdd(dstLocalFp32, biasFp32, oriBiasBf16, oriBiasFp16, oriBiasFp32, dstLocal, curAivN, curAivM);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            vecQueSrc_.FreeTensor(srcLocal);
            ub2GmParams.blockLen = curAivN * sizeof(yType);
            ub2GmParams.blockCount = curAivM;
            ub2GmParams.dstStride = (n_ - curAivN) * sizeof(yType);
            uint64_t aivOffset = mUbLoopIdx * ubCalcM_ * n_;
            uint64_t gmOffset = offsetBatchC_ * m_ * n_ + offsetC_ + baseMOfffset + baseNOfffset + aivOffset;
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopyPad(yGm_[gmOffset], dstLocal, ub2GmParams);
            vecQueOut_.FreeTensor(dstLocal);
        }
    }

    __aicore__ inline void MMDequantCompute(uint32_t singleM, uint32_t singleN)
    {
        if ASCEND_IS_AIC {
            MMCompute(singleM, singleN);
            NotifyEvent<PIPE_FIX>(0x4);
            mm.End();
        }

        if ASCEND_IS_AIV {
            WaitEvent(0x4);
            uint32_t fixpMtimes = DequantBmm::CeilDiv(singleM, baseM_);
            uint32_t fixpNTimes = DequantBmm::CeilDiv(singleN, baseN_);
            if (GetSubBlockIdx() == 0) {
                if (isMouter_) {
                    DequantMOuterSplit(singleM, singleN, fixpMtimes, fixpNTimes);
                } else {
                    DequantNOuterSplit(singleM, singleN, fixpMtimes, fixpNTimes);
                }
            }
        }
    }
};
}  // namespace AscendC

#endif  // QUANT_BATCH_MATMUL_V3_BF16_OPT_H
