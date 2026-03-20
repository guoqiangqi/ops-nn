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
 * \file quant_batch_matmul_v3_pertoken.h
 * \brief
 */
#ifndef QUANT_BATCH_MATMUL_V3_PERTOKEN_H
#define QUANT_BATCH_MATMUL_V3_PERTOKEN_H

#include "quant_batch_matmul_v3_base_impl.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace AscendC {

template <typename xType, typename wType, int fFormat, int wFormat, typename scaleType, typename yType, bool aTrans, bool bTrans,
          bool isAllAiv = false>
class BmmDequantPertoken : public QuantBatchMatmulV3BaseImpl<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans,
                                                              BmmDequantPertoken<xType, wType, fFormat, wFormat, scaleType, yType, aTrans, bTrans, isAllAiv>,
                                                              matmul::Matmul<typename matmul::MatmulType<TPosition::GM, DequantBmm::GetFormat(fFormat), xType, aTrans>,
                                                                           typename matmul::MatmulType<TPosition::GM, DequantBmm::GetFormat(wFormat), wType, bTrans>,
                                                                           typename matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>,
                                                                           typename matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>,
                                                                           MM_DEFAULT_MDL_CFG>> {
public:
    __aicore__ inline BmmDequantPertoken() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR y,
                                GM_ADDR workSpace, const QuantBatchMatmulV3TilingData *__restrict tilingData,
                                TPipe *tPipe)
    {
        blockIdx_ = GetBlockIdx();
        blockIdx_ /= GetTaskRation();

        InitTilingData(tilingData);
        if (blockIdx_ >= usedCoreNum_ || GetSubBlockIdx() == 1) {
            return;
        }
        pipe_ = tPipe;
        UpdateGlobalAddr(x1, x2, bias, scale, pertokenScale, y, workSpace);
        pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(int32_t));
        pipe_->InitBuffer(vecQueTmp_, ubTmpBuffer_);
        pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(yType));
        if (biasDtype_ != DT_INT32) {
            pipe_->InitBuffer(biasFp32Tmp_, ubCalcN_ * sizeof(float));
            pipe_->InitBuffer(vecQueBias_, BUFFER_NUM, ubCalcN_ * biasDtypeSize_);
        }
        if (!isPerTensor_) {
            pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, ubCalcN_ * sizeof(scaleType));
        }
        pipe_->InitBuffer(vecQuePertokenScale_, BUFFER_NUM, DequantBmm::Align(ubCalcM_, 8U) * sizeof(float));
        pipe_->InitBuffer(broadcastFp32Tmp_, ubCalcM_ * ubCalcN_ * sizeof(float));
        pipe_->InitBuffer(outFp32Tmp_, ubCalcM_ * ubCalcN_ * sizeof(float));
    }

    __aicore__ inline void UpdateGlobalAddr(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR pertokenScale,
                                            GM_ADDR y, GM_ADDR workSpace)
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
        pertokenScaleGm_.SetGlobalBuffer((__gm__ float *)pertokenScale);
        uint32_t singleOffset =
            DequantBmm::Max(singleTimeM_, baseM_) * DequantBmm::Max(singleTimeN_, baseN_) * sizeof(int32_t);
        mm.SetWorkspace(workSpace + blockIdx_ * singleOffset, singleOffset);
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= usedCoreNum_ || GetSubBlockIdx() == 1) {
            return;
        }
        uint32_t batchDim = DequantBmm::CeilDiv(batch_, singleCoreBatch_);
        uint32_t mDim = DequantBmm::CeilDiv(m_, singleCoreM_);
        uint32_t nDim = DequantBmm::CeilDiv(n_, singleCoreN_);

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
    GlobalTensor<float> pertokenScaleGm_;
    TQue<QuePosition::VECIN, 1> vecQuePertokenScale_;
    TBuf<TPosition::VECCALC> broadcastFp32Tmp_;
    uint64_t offsetPertokenScale_;

    __aicore__ inline void CalcOffsetImpl(uint32_t batchIndex, uint32_t batchCoreIndx, uint32_t mCoreIndx,
                                        uint32_t nCoreIndx, uint64_t batchCOffset, uint64_t mOffset, uint64_t nOffset)
    {
        offsetPertokenScale_ = mOffset;
    }

    __aicore__ inline void CalcMAxisOffsetImpl(uint32_t loopIdx, uint32_t nLoops)
    {
        offsetPertokenScale_ += singleTimeM_;
    }

    __aicore__ inline auto GetMmOutGm()
    {
        return mm.GetTensorC();
    }

    __aicore__ inline void MMCompute(uint32_t singleM, uint32_t singleN)
    {
        mm.SetTail(singleM, singleN, singleCoreK_);
        mm.SetTensorA(xGm_[offsetA_], aTrans);
        mm.SetTensorB(weightGm_[offsetB_], bTrans);
        if (hasBias_ != 0 && biasDtype_ == DT_INT32) {
            mm.SetBias(biasGmInt32_[offsetBias_]);
        }
        mm.template Iterate<false>();
    }

    __aicore__ inline void MMEnd()
    {
        mm.End();
    }

    __aicore__ inline void BiasTensorInit(LocalTensor<float> &dstLocalFp32, LocalTensor<float> &biasFp32,
                                      LocalTensor<bfloat16_t> &oriBiasBf16, LocalTensor<half> &oriBiasFp16,
                                      LocalTensor<float> &oriBiasFp32)
    {
        biasFp32 = biasFp32Tmp_.Get<float>();
        if (biasDtype_ == DT_BF16) {
            oriBiasBf16 = vecQueBias_.AllocTensor<bfloat16_t>();
        } else if (biasDtype_ == DT_FLOAT16) {
            oriBiasFp16 = vecQueBias_.AllocTensor<half>();
        } else if (biasDtype_ == DT_FLOAT) {
            oriBiasFp32 = vecQueBias_.AllocTensor<float>();
        }
    }

    __aicore__ inline void CalBiasAdd(LocalTensor<float> &dstLocalFp32, LocalTensor<float> &biasFp32,
                                      LocalTensor<bfloat16_t> &oriBiasBf16, LocalTensor<half> &oriBiasFp16,
                                      LocalTensor<float> &oriBiasFp32, uint32_t curAivN, uint32_t curAivM)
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

        for (uint32_t mIdx = 0; mIdx < curAivM; ++mIdx) {
            Add(dstLocalFp32[mIdx * ubResAlignedN], dstLocalFp32[mIdx * ubResAlignedN], biasFp32, ubResAlignedN);
        }
        AscendC::PipeBarrier<PIPE_V>();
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
        dstLocalFp32 = outFp32Tmp_.Get<float>();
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
            gm2UbParams.srcStride = (curAicN - curAivN) * sizeof(int32_t);
            uint32_t curAicAivOffset = mUbLoopIdx * ubCalcM_ * curAicN;
            DataCopyPad(srcLocal, curMmOutGm[curAicAivOffset], gm2UbParams, padParams);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (biasDtype_ != DT_INT32) {
                BiasTensorInit(dstLocalFp32, biasFp32, oriBiasBf16, oriBiasFp16, oriBiasFp32);
                BiasGm2Ub(oriBiasBf16, oriBiasFp16, oriBiasFp32, padParams, baseNOfffset, curAicN);
            }
            if (isPerTensor_) {
                AscendDequant(dstLocalFp32, srcLocal, scaleScalar_, tmpLocal, dequantParams);
            } else {
                LocalTensor<scaleType> scaleLocal = vecQueScale_.AllocTensor<scaleType>();
                Bf16ScaleGm2Ub(scaleLocal, scaleGm_, padParams, baseNOfffset, curAicN);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                AscendDequant(dstLocalFp32, srcLocal, scaleLocal, tmpLocal, dequantParams);
                vecQueScale_.FreeTensor(scaleLocal);
            }

            DataCopyParams scale2UbParams{1, 0, 0, 0};
            scale2UbParams.blockLen = curAivM * sizeof(float);
            uint64_t scaleOffset = offsetPertokenScale_ + mUbLoopIdx * ubCalcM_ + baseMOfffset / n_;

            uint32_t computedAivN = DequantBmm::Align(curAivN, 8U);
            uint32_t ubResAlignedN = DequantBmm::Align(curAivN);
            const uint32_t broadCastDst[M_N_TWO_DIMS] = {curAivM, computedAivN};
            const uint32_t broadCastSrc[M_N_TWO_DIMS] = {curAivM, 1};

            LocalTensor<float> broadcastFp32 = broadcastFp32Tmp_.Get<float>();
            LocalTensor<float> pertokenScaleLocal = vecQuePertokenScale_.AllocTensor<float>();

            DataCopyPad(pertokenScaleLocal, pertokenScaleGm_[scaleOffset], scale2UbParams, padParams);
            vecQuePertokenScale_.EnQue<float>(pertokenScaleLocal);
            pertokenScaleLocal = vecQuePertokenScale_.DeQue<float>();

            BroadCast<float, M_N_TWO_DIMS, 1>(broadcastFp32, pertokenScaleLocal, broadCastDst, broadCastSrc);

            AscendC::PipeBarrier<PIPE_V>();
            LocalTensor<float> tmpdstLocal = vecQueTmp_.Get<float>();
            if (computedAivN == ubResAlignedN) {
                Mul(tmpdstLocal, broadcastFp32, dstLocalFp32, computedAivN * curAivM);
            } else {
                for (auto i = 0; i < curAivM; i++) {
                    Mul(tmpdstLocal[ubResAlignedN * i], broadcastFp32[computedAivN * i], dstLocalFp32[computedAivN * i],
                        computedAivN);
                }
            }
            vecQuePertokenScale_.FreeTensor(pertokenScaleLocal);

            if (biasDtype_ != DT_INT32) {
                CalBiasAdd(tmpdstLocal, biasFp32, oriBiasBf16, oriBiasFp16, oriBiasFp32, curAivN, curAivM);
            }
            AscendC::PipeBarrier<PIPE_V>();
            Cast(dstLocal, tmpdstLocal, RoundMode::CAST_RINT, curAivM * ubResAlignedN);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            vecQueSrc_.FreeTensor(srcLocal);
            ub2GmParams.blockLen = curAivN * sizeof(yType);
            ub2GmParams.blockCount = curAivM;
            ub2GmParams.dstStride = (n_ - curAivN) * sizeof(yType);
            uint64_t aivOffset = mUbLoopIdx * ubCalcM_ * n_;
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopyPad(yGm_[offsetC_ + baseMOfffset + baseNOfffset + aivOffset], dstLocal, ub2GmParams);
            vecQueOut_.FreeTensor(dstLocal);
        }
    }
};
}  // namespace AscendC

#endif  // QUANT_BATCH_MATMUL_V3_PERTOKEN_H
