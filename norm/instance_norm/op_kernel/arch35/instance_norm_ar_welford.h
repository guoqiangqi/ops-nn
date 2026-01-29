/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file instance_norm_ar_welford.h
 * \brief
 */

/*
#ifndef INSTANCE_NORM_AR_WELFORD_H_
#define INSTANCE_NORM_AR_WELFORD_H_

#include "instance_norm_common.h"

namespace InstanceNorm {

template <typename T, typename T_BETA, typename T_MEAN>
class InstanceNormARWelford {
public:
    __aicore__ inline InstanceNormARWelford(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR variance, const InstanceNormARWelfordTilingData* tilingData)
    {
        // Init
        if (GetBlockIdx() >= td_->blockNum) {
            return;
        }

        // init global memory
        // 修正尾核要处理的A数据行数
        aBlockFactor_ = (GetBlockIdx() < blockNum_ - 1) ? aBlockFactor_ : a1_ - (blockNum_ - 1) * aBlockFactor_;
        rAlign_ = CeilDiv(td_->r * curElementByte, ubBlockSize) * ubBlockSize / curElementByte;

        int64_t gmOffset = GetBlockIdx() * aBlockFactor * td_->r;
        uint64_t gmLen = aBlockFactor_ * td_->r;

        xGm_.SetGlobalBuffer((__gm__ T*)x + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_BETA*)gamma, td_->r);
        betaGm_.SetGlobalBuffer((__gm__ T_BETA*)beta, td_->r);
        yGm_.SetGlobalBuffer((__gm__ T*)y + gmOffset, gmLen);
        meanGm_.SetGlobalBuffer((__gm__ T_MEAN*)mean + gmOffset, gmLen);
        varianceGm_.SetGlobalBuffer((__gm__ T_MEAN*)variance + gmOffset, gmLen);

        // init local memory
        uint64_t ubFactorRstd = CeilAlign(aBlockFactor_, B32_BLOCK_NUM);
        pipe_->InitBuffer(inQueueX_, DOUBLE_BUFFER, td_->tileLength * sizeof(T));
        pipe_->InitBuffer(outQueueY_, DOUBLE_BUFFER, td_->tileLength * sizeof(T));
        pipe_->InitBuffer(inQueueGamma_, DOUBLE_BUFFER_NUM, AGGREGATION_COUNT * sizeof(T_BETA));
        pipe_->InitBuffer(inQueueBeta_, DOUBLE_BUFFER_NUM, AGGREGATION_COUNT * sizeof(T_BETA));
        pipe_->InitBuffer(outQueueMean_, DOUBLE_BUFFER_NUM, ubFactorRstd * sizeof(T_MEAN));
        pipe_->InitBuffer(outQueueVariance_, DOUBLE_BUFFER_NUM, ubFactorRstd * sizeof(T_MEAN));

        pipe_->InitBuffer(welfordTempBuffer, td_->welfordTempSize);
        pipe_->InitBuffer(apiTempBuffer, td_->apiTempBufferSize);

        // 问：待观察是否需要 rstdBuf_
        pipe_->InitBuffer(rstdBuf_, DOUBLE_BUFFER, ubFactorRstd * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        // Process
        if (GetBlockIdx() >= td_->blockNum) {
            return;
        }

        ResetCache();
        paramAddr = 0;
        mean_ = welfordTempBuffer.Get<float>();
        variance_ = mean_[td_->tileLength];
        if constexpr (IsOutRstd) {
            varianceTensor = variance_[td_->tileLength];
        } else {
            rstdTensor = variance_[td_->tileLength];
        }
        shared_ = apiTempBuffer.Get<uint8_t>();

        for (int64_t i = 0; i < currentBlockFactor; ++i) {
            // Welford Algorithm
            WelfordInitialize(mean_, variance_, td_->tileLength);
            for (int64_t welfordUpdateCount = 0; welfordUpdateCount < td_->welfordUpdateTimes; welfordUpdateCount++) {
                int64_t offset = i * td_->r + welfordUpdateCount * td_->tileLength;
                ProcessWelfordUpdate(offset, td_->tileLength);
            }
            if (td_->welfordUpdateTail > 0) {
                int64_t offset = i * td_->r + td_->welfordUpdateTimes * td_->tileLength;
                ProcessWelfordUpdate(offset, td_->welfordUpdateTail);
            }

            WelfordFinalizePara para;
            para.rnLength = welfordCount;
            para.abLength = td_->tileLength;
            para.headCount = welfordCount;
            para.headCountLength = td_->welfordUpdateTail;
            para.tailCount = welfordCount - (td_->welfordUpdateTail > 0);
            para.tailCountLength = td_->tileLength - td_->welfordUpdateTail;
            para.abRec = 1.0f / static_cast<float>(td_->tileLength);
            para.rRec = 1.0f / static_cast<float>(td_->r);
            if constexpr (IsOutRstd) {
                WelfordFinalize<true>(meanTensor[paramAddr + cacheCount],
                                      varianceTensor[paramAddr + cacheCount],
                                      mean_, variance_, shared_, para);
            } else {
                WelfordFinalize<true>(meanTensor[paramAddr + cacheCount],
                                      lastoutTensor[paramAddr + cacheCount],
                                      mean_, variance_, shared_, para);
            }

            // Normalize
            for (int64_t welfordUpdateCount = 0; welfordUpdateCount < td_->welfordUpdateTimes; welfordUpdateCount++) {
                int64_t fmOffset = i * td_->r + welfordUpdateCount * td_->tileLength;
                int64_t paramOffset = welfordUpdateCount * td_->tileLength;
                ProcessNormalize(fmOffset, paramOffset, td_->tileLength);
            }
            if (td_->welfordUpdateTail > 0) {
                int64_t fmOffset = i * td_->r + td_->welfordUpdateTimes * td_->tileLength;
                int64_t paramOffset = td_->welfordUpdateTimes * td_->tileLength;
                ProcessNormalize(fmOffset, paramOffset, td_->welfordUpdateTail);
            }

            // check cache buffer
            if (cacheCount >= AGGREGATION_COUNT) {
                RefreshCache();
                ResetCache();
            } else {
                cacheCount++;
            }
        }

        // refresh cache
        if (cacheCount > 0) {
            RefreshCache();
        }
    }

private:
    __aicore__ inline void ResetCache()
    {
        // ResetCache
        cacheCount = 0;
        meanTensor = outQueueMean_.template AllocTensor<float>();
        lastoutTensor = outQueueLastout.template AllocTensor<float>();
    }

    __aicore__ inline void CastBatchMeanLastout(uint64_t currentANum)
    {
      __local_mem__ float* batchMeanInAddr = (__local_mem__ float*)meanTensor.GetPhyAddr();
      __local_mem__ float* batchLastoutInAddr = (__local_mem__ float*)lastoutTensor.GetPhyAddr();
      __local_mem__ T_MEAN* batchMeanOutAddr = (__local_mem__ T_MEAN*)meanTensor.GetPhyAddr();
      __local_mem__ T_MEAN* batchLastoutOutAddr = (__local_mem__ T_MEAN*)lastoutTensor.GetPhyAddr();

      uint32_t castCount = static_cast<uint32_t>(currentANum);
      uint16_t castLoops = static_cast<uint32_t>((castCount + VL_F32 - 1) / VL_F32);
      __VEC_SCOPE__
      {
        RegTensor<float> input_mean;
        RegTensor<float> input_lastout;
        RegTensor<M> output_mean;
        RegTensor<M> output_lastout;
        MicroAPI::MaskReg pregLoop;
        for (uint16_t i = 0; i < castLoops; i++) {
          pregLoop = MicroAPI::UpdateMask<float>(castCount);
          MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(input_mean, batchMeanInAddr + VL_F32 * i);
          MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(input_lastout, batchLastoutInAddr + VL_F32 * i);
          Cast<M, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
          Cast<M, float, castTraitB322B16>(output_lastout, input_lastout, pregLoop);
          DataCopy<M, StoreDist::DIST_PACK_B32>(((__local_mem__ M *)batchMeanOutAddr + i * VL_MEAN), output_mean, pregLoop);
          DataCopy<M, StoreDist::DIST_PACK_B32>(((__local_mem__ M *)batchLastoutOutAddr + i * VL_MEAN), output_lastout, pregLoop);
        }
      }
    }

    __aicore__ inline void RefreshCache()
    {
      if constexpr(!IsSameType<M, float>::value) {
        // float to bfloat16 or float16, input continue and output each repeat have only half value
        CastBatchMeanLastout(cacheCount);
        outQueueMean.EnQue(meanTensor);
        outQueueLastout.EnQue(lastoutTensor);
        meanTensor = outQueueMean.template DeQue<float>();
        lastoutTensor = outQueueLastout.template DeQue<float>();

        // VL_F32
        uint32_t castDmaCount = static_cast<uint32_t>(cacheCount);
        uint32_t castDmaLoops = static_cast<uint32_t>(castDmaCount / VL_F32);
        if (castDmaLoops > 0) {
          DataCopyExtParams copyInParams;
          copyInParams.blockCount = castDmaLoops;
          copyInParams.blockLen = VL_F32 * sizeof(M);
          copyInParams.srcStride = (VECTOR_REG_WIDTH - VL_F32 * sizeof(M)) / BLOCK_SIZE;
          copyInParams.dstStride = 0;
          DataCopyPad(meanGm[paramAddr], meanTensor.ReinterpretCast<M>(), copyInParams);
          DataCopyPad(lastoutGm[paramAddr], lastoutTensor.ReinterpretCast<M>(), copyInParams);
        }

        // tail
        uint32_t tailSize = static_cast<uint32_t>(castDmaCount % VL_F32);
        if (tailSize > 0) {
          DataCopyExtParams copyInParamsTail;
          copyInParamsTail.blockCount = 1;
          copyInParamsTail.blockLen = tailSize * sizeof(M);
          copyInParamsTail.srcStride = 0;
          copyInParamsTail.dstStride = 0;
          DataCopyPad(meanGm[paramAddr + castDmaLoops * VL_F32], meanTensor[castDmaLoops * VL_MEAN].ReinterpretCast<M>(), copyInParamsTail);
          DataCopyPad(lastoutGm[paramAddr + castDmaLoops * VL_F32], lastoutTensor[castDmaLoops * VL_MEAN].ReinterpretCast<M>(), copyInParamsTail);
        }
        outQueueMean.FreeTensor(meanTensor);
        outQueueLastout.FreeTensor(lastoutTensor);
      } else {
        // Refresh Cache
        outQueueMean.EnQue(meanTensor);
        meanTensor = outQueueMean.template DeQue<float>();
        CopyOut(meanGm[paramAddr], meanTensor, cacheCount);
        outQueueMean.FreeTensor(meanTensor);

        outQueueLastout.EnQue(lastoutTensor);
        lastoutTensor = outQueueLastout.template DeQue<float>();
        CopyOut(lastoutGm[paramAddr], lastoutTensor, cacheCount);
        outQueueLastout.FreeTensor(lastoutTensor);
      }
      paramAddr += cacheCount;
    }

    __aicore__ inline void WelfordInitialize(const LocalTensor<float>& mean, const LocalTensor<float>& variance,
                                             const int64_t elemCnt)
    {
        // WelfordInitialize
        welfordCount = 0;
        constexpr static uint32_t VL_B32 = platform::GetVRegSize() / sizeof(float);
        uint16_t loopTimes = (elemCnt + VL_B32 - 1) / VL_B32;
        __VEC_SCOPE__
        {
            __local_mem__ float* meamPtr = (__local_mem__ float*)mean.GetPhyAddr();
            __local_mem__ float* variancePtr = (__local_mem__ float*)variance.GetPhyAddr();
            uint32_t count = static_cast<uint32_t>(elemCnt);
            AscendC::MicroAPI::RegTensor<float> xReg;
            AscendC::MicroAPI::MaskReg pMask;
            Duplicate(xReg, 0.0f);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                DataCopy((__local_mem__ float*)meamPtr + i * VL_B32, xReg, pMask);
                DataCopy((__local_mem__ float*)variancePtr + i * VL_B32, xReg, pMask);
            }
        }
    }

    __aicore__ inline void ProcessWelfordUpdate(const int64_t offset, const int64_t elemCnt)
    {
        // ProcessWelfordUpdate
        welfordCount++;
        xTensor = inQueueX_.template AllocTensor<T>();
        CopyIn(xTensor, xGm_[offset], elemCnt);
        inQueueX_.EnQue(xTensor);
        xTensor = inQueueX_.template DeQue<T>();

        WelfordUpdateParam para;
        para.rnLength = 1;
        para.abLength = td_->tileLength;
        para.abComputeLength = elemCnt;
        para.nRec = 1.0f / static_cast<float>(welfordCount);
        WelfordUpdate<T, float, false>(mean_, variance_, mean_, variance_, xTensor, shared_, para);

        inQueueX_.FreeTensor(xTensor);
    }

    __aicore__ inline void ProcessNormalize(const int64_t fmOffset, const int64_t paramOffset, const int64_t elemCnt)
    {
        // ProcessNormalize
        xTensor = inQueueX_.template AllocTensor<T>();
        CopyIn(xTensor, xGm_[fmOffset], elemCnt);
        inQueueX_.EnQue(xTensor);
        xTensor = inQueueX_.template DeQue<T>();
        yTensor = outQueueY_.template AllocTensor<T>();

        NormalizePara para;
        para.aLength = 1;
        para.rLength = elemCnt;
        para.rLengthWithPadding = elemCnt;
        if constexpr (IsOutRstd) {
            Normalize<U, T, false>(yTensor,
                                   lastoutTensor[paramAddr + cacheCount],
                                   meanTensor[paramAddr + cacheCount],
                                   varianceTensor[paramAddr + cacheCount],
                                   xTensor, gammaTensor, betaTensor,
                                   shared_, td_->epsilon, para);
        } else {
            Normalize<U, T, false>(yTensor,
                                   rstdTensor[paramAddr + cacheCount],
                                   meanTensor[paramAddr + cacheCount],
                                   lastoutTensor[paramAddr + cacheCount],
                                   xTensor, gammaTensor, betaTensor,
                                   shared_, td_->epsilon, para);
        }

        inQueueX_.FreeTensor(xTensor);
        outQueueY_.EnQue(yTensor);
        yTensor = outQueueY_.template DeQue<T>();
        CopyOut(yGm_[fmOffset], yTensor, elemCnt);
        outQueueY.FreeTensor(yTensor);
    }



private:
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t AGGREGATION_COUNT = 256;

    TPipe* pipe_ = nullptr;
    // GM Buffer
    // global memory address 
    GlobalTensor<T> xGm_;
    GlobalTensor<T_BETA> gammaGm_;
    GlobalTensor<T_BETA> betaGm_;

    GlobalTensor<T> yGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varianceGm_;

    // Local Tensor
    LocalTensor<T> xTensor;
    LocalTensor<T> yTensor;
    LocalTensor<U> gammaTensor;
    LocalTensor<U> betaTensor;
    LocalTensor<float> meanTensor;
    LocalTensor<float> lastoutTensor;
    LocalTensor<float> varianceTensor;
    LocalTensor<float> rstdTensor;
    LocalTensor<float> mean_;
    LocalTensor<float> variance_;
    LocalTensor<uint8_t> shared_;

    // UB Buffer
    TQue<QuePosition::VECIN, 1> inQueueX_, inQueueGamma_, inQueueBeta_;
    TQue<QuePosition::VECOUT, 1> outQueueY_, outQueueMean_, outQueueVariance_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> level1Buf_;
    TBuf<TPosition::VECCALC> level2Buf_;
    TBuf<TPosition::VECCALC> level3Buf_;
    TBuf<TPosition::VECCALC> tempBuf_;

    // Tiling data
    uint64_t r_{0};
    uint64_t a1_{0};
    uint64_t aFactor_{0};
    uint64_t aBlockFactor_{0};
    uint64_t blockNum_{0};

    uint64_t binaryAddQuotient_{0};
    uint64_t binaryAddK_{0};
    uint64_t binaryAddLast_{0};
    uint64_t powerOfTwoForR_{0};
    float epsilon_{0};
    float avgFactor_{0};
    // Platform
    int64_t blockIdx_{0};
    // Cal params
    uint64_t rAlign_{0};


    uint64_t baseNDtypeAlign_{0};
    uint64_t tailNDtypeAlign_{0};
    uint64_t baseNReduceAlign_{0};
    uint64_t reduceBufAlign_{0};
    uint64_t powerSplit_{0};
    uint64_t powerLoop_{0};
    uint64_t mPerCore_{0};
    uint64_t mLastCore_{0};
    float epsilon_{0};
    float avgFactor_{0};
    // Platform
    int64_t blockIdx_{0};
    int64_t blockNum_{0};
    // Cal params
    uint64_t mCore_;
    uint64_t nCnt_;
    uint64_t tailN_;
    uint64_t baseNB8Align_;
    // Other
    uint32_t vfLength_{0};
};
} // namespace InstanceNorm
#endif // INSTANCE_NORM_AR_WELFORD_H_

*/
