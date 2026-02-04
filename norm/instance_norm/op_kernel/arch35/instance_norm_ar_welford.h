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
 * \file instance_norm_ar_welford.h
 * \brief
 */


#ifndef INSTANCE_NORM_AR_WELFORD_H_
#define INSTANCE_NORM_AR_WELFORD_H_

#include "instance_norm_common.h"
#include "op_kernel/platform_util.h"

namespace InstanceNormOps {
using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;

constexpr uint32_t DOUBLE_BUFFER_NUM = 2;

template <typename T>
__aicore__ inline void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize)
{
    // CopyIn
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(T);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T>
__aicore__ inline void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize)
{
    // CopyOut
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(T);
    DataCopyPad(dstTensor, srcTensor, params);
}

template <typename T, typename T_BETA, typename T_MEAN>
class InstanceNormARWelford {
public:
    __aicore__ inline uint64_t CEIL_DIV(uint64_t x, uint64_t y)
    {
        return (y != 0) ? (x + y - 1) / y : 0;
    }
    
    __aicore__ inline uint64_t CEIL_ALIGN(uint64_t x, uint64_t y)
    {
        return CEIL_DIV(x, y) * y;
    }

    __aicore__ inline InstanceNormARWelford(const InstanceNormARWelfordTilingData* tilingData)
    {
        td_ = tilingData;
        printf("tilingData->a1:%d \n", tilingData->a1);
        printf("tilingData->r:%d \n", tilingData->r);

        printf("tilingData->blockNum:%d \n", tilingData->blockNum);
        printf("tilingData->aBlockFactor:%d \n", tilingData->aBlockFactor);
        printf("tilingData->tileLength:%d \n", tilingData->tileLength);
        printf("tilingData->welfordTempSize:%d \n", tilingData->welfordTempSize);
        printf("tilingData->welfordUpdateTimes:%d \n", tilingData->welfordUpdateTimes);
        printf("tilingData->welfordUpdateTail:%d \n", tilingData->welfordUpdateTail);
        printf("tilingData->apiTempBufferSize:%d \n", tilingData->apiTempBufferSize);

        this->blockNum_ = tilingData->blockNum;   // 用tiling传进来的blockNum值，可以兼容a较小的情况
        this->r_ = tilingData->r;
        this->a1_ = tilingData->a1;
        this->aBlockFactor_ = tilingData->aBlockFactor; 
        this->tileLength_ = tilingData->tileLength;
        this->welfordUpdateTail_ = tilingData->welfordUpdateTail;   
        this->epsilon_ = tilingData->epsilon;
        this->welfordTempSize_ = tilingData->welfordTempSize;
        this->apiTempBufferSize_ = tilingData->apiTempBufferSize;

        // 修正尾核要处理的A数据行数
        this->aBlockFactor_ = (blockIdx_ < blockNum_ - 1) ? aBlockFactor_ : a1_ - (blockNum_ - 1) * aBlockFactor_;
        // rAlign_ = CeilDiv(numCol * curElementByte, ubBlockSize) * ubBlockSize / curElementByte;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR variance)
    {
        // Init
        if (GetBlockIdx() >= blockNum_) {
            return;
        }

        int64_t gmOffset = GetBlockIdx() * td_->aBlockFactor * r_;
        uint64_t gmLen = aBlockFactor_ * r_;

        int64_t paramOffset = GetBlockIdx() * td_->aBlockFactor;

        xGm_.SetGlobalBuffer((__gm__ T*)x + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_BETA*)gamma + GetBlockIdx() * tilingData->aBlockFactor, aBlockFactor_);
        betaGm_.SetGlobalBuffer((__gm__ T_BETA*)beta + GetBlockIdx() * tilingData->aBlockFactor, aBlockFactor_);
        yGm_.SetGlobalBuffer((__gm__ T*)y + gmOffset, gmLen);
        meanGm_.SetGlobalBuffer((__gm__ T_MEAN*)mean + paramOffset, aBlockFactor_);
        varianceGm_.SetGlobalBuffer((__gm__ T_MEAN*)variance + paramOffset, aBlockFactor_);

        // init local memory
        int64_t aBlockFactorTBetaAlign = CEIL_ALIGN(aBlockFactor_, BLOCK_SIZE / sizeof(T_BETA));

        pipe_.InitBuffer(inQueueX_, DOUBLE_BUFFER, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, DOUBLE_BUFFER, tileLength_ * sizeof(T));
        pipe_.InitBuffer(inQueueGamma_, DOUBLE_BUFFER_NUM, aBlockFactorTBetaAlign * sizeof(T_BETA));
        pipe_.InitBuffer(inQueueBeta_, DOUBLE_BUFFER_NUM, aBlockFactorTBetaAlign * sizeof(T_BETA));
        pipe_.InitBuffer(outQueueMean_, DOUBLE_BUFFER_NUM, AGGREGATION_COUNT * sizeof(float));
        pipe_.InitBuffer(outQueueVariance_, DOUBLE_BUFFER_NUM, AGGREGATION_COUNT * sizeof(float));

        pipe_.InitBuffer(welfordTempBuffer_, welfordTempSize_);
        pipe_.InitBuffer(apiTempBuffer_, apiTempBufferSize_);
    }

    __aicore__ inline void Process()
    {
        // Process
        if (GetBlockIdx() >= blockNum_) {
            return;
        }

        ResetCache();
        paramAddr_ = 0;
        mean_ = welfordTempBuffer_.Get<float>();
        variance_ = mean_[tileLength_];
        shared_ = apiTempBuffer_.Get<uint8_t>();

        for (int64_t i = 0; i < aBlockFactor_; ++i) {
            // Welford Algorithm
            WelfordInitialize(mean_, variance_, tileLength_);
            for (int64_t welfordUpdateCount = 0; welfordUpdateCount < welfordUpdateTimes_; welfordUpdateCount++) {
                int64_t offset = i * r_ + welfordUpdateCount * tileLength_;
                ProcessWelfordUpdate(offset, tileLength_);
            }
            if (welfordUpdateTail_ > 0) {
                int64_t offset = i * r_ + welfordUpdateTimes_ * tileLength_;
                ProcessWelfordUpdate(offset, welfordUpdateTail_);
            }

            WelfordFinalizePara para;
            para.rnLength = welfordCount_;
            para.abLength = tileLength_;
            para.headCount = welfordCount_;
            para.headCountLength = welfordUpdateTail_;
            para.tailCount = welfordCount_ - (welfordUpdateTail_ > 0);
            para.tailCountLength = tileLength_ - welfordUpdateTail_;
            para.abRec = 1.0f / static_cast<float>(tileLength_);
            para.rRec = 1.0f / static_cast<float>(r_);
            WelfordFinalize<true>(meanTensor[paramAddr_ + cacheCount_],
                varianceTensor[paramAddr_ + cacheCount_], mean_, variance_, shared_, para);

            // Normalize
            for (int64_t welfordUpdateCount = 0; welfordUpdateCount < welfordUpdateTimes_; welfordUpdateCount++) {
                int64_t fmOffset = i * r_ + welfordUpdateCount * tileLength_;
                int64_t paramOffset = welfordUpdateCount * tileLength_;
                ProcessNormalize(fmOffset, paramOffset, tileLength_);
            }
            if (welfordUpdateTail_ > 0) {
                int64_t fmOffset = i * r_ + welfordUpdateTimes_ * tileLength_;
                int64_t paramOffset = welfordUpdateTimes_ * tileLength_;
                ProcessNormalize(fmOffset, paramOffset, welfordUpdateTail_);
            }

            // check cache buffer
            if (cacheCount_ >= AGGREGATION_COUNT) {
                RefreshCache();
                ResetCache();
            } else {
                cacheCount_++;
            }
        }

        // refresh cache
        if (cacheCount_ > 0) {
            RefreshCache();
        }
    }

private:
    __aicore__ inline void ResetCache()
    {
        // ResetCache
        cacheCount_ = 0;
        meanTensor = outQueueMean_.template AllocTensor<float>();
        varianceTensor = outQueueVariance_.template AllocTensor<float>();
    }

    __aicore__ inline void CastBatchMeanVariance(uint64_t currentANum)
    {
      __local_mem__ float* batchMeanInAddr = (__local_mem__ float*)meanTensor.GetPhyAddr();
      __local_mem__ float* batchVarianceInAddr = (__local_mem__ float*)varianceTensor.GetPhyAddr();
      __local_mem__ T_MEAN* batchMeanOutAddr = (__local_mem__ T_MEAN*)meanTensor.GetPhyAddr();
      __local_mem__ T_MEAN* batchVarianceOutAddr = (__local_mem__ T_MEAN*)varianceTensor.GetPhyAddr();

      uint32_t castCount = static_cast<uint32_t>(currentANum);
      uint16_t castLoops = static_cast<uint32_t>((castCount + VL_F32 - 1) / VL_F32);
      __VEC_SCOPE__
      {
        RegTensor<float> input_mean;
        RegTensor<float> input_variance;
        RegTensor<T_MEAN> output_mean;
        RegTensor<T_MEAN> output_variance;
        MicroAPI::MaskReg pregLoop;
        for (uint16_t i = 0; i < castLoops; i++) {
          pregLoop = MicroAPI::UpdateMask<float>(castCount);
          MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(input_mean, batchMeanInAddr + VL_F32 * i);
          MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(input_variance, batchVarianceInAddr + VL_F32 * i);
          Cast<T_MEAN, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
          Cast<T_MEAN, float, castTraitB322B16>(output_variance, input_variance, pregLoop);
          DataCopy<T_MEAN, StoreDist::DIST_PACK_B32>(((__local_mem__ T_MEAN *)batchMeanOutAddr + i * VL_MEAN), output_mean, pregLoop);
          DataCopy<T_MEAN, StoreDist::DIST_PACK_B32>(((__local_mem__ T_MEAN *)batchVarianceOutAddr + i * VL_MEAN), output_variance, pregLoop);
        }
      }
    }

    __aicore__ inline void RefreshCache()
    {
      if constexpr(!IsSameType<T_MEAN, float>::value) {
        // float to bfloat16 or float16, input continue and output each repeat have only half value
        CastBatchMeanVariance(cacheCount_);
        outQueueMean_.EnQue(meanTensor);
        outQueueVariance_.EnQue(varianceTensor);
        meanTensor = outQueueMean_.template DeQue<float>();
        varianceTensor = outQueueVariance_.template DeQue<float>();

        // VL_F32
        uint32_t castDmaCount = static_cast<uint32_t>(cacheCount_);
        uint32_t castDmaLoops = static_cast<uint32_t>(castDmaCount / VL_F32);
        if (castDmaLoops > 0) {
          DataCopyExtParams copyInParams;
          copyInParams.blockCount = castDmaLoops;
          copyInParams.blockLen = VL_F32 * sizeof(T_MEAN);
          copyInParams.srcStride = (VECTOR_REG_WIDTH - VL_F32 * sizeof(T_MEAN)) / BLOCK_SIZE;
          copyInParams.dstStride = 0;
          DataCopyPad(meanGm_[paramAddr_], meanTensor.ReinterpretCast<T_MEAN>(), copyInParams);
          DataCopyPad(varianceGm_[paramAddr_], varianceTensor.ReinterpretCast<T_MEAN>(), copyInParams);
        }

        // tail
        uint32_t tailSize = static_cast<uint32_t>(castDmaCount % VL_F32);
        if (tailSize > 0) {
          DataCopyExtParams copyInParamsTail;
          copyInParamsTail.blockCount = 1;
          copyInParamsTail.blockLen = tailSize * sizeof(T_MEAN);
          copyInParamsTail.srcStride = 0;
          copyInParamsTail.dstStride = 0;
          DataCopyPad(meanGm_[paramAddr_ + castDmaLoops * VL_F32], meanTensor[castDmaLoops * VL_MEAN].ReinterpretCast<T_MEAN>(), copyInParamsTail);
          DataCopyPad(varianceGm_[paramAddr_ + castDmaLoops * VL_F32], varianceTensor[castDmaLoops * VL_MEAN].ReinterpretCast<T_MEAN>(), copyInParamsTail);
        }
        outQueueMean_.FreeTensor(meanTensor);
        outQueueVariance_.FreeTensor(varianceTensor);
      } else {
        // Refresh Cache
        outQueueMean_.EnQue(meanTensor);
        meanTensor = outQueueMean_.template DeQue<float>();
        CopyOut(meanGm_[paramAddr_], meanTensor, cacheCount_);
        outQueueMean_.FreeTensor(meanTensor);

        outQueueVariance_.EnQue(varianceTensor);
        varianceTensor = outQueueVariance_.template DeQue<float>();
        CopyOut(varianceGm_[paramAddr_], varianceTensor, cacheCount_);
        outQueueVariance_.FreeTensor(varianceTensor);
      }
      paramAddr_ += cacheCount_;
    }

    __aicore__ inline void WelfordInitialize(const LocalTensor<float>& mean, const LocalTensor<float>& variance,
                                             const int64_t elemCnt)
    {
        // WelfordInitialize
        welfordCount_ = 0;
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
        welfordCount_++;
        xTensor = inQueueX_.template AllocTensor<T>();
        CopyIn(xTensor, xGm_[offset], elemCnt);
        inQueueX_.EnQue(xTensor);
        xTensor = inQueueX_.template DeQue<T>();

        WelfordUpdateParam para;
        para.rnLength = 1;
        para.abLength = tileLength_;
        para.abComputeLength = elemCnt;
        para.nRec = 1.0f / static_cast<float>(welfordCount_);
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

        Normalize<T_BETA, T, false>(yTensor,
            rstdTensor[paramAddr_ + cacheCount_],
            meanTensor[paramAddr_ + cacheCount_],
            varianceTensor[paramAddr_ + cacheCount_],
            xTensor, gammaTensor, betaTensor,
            shared_, epsilon_, para);

        inQueueX_.FreeTensor(xTensor);
        outQueueY_.EnQue(yTensor);
        yTensor = outQueueY_.template DeQue<T>();
        CopyOut(yGm_[fmOffset], yTensor, elemCnt);
        outQueueY_.FreeTensor(yTensor);
    }

private:
    // Constants
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t AGGREGATION_COUNT = 256;
    constexpr static uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);
    constexpr static uint32_t VL_MEAN = VECTOR_REG_WIDTH / sizeof(T_MEAN);
    constexpr static int64_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

    TPipe pipe_;
    const InstanceNormARWelfordTilingData* __restrict td_;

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
    LocalTensor<T_BETA> gammaTensor;
    LocalTensor<T_BETA> betaTensor;
    LocalTensor<float> meanTensor;
    LocalTensor<float> varianceTensor;
    LocalTensor<float> mean_;
    LocalTensor<float> variance_;
    LocalTensor<uint8_t> shared_;

    // TQue
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;

    TQue<QuePosition::VECOUT, 1> outQueueY_;
    TQue<QuePosition::VECOUT, 1> outQueueMean_;
    TQue<QuePosition::VECOUT, 1> outQueueVariance_;

    TBuf<TPosition::VECCALC> welfordTempBuffer_;
    TBuf<TPosition::VECCALC> apiTempBuffer_;

    // Tiling data
    uint64_t r_{0};
    uint64_t a1_{0};
    uint64_t aFactor_{0};
    uint64_t aBlockFactor_{0};
    uint64_t blockNum_{0};
    uint64_t tileLength_{0};
    uint64_t welfordUpdateTimes_{0};
    uint64_t welfordUpdateTail_{0};
    uint64_t welfordTempSize_{0};
    uint64_t apiTempBufferSize_{0};
    float epsilon_{0};

    // Platform
    int64_t blockIdx_{0};
    // Cal params
    // uint64_t rAlign_{0};

    // params
    int64_t cacheCount_ = 0;
    int64_t paramAddr_ = 0;
    int64_t welfordCount_{0};
};
} // namespace InstanceNormOps
#endif // INSTANCE_NORM_AR_WELFORD_H_
