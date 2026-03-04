/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file smooth_l1_loss_v2.h
 * \brief SmoothL1LossV2 kernel operator
 */
#ifndef SMOOTH_L1_LOSS_V2_H
#define SMOOTH_L1_LOSS_V2_H
#include <algorithm>
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "smooth_l1_loss_v2_tiling_data.h"
#include "smooth_l1_loss_v2_tiling_key.h"

namespace MySmoothL1LossV2 {

using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
template <typename T>
constexpr bool kIsBFloat16 = std::is_same_v<T, bfloat16_t>;

// 支持三种数据类型，三输入（predict, label, loss）
template <typename TYPE_PREDICT, typename TYPE_LABEL, typename TYPE_LOSS>
class KernelSmoothL1LossV2 {
public:
    __aicore__ inline KernelSmoothL1LossV2(){};

    __aicore__ inline void Init(
        GM_ADDR predict, GM_ADDR label, GM_ADDR loss,
        uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum, uint64_t totalDataNum, float sigma, int reduction)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        (void)finalBigTileNum;
        (void)finalSmallTileNum;
        (void)smallTailDataNum;
        (void)bigTailDataNum;
        uint64_t coreId = AscendC::GetBlockIdx();
        uint64_t globalBufferIndex = bigCoreDataNum * coreId;
        constexpr uint64_t kAlignBytes = 32;
        const uint64_t alignPredict = kAlignBytes / sizeof(TYPE_PREDICT);
        const uint64_t alignLabel = kAlignBytes / sizeof(TYPE_LABEL);
        const uint64_t alignLoss = kAlignBytes / sizeof(TYPE_LOSS);
        const uint64_t alignFloat = kAlignBytes / sizeof(float);
        uint64_t maxPair = (alignPredict > alignLabel) ? alignPredict : alignLabel;
        uint64_t maxPair2 = (alignLoss > alignFloat) ? alignLoss : alignFloat;
        this->alignUnit = (maxPair > maxPair2) ? maxPair : maxPair2;
        constexpr uint64_t ubPoolBytes = 196608;
        constexpr uint64_t ubSafetyBytes = 512;
        const uint64_t usableUbBytes = (ubPoolBytes > ubSafetyBytes) ? (ubPoolBytes - ubSafetyBytes) : ubPoolBytes;
        const uint64_t bytesPerElem = static_cast<uint64_t>(BUFFER_NUM) *
            (sizeof(TYPE_PREDICT) + sizeof(TYPE_LABEL) + sizeof(TYPE_LOSS)) +
            sizeof(float) + sizeof(float) + sizeof(uint8_t);
        uint64_t maxTileDataNum = (bytesPerElem == 0) ? 0 : (usableUbBytes / bytesPerElem);
        if (maxTileDataNum == 0) {
            maxTileDataNum = 1;
        }
        this->tileDataNum = tileDataNum;
        if (this->tileDataNum == 0 || this->tileDataNum > maxTileDataNum) {
            this->tileDataNum = maxTileDataNum;
        }
        this->sigma = sigma;
        this->reduction = reduction;
        this->totalDataNum = totalDataNum;
        if (reduction != 0) {
            coreId = 0;
            globalBufferIndex = 0;
            this->coreDataNum = totalDataNum;
        } else if (coreId < tailBlockNum) {
            this->coreDataNum = bigCoreDataNum;
        } else {
            this->coreDataNum = smallCoreDataNum;
            globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
        }
        if (this->tileDataNum == 0) {
            this->tileNum = 0;
            this->tailDataNum = 0;
        } else {
            this->tileNum = (this->coreDataNum + this->tileDataNum - 1) / this->tileDataNum;
            this->tailDataNum = this->coreDataNum - this->tileDataNum * (this->tileNum - 1);
        }
        predictGm.SetGlobalBuffer((__gm__ TYPE_PREDICT*)predict + globalBufferIndex, this->coreDataNum);
        labelGm.SetGlobalBuffer((__gm__ TYPE_LABEL*)label + globalBufferIndex, this->coreDataNum);
        uint64_t lossSize = (reduction == 0) ? this->coreDataNum : ((this->alignUnit == 0) ? 1 : this->alignUnit);
        lossGm.SetGlobalBuffer((__gm__ TYPE_LOSS*)loss + globalBufferIndex, lossSize);
        pipe.InitBuffer(inQueuePredict, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_PREDICT));
        pipe.InitBuffer(inQueueLabel, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_LABEL));
        pipe.InitBuffer(outQueueLoss, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_LOSS));
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        if (this->reduction == 0) {
            int32_t loopCount = this->tileNum;
            this->processDataNum = this->tileDataNum;
            for (int32_t i = 0; i < loopCount - 1; i++) {
                CopyIn(i);
                Compute(i);
                CopyOut(i);
            }
            this->processDataNum = this->tailDataNum;
            CopyIn(loopCount - 1);
            Compute(loopCount - 1);
            CopyOut(loopCount - 1);
            return;
        }

        float totalSum = 0.0f;
        int32_t loopCount = this->tileNum;
        if (loopCount <= 0) {
            StoreReductionResult(totalSum);
            return;
        }
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount - 1; i++) {
            CopyIn(i);
            totalSum += ComputeReduce(i);
        }
        this->processDataNum = this->tailDataNum;
        CopyIn(loopCount - 1);
        totalSum += ComputeReduce(loopCount - 1);
        if (this->reduction == 2 && this->totalDataNum != 0) {
            totalSum = totalSum / static_cast<float>(static_cast<int64_t>(this->totalDataNum));
        }
        StoreReductionResult(totalSum);
    }

private:
    template <typename T>
    __aicore__ inline void CopyGmToLocalAligned(AscendC::LocalTensor<T> dst,
                                               AscendC::GlobalTensor<T> src,
                                               uint64_t count)
    {
        if (count == 0) {
            return;
        }
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            AscendC::DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            uint64_t tailCount = (this->alignUnit == 0) ? count : this->alignUnit;
            if (tailCount > count) {
                tailCount = count;
            }
            uint64_t tailOffset = (count >= tailCount) ? (count - tailCount) : 0;
            AscendC::DataCopy(dst[tailOffset], src[tailOffset], tailCount);
        }
    }

    template <typename T>
    __aicore__ inline void CopyLocalToGmAligned(AscendC::GlobalTensor<T> dst,
                                               AscendC::LocalTensor<T> src,
                                               uint64_t count)
    {
        if (count == 0) {
            return;
        }
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            AscendC::DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            uint64_t tailCount = (this->alignUnit == 0) ? count : this->alignUnit;
            if (tailCount > count) {
                tailCount = count;
            }
            uint64_t tailOffset = (count >= tailCount) ? (count - tailCount) : 0;
            AscendC::DataCopy(dst[tailOffset], src[tailOffset], tailCount);
        }
    }

    template <typename T>
    __aicore__ inline void CopyLocalToLocalAligned(AscendC::LocalTensor<T> dst,
                                                  AscendC::LocalTensor<T> src,
                                                  uint64_t count)
    {
        if (count == 0) {
            return;
        }
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            AscendC::DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            uint64_t tailCount = (this->alignUnit == 0) ? count : this->alignUnit;
            if (tailCount > count) {
                tailCount = count;
            }
            uint64_t tailOffset = (count >= tailCount) ? (count - tailCount) : 0;
            AscendC::DataCopy(dst[tailOffset], src[tailOffset], tailCount);
        }
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_PREDICT> predictLocal = inQueuePredict.AllocTensor<TYPE_PREDICT>();
        AscendC::LocalTensor<TYPE_LABEL> labelLocal = inQueueLabel.AllocTensor<TYPE_LABEL>();
        CopyGmToLocalAligned(predictLocal, predictGm[progress * this->tileDataNum], this->processDataNum);
        //验证输入数据是否被正确拷贝；
        /* if constexpr (!std::is_same_v<TYPE_PREDICT, bfloat16_t>) {
            if (this->processDataNum > 0) {
                AscendC::printf("CopyIn predict[0]=%f\n", static_cast<float>(predictLocal.GetValue(0)));
            }
            if (this->processDataNum > 1) {
                AscendC::printf("CopyIn predict[1]=%f\n", static_cast<float>(predictLocal.GetValue(1)));
            }
            if (this->processDataNum > 2) {
                AscendC::printf("CopyIn predict[2]=%f\n", static_cast<float>(predictLocal.GetValue(2)));
            }
            if (this->processDataNum > 3) {
                AscendC::printf("CopyIn predict[3]=%f\n", static_cast<float>(predictLocal.GetValue(3)));
            }
        } */
        CopyGmToLocalAligned(labelLocal, labelGm[progress * this->tileDataNum], this->processDataNum);
        inQueuePredict.EnQue(predictLocal);
        inQueueLabel.EnQue(labelLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_LOSS> lossLocal = outQueueLoss.DeQue<TYPE_LOSS>();
        CopyLocalToGmAligned(lossGm[progress * this->tileDataNum], lossLocal, this->processDataNum);
        outQueueLoss.FreeTensor(lossLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_PREDICT> predictLocal = inQueuePredict.DeQue<TYPE_PREDICT>();
        AscendC::LocalTensor<TYPE_LABEL> labelLocal = inQueueLabel.DeQue<TYPE_LABEL>();
        AscendC::LocalTensor<TYPE_LOSS> lossLocal = outQueueLoss.AllocTensor<TYPE_LOSS>();
        //在计算逻辑执行前打印输入值，计算完成后打印输出值，验证计算结果本身是否正确。
        /* if constexpr (!std::is_same_v<TYPE_PREDICT, bfloat16_t> && !std::is_same_v<TYPE_LABEL, bfloat16_t>) {
            if (this->processDataNum > 0) {
                AscendC::printf("Compute input predict[0]=%f label[0]=%f\n",
                                static_cast<float>(predictLocal.GetValue(0)),
                                static_cast<float>(labelLocal.GetValue(0)));
            }
            if (this->processDataNum > 1) {
                AscendC::printf("Compute input predict[1]=%f label[1]=%f\n",
                                static_cast<float>(predictLocal.GetValue(1)),
                                static_cast<float>(labelLocal.GetValue(1)));
            }
            if (this->processDataNum > 2) {
                AscendC::printf("Compute input predict[2]=%f label[2]=%f\n",
                                static_cast<float>(predictLocal.GetValue(2)),
                                static_cast<float>(labelLocal.GetValue(2)));
            }
            if (this->processDataNum > 3) {
                AscendC::printf("Compute input predict[3]=%f label[3]=%f\n",
                                static_cast<float>(predictLocal.GetValue(3)),
                                static_cast<float>(labelLocal.GetValue(3)));
            }
        } */
        float sigmaVal = this->sigma;
        float invSigma = (sigmaVal == 0.0f) ? 0.0f : 1.0f / sigmaVal;
        float halfSigma = 0.5f * sigmaVal;
        //打印sigmaval
        /* if (progress == 0 && this->processDataNum > 0) {
            AscendC::printf("Compute sigmaVal=%f\n", sigmaVal);
        } */

        AscendC::LocalTensor<float> diff = tmp1.Get<float>();
        AscendC::LocalTensor<float> absDiff = tmp2.Get<float>();
        AscendC::LocalTensor<uint8_t> mask = tmp3.Get<uint8_t>();

        // 输入为 float 时直接拷贝，否则做类型转换
        if constexpr (std::is_same_v<TYPE_PREDICT, float>) {
            CopyLocalToLocalAligned(diff, predictLocal, this->processDataNum);
        } else {
            AscendC::Cast(diff, predictLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        }
        if constexpr (std::is_same_v<TYPE_LABEL, float>) {
            CopyLocalToLocalAligned(absDiff, labelLocal, this->processDataNum);
        } else {
            AscendC::Cast(absDiff, labelLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        }
        // diff = predict - label, absDiff = |diff|
        AscendC::Sub(diff, diff, absDiff, this->processDataNum);
        AscendC::Abs(absDiff, diff, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        // 基于 |diff| 与 sigma 生成掩码（手动生成，避免 CMPMASK 覆盖）
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            float absVal = absDiff.GetValue(i);
            mask.SetValue(i, (absVal < sigmaVal) ? 1 : 0);
        }

        AscendC::LocalTensor<float> lossFloat = tmp1.Get<float>();
        // lossFloat = 0.5 * diff^2 / sigma
        AscendC::Mul(lossFloat, diff, diff, this->processDataNum);
        AscendC::Muls(lossFloat, lossFloat, 0.5f * invSigma, this->processDataNum);
        // absDiff = |diff| - 0.5 * sigma
        AscendC::Adds(absDiff, absDiff, -halfSigma, this->processDataNum);
        //打印中间计算值
        /* if (progress == 0) {
            if (this->processDataNum > 0) {
                AscendC::printf("Compute mid mask[0]=%d lossFloat[0]=%f absDiff[0]=%f\n",
                                static_cast<int>(mask.GetValue(0)),
                                lossFloat.GetValue(0),
                                absDiff.GetValue(0));
            }
            if (this->processDataNum > 1) {
                AscendC::printf("Compute mid mask[1]=%d lossFloat[1]=%f absDiff[1]=%f\n",
                                static_cast<int>(mask.GetValue(1)),
                                lossFloat.GetValue(1),
                                absDiff.GetValue(1));
            }
            if (this->processDataNum > 2) {
                AscendC::printf("Compute mid mask[2]=%d lossFloat[2]=%f absDiff[2]=%f\n",
                                static_cast<int>(mask.GetValue(2)),
                                lossFloat.GetValue(2),
                                absDiff.GetValue(2));
            }
            if (this->processDataNum > 3) {
                AscendC::printf("Compute mid mask[3]=%d lossFloat[3]=%f absDiff[3]=%f\n",
                                static_cast<int>(mask.GetValue(3)),
                                lossFloat.GetValue(3),
                                absDiff.GetValue(3));
            }
        } */
        // 根据掩码做分段选择（使用张量掩码，避免 CMPMASK 被覆盖）
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            if (mask.GetValue(i) != 0) {
                lossFloat.SetValue(i, lossFloat.GetValue(i));
            } else {
                lossFloat.SetValue(i, absDiff.GetValue(i));
            }
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Cast回原始类型
        // 输出为 float 时直接拷贝，否则做类型转换
        if constexpr (std::is_same_v<TYPE_LOSS, float>) {
            CopyLocalToLocalAligned(lossLocal, lossFloat, this->processDataNum);
        } else if constexpr (kIsBFloat16<TYPE_LOSS>) {
            AscendC::Cast(lossLocal, lossFloat, AscendC::RoundMode::CAST_RINT, this->processDataNum);
        } else {
            AscendC::Cast(lossLocal, lossFloat, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        }
        //在计算逻辑执行前打印输入值，计算完成后打印输出值，验证计算结果本身是否正确。
        /* if constexpr (!std::is_same_v<TYPE_LOSS, bfloat16_t>) {
            if (this->processDataNum > 0) {
                AscendC::printf("Compute output loss[0]=%f\n",
                                static_cast<float>(lossLocal.GetValue(0)));
            }
            if (this->processDataNum > 1) {
                AscendC::printf("Compute output loss[1]=%f\n",
                                static_cast<float>(lossLocal.GetValue(1)));
            }
            if (this->processDataNum > 2) {
                AscendC::printf("Compute output loss[2]=%f\n",
                                static_cast<float>(lossLocal.GetValue(2)));
            }
            if (this->processDataNum > 3) {
                AscendC::printf("Compute output loss[3]=%f\n",
                                static_cast<float>(lossLocal.GetValue(3)));
            }
        } */
        outQueueLoss.EnQue<TYPE_LOSS>(lossLocal);
        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
    }

    __aicore__ inline float ComputeReduce(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_PREDICT> predictLocal = inQueuePredict.DeQue<TYPE_PREDICT>();
        AscendC::LocalTensor<TYPE_LABEL> labelLocal = inQueueLabel.DeQue<TYPE_LABEL>();
        float sigmaVal = this->sigma;
        float invSigma = (sigmaVal == 0.0f) ? 0.0f : 1.0f / sigmaVal;
        float halfSigma = 0.5f * sigmaVal;

        AscendC::LocalTensor<float> diff = tmp1.Get<float>();
        AscendC::LocalTensor<float> absDiff = tmp2.Get<float>();
        AscendC::LocalTensor<uint8_t> mask = tmp3.Get<uint8_t>();
        if constexpr (std::is_same_v<TYPE_PREDICT, float>) {
            CopyLocalToLocalAligned(diff, predictLocal, this->processDataNum);
        } else {
            AscendC::Cast(diff, predictLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        }
        if constexpr (std::is_same_v<TYPE_LABEL, float>) {
            CopyLocalToLocalAligned(absDiff, labelLocal, this->processDataNum);
        } else {
            AscendC::Cast(absDiff, labelLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        }
        AscendC::Sub(diff, diff, absDiff, this->processDataNum);
        AscendC::Abs(absDiff, diff, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            float absVal = absDiff.GetValue(i);
            mask.SetValue(i, (absVal < sigmaVal) ? 1 : 0);
        }

        AscendC::LocalTensor<float> lossFloat = tmp1.Get<float>();
        AscendC::Mul(lossFloat, diff, diff, this->processDataNum);
        AscendC::Muls(lossFloat, lossFloat, 0.5f * invSigma, this->processDataNum);
        AscendC::Adds(absDiff, absDiff, -halfSigma, this->processDataNum);
        float sum = 0.0f;
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            if (mask.GetValue(i) != 0) {
                sum += lossFloat.GetValue(i);
            } else {
                sum += absDiff.GetValue(i);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
        return sum;
    }

    __aicore__ inline void StoreReductionResult(float totalSum)
    {
        AscendC::LocalTensor<TYPE_LOSS> lossLocal = outQueueLoss.AllocTensor<TYPE_LOSS>();
        AscendC::LocalTensor<float> outScalar = tmp1.Get<float>();
        uint64_t alignedCount = (this->alignUnit == 0) ? 1 : this->alignUnit;
        for (uint64_t i = 0; i < alignedCount; ++i) {
            outScalar.SetValue(i, 0.0f);
        }
        outScalar.SetValue(0, totalSum);
        if constexpr (std::is_same_v<TYPE_LOSS, float>) {
            AscendC::DataCopy(lossLocal, outScalar, alignedCount);
        } else if constexpr (kIsBFloat16<TYPE_LOSS>) {
            AscendC::Cast(lossLocal, outScalar, AscendC::RoundMode::CAST_RINT, alignedCount);
        } else {
            AscendC::Cast(lossLocal, outScalar, AscendC::RoundMode::CAST_NONE, alignedCount);
        }
        outQueueLoss.EnQue<TYPE_LOSS>(lossLocal);
        this->processDataNum = alignedCount;
        CopyOut(0);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueuePredict;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueLabel;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueLoss;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp2;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp3;
    AscendC::GlobalTensor<TYPE_PREDICT> predictGm;
    AscendC::GlobalTensor<TYPE_LABEL> labelGm;
    AscendC::GlobalTensor<TYPE_LOSS> lossGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t totalDataNum;
    float sigma;
    int reduction;
    uint64_t alignUnit;
};

} // namespace MySmoothL1LossV2
#endif // SMOOTH_L1_LOSS_V2_H
