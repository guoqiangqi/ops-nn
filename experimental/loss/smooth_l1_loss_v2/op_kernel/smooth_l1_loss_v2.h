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
#include <cstdint>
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

__aicore__ inline float Bf16ToFloatValue(bfloat16_t val)
{
    uint16_t bf16Bits = 0;
    __builtin_memcpy(&bf16Bits, &val, sizeof(bf16Bits));
    uint32_t fp32Bits = static_cast<uint32_t>(bf16Bits) << 16;
    float out = 0.0f;
    __builtin_memcpy(&out, &fp32Bits, sizeof(out));
    return out;
}

__aicore__ inline bfloat16_t FloatToBf16Value(float val)
{
    uint32_t fp32Bits = 0;
    __builtin_memcpy(&fp32Bits, &val, sizeof(fp32Bits));
    uint16_t bf16Bits = static_cast<uint16_t>((fp32Bits + 0x00008000U) >> 16);
    bfloat16_t out;
    __builtin_memcpy(&out, &bf16Bits, sizeof(bf16Bits));
    return out;
}

template <typename SRC>
__aicore__ inline float ToFloatValue(SRC val)
{
    if constexpr (kIsBFloat16<SRC>) {
        return Bf16ToFloatValue(val);
    }
    return static_cast<float>(val);
}

template <typename DST>
__aicore__ inline DST FromFloatValue(float val)
{
    if constexpr (kIsBFloat16<DST>) {
        return FloatToBf16Value(val);
    }
    return static_cast<DST>(val);
}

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
        if (coreId < tailBlockNum) {
            this->coreDataNum = bigCoreDataNum;
        } else {
            this->coreDataNum = smallCoreDataNum;
            globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
        }
        if (globalBufferIndex >= this->totalDataNum) {
            this->coreDataNum = 0;
        } else if (globalBufferIndex + this->coreDataNum > this->totalDataNum) {
            this->coreDataNum = this->totalDataNum - globalBufferIndex;
        }
        if (this->tileDataNum == 0 || this->coreDataNum == 0) {
            this->tileNum = 0;
            this->tailDataNum = 0;
        } else {
            this->tileNum = (this->coreDataNum + this->tileDataNum - 1) / this->tileDataNum;
            this->tailDataNum = this->coreDataNum - this->tileDataNum * (this->tileNum - 1);
        }
        predictGm.SetGlobalBuffer((__gm__ TYPE_PREDICT*)predict + globalBufferIndex, this->coreDataNum);
        labelGm.SetGlobalBuffer((__gm__ TYPE_LABEL*)label + globalBufferIndex, this->coreDataNum);
        if (reduction == 0) {
            lossGm.SetGlobalBuffer((__gm__ TYPE_LOSS*)loss + globalBufferIndex, this->coreDataNum);
        } else {
            lossGm.SetGlobalBuffer((__gm__ TYPE_LOSS*)loss, 1);
        }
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
            if (loopCount <= 0) {
                return;
            }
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
        float totalCompensation = 0.0f;
        int32_t loopCount = this->tileNum;
        if (loopCount > 0) {
            this->processDataNum = this->tileDataNum;
            for (int32_t i = 0; i < loopCount - 1; i++) {
                CopyIn(i);
                ComputeReduceAccumulate(i, totalSum, totalCompensation);
            }
            this->processDataNum = this->tailDataNum;
            CopyIn(loopCount - 1);
            ComputeReduceAccumulate(loopCount - 1, totalSum, totalCompensation);
        }

        AscendC::LocalTensor<float> reduceBuf = tmp1.Get<float>();
        reduceBuf.SetValue(0, totalSum);
        AscendC::WholeReduceSum(reduceBuf, reduceBuf, AscendC::GetBlockNum(), 1, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_ALL>();

        if (AscendC::GetBlockIdx() == 0) {
            float finalSum = reduceBuf.GetValue(0);
            if (this->reduction == 2 && this->totalDataNum != 0) {
                finalSum = finalSum / static_cast<float>(static_cast<int64_t>(this->totalDataNum));
            }
            StoreReductionResult(finalSum);
        }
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
        if (this->alignUnit != 0 && count < this->alignUnit) {
            for (uint64_t i = 0; i < count; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
            return;
        }
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            AscendC::DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            for (uint64_t i = alignedDown; i < count; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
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
        if (this->alignUnit != 0 && count < this->alignUnit) {
            for (uint64_t i = 0; i < count; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
            return;
        }
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            AscendC::DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            for (uint64_t i = alignedDown; i < count; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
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
        if (this->alignUnit != 0 && count < this->alignUnit) {
            for (uint64_t i = 0; i < count; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
            return;
        }
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            AscendC::DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            for (uint64_t i = alignedDown; i < count; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
        }
    }

    template <typename DST, typename SRC>
    __aicore__ inline void ConvertLocalByScalar(AscendC::LocalTensor<DST> dst,
                                                AscendC::LocalTensor<SRC> src,
                                                uint64_t count)
    {
        for (uint64_t i = 0; i < count; ++i) {
            if constexpr (std::is_same_v<DST, float>) {
                dst.SetValue(i, ToFloatValue(src.GetValue(i)));
            } else if constexpr (std::is_same_v<SRC, float>) {
                dst.SetValue(i, FromFloatValue<DST>(src.GetValue(i)));
            } else {
                dst.SetValue(i, static_cast<DST>(src.GetValue(i)));
            }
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
            ConvertLocalByScalar(diff, predictLocal, this->processDataNum);
        }
        if constexpr (std::is_same_v<TYPE_LABEL, float>) {
            CopyLocalToLocalAligned(absDiff, labelLocal, this->processDataNum);
        } else {
            ConvertLocalByScalar(absDiff, labelLocal, this->processDataNum);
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
        } else {
            ConvertLocalByScalar(lossLocal, lossFloat, this->processDataNum);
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

    __aicore__ inline void ComputeReduceAccumulate(int32_t progress, float& sum, float& compensation)
    {
        (void)progress;
        AscendC::LocalTensor<TYPE_PREDICT> predictLocal = inQueuePredict.DeQue<TYPE_PREDICT>();
        AscendC::LocalTensor<TYPE_LABEL> labelLocal = inQueueLabel.DeQue<TYPE_LABEL>();
        float sigmaVal = this->sigma;
        float invSigma = (sigmaVal == 0.0f) ? 0.0f : 1.0f / sigmaVal;
        float halfSigma = 0.5f * sigmaVal;

        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            float predictVal;
            if constexpr (std::is_same_v<TYPE_PREDICT, float>) {
                predictVal = predictLocal.GetValue(i);
            } else {
                predictVal = ToFloatValue(predictLocal.GetValue(i));
            }

            float labelVal;
            if constexpr (std::is_same_v<TYPE_LABEL, float>) {
                labelVal = labelLocal.GetValue(i);
            } else {
                labelVal = ToFloatValue(labelLocal.GetValue(i));
            }

            float diffVal = predictVal - labelVal;
            float absDiffVal = (diffVal >= 0.0f) ? diffVal : -diffVal;
            float lossVal;
            if (absDiffVal < sigmaVal) {
                lossVal = 0.5f * diffVal * diffVal * invSigma;
            } else {
                lossVal = absDiffVal - halfSigma;
            }
            if constexpr (std::is_same_v<TYPE_LOSS, float>) {
                // Keep accumulation behavior consistent with float32 golden generation.
                sum += lossVal;
            } else {
                // Compensated accumulation reduces reduction drift on lower-precision outputs.
                float y = lossVal - compensation;
                float t = sum + y;
                compensation = (t - sum) - y;
                sum = t;
            }
        }

        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
    }

    __aicore__ inline void StoreReductionResult(float totalSum)
    {
        AscendC::LocalTensor<TYPE_LOSS> lossLocal = outQueueLoss.AllocTensor<TYPE_LOSS>();
        AscendC::LocalTensor<float> outScalar = tmp1.Get<float>();
        uint64_t scalarCount = 1;
        outScalar.SetValue(0, totalSum);
        if constexpr (std::is_same_v<TYPE_LOSS, float>) {
            lossLocal.SetValue(0, totalSum);
        } else {
            lossLocal.SetValue(0, FromFloatValue<TYPE_LOSS>(outScalar.GetValue(0)));
        }
        outQueueLoss.EnQue<TYPE_LOSS>(lossLocal);
        this->processDataNum = scalarCount;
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
