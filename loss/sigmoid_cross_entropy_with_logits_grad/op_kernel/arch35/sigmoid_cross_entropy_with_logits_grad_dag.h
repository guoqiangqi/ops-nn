/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_DAG_H_
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_DAG_H_

#include "kernel_operator.h"

namespace SigmoidCrossEntropyWithLogitsGradOp {

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_ALIGN = 32;

template <typename T>
class SigmoidBceGradKernel {
public:
    __aicore__ inline SigmoidBceGradKernel() {}

    __aicore__ inline void Init(
        GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
        GM_ADDR weight, GM_ADDR posWeight, GM_ADDR gradient,
        uint32_t hasWeight, uint32_t hasPosWeight, float scale,
        uint64_t totalLength, uint32_t tileNum)
    {
        this->totalLength_ = totalLength;
        this->tileNum_ = tileNum;
        this->hasWeight_ = hasWeight;
        this->hasPosWeight_ = hasPosWeight;
        this->scale_ = scale;

        predictGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(predict), totalLength);
        targetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(target), totalLength);
        doutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dout), totalLength);
        gradientGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient), totalLength);
        if (hasWeight) {
            weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight), totalLength);
        }
        if (hasPosWeight) {
            posWeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(posWeight), totalLength);
        }

        uint32_t tileSize = AlignUp(tileNum);
        pipe_.InitBuffer(inQueuePredict_, BUFFER_NUM, tileSize * sizeof(T));
        pipe_.InitBuffer(inQueueTarget_, BUFFER_NUM, tileSize * sizeof(T));
        pipe_.InitBuffer(inQueueDout_, BUFFER_NUM, tileSize * sizeof(T));
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tileSize * sizeof(T));
        pipe_.InitBuffer(tmpBufA_, tileSize * sizeof(float));
        pipe_.InitBuffer(tmpBufB_, tileSize * sizeof(float));
        pipe_.InitBuffer(tmpBufC_, tileSize * sizeof(float));
        pipe_.InitBuffer(tmpBufD_, tileSize * sizeof(float));
        pipe_.InitBuffer(tmpBufE_, tileSize * sizeof(float));
        pipe_.InitBuffer(tmpBufF_, tileSize * sizeof(float));
        pipe_.InitBuffer(tmpBufG_, tileSize * sizeof(float));
        if (hasWeight) {
            pipe_.InitBuffer(inQueueWeight_, BUFFER_NUM, tileSize * sizeof(T));
        }
        if (hasPosWeight) {
            pipe_.InitBuffer(inQueuePosWeight_, BUFFER_NUM, tileSize * sizeof(T));
        }
    }

    __aicore__ inline void Process()
    {
        int64_t loopCount = static_cast<int64_t>(totalLength_) / tileNum_;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t offset = i * static_cast<int64_t>(tileNum_);
            CopyIn(offset, static_cast<int32_t>(tileNum_));
            Compute(static_cast<int32_t>(tileNum_));
            CopyOut(offset, static_cast<int32_t>(tileNum_));
        }
        int32_t remainder = static_cast<int32_t>(static_cast<int64_t>(totalLength_) % tileNum_);
        if (remainder > 0) {
            int64_t offset = loopCount * static_cast<int64_t>(tileNum_);
            CopyIn(offset, remainder);
            Compute(remainder);
            CopyOut(offset, remainder);
        }
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t n) {
        return (n + TILE_ALIGN - 1) / TILE_ALIGN * TILE_ALIGN;
    }

    __aicore__ inline void CopyIn(int64_t offset, int32_t len)
    {
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::LocalTensor<T> predictLocal = inQueuePredict_.AllocTensor<T>();
        AscendC::LocalTensor<T> targetLocal = inQueueTarget_.AllocTensor<T>();
        AscendC::LocalTensor<T> doutLocal = inQueueDout_.AllocTensor<T>();
        AscendC::DataCopyPad(predictLocal, predictGm_[offset], copyParams, padParams);
        AscendC::DataCopyPad(targetLocal, targetGm_[offset], copyParams, padParams);
        AscendC::DataCopyPad(doutLocal, doutGm_[offset], copyParams, padParams);
        inQueuePredict_.EnQue(predictLocal);
        inQueueTarget_.EnQue(targetLocal);
        inQueueDout_.EnQue(doutLocal);
        if (hasWeight_) {
            AscendC::LocalTensor<T> w = inQueueWeight_.AllocTensor<T>();
            AscendC::DataCopyPad(w, weightGm_[offset], copyParams, padParams);
            inQueueWeight_.EnQue(w);
        }
        if (hasPosWeight_) {
            AscendC::LocalTensor<T> pw = inQueuePosWeight_.AllocTensor<T>();
            AscendC::DataCopyPad(pw, posWeightGm_[offset], copyParams, padParams);
            inQueuePosWeight_.EnQue(pw);
        }
    }

    __aicore__ inline void Compute(int32_t len)
    {
        AscendC::LocalTensor<T> predictT = inQueuePredict_.DeQue<T>();
        AscendC::LocalTensor<T> targetT = inQueueTarget_.DeQue<T>();
        AscendC::LocalTensor<T> doutT = inQueueDout_.DeQue<T>();
        AscendC::LocalTensor<T> outT = outQueue_.AllocTensor<T>();

        if constexpr (!std::is_same_v<T, float>) {
            AscendC::LocalTensor<float> predictF = tmpBufA_.Get<float>();
            AscendC::LocalTensor<float> targetF = tmpBufB_.Get<float>();
            AscendC::LocalTensor<float> doutF = tmpBufC_.Get<float>();
            AscendC::LocalTensor<float> outF = tmpBufD_.Get<float>();
            AscendC::Cast(predictF, predictT, AscendC::RoundMode::CAST_NONE, len);
            AscendC::Cast(targetF, targetT, AscendC::RoundMode::CAST_NONE, len);
            AscendC::Cast(doutF, doutT, AscendC::RoundMode::CAST_NONE, len);
            ComputeCore<float>(predictF, targetF, doutF, outF, len);
            AscendC::Cast(outT, outF, AscendC::RoundMode::CAST_RINT, len);
        } else {
            ComputeCore<T>(predictT, targetT, doutT, outT, len);
        }

        inQueuePredict_.FreeTensor(predictT);
        inQueueTarget_.FreeTensor(targetT);
        inQueueDout_.FreeTensor(doutT);
        outQueue_.EnQue(outT);
    }

    template <typename CT>
    __aicore__ inline void ComputeCore(
        AscendC::LocalTensor<CT>& predict,
        AscendC::LocalTensor<CT>& target,
        AscendC::LocalTensor<CT>& dout,
        AscendC::LocalTensor<CT>& out,
        int32_t len)
    {
        AscendC::LocalTensor<CT> sig = tmpBufE_.Get<CT>();
        Sigmoid<CT>(predict, sig, len);

        if (hasPosWeight_) {
            AscendC::LocalTensor<T> pwT = inQueuePosWeight_.DeQue<T>();
            if constexpr (std::is_same_v<CT, float> && !std::is_same_v<T, float>) {
                AscendC::LocalTensor<float> pwF = tmpBufG_.Get<float>();
                AscendC::Cast(pwF, pwT, AscendC::RoundMode::CAST_NONE, len);
                ComputePosWeight<CT>(sig, target, pwF, len);
            } else {
                ComputePosWeight<CT>(sig, target, pwT, len);
            }
            inQueuePosWeight_.FreeTensor(pwT);
        } else {
            AscendC::Sub(sig, sig, target, len);
        }

        AscendC::Mul(out, sig, dout, len);

        if (hasWeight_) {
            AscendC::LocalTensor<T> weightT = inQueueWeight_.DeQue<T>();
            if constexpr (std::is_same_v<CT, float> && !std::is_same_v<T, float>) {
                AscendC::LocalTensor<float> weightF = tmpBufG_.Get<float>();
                AscendC::Cast(weightF, weightT, AscendC::RoundMode::CAST_NONE, len);
                AscendC::Mul(out, out, weightF, len);
            } else {
                AscendC::Mul(out, out, weightT, len);
            }
            inQueueWeight_.FreeTensor(weightT);
        }

        if (scale_ != 1.0f) {
            AscendC::Muls(out, out, static_cast<CT>(scale_), len);
        }
    }

    template <typename CT>
    __aicore__ inline void Sigmoid(
        AscendC::LocalTensor<CT>& input,
        AscendC::LocalTensor<CT>& output,
        int32_t len)
    {
        AscendC::Muls(output, input, static_cast<CT>(-1.0f), len);
        AscendC::Exp(output, output, len);
        AscendC::Adds(output, output, static_cast<CT>(1.0f), len);
        AscendC::Reciprocal(output, output, len);
    }

    template <typename CT>
    __aicore__ inline void ComputePosWeight(
        AscendC::LocalTensor<CT>& sigmoid,
        AscendC::LocalTensor<CT>& target,
        AscendC::LocalTensor<CT>& posWeight,
        int32_t len)
    {
        AscendC::LocalTensor<CT> tmpA = tmpBufF_.Get<CT>();
        AscendC::LocalTensor<CT> tmpB = tmpBufA_.Get<CT>();
        AscendC::Mul(tmpA, posWeight, target, len);
        AscendC::Adds(tmpB, tmpA, static_cast<CT>(1.0f), len);
        AscendC::Sub(tmpB, tmpB, target, len);
        AscendC::Mul(sigmoid, tmpB, sigmoid, len);
        AscendC::Sub(sigmoid, sigmoid, tmpA, len);
    }

    __aicore__ inline void CopyOut(int64_t offset, int32_t len)
    {
        AscendC::LocalTensor<T> outLocal = outQueue_.DeQue<T>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(gradientGm_[offset], outLocal, copyParams);
        outQueue_.FreeTensor(outLocal);
    }

    uint64_t totalLength_;
    uint32_t tileNum_;
    uint32_t hasWeight_;
    uint32_t hasPosWeight_;
    float scale_;

    AscendC::TPipe pipe_;
    AscendC::GlobalTensor<T> predictGm_;
    AscendC::GlobalTensor<T> targetGm_;
    AscendC::GlobalTensor<T> doutGm_;
    AscendC::GlobalTensor<T> weightGm_;
    AscendC::GlobalTensor<T> posWeightGm_;
    AscendC::GlobalTensor<T> gradientGm_;

    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueuePredict_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueTarget_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueDout_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueWeight_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueuePosWeight_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufA_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufB_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufC_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufD_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufE_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufF_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufG_;
};

} // namespace SigmoidCrossEntropyWithLogitsGradOp

#endif
