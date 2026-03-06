/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ...
 */

#ifndef SMOOTH_L1_LOSS_GRAD_V2_H
#define SMOOTH_L1_LOSS_GRAD_V2_H

#include <algorithm>
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "smooth_l1_loss_grad_v2_tiling_data.h"

namespace MySmoothL1LossGradV2 {

using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;

template <typename T>
constexpr bool kIsBFloat16 = std::is_same_v<T, bfloat16_t>;

template <typename TYPE_PREDICT, typename TYPE_LABEL, typename TYPE_DOUT, typename TYPE_GRAD>
class KernelSmoothL1LossGradV2 {
public:
    __aicore__ inline KernelSmoothL1LossGradV2() {}

    __aicore__ inline void Init(
        GM_ADDR predict, GM_ADDR label, GM_ADDR dout, GM_ADDR gradient,
        uint64_t smallCoreDataNum, uint64_t bigCoreDataNum,
        uint64_t finalBigTileNum, uint64_t finalSmallTileNum,
        uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum, uint64_t totalDataNum, uint64_t doutDataNum,
        float sigma, int reduction)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        (void)finalBigTileNum;
        (void)finalSmallTileNum;
        (void)smallTailDataNum;
        (void)bigTailDataNum;

        uint64_t coreId = GetBlockIdx();
        uint64_t globalBufferIndex = bigCoreDataNum * coreId;
        constexpr uint64_t kAlignBytes = 32;
        const uint64_t alignPredict = kAlignBytes / sizeof(TYPE_PREDICT);
        const uint64_t alignLabel   = kAlignBytes / sizeof(TYPE_LABEL);
        const uint64_t alignDout    = kAlignBytes / sizeof(TYPE_DOUT);
        const uint64_t alignGrad    = kAlignBytes / sizeof(TYPE_GRAD);
        const uint64_t alignFloat   = kAlignBytes / sizeof(float);
        uint64_t maxPair1 = (alignPredict > alignLabel) ? alignPredict : alignLabel;
        uint64_t maxPair2 = (alignDout > alignGrad) ? alignDout : alignGrad;
        uint64_t maxPair3 = (alignFloat > maxPair2) ? alignFloat : maxPair2;
        this->alignUnit = (maxPair1 > maxPair3) ? maxPair1 : maxPair3;

        constexpr uint64_t ubPoolBytes = 196608;
        constexpr uint64_t ubSafetyBytes = 512;
        const uint64_t usableUbBytes = (ubPoolBytes > ubSafetyBytes) ? (ubPoolBytes - ubSafetyBytes) : ubPoolBytes;
        const uint64_t bytesPerElem = static_cast<uint64_t>(BUFFER_NUM) *
            (sizeof(TYPE_PREDICT) + sizeof(TYPE_LABEL) + sizeof(TYPE_DOUT) + sizeof(TYPE_GRAD)) +
            sizeof(float) * 3 + sizeof(uint8_t); // diff, absDiff, gradFloat, mask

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
        this->doutDataNum = doutDataNum;

        // 分核：反向梯度输出形状与 predict 一致，无需因 reduction 调整核心数
        if (coreId < tailBlockNum) {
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
        //doutGm.SetGlobalBuffer((__gm__ TYPE_DOUT*)dout, doutDataNum); // dout 可能是标量，全量访问
        if (doutDataNum == 1) {
            doutGm.SetGlobalBuffer((__gm__ TYPE_DOUT*)dout, 1);
        } else {
            doutGm.SetGlobalBuffer((__gm__ TYPE_DOUT*)dout + globalBufferIndex, this->coreDataNum);
        }
        gradientGm.SetGlobalBuffer((__gm__ TYPE_GRAD*)gradient + globalBufferIndex, this->coreDataNum);

        pipe.InitBuffer(inQueuePredict, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_PREDICT));
        pipe.InitBuffer(inQueueLabel,   BUFFER_NUM, this->tileDataNum * sizeof(TYPE_LABEL));
        pipe.InitBuffer(inQueueDout,    BUFFER_NUM, this->tileDataNum * sizeof(TYPE_DOUT));
        pipe.InitBuffer(outQueueGrad,   BUFFER_NUM, this->tileDataNum * sizeof(TYPE_GRAD));
        pipe.InitBuffer(tmpDiff,        this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpAbsDiff,     this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpGradFloat,   this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpMask,        this->tileDataNum * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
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
    }

private:
    // ---------- 辅助拷贝函数（对齐拷贝）----------
    template <typename T>
    __aicore__ inline void CopyGmToLocalAligned(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t count)
    {
        if (count == 0) return;
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            DataCopy(dst, src, alignedDown);
        }
        // if (count > alignedDown) {
        //     uint64_t tailCount = (this->alignUnit == 0) ? count : this->alignUnit;
        //     if (tailCount > count) tailCount = count;
        //     uint64_t tailOffset = (count >= tailCount) ? (count - tailCount) : 0;
        //     DataCopy(dst[tailOffset], src[tailOffset], tailCount);
        // }
        
            // if (count > alignedDown) {
            //     uint64_t tailCount = (this->alignUnit == 0) ? count : this->alignUnit;
            //     if (tailCount > count) tailCount = count;
            //     uint64_t tailOffset = alignedDown; // 从 alignedDown 开始复制剩余部分
            //     DataCopy(dst[tailOffset], src[tailOffset], tailCount);
            // }       
        if (count > alignedDown) {
            uint64_t tailCount = count - alignedDown;
            for (uint64_t i = 0; i < tailCount; ++i) {
                dst.SetValue(alignedDown + i, src.GetValue(alignedDown + i));
            }
        }                                    
    }

    template <typename T>
    __aicore__ inline void CopyLocalToGmAligned(GlobalTensor<T> dst, LocalTensor<T> src, uint64_t count)
    {
        if (count == 0) return;
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            uint64_t tailCount = (this->alignUnit == 0) ? count : this->alignUnit;
            if (tailCount > count) tailCount = count;
            uint64_t tailOffset = (count >= tailCount) ? (count - tailCount) : 0;
            DataCopy(dst[tailOffset], src[tailOffset], tailCount);
        }
    }

    template <typename T>
    __aicore__ inline void CopyLocalToLocalAligned(LocalTensor<T> dst, LocalTensor<T> src, uint64_t count)
    {
        if (count == 0) return;
        uint64_t alignedDown = (this->alignUnit == 0) ? count : (count / this->alignUnit) * this->alignUnit;
        if (alignedDown > 0) {
            DataCopy(dst, src, alignedDown);
        }
        if (count > alignedDown) {
            uint64_t tailCount = (this->alignUnit == 0) ? count : this->alignUnit;
            if (tailCount > count) tailCount = count;
            uint64_t tailOffset = (count >= tailCount) ? (count - tailCount) : 0;
            DataCopy(dst[tailOffset], src[tailOffset], tailCount);
        }
    }

    // ---------- 数据搬运 ----------
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<TYPE_PREDICT> predictLocal = inQueuePredict.AllocTensor<TYPE_PREDICT>();
        LocalTensor<TYPE_LABEL>   labelLocal   = inQueueLabel.AllocTensor<TYPE_LABEL>();
        LocalTensor<TYPE_DOUT>    doutLocal    = inQueueDout.AllocTensor<TYPE_DOUT>();

        CopyGmToLocalAligned(predictLocal, predictGm[progress * this->tileDataNum], this->processDataNum);
        CopyGmToLocalAligned(labelLocal,   labelGm[progress * this->tileDataNum],   this->processDataNum);

        
        uint64_t doutCopyNum = (this->doutDataNum == 1) ? 1 : this->processDataNum;
        // if (this->doutDataNum == 1) {
        //      // 只复制一个元素到 local tensor 的起始位置
        //      DataCopy(doutLocal, doutGm[0], 1);
        // } else {
        //      // 正常分块拷贝
        //      CopyGmToLocalAligned(doutLocal, doutGm[progress * this->tileDataNum], doutCopyNum);
        // }
        if (this->doutDataNum == 1) {
            // [FIX] 标量 dout：用直接赋值代替 DataCopy
            doutLocal(0) = doutGm(0);
        } else {
            // 正常分块拷贝
            CopyGmToLocalAligned(doutLocal, doutGm[progress * this->tileDataNum], doutCopyNum);
        }

        inQueuePredict.EnQue(predictLocal);
        inQueueLabel.EnQue(labelLocal);
        inQueueDout.EnQue(doutLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<TYPE_GRAD> gradLocal = outQueueGrad.DeQue<TYPE_GRAD>();
        CopyLocalToGmAligned(gradientGm[progress * this->tileDataNum], gradLocal, this->processDataNum);
        outQueueGrad.FreeTensor(gradLocal);
    }

    // ---------- 计算 ----------
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<TYPE_PREDICT> predictLocal = inQueuePredict.DeQue<TYPE_PREDICT>();
        LocalTensor<TYPE_LABEL>   labelLocal   = inQueueLabel.DeQue<TYPE_LABEL>();
        LocalTensor<TYPE_DOUT>    doutLocal    = inQueueDout.DeQue<TYPE_DOUT>();
        LocalTensor<TYPE_GRAD>    gradLocal    = outQueueGrad.AllocTensor<TYPE_GRAD>();

        float sigmaVal = this->sigma;
        float invSigma = (sigmaVal == 0.0f) ? 0.0f : 1.0f / sigmaVal;

        // 分配中间缓冲
        LocalTensor<float> diff      = tmpDiff.Get<float>();
        LocalTensor<float> absDiff   = tmpAbsDiff.Get<float>();
        LocalTensor<float> gradFloat = tmpGradFloat.Get<float>();
        LocalTensor<uint8_t> mask    = tmpMask.Get<uint8_t>();

        // 1. 将 predict 和 label cast 到 float
        if constexpr (std::is_same_v<TYPE_PREDICT, float>) {
            CopyLocalToLocalAligned(diff, predictLocal, this->processDataNum);
        } else {
            Cast(diff, predictLocal, RoundMode::CAST_NONE, this->processDataNum);
        }
        if constexpr (std::is_same_v<TYPE_LABEL, float>) {
            CopyLocalToLocalAligned(absDiff, labelLocal, this->processDataNum);
        } else {
            Cast(absDiff, labelLocal, RoundMode::CAST_NONE, this->processDataNum);
        }

        // 2. diff = predict - label
        Sub(diff, diff, absDiff, this->processDataNum);
        // 3. absDiff = |diff|
        Abs(absDiff, diff, this->processDataNum);
        PipeBarrier<PIPE_V>();

        // 4. 生成掩码：|diff| < sigma
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            float absVal = absDiff.GetValue(i);
            mask.SetValue(i, (absVal < sigmaVal) ? 1 : 0);
        }

        // 5. 计算梯度分量
        //    当 |diff| < sigma 时，grad = diff / sigma
        //    否则 grad = sign(diff) (即 diff>0?1:-1, diff==0?0)
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            float d = diff.GetValue(i);
            if (mask.GetValue(i) != 0) {
                gradFloat.SetValue(i, d * invSigma);
            } else {
                gradFloat.SetValue(i, (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f));
            }
        }
        PipeBarrier<PIPE_V>();

        // 6. 处理 dout（可能为标量）
        if (this->doutDataNum == 1) {
            // 标量 dout：取出第一个元素并 cast 到 float
            float doutScalar;
            if constexpr (std::is_same_v<TYPE_DOUT, float>) {
                doutScalar = doutLocal.GetValue(0);
            } else {
                LocalTensor<float> tmp = tmpDiff.Get<float>(); // 复用 diff 空间
                Cast(tmp, doutLocal, RoundMode::CAST_NONE, 1);
                doutScalar = tmp.GetValue(0);
            }
            // gradFloat *= doutScalar
            Muls(gradFloat, gradFloat, doutScalar, this->processDataNum);
        } else {
            // 向量 dout：先 cast 到 float
            LocalTensor<float> doutFloat = tmpDiff.Get<float>(); // 复用 diff
            if constexpr (std::is_same_v<TYPE_DOUT, float>) {
                CopyLocalToLocalAligned(doutFloat, doutLocal, this->processDataNum);
            } else {
                Cast(doutFloat, doutLocal, RoundMode::CAST_NONE, this->processDataNum);
            }
            // gradFloat = gradFloat * doutFloat
            Mul(gradFloat, gradFloat, doutFloat, this->processDataNum);
        }

        // 7. reduction = mean 时，除以 totalDataNum
        if (this->reduction == 2) { // mean
            float invN = 1.0f / static_cast<float>(static_cast<int64_t>(this->totalDataNum));
            Muls(gradFloat, gradFloat, invN, this->processDataNum);
        }

        // 8. cast 回输出类型
        if constexpr (std::is_same_v<TYPE_GRAD, float>) {
            CopyLocalToLocalAligned(gradLocal, gradFloat, this->processDataNum);
        } else if constexpr (kIsBFloat16<TYPE_GRAD>) {
            Cast(gradLocal, gradFloat, RoundMode::CAST_RINT, this->processDataNum);
        } else {
            Cast(gradLocal, gradFloat, RoundMode::CAST_NONE, this->processDataNum);
        }

        outQueueGrad.EnQue<TYPE_GRAD>(gradLocal);
        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
        inQueueDout.FreeTensor(doutLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePredict;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueLabel;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDout;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGrad;

    TBuf<QuePosition::VECCALC> tmpDiff;      // float
    TBuf<QuePosition::VECCALC> tmpAbsDiff;   // float
    TBuf<QuePosition::VECCALC> tmpGradFloat; // float
    TBuf<QuePosition::VECCALC> tmpMask;      // uint8_t

    GlobalTensor<TYPE_PREDICT> predictGm;
    GlobalTensor<TYPE_LABEL>   labelGm;
    GlobalTensor<TYPE_DOUT>    doutGm;
    GlobalTensor<TYPE_GRAD>    gradientGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t totalDataNum;
    uint64_t doutDataNum;
    float sigma;
    int reduction;
    uint64_t alignUnit;
};

} // namespace MySmoothL1LossGradV2

#endif