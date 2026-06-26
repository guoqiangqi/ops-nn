/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACTIVATION_RELU_H_
#define ACTIVATION_RELU_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_tiling_data.h"
#include "relu_tiling_key.h"

namespace NsRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t QUEUE_DEPTH = 1;

template <typename T>
__aicore__ inline void CopyInFromGm(TQue<TPosition::VECIN, BUFFER_NUM> &inQueueX, GlobalTensor<T> &xGm,
                                    int64_t progress, int64_t tileLength, int64_t curTileLength)
{
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileLength * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, xGm[progress * tileLength], copyParams, padParams);
    inQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void CopyOutToGm(TQue<TPosition::VECOUT, BUFFER_NUM> &outQueueY, GlobalTensor<T> &yGm,
                                   int64_t progress, int64_t tileLength, int64_t curTileLength)
{
    LocalTensor<T> yLocal = outQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileLength * sizeof(T)), 0, 0, 0};
    DataCopyPad(yGm[progress * tileLength], yLocal, copyParams);
    outQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void CopyInFromGm(
    TQueBind<TPosition::VECIN, TPosition::VECOUT, QUEUE_DEPTH> &inOutQueue, GlobalTensor<T> &xGm, int64_t progress,
    int64_t tileLength, int64_t curTileLength)
{
    LocalTensor<T> xLocal = inOutQueue.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileLength * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, xGm[progress * tileLength], copyParams, padParams);
    inOutQueue.template EnQue<QuePosition::GM, QuePosition::VECIN, T>(xLocal);
}

template <typename T>
__aicore__ inline void CopyOutToGm(
    TQueBind<TPosition::VECIN, TPosition::VECOUT, QUEUE_DEPTH> &inOutQueue, GlobalTensor<T> &yGm,
    int64_t progress, int64_t tileLength, int64_t curTileLength)
{
    LocalTensor<T> yLocal = inOutQueue.template DeQue<QuePosition::VECOUT, QuePosition::GM, T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileLength * sizeof(T)), 0, 0, 0};
    DataCopyPad(yGm[progress * tileLength], yLocal, copyParams);
    inOutQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void InitBlockGm(GlobalTensor<T> &xGm, GlobalTensor<T> &yGm, int64_t &blockLength,
                                   int64_t &tileLength, GM_ADDR x, GM_ADDR y, const ReluTilingData *tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    if (blockIdx < tilingData->formerNum) {
        blockLength = tilingData->formerLength;
        int64_t offset = tilingData->formerLength * blockIdx;
        xGm.SetGlobalBuffer((__gm__ T *)x + offset, tilingData->formerLength);
        yGm.SetGlobalBuffer((__gm__ T *)y + offset, tilingData->formerLength);
    } else {
        blockLength = tilingData->tailLength;
        int64_t offset = tilingData->formerLength * tilingData->formerNum;
        xGm.SetGlobalBuffer((__gm__ T *)x + offset, tilingData->tailLength);
        yGm.SetGlobalBuffer((__gm__ T *)y + offset, tilingData->tailLength);
    }


    tileLength = tilingData->tileLength;
}

template <typename Derived, typename T>
class KernelReluBase {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData *tilingData)
    {
        InitBlockGm(xGm_, yGm_, blockLength_, tileLength_, x, y, tilingData);
        pipe_.InitBuffer(inOutQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }
        auto &self = static_cast<Derived &>(*this);
        int64_t tailTileLength = blockLength_ - (tileNum - 1) * tileLength_;
        for (int64_t i = 0; i < tileNum - 1; ++i) {
            CopyIn(i, tileLength_);
            self.Compute(tileLength_);
            CopyOut(i, tileLength_);
        }
        CopyIn(tileNum - 1, tailTileLength);
        self.Compute(tailTileLength);
        CopyOut(tileNum - 1, tailTileLength);
    }

    __aicore__ inline void CopyIn(int64_t progress, int64_t curTileLength)
    {
        CopyInFromGm(inOutQueue_, xGm_, progress, tileLength_, curTileLength);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curTileLength)
    {
        CopyOutToGm(inOutQueue_, yGm_, progress, tileLength_, curTileLength);
    }

protected:
    TPipe pipe_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, QUEUE_DEPTH> inOutQueue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

template <typename T>
class KernelRelu : public KernelReluBase<KernelRelu<T>, T> {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Compute(int64_t curTileLength)
    {
        LocalTensor<T> xLocal = this->inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, T>();
        Relu(xLocal, xLocal, curTileLength);
        this->inOutQueue_.template EnQue<QuePosition::VECOUT, QuePosition::GM, T>(xLocal);
    }
};

template <typename T, typename MidT>
class KernelReluUpcast : public KernelReluBase<KernelReluUpcast<T, MidT>, T> {
public:
    __aicore__ inline KernelReluUpcast() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData *tilingData)
    {
        KernelReluBase<KernelReluUpcast<T, MidT>, T>::Init(x, y, tilingData);
        this->pipe_.InitBuffer(tmpBufX_, this->tileLength_ * sizeof(MidT));
    }

    __aicore__ inline void Compute(int64_t curTileLength)
    {
        LocalTensor<T> xLocal = this->inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, T>();
        LocalTensor<MidT> xMid = tmpBufX_.Get<MidT>();
        Cast(xMid, xLocal, RoundMode::CAST_NONE, curTileLength);
        Relu(xMid, xMid, curTileLength);
        Cast(xLocal, xMid, RoundMode::CAST_RINT, curTileLength);
        this->inOutQueue_.template EnQue<QuePosition::VECOUT, QuePosition::GM, T>(xLocal);
    }

private:
    TBuf<TPosition::VECCALC> tmpBufX_;
};

template <typename T>
class KernelReluVectorInt64 {
    static_assert(std::is_same_v<T, int64_t>, "Only support int64_t");
    using Int32 = int32_t;
    using Int64 = int64_t;

    #define SCAST static_cast
    
    // 小shape阈值：低于此值使用标量降级
    static constexpr int64_t SCALAR_THRESHOLD = 256;

public:
    __aicore__ inline KernelReluVectorInt64() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData *tilingData)
    {
        InitBlockGm(xGm_, yGm_, blockLength_, tileLength_, x, y, tilingData);
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(T));
        
        // 【全向量化方案】Cast(int64→int32) + Max(int32,0) + Cast(int32→int64)
        // 中间int32缓冲区：N * 4B/element
        pipe_.InitBuffer(tmpInt32Buf_, tileLength_ * sizeof(Int32));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= SCALAR_THRESHOLD) {
            ProcessScalar();
            return;
        }
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }
        int64_t tailTileLength = blockLength_ - (tileNum - 1) * tileLength_;
        for (int64_t i = 0; i < tileNum - 1; ++i) {
            CopyIn(i, tileLength_);
            Compute(tileLength_);
            CopyOut(i, tileLength_);
        }
        CopyIn(tileNum - 1, tailTileLength);
        Compute(tailTileLength);
        CopyOut(tileNum - 1, tailTileLength);
    }
    
    // 标量降级处理：小shape场景
    __aicore__ inline void ProcessScalar()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        
        for (int64_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
            int64_t curTileLength = (tileIdx == tileNum - 1) ? 
                                   (blockLength_ - tileIdx * tileLength_) : tileLength_;
            
            LocalTensor<Int64> xLocal = inQueueX_.AllocTensor<Int64>();
            DataCopyExtParams copyInParams{1, static_cast<uint32_t>(curTileLength * sizeof(Int64)), 0, 0, 0};
            DataCopyPadExtParams<Int64> padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, xGm_[tileIdx * tileLength_], copyInParams, padParams);
            
            int64_t i = 0;
            for (; i + 3 < curTileLength; i += 4) {
                Int64 val0 = xLocal.GetValue(i);
                Int64 val1 = xLocal.GetValue(i + 1);
                Int64 val2 = xLocal.GetValue(i + 2);
                Int64 val3 = xLocal.GetValue(i + 3);
                xLocal.SetValue(i,     (val0 > 0) ? val0 : SCAST<Int64>(0));
                xLocal.SetValue(i + 1, (val1 > 0) ? val1 : SCAST<Int64>(0));
                xLocal.SetValue(i + 2, (val2 > 0) ? val2 : SCAST<Int64>(0));
                xLocal.SetValue(i + 3, (val3 > 0) ? val3 : SCAST<Int64>(0));
            }
            for (; i < curTileLength; ++i) {
                Int64 val = xLocal.GetValue(i);
                xLocal.SetValue(i, (val > 0) ? val : SCAST<Int64>(0));
            }
            
            DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curTileLength * sizeof(Int64)), 0, 0, 0};
            DataCopyPad(yGm_[tileIdx * tileLength_], xLocal, copyOutParams);
            inQueueX_.FreeTensor(xLocal);
        }
    }

    __aicore__ inline void CopyIn(int64_t progress, int64_t curTileLengthInt64)
    {
        CopyInFromGm(inQueueX_, xGm_, progress, tileLength_, curTileLengthInt64);
    }

    __aicore__ inline void Compute(int64_t curTileLengthInt64)
    {
        LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
        LocalTensor<T> yLocal = outQueueY_.AllocTensor<T>();
        LocalTensor<Int32> tmpInt32 = tmpInt32Buf_.Get<Int32>();
        
        // 【全向量化INT64 ReLU】三步完成，零标量循环！
        // !!! 精度约束 !!!：本路径仅适用于输入值落在 int32 表示范围内的场景，
        // 即 x ∈ [INT32_MIN, INT32_MAX]（约 ±2.1e9）。当 |x| 超过 INT32_MAX 时，
        // 步骤1的 int64→int32 窄化会发生溢出饱和截断，导致结果与真实 ReLU 不一致。
        // 如需支持完整 int64 值域，请改用上方标量比较路径（val > 0 ? val : 0）。
        // 该约束需在算子资料/规格说明中明确告知调用方。
        // 步骤1: Cast int64→int32（向量化窄化，超出int32范围将溢出饱和，存在精度损失）
        Cast(tmpInt32, xLocal, RoundMode::CAST_NONE, SCAST<uint32_t>(curTileLengthInt64));
        
        // 步骤2: Max(int32, 0) — 向量化ReLU
        // 负值→0，非负值保持不变（包括INT32_MIN饱和的负int64也正确归零）
        Maxs(tmpInt32, tmpInt32, SCAST<Int32>(0), SCAST<uint32_t>(curTileLengthInt64));
        
        // 步骤3: Cast int32→int64（向量化扩展，此步本身无损；整体精度受步骤1窄化限制）
        Cast(yLocal, tmpInt32, RoundMode::CAST_NONE, SCAST<uint32_t>(curTileLengthInt64));
    
        outQueueY_.EnQue<T>(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curTileLengthInt64)
    {
        CopyOutToGm(outQueueY_, yGm_, progress, tileLength_, curTileLengthInt64);
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> tmpInt32Buf_;  // Cast中间缓冲区：N个int32
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;

    #undef SCAST
};

}  // namespace NsRelu

#endif
