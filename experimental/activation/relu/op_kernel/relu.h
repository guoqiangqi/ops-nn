/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_ACTIVATION_RELU_H_
#define EXPERIMENTAL_ACTIVATION_RELU_H_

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

template <typename Kernel>
__aicore__ inline void ProcessTiles(Kernel &kernel, int64_t blockLength, int64_t tileLength)
{
    int64_t tileNum = (blockLength + tileLength - 1) / tileLength;
    if (tileNum == 0) {
        return;
    }

    int64_t tailTileLength = blockLength - (tileNum - 1) * tileLength;
    for (int64_t i = 0; i < tileNum - 1; ++i) {
        kernel.CopyIn(i, tileLength);
        kernel.Compute(tileLength);
        kernel.CopyOut(i, tileLength);
    }
    kernel.CopyIn(tileNum - 1, tailTileLength);
    kernel.Compute(tailTileLength);
    kernel.CopyOut(tileNum - 1, tailTileLength);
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
        ProcessTiles(static_cast<Derived &>(*this), blockLength_, tileLength_);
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
    using Int16 = int16_t;
    using Int32 = int32_t;
    using Int64 = int64_t;

    // 复用标准宏
    #define SCAST static_cast
    #define VCAST(T, vec) vec.template ReinterpretCast<T>()

public:
    __aicore__ inline KernelReluVectorInt64() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData *tilingData)
    {
        InitBlockGm(xGm_, yGm_, blockLength_, tileLength_, x, y, tilingData);
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(T));
        
        // 临时缓冲区：合并tmpBuf1_和tmpBuf2_，因为它们不会同时活跃
        // tmpBuf1_用于步骤1-2 (ShiftRight + And)
        // tmpBuf2_用于步骤3-5 (Gather + Not + And)
        // 两者生命周期不重叠，可以复用同一块Buffer
        pipe_.InitBuffer(tempBuf_, tileLength_ * sizeof(T));  // 8B (复用于signMask和signMaskGathered)
        
        // 预初始化符号位位置掩码：仅每个int64_t的第4个int16位(索引3,7,11...)为0xFFFF
        pipe_.InitBuffer(signPosMaskBuf_, tileLength_ * sizeof(T));
        LocalTensor<Int16> signPosMask = signPosMaskBuf_.Get<Int16>();
        
        // 每个int64_t对应4个int16_t，总长度 = tileLength * 4
        int64_t totalInt16 = tileLength_ * 4;
        for (int64_t i = 0; i < totalInt16; ++i) {
            // 索引3,7,11...为符号位位置
            signPosMask.SetValue(i, (i % 4 == 3) ? SCAST<Int16>(0xFFFF) : SCAST<Int16>(0));
        }
        
        // ✅ 修正1：Gather索引是字节偏移，不是元素索引，乘以sizeof(Int16)=2
        pipe_.InitBuffer(gatherIdxBuf_, totalInt16 * sizeof(uint32_t));
        LocalTensor<uint32_t> gatherIdx = gatherIdxBuf_.Get<uint32_t>();
        for (int64_t i = 0; i < totalInt16; ++i) {
            // 每个int64_t的4个位置都指向对应符号位的字节偏移
            gatherIdx.SetValue(i, SCAST<uint32_t>(((i / 4) * 4 + 3) * sizeof(Int16)));
        }
    }

    __aicore__ inline void Process()
    {
        ProcessTiles(*this, blockLength_, tileLength_);
    }

    __aicore__ inline void CopyIn(int64_t progress, int64_t curTileLengthInt64)
    {
        CopyInFromGm(inQueueX_, xGm_, progress, tileLength_, curTileLengthInt64);
    }

    __aicore__ inline void Compute(int64_t curTileLengthInt64)
    {
        LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
        LocalTensor<T> yLocal = outQueueY_.AllocTensor<T>();
        
        int64_t curTileLengthInt16 = curTileLengthInt64 * 4;
        auto xInt16 = VCAST(Int16, xLocal);
        auto yInt16 = VCAST(Int16, yLocal);
        
        LocalTensor<Int16> tempBuf = tempBuf_.Get<Int16>();
        LocalTensor<Int16> signPosMask = signPosMaskBuf_.Get<Int16>();
        LocalTensor<uint32_t> gatherIdx = gatherIdxBuf_.Get<uint32_t>();
    
        // 1. 提取每个int16的符号位（算术右移15位）→ 存入tempBuf
        ShiftRight(tempBuf, xInt16, SCAST<Int16>(15), curTileLengthInt16);
    
        // 2. 过滤仅保留符号位位置的掩码 → 原地更新tempBuf
        And(tempBuf, tempBuf, signPosMask, curTileLengthInt16);
    
        // 3. Gather实现掩码广播 → 原地Gather (dst=src=tempBuf)
        Gather(tempBuf, tempBuf, gatherIdx, 0U, SCAST<uint32_t>(curTileLengthInt16));
    
        // 4. 取反得到最终掩码（正数全1，负数全0）→ 原地更新tempBuf
        Not(tempBuf, tempBuf, curTileLengthInt16);
    
        // 5. 按位与实现ReLU（负数置零，正数保留）
        And(yInt16, xInt16, tempBuf, curTileLengthInt16);
    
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
    TBuf<TPosition::VECCALC> tempBuf_;  // 复用缓冲区：步骤1-2作为signMask，步骤3-5作为signMaskGathered
    TBuf<TPosition::VECCALC> signPosMaskBuf_;
    TBuf<TPosition::VECCALC> gatherIdxBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;

    // 清理宏定义
    #undef SCAST
    #undef VCAST
};

}  // namespace NsRelu

#endif