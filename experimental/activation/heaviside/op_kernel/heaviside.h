/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_ACTIVATION_HEAVISIDE_H_
#define EXPERIMENTAL_ACTIVATION_HEAVISIDE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "heaviside_tiling_data.h"
#include "heaviside_tiling_key.h"

namespace NsHeaviside {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t COMPARE_ALIGN_BYTE_LENGTH = 256;

template <typename T>
__aicore__ inline int64_t GetCompareAlignedLength(int64_t length)
{
    const int64_t alignCount = COMPARE_ALIGN_BYTE_LENGTH / static_cast<int64_t>(sizeof(T));
    return (length + alignCount - 1) / alignCount * alignCount;
}

template <typename T>
__aicore__ inline void InitBlockGm(GlobalTensor<T>& xGm, GlobalTensor<T>& valuesGm, GlobalTensor<T>& yGm,
                                   int64_t& blockLength, int64_t& tileLength, GM_ADDR x, GM_ADDR values, GM_ADDR y,
                                   const HeavisideTilingData* tilingData)
{
    const int64_t blockIdx = GetBlockIdx();
    int64_t offset = 0;
    if (blockIdx < tilingData->formerNum) {
        blockLength = tilingData->formerLength;
        offset = tilingData->formerLength * blockIdx;
    } else {
        blockLength = tilingData->tailLength;
        offset = tilingData->formerLength * tilingData->formerNum;
    }
    xGm.SetGlobalBuffer((__gm__ T*)x + offset, blockLength);
    valuesGm.SetGlobalBuffer((__gm__ T*)values + offset, blockLength);
    yGm.SetGlobalBuffer((__gm__ T*)y + offset, blockLength);
    tileLength = tilingData->tileLength;
}

template <typename T>
class KernelHeaviside {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR values, GM_ADDR y, const HeavisideTilingData* tilingData)
    {
        InitBlockGm(xGm_, valuesGm_, yGm_, blockLength_, tileLength_, x, values, y, tilingData);
        pipe_.InitBuffer(xQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(valuesQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        maskLength_ = GetCompareAlignedLength<T>(tileLength_);
        pipe_.InitBuffer(maskLtBuf_, maskLength_ * sizeof(uint8_t));
        pipe_.InitBuffer(maskGtBuf_, maskLength_ * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        const int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        for (int64_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
            const int64_t currentLength = tileIdx == tileNum - 1 ? blockLength_ - tileIdx * tileLength_ : tileLength_;
            CopyIn(tileIdx, currentLength);
            Compute(currentLength);
            CopyOut(tileIdx, currentLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t tileIdx, int64_t currentLength)
    {
        LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
        LocalTensor<T> valuesLocal = valuesQueue_.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm_[tileIdx * tileLength_], params, padParams);
        DataCopyPad(valuesLocal, valuesGm_[tileIdx * tileLength_], params, padParams);
        xQueue_.EnQue(xLocal);
        valuesQueue_.EnQue(valuesLocal);
    }

    __aicore__ inline void Compute(int64_t currentLength)
    {
        LocalTensor<T> xLocal = xQueue_.DeQue<T>();
        LocalTensor<T> valuesLocal = valuesQueue_.DeQue<T>();
        LocalTensor<T> yLocal = yQueue_.AllocTensor<T>();
        LocalTensor<uint8_t> maskLt = maskLtBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> maskGt = maskGtBuf_.Get<uint8_t>();
        const int64_t compareLength = GetCompareAlignedLength<T>(currentLength);
        if (compareLength > maskLength_) {
            return;
        }

        Duplicate(yLocal, static_cast<T>(0), currentLength);
        PipeBarrier<PIPE_V>();
        CompareScalar(maskLt, xLocal, static_cast<T>(0), CMPMODE::LT, compareLength);
        PipeBarrier<PIPE_V>();
        CompareScalar(maskGt, xLocal, static_cast<T>(0), CMPMODE::GT, compareLength);
        PipeBarrier<PIPE_V>();
        Select(yLocal, maskLt, yLocal, valuesLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentLength);
        PipeBarrier<PIPE_V>();
        Duplicate(xLocal, static_cast<T>(1), currentLength);
        PipeBarrier<PIPE_V>();
        Select(yLocal, maskGt, xLocal, yLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentLength);
        PipeBarrier<PIPE_V>();

        yQueue_.EnQue(yLocal);
        xQueue_.FreeTensor(xLocal);
        valuesQueue_.FreeTensor(valuesLocal);
    }

    __aicore__ inline void CopyOut(int64_t tileIdx, int64_t currentLength)
    {
        LocalTensor<T> yLocal = yQueue_.DeQue<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[tileIdx * tileLength_], yLocal, params);
        yQueue_.FreeTensor(yLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> xQueue_;
    TQue<TPosition::VECIN, BUFFER_NUM> valuesQueue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> yQueue_;
    TBuf<TPosition::VECCALC> maskLtBuf_;
    TBuf<TPosition::VECCALC> maskGtBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> valuesGm_;
    GlobalTensor<T> yGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    int64_t maskLength_ = 0;
};

template <typename T, typename MidT>
class KernelHeavisideUpcast {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR values, GM_ADDR y, const HeavisideTilingData* tilingData)
    {
        InitBlockGm(xGm_, valuesGm_, yGm_, blockLength_, tileLength_, x, values, y, tilingData);
        pipe_.InitBuffer(xQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(valuesQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(xMidBuf_, tileLength_ * sizeof(MidT));
        pipe_.InitBuffer(valuesMidBuf_, tileLength_ * sizeof(MidT));
        pipe_.InitBuffer(yMidBuf_, tileLength_ * sizeof(MidT));
        maskLength_ = GetCompareAlignedLength<MidT>(tileLength_);
        pipe_.InitBuffer(maskLtBuf_, maskLength_ * sizeof(uint8_t));
        pipe_.InitBuffer(maskGtBuf_, maskLength_ * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        const int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        for (int64_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
            const int64_t currentLength = tileIdx == tileNum - 1 ? blockLength_ - tileIdx * tileLength_ : tileLength_;
            CopyIn(tileIdx, currentLength);
            Compute(currentLength);
            CopyOut(tileIdx, currentLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t tileIdx, int64_t currentLength)
    {
        LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
        LocalTensor<T> valuesLocal = valuesQueue_.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm_[tileIdx * tileLength_], params, padParams);
        DataCopyPad(valuesLocal, valuesGm_[tileIdx * tileLength_], params, padParams);
        xQueue_.EnQue(xLocal);
        valuesQueue_.EnQue(valuesLocal);
    }

    __aicore__ inline void Compute(int64_t currentLength)
    {
        LocalTensor<T> xLocal = xQueue_.DeQue<T>();
        LocalTensor<T> valuesLocal = valuesQueue_.DeQue<T>();
        LocalTensor<T> yLocal = yQueue_.AllocTensor<T>();
        LocalTensor<MidT> xMid = xMidBuf_.Get<MidT>();
        LocalTensor<MidT> valuesMid = valuesMidBuf_.Get<MidT>();
        LocalTensor<MidT> yMid = yMidBuf_.Get<MidT>();
        LocalTensor<uint8_t> maskLt = maskLtBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> maskGt = maskGtBuf_.Get<uint8_t>();
        const int64_t compareLength = GetCompareAlignedLength<MidT>(currentLength);
        if (compareLength > maskLength_) {
            return;
        }

        Cast(xMid, xLocal, RoundMode::CAST_NONE, currentLength);
        Cast(valuesMid, valuesLocal, RoundMode::CAST_NONE, currentLength);
        PipeBarrier<PIPE_V>();
        Duplicate(yMid, static_cast<MidT>(0), currentLength);
        PipeBarrier<PIPE_V>();
        CompareScalar(maskLt, xMid, static_cast<MidT>(0), CMPMODE::LT, compareLength);
        PipeBarrier<PIPE_V>();
        CompareScalar(maskGt, xMid, static_cast<MidT>(0), CMPMODE::GT, compareLength);
        PipeBarrier<PIPE_V>();
        Select(yMid, maskLt, yMid, valuesMid, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentLength);
        PipeBarrier<PIPE_V>();
        Duplicate(xMid, static_cast<MidT>(1), currentLength);
        PipeBarrier<PIPE_V>();
        Select(yMid, maskGt, xMid, yMid, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentLength);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, yMid, RoundMode::CAST_RINT, currentLength);
        PipeBarrier<PIPE_V>();

        yQueue_.EnQue(yLocal);
        xQueue_.FreeTensor(xLocal);
        valuesQueue_.FreeTensor(valuesLocal);
    }

    __aicore__ inline void CopyOut(int64_t tileIdx, int64_t currentLength)
    {
        LocalTensor<T> yLocal = yQueue_.DeQue<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[tileIdx * tileLength_], yLocal, params);
        yQueue_.FreeTensor(yLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> xQueue_;
    TQue<TPosition::VECIN, BUFFER_NUM> valuesQueue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> yQueue_;
    TBuf<TPosition::VECCALC> xMidBuf_;
    TBuf<TPosition::VECCALC> valuesMidBuf_;
    TBuf<TPosition::VECCALC> yMidBuf_;
    TBuf<TPosition::VECCALC> maskLtBuf_;
    TBuf<TPosition::VECCALC> maskGtBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> valuesGm_;
    GlobalTensor<T> yGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    int64_t maskLength_ = 0;
};

template <typename T>
class KernelHeavisideScalar {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR values, GM_ADDR y, const HeavisideTilingData* tilingData)
    {
        InitBlockGm(xGm_, valuesGm_, yGm_, blockLength_, tileLength_, x, values, y, tilingData);
        pipe_.InitBuffer(xQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(valuesQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        const int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        for (int64_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
            const int64_t currentLength = tileIdx == tileNum - 1 ? blockLength_ - tileIdx * tileLength_ : tileLength_;
            LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
            LocalTensor<T> valuesLocal = valuesQueue_.AllocTensor<T>();
            DataCopyExtParams params{1, static_cast<uint32_t>(currentLength * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, xGm_[tileIdx * tileLength_], params, padParams);
            DataCopyPad(valuesLocal, valuesGm_[tileIdx * tileLength_], params, padParams);
            xQueue_.EnQue(xLocal);
            valuesQueue_.EnQue(valuesLocal);

            xLocal = xQueue_.DeQue<T>();
            valuesLocal = valuesQueue_.DeQue<T>();
            LocalTensor<T> yLocal = yQueue_.AllocTensor<T>();
            for (int64_t idx = 0; idx < currentLength; ++idx) {
                const T value = xLocal.GetValue(idx);
                yLocal.SetValue(idx, value > static_cast<T>(0) ?
                                         static_cast<T>(1) :
                                         (value < static_cast<T>(0) ? static_cast<T>(0) : valuesLocal.GetValue(idx)));
            }
            yQueue_.EnQue(yLocal);
            xQueue_.FreeTensor(xLocal);
            valuesQueue_.FreeTensor(valuesLocal);

            yLocal = yQueue_.DeQue<T>();
            DataCopyPad(yGm_[tileIdx * tileLength_], yLocal, params);
            yQueue_.FreeTensor(yLocal);
        }
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> xQueue_;
    TQue<TPosition::VECIN, BUFFER_NUM> valuesQueue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> yQueue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> valuesGm_;
    GlobalTensor<T> yGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

} // namespace NsHeaviside

#endif
