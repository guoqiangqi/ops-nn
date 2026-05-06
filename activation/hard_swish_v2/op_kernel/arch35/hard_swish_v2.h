/**
 * This file is a part of the CANN Open Software.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef HARD_SWISH_V2_ARCH35_H
#define HARD_SWISH_V2_ARCH35_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hard_swish_v2_tiling_data.h"
#include "hard_swish_v2_tiling_key.h"

namespace NsHardSwishV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class HardSwishV2 {
public:
    __aicore__ inline HardSwishV2() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, const HardSwishV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute();

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMZ;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    uint32_t coreDataNum = 0;
    uint32_t tileNum = 0;
    uint32_t tileDataNum = 0;
    uint32_t tailDataNum = 0;
    uint32_t processDataNum = 0;
};

template <typename T>
__aicore__ inline void HardSwishV2<T>::Init(GM_ADDR x, GM_ADDR z, const HardSwishV2TilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t blockIdx = GetBlockIdx();
    uint32_t globalBufferIndex = tilingData->bigCoreDataNum * blockIdx;
    tileDataNum = static_cast<uint32_t>(tilingData->tileDataNum);
    if (blockIdx < tilingData->tailBlockNum) {
        coreDataNum = static_cast<uint32_t>(tilingData->bigCoreDataNum);
        tileNum = static_cast<uint32_t>(tilingData->finalBigTileNum);
        tailDataNum = static_cast<uint32_t>(tilingData->bigTailDataNum);
    } else {
        coreDataNum = static_cast<uint32_t>(tilingData->smallCoreDataNum);
        tileNum = static_cast<uint32_t>(tilingData->finalSmallTileNum);
        tailDataNum = static_cast<uint32_t>(tilingData->smallTailDataNum);
        globalBufferIndex -=
            (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (blockIdx - tilingData->tailBlockNum);
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, coreDataNum);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + globalBufferIndex, coreDataNum);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, tileDataNum * sizeof(T));
    if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value || AscendC::Std::is_same<T, float16_t>::value) {
        pipe.InitBuffer(tmpBuf0, tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpBuf1, tileDataNum * sizeof(float));
    } else {
        pipe.InitBuffer(tmpBuf0, tileDataNum * sizeof(T));
    }
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::CopyIn(int32_t progress)
{
    auto xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress * tileDataNum], processDataNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::CopyOut(int32_t progress)
{
    auto zLocal = outputQueueZ.DeQue<T>();
    DataCopy(outputGMZ[progress * tileDataNum], zLocal, processDataNum);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::Compute()
{
    auto xLocal = inputQueueX.DeQue<T>();
    auto zLocal = outputQueueZ.AllocTensor<T>();
    if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value || AscendC::Std::is_same<T, float16_t>::value) {
        auto xFp32 = tmpBuf0.Get<float>();
        auto tmpFp32 = tmpBuf1.Get<float>();
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, processDataNum);
        PipeBarrier<PIPE_V>();
        Adds(tmpFp32, xFp32, 3.0f, processDataNum);
        PipeBarrier<PIPE_V>();
        Maxs(tmpFp32, tmpFp32, 0.0f, processDataNum);
        PipeBarrier<PIPE_V>();
        Mins(tmpFp32, tmpFp32, 6.0f, processDataNum);
        PipeBarrier<PIPE_V>();
        Muls(tmpFp32, tmpFp32, 1.0f / 6.0f, processDataNum);
        PipeBarrier<PIPE_V>();
        Mul(tmpFp32, xFp32, tmpFp32, processDataNum);
        PipeBarrier<PIPE_V>();
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            Cast(zLocal, tmpFp32, RoundMode::CAST_RINT, processDataNum);
        } else {
            Cast(zLocal, tmpFp32, RoundMode::CAST_NONE, processDataNum);
        }
    } else {
        auto tmp0 = tmpBuf0.Get<T>();
        Adds(zLocal, xLocal, static_cast<T>(3.0f), processDataNum);
        PipeBarrier<PIPE_V>();
        Maxs(zLocal, zLocal, static_cast<T>(0.0f), processDataNum);
        PipeBarrier<PIPE_V>();
        Mins(zLocal, zLocal, static_cast<T>(6.0f), processDataNum);
        PipeBarrier<PIPE_V>();
        Duplicate<T>(tmp0, static_cast<T>(6.0f), processDataNum);
        PipeBarrier<PIPE_V>();
        Div(zLocal, zLocal, tmp0, processDataNum);
        PipeBarrier<PIPE_V>();
        Mul(zLocal, xLocal, zLocal, processDataNum);
    }
    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::Process()
{
    processDataNum = tileDataNum;
    for (uint32_t i = 0; i < tileNum; ++i) {
        if (i == tileNum - 1U) {
            processDataNum = tailDataNum;
        }
        CopyIn(static_cast<int32_t>(i));
        Compute();
        CopyOut(static_cast<int32_t>(i));
    }
}

} // namespace NsHardSwishV2

#endif // HARD_SWISH_V2_ARCH35_H
