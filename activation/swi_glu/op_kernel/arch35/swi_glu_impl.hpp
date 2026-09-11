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
 * \file swi_glu_impl.hpp
 * \brief
 */
#ifndef OPP_SWI_GLU_IMPL_HPP
#define OPP_SWI_GLU_IMPL_HPP
#include "kernel_operator.h"

using namespace AscendC;
template <typename inType, typename outType, uint16_t bufferNum>
class SwigluVector {
public:
    __aicore__ inline SwigluVector() {}
    __aicore__ inline ~SwigluVector() = default;

protected:
    __aicore__ inline void InitUbBuffer(uint64_t tileLength);
    __aicore__ inline void Compute(uint64_t curTileLen);
    // swiglu-r1-rowcontig: 合并buffer(2*tileLength)初始化 + 按行段计算
    __aicore__ inline void InitUbBufferRowContig(uint64_t tileLength);
    __aicore__ inline void ComputeRowContig(uint64_t curTileLen, uint64_t colLen);
    float beta = 1.0;
    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> inQueueA;
    TQue<QuePosition::VECIN, bufferNum> inQueueB;
    TQue<QuePosition::VECOUT, bufferNum> outQueueC;
    TBuf<TPosition::VECCALC> tmpQueue;

    GlobalTensor<inType> aGm;
    GlobalTensor<inType> bGm;
    GlobalTensor<outType> cGm;
};

template <typename inType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVector<inType, outType, bufferNum>::InitUbBuffer(uint64_t tileLength)
{
    // pipe alloc memory to queue, the unit is Bytes
    pipe.InitBuffer(inQueueA, bufferNum, tileLength * sizeof(inType));
    pipe.InitBuffer(inQueueB, bufferNum, tileLength * sizeof(inType));
    pipe.InitBuffer(outQueueC, bufferNum, tileLength * sizeof(outType));
    pipe.InitBuffer(tmpQueue, tileLength * sizeof(float));
    LocalTensor<float> tempLocal = tmpQueue.Get<float>();
    Duplicate<float>(tempLocal, (float)(1.0), tileLength);
}

template <typename inType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVector<inType, outType, bufferNum>::InitUbBufferRowContig(uint64_t tileLength)
{
    // swiglu-r1-rowcontig: inQueueA单buffer容纳2*tileLength(A|B合并行)，inQueueB不初始化不使用；
    // 队列字节总量bufferNum*(2+1)*tileLength与原A+B+C三队列一致
    pipe.InitBuffer(inQueueA, bufferNum, tileLength * 2 * sizeof(inType));
    pipe.InitBuffer(outQueueC, bufferNum, tileLength * sizeof(outType));
    pipe.InitBuffer(tmpQueue, tileLength * sizeof(float));
    LocalTensor<float> tempLocal = tmpQueue.Get<float>();
    Duplicate<float>(tempLocal, (float)(1.0), tileLength);
}

// swiglu-r1-rowcontig: 合并buffer第r行布局为[A_r(colLen)|B_r(colLen)]，
// 第r行A段=abLocal[r*2*colLen]，B段=abLocal[r*2*colLen+colLen]，输出段=cLocal[r*colLen]。
// 逐元素指令序列与原Compute一致(Muls/Exp/Adds/Div(temp,1)/Mul/Mul)，
// barrier按数据流精简：仅保留写->读依赖边各1个PipeBarrier<PIPE_V>；
// 行间A/B/C段互不相交无依赖边；跨tile的buffer复用由TQue事件链(EnQue/FreeTensor/Alloc/DeQue)定序
template <typename inType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVector<inType, outType, bufferNum>::ComputeRowContig(uint64_t curTileLen,
                                                                                  uint64_t colLen)
{
    LocalTensor<inType> abLocal = inQueueA.template DeQue<inType>();
    LocalTensor<outType> cLocal = outQueueC.template AllocTensor<outType>();
    LocalTensor<float> tempLocal = tmpQueue.Get<float>();
    uint64_t rowNum = curTileLen / colLen;
    for (uint64_t rowIdx = 0; rowIdx < rowNum; rowIdx++) {
        LocalTensor<inType> aRow = abLocal[rowIdx * 2 * colLen];
        LocalTensor<inType> bRow = abLocal[rowIdx * 2 * colLen + colLen];
        LocalTensor<outType> cRow = cLocal[rowIdx * colLen];
        Muls(cRow, aRow, beta, colLen);
        PipeBarrier<PIPE_V>(); // RAW: cRow W->R (Exp)
        Exp(cRow, cRow, colLen);
        PipeBarrier<PIPE_V>(); // RAW: cRow W->R (Adds)
        Adds(cRow, cRow, (outType)(1.0), colLen);
        PipeBarrier<PIPE_V>(); // RAW: cRow W->R (Div)，同时定序Init期Duplicate(tempLocal)->Div读
        Div(cRow, tempLocal, cRow, colLen);
        PipeBarrier<PIPE_V>(); // RAW: cRow W->R (Mul)
        Mul(cRow, cRow, aRow, colLen);
        PipeBarrier<PIPE_V>(); // RAW: cRow W->R (Mul)
        Mul(cRow, cRow, bRow, colLen);
    }
    inQueueA.template FreeTensor(abLocal);
    // enque the output tensor to VECOUT queue (V->MTE3 由 TQue EnQue 事件交接，无需额外barrier)
    outQueueC.template EnQue<outType>(cLocal);
}

template <typename inType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVector<inType, outType, bufferNum>::Compute(uint64_t curTileLen)
{
    LocalTensor<inType> aLocal = inQueueA.template DeQue<inType>();
    LocalTensor<outType> cLocal = outQueueC.template AllocTensor<outType>();
    Muls(cLocal, aLocal, beta, curTileLen);
    PipeBarrier<PIPE_V>(); // RAW: cLocal W->R (Exp)
    Exp(cLocal, cLocal, curTileLen);
    PipeBarrier<PIPE_V>(); // RAW: cLocal W->R (Adds)
    Adds(cLocal, cLocal, (outType)(1.0), curTileLen);
    PipeBarrier<PIPE_V>(); // RAW: cLocal W->R (Div)，同时定序Init期Duplicate(tempLocal)->Div读
    LocalTensor<float> tempLocal = tmpQueue.Get<float>();
    Div(cLocal, tempLocal, cLocal, curTileLen);
    PipeBarrier<PIPE_V>(); // RAW: cLocal W->R (Mul)
    Mul(cLocal, cLocal, aLocal, curTileLen);
    PipeBarrier<PIPE_V>(); // RAW: cLocal W->R (Mul)
    inQueueA.template FreeTensor(aLocal);

    LocalTensor<inType> bLocal = inQueueB.template DeQue<inType>();
    Mul(cLocal, cLocal, bLocal, curTileLen);
    // enque the output tensor to VECOUT queue
    outQueueC.template EnQue<outType>(cLocal);
    // free input tensors for reuse
    inQueueB.template FreeTensor(bLocal);
}
#endif // OPP_SWI_GLU_IMPL_HPP
