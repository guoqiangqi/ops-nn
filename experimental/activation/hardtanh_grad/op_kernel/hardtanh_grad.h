/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hardtanh_grad.h
 * \brief
 */
#ifndef HARDTANHGRAD_H
#define HARDTANHGRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hardtanh_grad_tiling_data.h"
#include "hardtanh_grad_tiling_key.h"

namespace MyHardtanhGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BITS_PER_INT16 = 16;
constexpr uint32_t MAX_TILEDATA = 6144;

template <typename TYPE_X, typename TYPE_Y>
class KernelHardtanhGrad {
public:
    __aicore__ inline KernelHardtanhGrad(){};

    __aicore__ inline void Init(
        GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum, uint64_t maskTileDataNum, float min, float max, TPipe* pipeIn);//
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueC, inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> maskBuf, tmpBuf, calcBuf;

    AscendC::GlobalTensor<TYPE_X> gradOutputGm, selfGm;
    AscendC::GlobalTensor<TYPE_Y> outGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t maskTileDataNum;
    float min;
    float max;
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelHardtanhGrad<TYPE_X, TYPE_Y>::Init(
    GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
    uint64_t tailBlockNum, uint64_t maskTileDataNum, float min, float max, TPipe* pipeIn) //
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * AscendC::GetBlockIdx();
    this->tileDataNum = tileDataNum;
    if (coreId < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (AscendC::GetBlockIdx() - tailBlockNum);
    }
    this->maskTileDataNum = maskTileDataNum;
    this->min = min;
    this->max = max;

    gradOutputGm.SetGlobalBuffer((__gm__ TYPE_Y*)gradOutput + globalBufferIndex, this->coreDataNum);
    selfGm.SetGlobalBuffer((__gm__ TYPE_Y*)self + globalBufferIndex, this->coreDataNum);
    outGm.SetGlobalBuffer((__gm__ TYPE_Y*)out + globalBufferIndex, this->coreDataNum);

    pipeIn->InitBuffer(inQueueX, BUFFER_NUM, 2 * this->tileDataNum * sizeof(TYPE_Y));
    pipeIn->InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
    pipeIn->InitBuffer(maskBuf, 3 * this->maskTileDataNum * sizeof(uint8_t));

    if constexpr((std::is_same_v<TYPE_Y, float16_t>) || (std::is_same_v<TYPE_Y, bfloat16_t>)) {
        pipeIn->InitBuffer(tmpBuf, this->tileDataNum * sizeof(float));
    }
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelHardtanhGrad<TYPE_X, TYPE_Y>::CopyIn(int32_t progress)
{
    LocalTensor<TYPE_Y> xLocal = inQueueX.AllocTensor<TYPE_Y>();

    DataCopy(xLocal, gradOutputGm[progress * this->tileDataNum], this->processDataNum);
    DataCopy(xLocal[this->tileDataNum], selfGm[progress * this->tileDataNum], this->processDataNum);

    inQueueX.EnQue(xLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelHardtanhGrad<TYPE_X, TYPE_Y>::CopyOut(int32_t progress)
{
    LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();

    DataCopy(outGm[progress * this->tileDataNum], yLocal, this->processDataNum);

    outQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelHardtanhGrad<TYPE_X, TYPE_Y>::Compute(int32_t progress)
{
    LocalTensor<uint8_t> maskTmp = maskBuf.Get<uint8_t>();
    LocalTensor<uint8_t> maskTmp1 = maskTmp;
    LocalTensor<uint8_t> maskTmp2 = maskTmp[this->maskTileDataNum];
    LocalTensor<uint8_t> maskTmp3 = maskTmp[2 * this->maskTileDataNum];       
    // 计算mask
    if constexpr (std::is_same_v<TYPE_X, float32_t>) 
    {
        LocalTensor<float> xLocal = inQueueX.DeQue<float>();
        LocalTensor<float> yLocal = outQueueY.AllocTensor<float>();
        LocalTensor<float> x2Local = xLocal;
        LocalTensor<float> x1Local = xLocal[this->tileDataNum];
    
        CompareScalar(maskTmp1, x2Local, (float)(1.0), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, x2Local, (float)(1.0), CMPMODE::GT, this->processDataNum);
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Not(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        CompareScalar(maskTmp3, x2Local, (float)(this->max), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, x2Local, (float)(this->min), CMPMODE::GE, this->processDataNum);
        And(maskTmp2.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), maskTmp3.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));   
        Select(yLocal, maskTmp1, x1Local, static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
        
        outQueueY.EnQue<float>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    if constexpr (std::is_same_v<TYPE_X, float16_t>) 
    {
        LocalTensor<float16_t> xLocal = inQueueX.DeQue<float16_t>();
        LocalTensor<float16_t> yLocal = outQueueY.AllocTensor<float16_t>();
        LocalTensor<float16_t> x2Local = xLocal;
        LocalTensor<float16_t> x1Local = xLocal[this->tileDataNum];

        LocalTensor<float> p1 = tmpBuf.Get<float>();
        Cast(p1, x2Local, RoundMode::CAST_NONE, this->processDataNum);
        CompareScalar(maskTmp1, p1, (float)(1.0), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(1.0), CMPMODE::GT, this->processDataNum);
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Not(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        CompareScalar(maskTmp3, p1, (float)(this->max), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(this->min), CMPMODE::GE, this->processDataNum);
        And(maskTmp2.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), maskTmp3.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));   
        Select(yLocal, maskTmp1, x1Local, static_cast<float16_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
        outQueueY.EnQue<float16_t>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    if constexpr (std::is_same_v<TYPE_X, bfloat16_t>) 
    {
        LocalTensor<bfloat16_t> xLocal = inQueueX.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> yLocal = outQueueY.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> x2Local = xLocal;
        LocalTensor<bfloat16_t> x1Local = xLocal[this->tileDataNum];

        LocalTensor<float> p1 = tmpBuf.Get<float>();
        Cast(p1, x2Local, RoundMode::CAST_NONE, this->processDataNum);
        CompareScalar(maskTmp1, p1, (float)(1.0), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(1.0), CMPMODE::GT, this->processDataNum);
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Not(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        CompareScalar(maskTmp3, p1, (float)(this->max), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(this->min), CMPMODE::GE, this->processDataNum);
        And(maskTmp2.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), maskTmp3.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));    
        Select(yLocal.ReinterpretCast<float16_t>(), maskTmp1, x1Local.ReinterpretCast<float16_t>(), static_cast<float16_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
        outQueueY.EnQue<bfloat16_t>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelHardtanhGrad<TYPE_X, TYPE_Y>::Process()
{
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
}
    
template <typename TYPE_X, typename TYPE_Y>
class KernelHardtanhGrad_NoDB {
public:
    __aicore__ inline KernelHardtanhGrad_NoDB(){};
    __aicore__ inline void Init(
        GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, 
        uint64_t tileDataNum, uint64_t smallTailDataNum, 
        uint64_t maskTileDataNum, float min, float max, 
        TPipe* pipeIn);
private:
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueC, inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> maskBuf, tmpBuf, calcBuf;
    AscendC::GlobalTensor<TYPE_X> gradOutputGm, selfGm;
    AscendC::GlobalTensor<TYPE_Y> outGm;
    uint64_t processDataNum;
    uint32_t maskTileDataNum;
    float min;
    float max;
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelHardtanhGrad_NoDB<TYPE_X, TYPE_Y>::Init(
        GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, 
        uint64_t tileDataNum, uint64_t smallTailDataNum, 
        uint64_t maskTileDataNum, float min, float max, 
        TPipe* pipeIn)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t coreNum = AscendC::GetBlockNum();
    if (coreId != coreNum - 1)
    {
        this->processDataNum = tileDataNum;
    }
    else
    {
        this->processDataNum = smallTailDataNum;
    }
    uint64_t globalBufferIndex = tileDataNum * coreId;
    this->maskTileDataNum = maskTileDataNum;
    this->min = min;
    this->max = max;

    gradOutputGm.SetGlobalBuffer((__gm__ TYPE_Y*)gradOutput + globalBufferIndex, tileDataNum);
    selfGm.SetGlobalBuffer((__gm__ TYPE_Y*)self + globalBufferIndex, tileDataNum);
    outGm.SetGlobalBuffer((__gm__ TYPE_Y*)out + globalBufferIndex, tileDataNum);

    pipeIn->InitBuffer(inQueueX, BUFFER_NUM, 2 * 6144 * sizeof(TYPE_Y));
    pipeIn->InitBuffer(outQueueY, BUFFER_NUM, 6144 * sizeof(TYPE_Y));
    pipeIn->InitBuffer(maskBuf, 3 * MAX_TILEDATA * sizeof(uint8_t));

    if constexpr((std::is_same_v<TYPE_Y, float16_t>) || (std::is_same_v<TYPE_Y, bfloat16_t>)) {
        pipeIn->InitBuffer(tmpBuf, 6144 * sizeof(float));
    }
    LocalTensor<TYPE_Y> xLocal = inQueueX.AllocTensor<TYPE_Y>();

    DataCopy(xLocal, gradOutputGm, this->processDataNum);
    DataCopy(xLocal[MAX_TILEDATA], selfGm, this->processDataNum);

    event_t eventId1 = static_cast<event_t>(pipeIn->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId1);

    LocalTensor<uint8_t> maskTmp = maskBuf.Get<uint8_t>();
    LocalTensor<uint8_t> maskTmp1 = maskTmp;
    LocalTensor<uint8_t> maskTmp2 = maskTmp[MAX_TILEDATA];
    LocalTensor<uint8_t> maskTmp3 = maskTmp[2 * MAX_TILEDATA];   
    
    WaitFlag<HardEvent::MTE2_V>(eventId1);

    if constexpr (std::is_same_v<TYPE_X, float>) 
    {
        LocalTensor<float> yLocal = outQueueY.AllocTensor<float>();
        LocalTensor<float> x2Local = xLocal;
        LocalTensor<float> x1Local = xLocal[MAX_TILEDATA];
  
        CompareScalar(maskTmp1, x2Local, (float)(1.0), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, x2Local, (float)(1.0), CMPMODE::GT, this->processDataNum);
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Not(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        CompareScalar(maskTmp3, x2Local, (float)(this->max), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, x2Local, (float)(this->min), CMPMODE::GE, this->processDataNum);
        And(maskTmp2.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), maskTmp3.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));   
        Select(yLocal, maskTmp1, x1Local, static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
        
        event_t eventId2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId2);
        inQueueX.FreeTensor(xLocal);
        WaitFlag<HardEvent::V_MTE3>(eventId2);
        DataCopy(outGm, yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);            
    }

    if constexpr (std::is_same_v<TYPE_X, half>) 
    {
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        LocalTensor<half> x2Local = xLocal;
        LocalTensor<half> x1Local = xLocal[MAX_TILEDATA];

        LocalTensor<float> p1 = tmpBuf.Get<float>();
        Cast(p1, x2Local, RoundMode::CAST_NONE, this->processDataNum);
        CompareScalar(maskTmp1, p1, (float)(1.0), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(1.0), CMPMODE::GT, this->processDataNum);
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Not(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        CompareScalar(maskTmp3, p1, (float)(this->max), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(this->min), CMPMODE::GE, this->processDataNum);
        And(maskTmp2.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), maskTmp3.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));   
        Select(yLocal, maskTmp1, x1Local, static_cast<float16_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);

        event_t eventId2 = static_cast<event_t>(pipeIn->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId2);
        inQueueX.FreeTensor(xLocal);
        WaitFlag<HardEvent::V_MTE3>(eventId2);

        DataCopy(outGm, yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);            
    }

    if constexpr (std::is_same_v<TYPE_X, bfloat16_t>) 
    {
        LocalTensor<bfloat16_t> yLocal = outQueueY.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> x2Local = xLocal;
        LocalTensor<bfloat16_t> x1Local = xLocal[MAX_TILEDATA];
        LocalTensor<float> p1 = tmpBuf.Get<float>();
        Cast(p1, x2Local, RoundMode::CAST_NONE, this->processDataNum);
        CompareScalar(maskTmp1, p1, (float)(1.0), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(1.0), CMPMODE::GT, this->processDataNum);
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Not(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        CompareScalar(maskTmp3, p1, (float)(this->max), CMPMODE::LE, this->processDataNum);
        CompareScalar(maskTmp2, p1, (float)(this->min), CMPMODE::GE, this->processDataNum);
        And(maskTmp2.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), maskTmp3.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));
        Or(maskTmp1.ReinterpretCast<uint16_t>(), maskTmp1.ReinterpretCast<uint16_t>(), maskTmp2.ReinterpretCast<uint16_t>(), (this->processDataNum / BITS_PER_INT16));   
        Select(yLocal.ReinterpretCast<float16_t>(), maskTmp1, x1Local.ReinterpretCast<float16_t>(), static_cast<float16_t>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);

        event_t eventId2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId2);
        inQueueX.FreeTensor(xLocal);
        WaitFlag<HardEvent::V_MTE3>(eventId2);

        DataCopy(outGm, yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);        
    }
}    
    
} // namespace Myhardtanh_grad
#endif // HARDTANHGRAD_H
