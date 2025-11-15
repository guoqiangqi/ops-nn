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
 * \file mish.h
 * \brief
 */
#ifndef MISH_H
#define MISH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mish_tiling_data.h"
#include "mish_tiling_key.h"

namespace NsMish {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class Mish {
public:
    __aicore__ inline Mish(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MishTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t startpos, uint32_t length);
    __aicore__ inline void CopyOut(uint32_t startpos, uint32_t length);
    __aicore__ inline void Compute(uint32_t length);

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpBuffer1, tmpBuffer2, tmpBuffer3; 
    TBuf<QuePosition::VECCALC> QueueTmpX, QueueTmpY;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;

    LocalTensor<uint32_t> tmpP1;


    uint32_t alignnum;
    uint32_t process_length;

    uint32_t tilelength;
    uint32_t corelength;
    uint32_t tailcorelength;
    uint32_t aivNum;

};

template <typename T>
__aicore__ inline void Mish<T>::Init(GM_ADDR x, GM_ADDR y, const MishTilingData* tilingData)
{

    tilelength = tilingData->tilelength;
    corelength = tilingData->corelength;
    tailcorelength = tilingData->tailcorelength;
    aivNum = tilingData->aivNum;

    alignnum = 32 / sizeof(T);
    process_length = AscendC::GetBlockIdx() == aivNum - 1 ? tailcorelength : corelength;

    process_length = (process_length + alignnum - 1) / alignnum * alignnum;

    xGm.SetGlobalBuffer((__gm__ T*)x + AscendC::GetBlockIdx() * corelength);
    yGm.SetGlobalBuffer((__gm__ T*)y + AscendC::GetBlockIdx() * corelength); 

    pipe.InitBuffer(inQueueX, BUFFER_NUM, tilelength * sizeof(T));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, tilelength * sizeof(T));

    pipe.InitBuffer(tmpBuffer1, this->tilelength * sizeof(float));
    pipe.InitBuffer(tmpBuffer2, this->tilelength * sizeof(float));
    pipe.InitBuffer(tmpBuffer3, this->tilelength * sizeof(uint8_t));
}

template <typename T>
__aicore__ inline void Mish<T>::CopyIn(uint32_t startpos, uint32_t length)
{
    AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    AscendC::DataCopy(xLocal, xGm[startpos], length);
    inQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::CopyOut(uint32_t startpos, uint32_t length)
{
    AscendC::LocalTensor<T> yLocal = outQueueY.DeQue<T>();
    AscendC::DataCopy(yGm[startpos], yLocal, length);
    outQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::Compute(uint32_t length)
{

    AscendC::LocalTensor<T> xLocal = inQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
    #if defined(SUPER_PERFORMANCE) && SUPER_PERFORMANCE == 1 
        AscendC::Muls(yLocal, xLocal, typeT(0.015625), length);
        AscendC::Adds(yLocal, yLocal, typeT(1), length);
        AscendC::Mul(yLocal, yLocal, yLocal, length);
        AscendC::Mul(yLocal, yLocal, yLocal, length);
        AscendC::Mul(yLocal, yLocal, yLocal, length);
        AscendC::Mul(yLocal, yLocal, yLocal, length);
        AscendC::Mul(yLocal, yLocal, yLocal, length);
        AscendC::Mul(yLocal, yLocal, yLocal, length);
        AscendC::Adds(yLocal, yLocal, typeT(1), length);
        AscendC::Mul(yLocal, yLocal, yLocal, length);
        AscendC::Adds(yLocal, yLocal, typeT(1), length);
        AscendC::Reciprocal(yLocal, yLocal, length);
        AscendC::Muls(yLocal, yLocal, typeT(-2), length);
        AscendC::Adds(yLocal, yLocal, typeT(1), length);
        AscendC::Mul(yLocal, xLocal, yLocal, length);
    #else
        AscendC::LocalTensor<typeT> tmp1Local = tmpBuffer1.Get<typeT>();
        AscendC::LocalTensor<typeT> tmp2Local = tmpBuffer2.Get<typeT>();
        AscendC::LocalTensor<uint8_t> cmp1 = tmpBuffer3.Get<uint8_t>();

        AscendC::Duplicate(tmp1Local, typeT(0), length);
        AscendC::Compare(cmp1, xLocal, tmp1Local, CMPMODE::GT, length);   

        AscendC::Muls(tmp1Local , xLocal, typeT(-1), length);
        AscendC::Exp(tmp1Local, tmp1Local, length);
        AscendC::Muls(tmp1Local, tmp1Local, typeT(2), length);
        AscendC::Adds(tmp1Local, tmp1Local, typeT(1), length);

        AscendC::Muls(tmp2Local , xLocal, typeT(-2), length);
        AscendC::Exp(tmp2Local, tmp2Local, length);
        AscendC::Muls(tmp2Local, tmp2Local, typeT(2), length);

        AscendC::Add(tmp2Local, tmp1Local, tmp2Local, length);

        AscendC::Div(tmp1Local, tmp1Local, tmp2Local, length);    // res for x > 0

        AscendC::Muls(tmp2Local , xLocal, typeT(2), length);
        AscendC::Exp(tmp2Local, tmp2Local, length);

        AscendC::Exp(yLocal, xLocal, length);
        AscendC::Muls(yLocal, yLocal, typeT(2), length);
        AscendC::Add(yLocal, yLocal, tmp2Local, length);
        AscendC::Adds(tmp2Local, yLocal, typeT(2), length);
        AscendC::Div(yLocal, yLocal, tmp2Local, length);    //res for x <= 0

        AscendC::Select(yLocal, cmp1, tmp1Local, yLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, length);
        AscendC::Mul(yLocal, yLocal, xLocal, length);
    #endif 

    outQueueY.EnQue(yLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::Process()
{
    int32_t loopcount = process_length / tilelength;
    int32_t taillength = process_length % tilelength;

    for (int32_t i = 0; i < loopcount; i++){
        CopyIn(i * tilelength, tilelength);
        Compute(tilelength);
        CopyOut(i * tilelength, tilelength);
    }
    if(taillength > 0) {
        CopyIn(loopcount * tilelength, taillength);
        Compute(taillength);
        CopyOut(loopcount * tilelength, taillength);
    }
}

} // namespace NsMish
#endif // MISH_H