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
 * \file gelu_grad_v2.h
 * \brief
 */
#ifndef GELU_GRAD_V2_H
#define GELU_GRAD_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_grad_v2_tiling_data.h"
#include "gelu_grad_v2_tiling_key.h"

#include "kernel_operator.h"

namespace NsGeluGradV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X>
class KernelGeluGradV2 {
public:
    __aicore__ inline KernelGeluGradV2(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dy, GM_ADDR z, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t haveTanh);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueDY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpQueue1, tmpQueue2, tmpQueue3, tmpQueue4, tmpQueueMask;

    AscendC::GlobalTensor<TYPE_X> xGm, dyGm, zGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t haveTanh;
};

template <typename TYPE_X>
__aicore__ inline void KernelGeluGradV2<TYPE_X>::Init(GM_ADDR x, GM_ADDR dy, GM_ADDR z, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t haveTanh)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * coreId;
    this->tileDataNum = tileDataNum;
    this->haveTanh = haveTanh;
    if (coreId < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
    }
    xGm.SetGlobalBuffer((__gm__ TYPE_X *)x + globalBufferIndex, this->coreDataNum);
    dyGm.SetGlobalBuffer((__gm__ TYPE_X *)dy + globalBufferIndex, this->coreDataNum);
    zGm.SetGlobalBuffer((__gm__ TYPE_X *)z + globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(inQueueDY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    
    pipe.InitBuffer(tmpQueue1, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpQueue2, this->tileDataNum * sizeof(float));
    if (std::is_same_v<TYPE_X, float> && this->haveTanh == 1) {
        pipe.InitBuffer(tmpQueueMask, this->tileDataNum * sizeof(uint8_t));
    } else if (!std::is_same_v<TYPE_X, float> && this->haveTanh == 1) {
        pipe.InitBuffer(tmpQueueMask, this->tileDataNum * sizeof(uint8_t));
        pipe.InitBuffer(tmpQueue3, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpQueue4, this->tileDataNum * sizeof(float));
    } else if (!std::is_same_v<TYPE_X, float> && this->haveTanh == 0) {
        pipe.InitBuffer(tmpQueue3, this->tileDataNum * sizeof(float));
    }
}

template <typename TYPE_X>
__aicore__ inline void KernelGeluGradV2<TYPE_X>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> dyLocal = inQueueDY.AllocTensor<TYPE_X>();
    AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    AscendC::DataCopy(dyLocal, dyGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
    inQueueDY.EnQue(dyLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelGeluGradV2<TYPE_X>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> zLocal = outQueueZ.DeQue<TYPE_X>();
    AscendC::DataCopy(zGm[progress * this->tileDataNum], zLocal, this->processDataNum);
    outQueueZ.FreeTensor(zLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelGeluGradV2<TYPE_X>::Compute(int32_t progress)
{
    if (std::is_same_v<TYPE_X, float>) {
        if (this->haveTanh == 1) {
            AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> dyLocal = inQueueDY.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> zLocal = outQueueZ.AllocTensor<TYPE_X>();
            AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp2Local = tmpQueue2.AllocTensor<float>();
            AscendC::LocalTensor<uint8_t> maskLocal = tmpQueueMask.AllocTensor<uint8_t>();

            AscendC::Mul(tmp1Local, xLocal, xLocal, this->processDataNum);
            AscendC::Muls(zLocal, zLocal, static_cast<float>(-0.0713548162726002527220), this->processDataNum);
            AscendC::Adds(zLocal, zLocal, static_cast<float>(-1.595769121605730711759), this->processDataNum);
            AscendC::Mul(zLocal, zLocal, xLocal, this->processDataNum);
            AscendC::Exp(zLocal, zLocal, this->processDataNum);
            AscendC::Muls(tmp1Local, tmp1Local, static_cast<float>(0.2140644488178007), this->processDataNum);
            AscendC::Adds(tmp1Local, tmp1Local, static_cast<float>(1.595769121605730711759), this->processDataNum);
            AscendC::Mul(xLocal, tmp1Local, xLocal, this->processDataNum);
            AscendC::Adds(tmp1Local, zLocal, static_cast<float>(1.0), this->processDataNum);
            AscendC::Duplicate(tmp2Local,  static_cast<float>(1.0), this->processDataNum);
            AscendC::Div(tmp1Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Mul(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Mul(zLocal, zLocal, xLocal, this->processDataNum);
            AscendC::Mul(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Compare(maskLocal, zLocal, zLocal, AscendC::CMPMODE::EQ, this->processDataNum);
            AscendC::Select(zLocal, maskLocal, zLocal, static_cast<float>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
            AscendC::Add(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Mul(zLocal, zLocal, dyLocal, this->processDataNum);
            
            outQueueZ.EnQue<TYPE_X>(zLocal);
            inQueueX.FreeTensor(xLocal);
            inQueueDY.FreeTensor(dyLocal);
        } else {
            AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> dyLocal = inQueueDY.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> zLocal = outQueueZ.AllocTensor<TYPE_X>();
            AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp2Local = tmpQueue2.AllocTensor<float>();

            AscendC::Abs(tmp1Local, xLocal, this->processDataNum);
            AscendC::Mins(tmp1Local, tmp1Local, static_cast<float>(30.0), this->processDataNum);
            AscendC::Muls(zLocal, zLocal, static_cast<float>(-0.7978849236182753), this->processDataNum);
            AscendC::Adds(zLocal, zLocal, static_cast<float>(-6.223065142195392), this->processDataNum);
            AscendC::Mul(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Adds(zLocal, tmp2Local, static_cast<float>(-20.451359645895863), this->processDataNum);
            AscendC::Mul(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Adds(zLocal, zLocal, static_cast<float>(-29.633095101286557), this->processDataNum);
            AscendC::Mul(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Adds(zLocal, zLocal, static_cast<float>(-4.474629239730099), this->processDataNum);
            AscendC::Mul(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Adds(zLocal, zLocal, static_cast<float>(30.9817411426), this->processDataNum);
            AscendC::Adds(tmp2Local, tmp1Local, static_cast<float>(7.79950327625), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(26.6304065815), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(44.965039885), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(30.9817411527), this->processDataNum);
            AscendC::Div(zLocal, zLocal, tmp2Local, this->processDataNum);
            AscendC::Mul(tmp1Local, tmp1Local, tmp1Local, this->processDataNum);
            AscendC::Muls(tmp1Local, tmp1Local, static_cast<float>(-0.5), this->processDataNum);
            AscendC::Exp(tmp1Local, tmp1Local, this->processDataNum);
            AscendC::Mul(zLocal, zLocal, tmp1Local,  this->processDataNum);
            AscendC::Sign(xLocal, xLocal, this->processDataNum);
            AscendC::Adds(tmp1Local, xLocal, static_cast<float>(-0.5), this->processDataNum);
            AscendC::Mul(zLocal, tmp1Local, zLocal, this->processDataNum);
            AscendC::Adds(tmp1Local, xLocal, static_cast<float>(-1.0), this->processDataNum);
            AscendC::Sub(zLocal, zLocal, tmp1Local, this->processDataNum);
            AscendC::Mul(zLocal, zLocal, dyLocal, this->processDataNum);

            outQueueZ.EnQue<TYPE_X>(zLocal);
            inQueueX.FreeTensor(xLocal);
            inQueueDY.FreeTensor(dyLocal);
        }
    } else {
        if (this->haveTanh == 1) {
            AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> dyLocal = inQueueDY.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> zLocal = outQueueZ.AllocTensor<TYPE_X>();
            AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp2Local = tmpQueue2.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp3Local = tmpQueue3.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp4Local = tmpQueue4.AllocTensor<float>();
            AscendC::LocalTensor<uint8_t> maskLocal = tmpQueueMask.AllocTensor<uint8_t>();
            
            AscendC::Cast(tmp1Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(tmp3Local, tmp1Local, tmp1Local, this->processDataNum);
            AscendC::Muls(tmp2Local, tmp3Local, static_cast<float>(-0.0713548162726002527220), this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(-1.595769121605730711759), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Exp(tmp2Local, tmp2Local, this->processDataNum);
            AscendC::Muls(tmp3Local, tmp3Local, static_cast<float>(0.2140644488178007), this->processDataNum);
            AscendC::Adds(tmp3Local, tmp3Local, static_cast<float>(1.595769121605730711759), this->processDataNum);
            AscendC::Mul(tmp3Local, tmp3Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp4Local, tmp2Local, static_cast<float>(1.0), this->processDataNum);
            AscendC::Duplicate(tmp1Local,  static_cast<float>(1.0), this->processDataNum);
            AscendC::Div(tmp4Local, tmp1Local, tmp4Local, this->processDataNum);
            AscendC::Mul(tmp1Local, tmp2Local, tmp4Local, this->processDataNum);
            AscendC::Mul(tmp1Local, tmp1Local, tmp3Local, this->processDataNum);
            AscendC::Mul(tmp1Local, tmp1Local, tmp4Local, this->processDataNum);
            AscendC::Compare(maskLocal, tmp1Local, tmp1Local, AscendC::CMPMODE::EQ, this->processDataNum);
            AscendC::Select(tmp1Local, maskLocal, tmp1Local, static_cast<float>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
            AscendC::Add(tmp2Local, tmp1Local, tmp4Local, this->processDataNum);
            AscendC::Cast(tmp1Local, dyLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(tmp1Local, tmp1Local, tmp2Local, this->processDataNum);
            AscendC::Cast(zLocal, tmp1Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);

            outQueueZ.EnQue<TYPE_X>(zLocal);
            inQueueX.FreeTensor(xLocal);
            inQueueDY.FreeTensor(dyLocal);
        } else {
            AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> dyLocal = inQueueDY.DeQue<TYPE_X>();
            AscendC::LocalTensor<TYPE_X> zLocal = outQueueZ.AllocTensor<TYPE_X>();
            AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp2Local = tmpQueue2.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp3Local = tmpQueue3.AllocTensor<float>();

            AscendC::Cast(tmp1Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Abs(tmp1Local, tmp1Local, this->processDataNum);
            AscendC::Mins(tmp1Local, tmp1Local, static_cast<float>(30.0), this->processDataNum);
            AscendC::Muls(tmp2Local, tmp1Local, static_cast<float>(-0.7978849236182753), this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(-6.223065142195392), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(-20.451359645895863), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(-29.633095101286557), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(-4.474629239730099), this->processDataNum);
            AscendC::Mul(tmp2Local, tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(30.9817411426), this->processDataNum);
            AscendC::Adds(tmp3Local, tmp1Local, static_cast<float>(7.79950327625), this->processDataNum);
            AscendC::Mul(tmp3Local, tmp3Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp3Local, tmp3Local, static_cast<float>(26.6304065815), this->processDataNum);
            AscendC::Mul(tmp3Local, tmp3Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp3Local, tmp3Local, static_cast<float>(44.965039885), this->processDataNum);
            AscendC::Mul(tmp3Local, tmp3Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp3Local, tmp3Local, static_cast<float>(30.9817411527), this->processDataNum);
            AscendC::Div(tmp2Local, tmp2Local, tmp3Local, this->processDataNum);
            AscendC::Mul(tmp3Local, tmp1Local, tmp1Local, this->processDataNum);
            AscendC::Muls(tmp3Local, tmp3Local, static_cast<float>(-0.5), this->processDataNum);
            AscendC::Exp(tmp3Local, tmp3Local, this->processDataNum);
            AscendC::Mul(tmp3Local, tmp2Local, tmp3Local,  this->processDataNum);
            AscendC::Cast(tmp1Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Sign(tmp2Local, tmp1Local, this->processDataNum);
            AscendC::Adds(tmp1Local, tmp2Local, static_cast<float>(-0.5), this->processDataNum);
            AscendC::Mul(tmp1Local, tmp1Local, tmp3Local, this->processDataNum);
            AscendC::Adds(tmp2Local, tmp2Local, static_cast<float>(-1.0), this->processDataNum);
            AscendC::Sub(tmp3Local, tmp1Local, tmp2Local, this->processDataNum);
            AscendC::Cast(tmp1Local, dyLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(tmp3Local, tmp1Local, tmp3Local, this->processDataNum);
            AscendC::Cast(zLocal, tmp3Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);

            outQueueZ.EnQue<TYPE_X>(zLocal);
            inQueueX.FreeTensor(xLocal);
            inQueueDY.FreeTensor(dyLocal);
        }
    }
}

template <typename TYPE_X>
__aicore__ inline void KernelGeluGradV2<TYPE_X>::Process()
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

} // namespace NsGeluGradV2
#endif // GELU_GRAD_V2_H