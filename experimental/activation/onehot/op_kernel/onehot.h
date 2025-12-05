/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Liu Jun <@kbryantttt>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file onehot.h
 * \brief
 */
#ifndef __ONEHOT_H__
#define __ONEHOT_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "onehot_tiling_data.h"
#include "onehot_tiling_key.h"

namespace NsOnehot {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Onehot {
public:
    __aicore__ inline Onehot(){};

    __aicore__ inline void Init(GM_ADDR x,  GM_ADDR z, const OnehotTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress,int32_t j);
    __aicore__ inline void CopyOut(int32_t progress,int32_t j);
    __aicore__ inline void Compute(int32_t progress,int32_t j);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<int32_t> xGm;
    AscendC::GlobalTensor<int32_t> zGm;

    AscendC::TBuf<AscendC::QuePosition::VECCALC> cmpBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> oneBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> zBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> dBuf;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    int32_t DEPTH;
    int32_t DEPTH_align;
    uint64_t mask_cmp;
    int repeat = 1;

    AscendC::UnaryRepeatParams repeatParams = { 1, 1, 8, 8 };
};

template <typename T>
__aicore__ inline void Onehot<T>::Init(GM_ADDR x,  GM_ADDR z, const OnehotTilingData* tilingData)
{
     ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalBufferIndex = tilingData->bigCoreDataNum * AscendC::GetBlockIdx();
        this->tileDataNum = tilingData->tileDataNum;
        this->DEPTH = tilingData->depth;
        this->DEPTH_align =  ((this->DEPTH + 8 - 1) / 8) * 8;
        this->mask_cmp = DEPTH_align;
        if (coreNum < tilingData->tailBlockNum) { 
          this->coreDataNum = tilingData->bigCoreDataNum;
          this->tileNum = tilingData->finalBigTileNum;
          this->tailDataNum = tilingData->bigTailDataNum;
        }
        else { 
          this->coreDataNum = tilingData->smallCoreDataNum;
          this->tileNum = tilingData->finalSmallTileNum;
          this->tailDataNum = tilingData->smallTailDataNum;
          globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (AscendC::GetBlockIdx() - tilingData->tailBlockNum);
        }
        xGm.SetGlobalBuffer((__gm__ int32_t*)x + globalBufferIndex, this->coreDataNum);
        zGm.SetGlobalBuffer((__gm__ int32_t*)z + globalBufferIndex*this->DEPTH, this->coreDataNum*this->DEPTH);

        pipe.InitBuffer(cmpBuf, 8*DEPTH_align * sizeof(uint8_t));

        pipe.InitBuffer(oneBuf, DEPTH_align * sizeof(float));
        //pipe.InitBuffer(oneBuf, this->tileDataNum*DEPTH * sizeof(float));
        pipe.InitBuffer(zBuf, DEPTH_align * sizeof(float));
        pipe.InitBuffer(dBuf, DEPTH_align * sizeof(int32_t));

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(int32_t));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, DEPTH_align * sizeof(int32_t));
}

template <typename T>
__aicore__ inline void Onehot<T>::CopyIn(int32_t progress,int32_t j)
{
    AscendC::LocalTensor<int32_t> xLocal = inQueueX.AllocTensor<int32_t>();
      AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
      inQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Onehot<T>::CopyOut(int32_t progress,int32_t j)
{
    AscendC::LocalTensor<int32_t> zLocal = outQueueZ.DeQue<int32_t>();
        AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(this->DEPTH * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(zGm[(progress * this->tileDataNum+j)*this->DEPTH], zLocal, copyParams);
        outQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Onehot<T>::Compute(int32_t progress,int32_t j)
{
    AscendC::LocalTensor<int32_t> xLocal = inQueueX.DeQue<int32_t>();
      AscendC::LocalTensor<int32_t> zLocal = outQueueZ.AllocTensor<int32_t>();
      AscendC::LocalTensor<uint8_t> cmp = cmpBuf.AllocTensor<uint8_t>();
      AscendC::LocalTensor<float> zfloat = zBuf.AllocTensor<float>();
      AscendC::LocalTensor<float> oneLocal = oneBuf.AllocTensor<float>();
      AscendC::LocalTensor<int32_t> dLocal = dBuf.AllocTensor<int32_t>();
      //AscendC::Duplicate(oneLocal, 1.0f, this->processDataNum*DEPTH);
      AscendC::Duplicate(oneLocal, 1.0f, DEPTH_align);
      for(int i=0;i<this->DEPTH;i++){
        dLocal.SetValue(i, i);
      }
      for(int i=this->DEPTH;i<DEPTH_align;i++){
        dLocal.SetValue(i, -1);
      }
       int32_t xVal = xLocal.GetValue(j);
      AscendC::CompareScalar(cmp, dLocal, xVal, AscendC::CMPMODE::EQ, mask_cmp, repeat, repeatParams);
      AscendC::LocalTensor<uint16_t> mask_Dup = cmpBuf.AllocTensor<uint16_t>();
      AscendC::Select(zfloat, mask_Dup[0], oneLocal, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->DEPTH);
      AscendC::Cast(zLocal, zfloat, AscendC::RoundMode::CAST_CEIL,this->DEPTH);
      outQueueZ.EnQue<int32_t>(zLocal);
      inQueueX.FreeTensor(xLocal);
      cmpBuf.FreeTensor(cmp);
      oneBuf.FreeTensor(oneLocal);
      zBuf.FreeTensor(zfloat);
      dBuf.FreeTensor(dLocal);
}

template <typename T>
__aicore__ inline void Onehot<T>::Process()
{
    int32_t loopCount = this->tileNum;
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount; i++) {
          if (i == this->tileNum - 1) {
              this->processDataNum = this->tailDataNum;
            }
          for (int32_t j = 0; j<this->processDataNum; j++) {
            CopyIn(i,j);
            Compute(i,j);
            CopyOut(i,j);
          }
        }
}

} // namespace NsOnehot
#endif // ONEHOT_H