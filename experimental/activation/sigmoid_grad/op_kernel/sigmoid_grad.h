/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad.h
 * \brief
 */

#ifndef SIGMOID_GRAD_H
#define SIGMOID_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sigmoid_grad_tiling_data.h"

namespace NsSigmoidGrad {

using namespace AscendC;
using namespace optiling;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_NUM = 8;

template <typename T>
class SigmoidGrad
{
public:
    __aicore__ inline SigmoidGrad(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const optiling::SigmoidGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(const int32_t dataLength);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t tileNum_ = TILE_NUM;
    uint32_t tileLength_ = 0;
};

template <typename T>
__aicore__ inline void SigmoidGrad<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                             const SigmoidGradTilingData* tilingData)
{
    int64_t totalLength = tilingData->get_elementNum();
    blockLength_ = totalLength / AscendC::GetBlockNum();
    tileLength_ = blockLength_ / tileNum_ / BUFFER_NUM;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + blockLength_ * AscendC::GetBlockIdx(), blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, tileLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGMX[progress * tileLength_], tileLength_);
    AscendC::DataCopy(yLocal, inputGMY[progress * tileLength_], tileLength_);
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    AscendC::DataCopy(outputGMZ[progress * tileLength_], zLocal, tileLength_);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::Compute(int32_t dataLength)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    // 对于FP16/BF16，需要转换为FP32计算
    if constexpr (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value) {
        // 分配FP32临时buffer
        AscendC::LocalTensor<float> xFP32 = xLocal.template ReinterpretCast<float>();
        AscendC::LocalTensor<float> yFP32 = yLocal.template ReinterpretCast<float>();
        AscendC::LocalTensor<float> zFP32 = zLocal.template ReinterpretCast<float>();
        AscendC::LocalTensor<float> tempFP32 = zFP32;  // 复用buffer

        // 1. Cast to FP32
        AscendC::Cast(xFP32, xLocal, AscendC::RoundMode::CAST_NONE, dataLength);
        AscendC::Cast(yFP32, yLocal, AscendC::RoundMode::CAST_NONE, dataLength);

        // 2. Compute: z = x * y * (1 - y)
        // temp = 1 - y
        // AscendC::Adds(tempFP32, yFP32, (float)-1.0, dataLength);
        // AscendC::Abs(tempFP32, tempFP32, dataLength);  // temp = |y - 1| = 1 - y
        AscendC::Duplicate(tempFP32, (float)1.0, dataLength);
        AscendC::Sub(tempFP32, tempFP32, yFP32, dataLength);
        
        // z = x * y
        AscendC::Mul(zFP32, xFP32, yFP32, dataLength);
        
        // z = z * (1 - y)
        AscendC::Mul(zFP32, zFP32, tempFP32, dataLength);

        // 3. Cast back to original dtype
        AscendC::Cast(zLocal, zFP32, AscendC::RoundMode::CAST_RINT, dataLength);
    } else {
        // FP32: 直接计算
        AscendC::LocalTensor<T> temp = zLocal;  // 复用buffer

        // temp = 1 - y
        AscendC::Duplicate(temp, (T)1.0, dataLength);
        AscendC::Sub(temp, temp, yLocal, dataLength);
        
        // z = x * y
        AscendC::Mul(zLocal, xLocal, yLocal, dataLength);
        
        // z = z * (1 - y)
        AscendC::Mul(zLocal, zLocal, temp, dataLength);
    }

    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::Process()
{
    int32_t loopCount = tileNum_ * BUFFER_NUM;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(tileLength_);
        CopyOut(i);
    }
}

} // namespace NsSigmoidGrad
#endif // SIGMOID_GRAD_H
