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
 * \file swish_grad.h
 * \brief
 */
#ifndef SWISH_GRAD_H
#define SWISH_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "swish_grad_tiling_data.h"
#include "swish_grad_tiling_key.h"

namespace MySwishGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelSwishGrad
{
public:
    __aicore__ inline KernelSwishGrad(){};

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR x, GM_ADDR y, GM_ADDR grad_x, GM_ADDR scale, const SwishGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(const int32_t dataLength);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueGrad;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueGradX;

    GlobalTensor<T> inputGMGrad;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMGradX;

    TBuf<AscendC::QuePosition::VECCALC> tmp1;
    TBuf<AscendC::QuePosition::VECCALC> tmp2;
    TBuf<AscendC::QuePosition::VECCALC> tmp3;
    TBuf<AscendC::QuePosition::VECCALC> tmp4;

    int64_t blockLength_ = 0;
    int64_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
};

template <typename T>
__aicore__ inline void KernelSwishGrad<T>::Init(GM_ADDR grad, GM_ADDR x, GM_ADDR y, GM_ADDR grad_x, const SwishGradTilingData* tilingData)
{
    blockLength_ = tilingData->totalLength / GetBlockNum();
    tileNum_ = tilingData->tileNum;
    tileLength_ = blockLength_ / tileNum_ / BUFFER_NUM;

    inputGMGrad.SetGlobalBuffer((__gm__ T*)grad + blockLength_ * GetBlockIdx(), blockLength_);
    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockLength_ * GetBlockIdx(), blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + blockLength_ * GetBlockIdx(), blockLength_);
    outputGMGradX.SetGlobalBuffer((__gm__ T*)grad_x + blockLength_ * GetBlockIdx(), blockLength_);

    pipe.InitBuffer(inputQueueGrad, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueGradX, BUFFER_NUM, tileLength_ * sizeof(T));
    if constexpr (!std::is_same_v<T, float32_t>) {
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp4, this->tileDataNum * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void KernelSwishGrad<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> gradLocal = inputQueueGrad.AllocTensor<T>();
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    DataCopy(gradLocal, inputGMGrad[progress * tileLength_], tileLength_);
    DataCopy(xLocal, inputGMX[progress * tileLength_], tileLength_);
    DataCopy(yLocal, inputGMY[progress * tileLength_], tileLength_);
    inputQueueGrad.EnQue(gradLocal);
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void KernelSwishGrad<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> gradXLocal = outputQueueGradX.DeQue<T>();
    DataCopy(outputGMGradX[progress * tileLength_], gradXLocal, tileLength_);
    outputQueueGradX.FreeTensor(gradXLocal);
}

template <typename T>
__aicore__ inline void KernelSwishGrad<T>::Compute(int32_t progress)
{
    LocalTensor<T> gradLocal = inputQueueGrad.DeQue<T>();
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> gradXLocal = outputQueueGradX.AllocTensor<T>();
    if (std::is_same<T, half>::value) {
        LocalTensor<float> p1 = tmp1.Get<float>();
        LocalTensor<float> p2 = tmp2.Get<float>();
        LocalTensor<float> p3 = tmp3.Get<float>();
        LocalTensor<float> p4 = tmp4.Get<float>();
        Cast(p1, gradLocal, RoundMode::CAST_NONE, tileLength_);
        Cast(p2, xLocal, RoundMode::CAST_NONE, tileLength_);
        Cast(p3, yLocal, RoundMode::CAST_NONE, tileLength_);
    
        Muls(p2, p2, scale, tileLength_);
        Muls(p3, p3, scale, tileLength_);

        Muls(p2, p2, -1, tileLength_);
        Exp(p2, p2, tileLength_);
        Adds(p2, p2, 1, tileLength_);
        Reciprocal(p2, p2, tileLength_);
        
        Muls(p4, p2, -1, tileLength_);
        Adds(p4, p4, 1, tileLength_);
        Mul(p4, p4, p3, tileLength_);
        Add(p4, p4, p2, tileLength_);
        
        Cast(gradXLocal, p4, RoundMode::CAST_ODD, tileLength_);
    }
    
    if (std::is_same<T, bfloat16_t>::value) {
        LocalTensor<float> p1 = tmp1.Get<float>();
        LocalTensor<float> p2 = tmp2.Get<float>();
        LocalTensor<float> p3 = tmp3.Get<float>();
        LocalTensor<float> p4 = tmp4.Get<float>();
        Cast(p1, gradLocal, RoundMode::CAST_NONE, tileLength_);
        Cast(p2, xLocal, RoundMode::CAST_NONE, tileLength_);
        Cast(p3, yLocal, RoundMode::CAST_NONE, tileLength_);
    
        Muls(p2, p2, scale, tileLength_);
        Muls(p3, p3, scale, tileLength_);

        Muls(p2, p2, -1, tileLength_);
        Exp(p2, p2, tileLength_);
        Adds(p2, p2, 1, tileLength_);
        Reciprocal(p2, p2, tileLength_);
        
        Muls(p4, p2, -1, tileLength_);
        Adds(p4, p4, 1, tileLength_);
        Mul(p4, p4, p3, tileLength_);
        Add(p4, p4, p2, tileLength_);
        
        Cast(gradXLocal, p4, RoundMode::CAST_RINT, tileLength_);
    }
    
    if (std::is_same<T, float>::value) {
        Muls(xLocal, xLocal, scale, tileLength_);
        Muls(yLocal, yLocal, scale, tileLength_);

        Muls(xLocal, xLocal, -1, tileLength_);
        Exp(xLocal, xLocal, tileLength_);
        Adds(xLocal, xLocal, 1, tileLength_);
        Reciprocal(xLocal, xLocal, tileLength_);
        
        Muls(gradXLocal, xLocal, -1, tileLength_);
        Adds(gradXLocal, gradXLocal, 1, tileLength_);
        Mul(gradXLocal, gradXLocal, yLocal, tileLength_);
        Add(gradXLocal, gradXLocal, xLocal, tileLength_);
    }

    outputQueueGradX.EnQue<T>(gradXLocal);
    inputQueueGrad.FreeTensor(gradLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void KernelSwishGrad<T>::Process()
{
    int32_t loopCount = tileNum_ * BUFFER_NUM;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace MySwishGrad
#endif // SWISH_GRAD_H