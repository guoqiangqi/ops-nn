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
 * \file log_softmax_grad_base.h
 * \brief
 */
#ifndef __LOG_SOFTMAX_GRAD_BASE_H__
#define __LOG_SOFTMAX_GRAD_BASE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "log_softmax_grad_tiling_data.h"
#include "log_softmax_grad_tiling_key.h"

namespace NsLogSoftmaxGrad {

using namespace AscendC;

constexpr uint32_t DOUBLE_BUF = 2;
constexpr uint32_t SINGLE_BUF = 1;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t REPEAT_SIZE = 256;

template <typename T>
class LogSoftmaxGradBase {
protected:
    __aicore__ inline LogSoftmaxGradBase() = default;

    __aicore__ inline void BaseInit(LogSoftmaxGradTilingData& tiling) {
        ubMaxElems_ = tiling.ubMaxElems;
        mergedDim0_ = tiling.mergedDim0;
        mergedDim1_ = tiling.mergedDim1;
        mergedDim2_ = tiling.mergedDim2;
        dim1Tile_ = tiling.dim1Tile;
        dim2Tile_ = tiling.dim2Tile;
        totalElems_ = tiling.totalElems;
        dim1LoopTime_ = tiling.dim1LoopTime;
        dim1Remained_ = tiling.dim1Remained;
        dim2LoopTime_ = tiling.dim2LoopTime;
        dim2Remained_ = tiling.dim2Remained;

        elemsPerBlock_ = BLOCK_SIZE / sizeof(float);
        elemsPerRepeat_ = REPEAT_SIZE / sizeof(float);
        printf(
            "ubMaxElems_:%lu,mergedDim0_:%lu,mergedDim1_:%lu,mergedDim2_:%lu,dim1Tile_:%lu,dim2Tile_:%lu,dim1LoopTime_:"
            "%lu,"
            "dim1Remained_:%lu,dim2LoopTime_:%lu,dim2Remained_:%lu,elemsPerBlock_:%lu,elemsPerRepeat_:%lu\n",
            ubMaxElems_, mergedDim0_, mergedDim1_, mergedDim2_, dim1Tile_, dim2Tile_, dim1LoopTime_, dim1Remained_,
            dim2LoopTime_, dim2Remained_, elemsPerBlock_, elemsPerRepeat_);

        copyParams_.dstStride = DEFAULT_DATA_COPY_STRIDE;

        padParams_.isPad = false;
        padParams_.leftPadding = 0;
        padParams_.rightPadding = 0;
        padParams_.paddingValue = T(0);
    }

    template <typename T1, typename T2>
    __aicore__ inline T1 CeilDiv(T1 a, T2 b) {
        T1 tempB = static_cast<T1>(b);
        return tempB == 0 ? a : (a + tempB - 1) / tempB;
    }

    template <typename T1, typename T2>
    __aicore__ inline T1 AlignUp(T1 a, T2 b) {
        T1 tempB = static_cast<T1>(b);
        return tempB == 0 ? a : CeilDiv(a, tempB) * tempB;
    }

    template <typename T1, typename T2>
    __aicore__ inline T1 GetMin(T1 a, T2 b) {
        T1 tempB = static_cast<T1>(b);
        return a <= tempB ? a : tempB;
    }

protected:
    GlobalTensor<T> dyGM_, xGM_, zGM_;
    uint64_t elemsPerBlock_;
    uint64_t elemsPerRepeat_;
    DataCopyExtParams copyParams_;
    DataCopyPadExtParams<T> padParams_;

    // tiling参数
    uint64_t ubMaxElems_;
    uint64_t mergedDim0_;
    uint64_t mergedDim1_;
    uint64_t mergedDim2_;
    uint64_t dim1Tile_;
    uint64_t dim2Tile_;
    uint64_t totalElems_;
    uint64_t dim1LoopTime_;
    uint64_t dim1Remained_;
    uint64_t dim2LoopTime_;
    uint64_t dim2Remained_;
};

}  // namespace NsLogSoftmaxGrad
#endif  // __LOG_SOFTMAX_GRAD_BASE_H__