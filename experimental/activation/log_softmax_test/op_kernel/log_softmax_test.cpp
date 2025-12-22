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
 * \file log_softmax_test.cpp
 * \brief
*/

#include "log_softmax_test.h"

template <uint32_t schMode>
__global__ __aicore__ void log_softmax_test(GM_ADDR input, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LogSoftmaxTestTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogSoftmaxTestTilingData, tilingData, tiling);
    const uint32_t axis = tilingData.axis;
    const uint32_t dims = tilingData.dims;
    const uint64_t* shape = tilingData.shape;
    
    int blockIdx = GetBlockIdx();
    int blockDim = GetBlockNum();
    // if (TILING_KEY_IS(1)) {
    //     LogSoftmax op;
    //     op.Init(input, out, shape[0], shape[1]);
    //     int start = blockIdx * shape[0] / blockDim;
    //     int end = (blockIdx + 1) * shape[0] / blockDim;
    //     if(end > start) op.Process1(start, end);
    // }
    // else if (TILING_KEY_IS(2)) {
    //     LogSoftmaxHalf op;
    //     op.Init(input, out, shape[0], shape[1]);
    //     int start = blockIdx * shape[0] / blockDim;
    //     int end = (blockIdx + 1) * shape[0] / blockDim;
    //     if(end > start) op.Process1(start, end);
    // }
    // else if (TILING_KEY_IS(3)) {
    //     LogSoftmaxBf16 op;
    //     op.Init(input, out, shape[0], shape[1]);
    //     int start = blockIdx * shape[0] / blockDim;
    //     int end = (blockIdx + 1) * shape[0] / blockDim;
    //     if(end > start) op.Process1(start, end);
    // }
    // else if (TILING_KEY_IS(4)) {
    //     LogSoftmaxCol op;
    //     op.Init(input, out, shape[1], shape[2]);
    //     int total = ((shape[2] + 127) / 128) * shape[0];
    //     int start = blockIdx * total / blockDim;
    //     int end = (blockIdx + 1) * total / blockDim;
    //     if(end > start) op.Process1(start, end);
    // }
    // else if (TILING_KEY_IS(5)) {
    //     LogSoftmaxHalfCol op;
    //     op.Init(input, out, shape[1], shape[2]);
    //     int total = ((shape[2] + 255) / 256) * shape[0];
    //     int start = blockIdx * total / blockDim;
    //     int end = (blockIdx + 1) * total / blockDim;
    //     if(end > start) op.Process1(start, end);
    // }
    // else if (TILING_KEY_IS(6)) {
    //     LogSoftmaxBF16Col op;
    //     op.Init(input, out, shape[1], shape[2]);
    //     int total = ((shape[2] + 127) / 128) * shape[0];
    //     int start = blockIdx * total / blockDim;
    //     int end = (blockIdx + 1) * total / blockDim;
    //     if(end > start) op.Process1(start, end);
    // }
    
    if (std::is_same_v<DTYPE_INPUT, float> && dims == 2) {
        LogSoftmax op;
        op.Init(input, out, shape[0], shape[1]);
        int start = blockIdx * shape[0] / blockDim;
        int end = (blockIdx + 1) * shape[0] / blockDim;
        if(end > start) op.Process1(start, end);
    }
    else if (std::is_same_v<DTYPE_INPUT, half> && dims == 2) {
        LogSoftmaxHalf op;
        op.Init(input, out, shape[0], shape[1]);
        int start = blockIdx * shape[0] / blockDim;
        int end = (blockIdx + 1) * shape[0] / blockDim;
        if(end > start) op.Process1(start, end);
    }
    else if (std::is_same_v<DTYPE_INPUT, bfloat16_t> && dims == 2) {
        LogSoftmaxBf16 op;
        op.Init(input, out, shape[0], shape[1]);
        int start = blockIdx * shape[0] / blockDim;
        int end = (blockIdx + 1) * shape[0] / blockDim;
        if(end > start) op.Process1(start, end);
    }
    else if (std::is_same_v<DTYPE_INPUT, float> && dims == 3) {
        LogSoftmaxCol op;
        if(shape[1] <= 16) {
            int size = 8192 / shape[1];
            size = (int(size / 128)) * 128;
            size = min(2048, size);
            op.Init(input, out, shape[1], shape[2], 1);
            int chunk = ((shape[2] + size - 1) / size);
            int total = chunk * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end <= start) return;
            for(int i = start; i != end; i++) {
                int batch = i / chunk;
                int index = i % chunk;
                op.Process4(batch, index, index+1, size);
            }
        } else if(shape[2] >= 8192) {
            op.Init(input, out, shape[1], shape[2], 1);
            int chunk = ((shape[2] + 2047) / 2048);
            int total = chunk * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end <= start) return;
            for(int i = start; i != end; i++) {
                int batch = i / chunk;
                int index = i % chunk;
                op.Process3(batch, index, index+1);
            }
        } else if(shape[0] * shape[2] <= 1024) {
            op.Init(input, out, shape[1], shape[2], 1);
            int total = ((shape[2] + 15) / 16) * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end > start) op.Process1(start, end);
        } else {
            op.Init(input, out, shape[1], shape[2], 0);
            int total = ((shape[2] + 127) / 128) * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end > start) op.Process2(start, end);
        }
    }
    else if (std::is_same_v<DTYPE_INPUT, half> && dims == 3) {
        LogSoftmaxHalfCol op;
        if(shape[0] * shape[2] <= 1024) {
            op.Init(input, out, shape[1], shape[2], 1);
            int total = ((shape[2] + 63) / 64) * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end > start) op.Process1(start, end);
        } else if(shape[1] <= 16) {
            int size = 8192 / shape[1];
            size = (int(size / 128)) * 128;
            size = min(2048, size);
            op.Init(input, out, shape[1], shape[2], 1);
            int chunk = ((shape[2] + size - 1) / size);
            int total = chunk * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end <= start) return;
            for(int i = start; i != end; i++) {
                int batch = i / chunk;
                int index = i % chunk;
                op.Process4(batch, index, index+1, size);
            } 
        } else if(shape[2] >= blockDim*2048) {
            op.Init(input, out, shape[1], shape[2], 1);
            int chunk = ((shape[2] + 2047) / 2048);
            int total = chunk * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end <= start) return;
            for(int i = start; i != end; i++) {
                int batch = i / chunk;
                int index = i % chunk;
                op.Process3(batch, index, index+1);
            }
        } else {
            op.Init(input, out, shape[1], shape[2], 0);
            int total = ((shape[2] + 255) / 256) * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end > start) op.Process2(start, end);
        }
    }
    else if (std::is_same_v<DTYPE_INPUT, bfloat16_t> && dims == 3) {
        LogSoftmaxBF16Col op;
        if(shape[1] <= 16) {
            int size = 8192 / shape[1];
            size = (int(size / 128)) * 128;
            size = min(2048, size);
            op.Init(input, out, shape[1], shape[2], 1);
            int chunk = ((shape[2] + size - 1) / size);
            int total = chunk * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end <= start) return;
            for(int i = start; i != end; i++) {
                int batch = i / chunk;
                int index = i % chunk;
                op.Process4(batch, index, index+1, size);
            }
        } else if(shape[2] >= blockDim*2048) {
            op.Init(input, out, shape[1], shape[2], 1);
            int chunk = ((shape[2] + 2047) / 2048);
            int total = chunk * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end <= start) return;
            for(int i = start; i != end; i++) {
                int batch = i / chunk;
                int index = i % chunk;
                op.Process2(batch, index, index+1);
            }
        } else if (shape[0] * shape[2] >= 1024){
            op.Init(input, out, shape[1], shape[2], 1);
            int total = ((shape[2] + 127) / 128) * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end > start) op.Process1(start, end);
        } else {
            op.Init(input, out, shape[1], shape[2], 0);
            int total = ((shape[2] + 63) / 64) * shape[0];
            int start = blockIdx * total / blockDim;
            int end = (blockIdx + 1) * total / blockDim;
            if(end > start) op.Process3(start, end);
        }
    }
}
