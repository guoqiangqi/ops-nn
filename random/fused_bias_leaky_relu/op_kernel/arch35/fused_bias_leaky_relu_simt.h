/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_bias_leaky_relu_simt.h
 * \brief fused_bias_leaky_relu SIMT kernel implementation
 */

#ifndef FUSED_BIAS_LEAKY_RELU_SIMT_H
#define FUSED_BIAS_LEAKY_RELU_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fused_bias_leaky_relu_tiling_data.h"
#include "fused_bias_leaky_relu_tiling_key.h"

namespace NsFusedBiasLeakyRelu {

using namespace AscendC;

constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 1024;

template <typename T, typename ComputeT = float>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND)
inline void OpFusedBiasLeakyReluSimt(
    uint64_t totalElements,
    float scale,
    float negativeSlope,
    __gm__ T* x,
    __gm__ T* bias,
    __gm__ T* y) {
    
    // 统一编程模式：每个线程处理stride间隔的元素
    // blockIdx * threadNum + threadIdx 是当前线程的全局索引
    // 以 threadNum * blockNum 为步长遍历所有元素
    for (uint64_t index = static_cast<uint64_t>(
            Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx());
         index < totalElements;
         index += static_cast<uint64_t>(Simt::GetThreadNum() * Simt::GetBlockNum())) {
        
        // Step1: 读取输入并转换到计算精度
        ComputeT x_val = static_cast<ComputeT>(x[index]);
        ComputeT bias_val = static_cast<ComputeT>(bias[index]);
        
        // Step2: Bias Addition: temp = x + bias
        ComputeT temp = x_val + bias_val;
        
        // Step3: Leaky ReLU Activation: temp >= 0 ? temp : temp * negativeSlope
        ComputeT activated = (temp >= static_cast<ComputeT>(0.0)) ? 
                             temp : temp * static_cast<ComputeT>(negativeSlope);
        
        // Step4: Scale Multiplication: y = activated * scale
        ComputeT result = activated * static_cast<ComputeT>(scale);
        
        // Step5: 转换回输出类型并写入
        y[index] = static_cast<T>(result);
    }
}

template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR bias, GM_ADDR y, const FusedBiasLeakyReluTilingData* tilingData) {
    __gm__ T* x_gm = (__gm__ T*)x;
    __gm__ T* bias_gm = (__gm__ T*)bias;
    __gm__ T* y_gm = (__gm__ T*)y;
    
    // 启动SIMT kernel（使用统一编程模式）
    Simt::VF_CALL<OpFusedBiasLeakyReluSimt<T, float>>(
        Simt::Dim3(THREAD_NUM_LAUNCH_BOUND),
        tilingData->totalElements,
        tilingData->scale,
        tilingData->negativeSlope,
        x_gm,
        bias_gm,
        y_gm);
}

} // namespace NsFusedBiasLeakyRelu

#endif // FUSED_BIAS_LEAKY_RELU_SIMT_H