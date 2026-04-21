/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include <array>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

// 引入你的 tiling data 结构体
#include "../../../op_kernel/apply_adam_w_tiling_data.h"
#include "../../../op_kernel/apply_adam_w_float.h"
#include "../../../op_kernel/apply_adam_w_float16.h"
#include "../../../op_kernel/apply_adam_w_bfloat16.h"
#include <cstdint>

// 声明外部的 Kernel 函数入口
extern "C" __global__ __aicore__ void apply_adam_w(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR beta1_power,
    GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay,
    GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad,
    GM_ADDR max_grad_norm, GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
    GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

class apply_adam_w_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "apply_adam_w_kernel_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "apply_adam_w_kernel_test TearDown\n" << endl;
    }
};

// Test case for float32
TEST_F(apply_adam_w_kernel_test, test_case_float32)
{
    int64_t totalNum = 256;
    size_t tensorByteSize = totalNum * sizeof(float);
    size_t scalarByteSize = sizeof(float);
    size_t tiling_data_size = sizeof(ApplyAdamWTilingData);
    uint32_t blockDim = 1;

    // 1. 模拟申请 NPU 的全局内存 (Global Memory)
    // 向量输入：var, m, v, grad, max_grad_norm
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* m = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* v = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* max_grad_norm = (uint8_t*)AscendC::GmAlloc(tensorByteSize);

    // 标量输入：beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon
    uint8_t* beta1_power = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* beta2_power = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* lr = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* weight_decay = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* beta1 = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* beta2 = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* epsilon = (uint8_t*)AscendC::GmAlloc(scalarByteSize);

    // 向量输出：var_out, m_out, v_out
    uint8_t* var_out = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* m_out = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* v_out = (uint8_t*)AscendC::GmAlloc(tensorByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    // 2. 初始化标量内存里的数据
    float val_b1p = 0.9f;     memcpy(beta1_power, &val_b1p, sizeof(float));
    float val_b2p = 0.999f;   memcpy(beta2_power, &val_b2p, sizeof(float));
    float val_lr = 0.001f;    memcpy(lr, &val_lr, sizeof(float));
    float val_wd = 0.01f;     memcpy(weight_decay, &val_wd, sizeof(float));
    float val_b1 = 0.9f;      memcpy(beta1, &val_b1, sizeof(float));
    float val_b2 = 0.999f;    memcpy(beta2, &val_b2, sizeof(float));
    float val_eps = 1e-8f;    memcpy(epsilon, &val_eps, sizeof(float));


    ApplyAdamWTilingData* tilingData = reinterpret_cast<ApplyAdamWTilingData*>(tiling);
    tilingData->smallCoreDataNum = totalNum;
    tilingData->bigCoreDataNum = totalNum;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 1;
    tilingData->tileDataNum = totalNum;
    tilingData->smallTailDataNum = totalNum;
    tilingData->bigTailDataNum = totalNum;
    tilingData->tailBlockNum = 0;
    tilingData->buffersign = 0; 
    tilingData->amsgrad = 0;    
    tilingData->maximize = 0;   

    ICPU_SET_TILING_KEY(0); 
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    auto AdamWKernel = [](GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR beta1_power,
                          GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay,
                          GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad,
                          GM_ADDR max_grad_norm, GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                          GM_ADDR workspace, GM_ADDR tiling) {
        ::apply_adam_w(var, m, v, beta1_power, beta2_power, lr, weight_decay,
                       beta1, beta2, epsilon, grad, max_grad_norm, var_out, m_out, v_out, workspace, tiling);
    };

    // 触发执行
    ICPU_RUN_KF(AdamWKernel, blockDim, var, m, v, beta1_power, beta2_power, lr, weight_decay,
                beta1, beta2, epsilon, grad, max_grad_norm, var_out, m_out, v_out, workspace, (uint8_t*)(tilingData));


    AscendC::GmFree(var);
    AscendC::GmFree(m);
    AscendC::GmFree(v);
    AscendC::GmFree(grad);
    AscendC::GmFree(max_grad_norm);
    
    AscendC::GmFree(beta1_power);
    AscendC::GmFree(beta2_power);
    AscendC::GmFree(lr);
    AscendC::GmFree(weight_decay);
    AscendC::GmFree(beta1);
    AscendC::GmFree(beta2);
    AscendC::GmFree(epsilon);
    
    AscendC::GmFree(var_out);
    AscendC::GmFree(m_out);
    AscendC::GmFree(v_out);
    
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}