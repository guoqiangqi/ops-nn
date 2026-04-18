/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_adam_apply_one_with_decay.cpp
 * \brief AdamApplyOneWithDecay UT tests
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
#include "../../../op_kernel/adam_apply_one_with_decay_tiling_data.h"
#include "../../../op_kernel/adam_apply_one_with_decay_float.h"
#include "../../../op_kernel/adam_apply_one_with_decay_half.h"
#include "../../../op_kernel/adam_apply_one_with_decay_bf16.h"
#include <cstdint>

// Extern declaration of kernel function (definition comes from CMake-compiled kernel object)
extern "C" __global__ __aicore__ void adam_apply_one_with_decay(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
    GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
    GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
    GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
    GM_ADDR workspace, GM_ADDR tiling);

// Forward declaration of float kernel class (for compilation)
namespace NsAdamApplyOneWithDecay {
    class AdamApplyOneWithDecayKernel;
}

using namespace std;

class adam_apply_one_with_decay_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "adam_apply_one_with_decay_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "adam_apply_one_with_decay_test TearDown\n" << endl;
    }
};

// Test case for float32
TEST_F(adam_apply_one_with_decay_test, test_case_float32)
{
    int64_t totalNum = 256;
    size_t tensorByteSize = totalNum * sizeof(float);
    size_t scalarByteSize = sizeof(float);
    size_t tiling_data_size = sizeof(AdamApplyOneWithDecayTilingData);
    uint32_t blockDim = 1;

    // Broadcast tensor inputs: input0-input3
    uint8_t* input0 = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* input1 = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* input2 = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* input3 = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    // Scalar inputs: input4, mul0_x-mul4_x, add2_y
    uint8_t* input4 = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* mul0_x = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* mul1_x = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* mul2_x = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* mul3_x = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* mul4_x = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* add2_y = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    // Outputs
    uint8_t* output0 = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* output1 = (uint8_t*)AscendC::GmAlloc(tensorByteSize);
    uint8_t* output2 = (uint8_t*)AscendC::GmAlloc(tensorByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    // Fill scalar inputs with test values
    float val_input4 = 0.001f;
    float val_mul0_x = 0.9f;
    float val_mul1_x = 0.1f;
    float val_mul2_x = 1.0f;
    float val_mul3_x = 0.999f;
    float val_mul4_x = 0.01f;
    float val_add2_y = 1e-8f;
    memcpy(input4, &val_input4, sizeof(float));
    memcpy(mul0_x, &val_mul0_x, sizeof(float));
    memcpy(mul1_x, &val_mul1_x, sizeof(float));
    memcpy(mul2_x, &val_mul2_x, sizeof(float));
    memcpy(mul3_x, &val_mul3_x, sizeof(float));
    memcpy(mul4_x, &val_mul4_x, sizeof(float));
    memcpy(add2_y, &val_add2_y, sizeof(float));

    // Set tiling data
    AdamApplyOneWithDecayTilingData* tilingData = reinterpret_cast<AdamApplyOneWithDecayTilingData*>(tiling);
    tilingData->totalNum = totalNum;
    tilingData->blockFactor = totalNum;
    tilingData->ubFactor = totalNum;
    tilingData->useDoubleBuffer = 0;  // UT场景使用单buffer
    tilingData->tilingKey = 0;  // FLOAT32_MODE

    // Set tiling key and run kernel
    ICPU_SET_TILING_KEY(tilingData->tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto AdamKernel = [](GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
                         GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
                         GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
                         GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
                         GM_ADDR workspace, GM_ADDR tiling) {
        ::adam_apply_one_with_decay(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x,
                                    mul3_x, mul4_x, add2_y, output0, output1, output2, workspace, tiling);
    };
    ICPU_RUN_KF(AdamKernel, blockDim, input0, input1, input2, input3, input4,
                mul0_x, mul1_x, mul2_x, mul3_x, mul4_x, add2_y,
                output0, output1, output2, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(input0);
    AscendC::GmFree(input1);
    AscendC::GmFree(input2);
    AscendC::GmFree(input3);
    AscendC::GmFree(input4);
    AscendC::GmFree(mul0_x);
    AscendC::GmFree(mul1_x);
    AscendC::GmFree(mul2_x);
    AscendC::GmFree(mul3_x);
    AscendC::GmFree(mul4_x);
    AscendC::GmFree(add2_y);
    AscendC::GmFree(output0);
    AscendC::GmFree(output1);
    AscendC::GmFree(output2);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
