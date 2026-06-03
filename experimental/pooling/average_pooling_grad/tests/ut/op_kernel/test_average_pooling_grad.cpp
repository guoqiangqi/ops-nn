/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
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
#include <cstdint>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <string>
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#endif
#include "../../../op_kernel/average_pooling_grad.cpp"
#include "../../../op_kernel/average_pooling_grad_tiling_data.h"

using namespace std;

class AveragePoolingGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        kernel_ut::SetupTestEnvironment(
            "experimental/pooling/average_pooling_grad/tests/ut/op_kernel/average_pooling_grad_data",
            "average_pooling_grad_data");
    }
    static void TearDownTestCase() {}
};

// ============================================================================
// float32 测试用例
// ============================================================================

TEST_F(AveragePoolingGradTest, test_case_float32_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./average_pooling_grad_data", {"'(2, 1, 4, 6)'", "float32"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 2 * 1 * 4 * 6; // 48
    size_t inputByteSize = totalNum * sizeof(float);

    std::string dyFile = "./average_pooling_grad_data/float32_dy_t_average_pooling_grad.bin";
    uint8_t* dyGm = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(dyFile, inputByteSize, dyGm, inputByteSize);

    uint32_t dxNum = 2 * 1 * 4 * 6; // 48 (same as dy when kernel=[1,1])
    size_t outputByteSize = dxNum * sizeof(float);
    uint8_t* dxGm = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(AveragePoolingGradTilingData));

    // 3. 手动构造 TilingData (blockDim=1, 单核处理全部 8 行)
    AveragePoolingGradTilingData* tilingData = reinterpret_cast<AveragePoolingGradTilingData*>(tl);
    tilingData->totalRows = 8;       // N*C*H_out = 2*1*4
    tilingData->H_out = 4;
    tilingData->W_out = 6;
    tilingData->H = 4;              // (4-1)*1+1=4
    tilingData->W = 6;              // (6-1)*1+1=6
    tilingData->C = 1;
    tilingData->kH = 1;
    tilingData->kW = 1;
    tilingData->invKernelArea = 1.0f; // 1/(1*1)

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(1); // FP32
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR dy, GM_ADDR dx, GM_ADDR w, GM_ADDR tl) {
        ::average_pooling_grad<1>(dy, dx, w, tl);
    };
    ICPU_RUN_KF(kf, 1, dyGm, dxGm, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./average_pooling_grad_data/float32_output_dx_t_average_pooling_grad.bin";
    WriteFile(outFile, dxGm, outputByteSize);

    AscendC::GmFree((void*)dyGm);
    AscendC::GmFree((void*)dxGm);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./average_pooling_grad_data", {"float32"});
}

// ============================================================================
// float16 测试用例
// ============================================================================

TEST_F(AveragePoolingGradTest, test_case_float16_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./average_pooling_grad_data", {"'(2, 1, 4, 6)'", "float16"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 2 * 1 * 4 * 6; // 48
    size_t inputByteSize = totalNum * sizeof(half);

    std::string dyFile = "./average_pooling_grad_data/float16_dy_t_average_pooling_grad.bin";
    uint8_t* dyGm = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(dyFile, inputByteSize, dyGm, inputByteSize);

    uint32_t dxNum = 2 * 1 * 4 * 6; // 48
    size_t outputByteSize = dxNum * sizeof(half);
    uint8_t* dxGm = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(AveragePoolingGradTilingData));

    // 3. 手动构造 TilingData
    AveragePoolingGradTilingData* tilingData = reinterpret_cast<AveragePoolingGradTilingData*>(tl);
    tilingData->totalRows = 8;
    tilingData->H_out = 4;
    tilingData->W_out = 6;
    tilingData->H = 4;
    tilingData->W = 6;
    tilingData->C = 1;
    tilingData->kH = 1;
    tilingData->kW = 1;
    tilingData->invKernelArea = 1.0f;

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(0); // FP16
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR dy, GM_ADDR dx, GM_ADDR w, GM_ADDR tl) {
        ::average_pooling_grad<0>(dy, dx, w, tl);
    };
    ICPU_RUN_KF(kf, 1, dyGm, dxGm, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./average_pooling_grad_data/float16_output_dx_t_average_pooling_grad.bin";
    WriteFile(outFile, dxGm, outputByteSize);

    AscendC::GmFree((void*)dyGm);
    AscendC::GmFree((void*)dxGm);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./average_pooling_grad_data", {"float16"});
}

// ============================================================================
// bfloat16 测试用例
// ============================================================================

TEST_F(AveragePoolingGradTest, test_case_bfloat16_1)
{
    // 1. 数据生成
    kernel_ut::RunGenData("./average_pooling_grad_data", {"'(2, 1, 4, 6)'", "bfloat16"});

    // 2. 申请内存并加载输入
    uint32_t totalNum = 2 * 1 * 4 * 6; // 48
    size_t inputByteSize = totalNum * sizeof(bfloat16_t);

    std::string dyFile = "./average_pooling_grad_data/bfloat16_dy_t_average_pooling_grad.bin";
    uint8_t* dyGm = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(dyFile, inputByteSize, dyGm, inputByteSize);

    uint32_t dxNum = 2 * 1 * 4 * 6; // 48
    size_t outputByteSize = dxNum * sizeof(bfloat16_t);
    uint8_t* dxGm = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(AveragePoolingGradTilingData));

    // 3. 手动构造 TilingData
    AveragePoolingGradTilingData* tilingData = reinterpret_cast<AveragePoolingGradTilingData*>(tl);
    tilingData->totalRows = 8;
    tilingData->H_out = 4;
    tilingData->W_out = 6;
    tilingData->H = 4;
    tilingData->W = 6;
    tilingData->C = 1;
    tilingData->kH = 1;
    tilingData->kW = 1;
    tilingData->invKernelArea = 1.0f;

    // 4. 执行 kernel
    ICPU_SET_TILING_KEY(2); // BF16
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR dy, GM_ADDR dx, GM_ADDR w, GM_ADDR tl) {
        ::average_pooling_grad<2>(dy, dx, w, tl);
    };
    ICPU_RUN_KF(kf, 1, dyGm, dxGm, ws, tl);

    // 5. 写出结果并比对
    std::string outFile = "./average_pooling_grad_data/bfloat16_output_dx_t_average_pooling_grad.bin";
    WriteFile(outFile, dxGm, outputByteSize);

    AscendC::GmFree((void*)dyGm);
    AscendC::GmFree((void*)dxGm);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./average_pooling_grad_data", {"bfloat16"});
}
