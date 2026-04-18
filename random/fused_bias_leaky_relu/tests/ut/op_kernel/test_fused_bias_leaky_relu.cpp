/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in in compliance with the License.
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
#include "../../../op_kernel/fused_bias_leaky_relu.cpp"
#include "../../../op_kernel/arch35/fused_bias_leaky_relu_tiling_data.h"
#include <cstdint>

using namespace std;

class FusedBiasLeakyReluTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "FusedBiasLeakyReluTest SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "FusedBiasLeakyReluTest TearDown\n" << endl;
    }
};

TEST_F(FusedBiasLeakyReluTest, test_case_fp32)
{
    size_t xByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t biasByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t yByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(FusedBiasLeakyReluTilingData);
    uint32_t numBlocks = 8;  // ascend950最大核数为64，这里使用8核测试

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(biasByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    FusedBiasLeakyReluTilingData* tilingDatafromBin = reinterpret_cast<FusedBiasLeakyReluTilingData*>(tiling);

    // 设置tiling参数
    tilingDatafromBin->totalElements = 32 * 4 * 4 * 4;  // 2048 elements
    tilingDatafromBin->perCoreElements = 256;
    tilingDatafromBin->lastCoreElements = 2048 - 256 * 7;  // 256
    tilingDatafromBin->needCoreNum = 8;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->negativeSlope = 0.1f;

    auto FusedBiasLeakyReluKernel = [](GM_ADDR x, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::fused_bias_leaky_relu<0>(x, bias, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);  // TILING_KEY_FP32 = 0
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(FusedBiasLeakyReluKernel,
        numBlocks,
        x,
        bias,
        y,
        workspace,
        (uint8_t *)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(bias);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(FusedBiasLeakyReluTest, test_case_fp16)
{
    size_t xByteSize = 32 * 4 * 4 * 4 * sizeof(float);  // 使用float作为测试数据
    size_t biasByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t yByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(FusedBiasLeakyReluTilingData);
    uint32_t numBlocks = 8;  // ascend950最大核数为64，这里使用8核测试

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(biasByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    FusedBiasLeakyReluTilingData* tilingDatafromBin = reinterpret_cast<FusedBiasLeakyReluTilingData*>(tiling);

    // 设置tiling参数
    tilingDatafromBin->totalElements = 32 * 4 * 4 * 4;  // 2048 elements
    tilingDatafromBin->perCoreElements = 256;
    tilingDatafromBin->lastCoreElements = 2048 - 256 * 7;  // 256
    tilingDatafromBin->needCoreNum = 8;
    tilingDatafromBin->scale = 1.0f;
    tilingDatafromBin->negativeSlope = 0.1f;

    auto FusedBiasLeakyReluKernel = [](GM_ADDR x, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::fused_bias_leaky_relu<1>(x, bias, y, workspace, tiling);  // TILING_KEY_FP16 = 1
    };

    ICPU_SET_TILING_KEY(1);  // TILING_KEY_FP16 = 1
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(FusedBiasLeakyReluKernel,
        numBlocks,
        x,
        bias,
        y,
        workspace,
        (uint8_t *)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(bias);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}