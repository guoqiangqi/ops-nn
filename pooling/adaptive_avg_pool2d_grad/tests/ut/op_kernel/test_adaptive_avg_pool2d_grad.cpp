/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include "adaptive_avg_pool2d_grad_tiling_def.h"

using namespace std;

extern "C" void adaptive_avg_pool2d_grad(GM_ADDR input_grad, GM_ADDR output_grad, GM_ADDR workspace, GM_ADDR tiling);

struct AdaptiveAvgPool2dGradBigKernelTestParam {
    string case_name;

    int64_t N;
    int64_t C;
    int64_t hIn;
    int64_t wIn;
    int64_t hOut;
    int64_t wOut;

    size_t dataTypeSize;

    uint32_t tilingKey;
    AdaptiveAvgPool2dGradBigKernelTilingData tiling;
};

class AdaptiveAvgPool2dGradBigKernelTest : public testing::TestWithParam<AdaptiveAvgPool2dGradBigKernelTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "AdaptiveAvgPool2dGradBigKernelTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AdaptiveAvgPool2dGradBigKernelTest TearDown" << std::endl; }
};

TEST_P(AdaptiveAvgPool2dGradBigKernelTest, test_big_kernel)
{
    AdaptiveAvgPool2dGradBigKernelTestParam param = GetParam();

    int64_t NC = param.N * param.C;
    int64_t inputGradShapeSize = NC * param.hOut * param.wOut;
    int64_t outputGradShapeSize = NC * param.hIn * param.wIn;

    int64_t inputGradByteSize = inputGradShapeSize * param.dataTypeSize;
    int64_t outputGradByteSize = outputGradShapeSize * param.dataTypeSize;
    int64_t workspaceSize = outputGradShapeSize * 4;
    int64_t tilingSize = sizeof(AdaptiveAvgPool2dGradBigKernelTilingData);

    uint8_t* inputGrad = (uint8_t*)AscendC::GmAlloc(inputGradByteSize);
    uint8_t* outputGrad = (uint8_t*)AscendC::GmAlloc(outputGradByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    AdaptiveAvgPool2dGradBigKernelTilingData* tilingData =
        reinterpret_cast<AdaptiveAvgPool2dGradBigKernelTilingData*>(tiling);
    *tilingData = param.tiling;

    uint32_t blockDim = tilingData->usedCoreNum;
    ICPU_SET_TILING_KEY(param.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(adaptive_avg_pool2d_grad, blockDim, inputGrad, outputGrad, workspace, tiling);

    AscendC::GmFree((void*)inputGrad);
    AscendC::GmFree((void*)outputGrad);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

static AdaptiveAvgPool2dGradBigKernelTestParam bigKernelCases[] = {
    {
        "big_kernel_float32_single_core",
        1,
        8,
        8,
        8,
        4,
        4,
        sizeof(float),
        0,
        {
            8,
            8,
            4,
            4,
            8,
            8,
            1,
            4,
            4,
            1,
            4,
            4,
            1,
            1,
            1,
            1,
            1024,
            2048,
        },
    },
    {
        "big_kernel_float16_single_core",
        1,
        8,
        8,
        8,
        4,
        4,
        sizeof(half),
        10,
        {
            8,
            8,
            4,
            4,
            8,
            8,
            1,
            4,
            4,
            1,
            4,
            4,
            1,
            1,
            1,
            1,
            1024,
            1024,
        },
    },
    {
        "big_kernel_float32_multi_core",
        1,
        8,
        12,
        12,
        4,
        4,
        sizeof(float),
        20,
        {
            12,
            12,
            4,
            4,
            8,
            8,
            1,
            2,
            2,
            2,
            2,
            2,
            2,
            1,
            1,
            4,
            512,
            288,
        },
    },
};

INSTANTIATE_TEST_CASE_P(AdaptiveAvgPool2dGrad, AdaptiveAvgPool2dGradBigKernelTest, testing::ValuesIn(bigKernelCases));

struct AdaptiveAvgPool2dGradSimtTestParam {
    string case_name;

    int64_t N;
    int64_t C;
    int64_t hIn;
    int64_t wIn;
    int64_t hOut;
    int64_t wOut;

    size_t dataTypeSize;

    uint32_t tilingKey;
    AdaptiveAvgPool2dGradSimtTilingData tiling;
};

class AdaptiveAvgPool2dGradSimtTest : public testing::TestWithParam<AdaptiveAvgPool2dGradSimtTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "AdaptiveAvgPool2dGradSimtTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AdaptiveAvgPool2dGradSimtTest TearDown" << std::endl; }
};

TEST_P(AdaptiveAvgPool2dGradSimtTest, test_simt)
{
    AdaptiveAvgPool2dGradSimtTestParam param = GetParam();

    int64_t NC = param.N * param.C;
    int64_t inputGradShapeSize = NC * param.hOut * param.wOut;
    int64_t outputGradShapeSize = NC * param.hIn * param.wIn;

    int64_t inputGradByteSize = inputGradShapeSize * param.dataTypeSize;
    int64_t outputGradByteSize = outputGradShapeSize * param.dataTypeSize;
    int64_t workspaceSize = outputGradShapeSize * 4;
    int64_t tilingSize = sizeof(AdaptiveAvgPool2dGradSimtTilingData);

    uint8_t* inputGrad = (uint8_t*)AscendC::GmAlloc(inputGradByteSize);
    uint8_t* outputGrad = (uint8_t*)AscendC::GmAlloc(outputGradByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    AdaptiveAvgPool2dGradSimtTilingData* tilingData = reinterpret_cast<AdaptiveAvgPool2dGradSimtTilingData*>(tiling);
    *tilingData = param.tiling;

    ICPU_SET_TILING_KEY(param.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(adaptive_avg_pool2d_grad, 1, inputGrad, outputGrad, workspace, tiling);

    AscendC::GmFree((void*)inputGrad);
    AscendC::GmFree((void*)outputGrad);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

static AdaptiveAvgPool2dGradSimtTestParam simtCases[] = {
    {
        "simt_float32_small",
        1,
        2,
        4,
        4,
        2,
        2,
        sizeof(float),
        30,
        {
            1,
            2,
            4,
            4,
            2,
            2,
        },
    },
    {
        "simt_float16_medium",
        1,
        8,
        8,
        8,
        4,
        4,
        sizeof(half),
        40,
        {
            1,
            8,
            8,
            8,
            4,
            4,
        },
    },
    {
        "simt_float32_large",
        2,
        16,
        16,
        16,
        4,
        4,
        sizeof(float),
        50,
        {
            2,
            16,
            16,
            16,
            4,
            4,
        },
    },
};

INSTANTIATE_TEST_CASE_P(AdaptiveAvgPool2dGrad, AdaptiveAvgPool2dGradSimtTest, testing::ValuesIn(simtCases));
