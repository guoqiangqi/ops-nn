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

// ============================ Big Kernel Test ============================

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
        1, // N
        8, // C
        8, // hIn
        8, // wIn
        4, // hOut
        4, // wOut
        sizeof(float),
        0,
        {
            8,    // hInput
            8,    // wInput
            4,    // hOutput
            4,    // wOutput
            8,    // highAxisInner
            8,    // highAxisTail
            1,    // highAxisOuter
            4,    // hOutputInner
            4,    // hOutputTail
            1,    // hOutputOuter
            4,    // wOutputInner
            4,    // wOutputTail
            1,    // wOutputOuter
            1,    // normalCoreProcessNum
            1,    // tailCoreProcessNum
            1,    // usedCoreNum
            1024, // outputBufferSize
            2048, // gradInputBufferSize
        },
    },
    {
        "big_kernel_float16_single_core",
        1, // N
        8, // C
        8, // hIn
        8, // wIn
        4, // hOut
        4, // wOut
        sizeof(half),
        10,
        {
            8,    // hInput
            8,    // wInput
            4,    // hOutput
            4,    // wOutput
            8,    // highAxisInner
            8,    // highAxisTail
            1,    // highAxisOuter
            4,    // hOutputInner
            4,    // hOutputTail
            1,    // hOutputOuter
            4,    // wOutputInner
            4,    // wOutputTail
            1,    // wOutputOuter
            1,    // normalCoreProcessNum
            1,    // tailCoreProcessNum
            1,    // usedCoreNum
            1024, // outputBufferSize
            1024, // gradInputBufferSize
        },
    },
    {
        "big_kernel_float32_multi_core",
        1,  // N
        8,  // C
        12, // hIn
        12, // wIn
        4,  // hOut
        4,  // wOut
        sizeof(float),
        20,
        {
            12,  // hInput
            12,  // wInput
            4,   // hOutput
            4,   // wOutput
            8,   // highAxisInner
            8,   // highAxisTail
            1,   // highAxisOuter
            2,   // hOutputInner
            2,   // hOutputTail
            2,   // hOutputOuter
            2,   // wOutputInner
            2,   // wOutputTail
            2,   // wOutputOuter
            1,   // normalCoreProcessNum
            1,   // tailCoreProcessNum
            4,   // usedCoreNum
            512, // outputBufferSize
            288, // gradInputBufferSize
        },
    },
};

INSTANTIATE_TEST_CASE_P(AdaptiveAvgPool2dGrad, AdaptiveAvgPool2dGradBigKernelTest, testing::ValuesIn(bigKernelCases));

// ============================ SIMT Kernel Test ============================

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
        1, // N
        2, // C
        4, // hIn
        4, // wIn
        2, // hOut
        2, // wOut
        sizeof(float),
        30,
        {
            1, // nDim
            2, // cDim
            4, // hInDim
            4, // wInDim
            2, // hOutDim
            2, // wOutDim
        },
    },
    {
        "simt_float16_medium",
        1, // N
        8, // C
        8, // hIn
        8, // wIn
        4, // hOut
        4, // wOut
        sizeof(half),
        40,
        {
            1, // nDim
            8, // cDim
            8, // hInDim
            8, // wInDim
            4, // hOutDim
            4, // wOutDim
        },
    },
    {
        "simt_float32_large",
        2,  // N
        16, // C
        16, // hIn
        16, // wIn
        4,  // hOut
        4,  // wOut
        sizeof(float),
        50,
        {
            2,  // nDim
            16, // cDim
            16, // hInDim
            16, // wInDim
            4,  // hOutDim
            4,  // wOutDim
        },
    },
};

INSTANTIATE_TEST_CASE_P(AdaptiveAvgPool2dGrad, AdaptiveAvgPool2dGradSimtTest, testing::ValuesIn(simtCases));
