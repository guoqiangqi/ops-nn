/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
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
#include "../../../op_kernel/group_normalization_grad.cpp"
#include "../../../op_kernel/group_normalization_grad_tiling_data.h"

using namespace std;

class GroupNormalizationGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        kernel_ut::SetupTestEnvironment(
            "experimental/normalization/group_normalization_grad/tests/ut/op_kernel/group_normalization_grad_data",
            "group_normalization_grad_data");
    }
    static void TearDownTestCase() {}
};

// ============================================================================
// float32 test
// ============================================================================

TEST_F(GroupNormalizationGradTest, test_case_float32_1)
{
    kernel_ut::RunGenData("./group_normalization_grad_data", {"'(2, 2, 64)'", "float32"});

    // shape: [2, 2, 64], groupCount=4, groupElemNum=64, totalElements=256
    uint32_t totalNum = 256;
    size_t elemByteSize = sizeof(float);
    size_t inputByteSize = totalNum * elemByteSize;
    size_t scalarByteSize = 4 * elemByteSize; // mean/rstd: 4 elements

    std::string xFile = "./group_normalization_grad_data/float32_x_t_group_normalization_grad.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x, inputByteSize);

    std::string dyFile = "./group_normalization_grad_data/float32_dy_t_group_normalization_grad.bin";
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(dyFile, inputByteSize, dy, inputByteSize);

    std::string gammaFile = "./group_normalization_grad_data/float32_gamma_t_group_normalization_grad.bin";
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(gammaFile, inputByteSize, gamma, inputByteSize);

    std::string meanFile = "./group_normalization_grad_data/float32_mean_t_group_normalization_grad.bin";
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    ReadFile(meanFile, scalarByteSize, mean, scalarByteSize);

    std::string rstdFile = "./group_normalization_grad_data/float32_rstd_t_group_normalization_grad.bin";
    uint8_t* rstd = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    ReadFile(rstdFile, scalarByteSize, rstd, scalarByteSize);

    size_t outputByteSize = totalNum * elemByteSize;
    uint8_t* dx = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(GroupNormalizationGradTilingData));

    GroupNormalizationGradTilingData* tilingData = reinterpret_cast<GroupNormalizationGradTilingData*>(tl);
    tilingData->groupElemNum = 64;
    tilingData->groupCount = 4;
    tilingData->smallCoreGroupNum = 4;
    tilingData->bigCoreGroupNum = 5;
    tilingData->finalGroupTileNum = 1;
    tilingData->tileDataNum = 64;
    tilingData->alignedTileDataNum = 64;
    tilingData->tailDataNum = 64;
    tilingData->tailBlockNum = 0;
    tilingData->dataTypeId = 1; // FLOAT
    tilingData->groupElemNumFloat = 64.0f;
    tilingData->groupElemNumReciprocal = 1.0f / 64.0f;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR dy, GM_ADDR gamma, GM_ADDR mean, GM_ADDR rstd,
                 GM_ADDR dx, GM_ADDR w, GM_ADDR tl) {
        ::group_normalization_grad<float>(x, dy, gamma, mean, rstd, dx, w, tl);
    };
    ICPU_RUN_KF(kf, 1, x, dy, gamma, mean, rstd, dx, ws, tl);

    std::string outFile = "./group_normalization_grad_data/float32_output_t_group_normalization_grad.bin";
    WriteFile(outFile, dx, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)dy);
    AscendC::GmFree((void*)gamma);
    AscendC::GmFree((void*)mean);
    AscendC::GmFree((void*)rstd);
    AscendC::GmFree((void*)dx);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./group_normalization_grad_data", {"float32"});
}

// ============================================================================
// float16 test
// ============================================================================

TEST_F(GroupNormalizationGradTest, test_case_float16_1)
{
    kernel_ut::RunGenData("./group_normalization_grad_data", {"'(2, 2, 64)'", "float16"});

    uint32_t totalNum = 256;
    size_t elemByteSize = sizeof(half);
    size_t inputByteSize = totalNum * elemByteSize;
    size_t scalarByteSize = 4 * elemByteSize;

    std::string xFile = "./group_normalization_grad_data/float16_x_t_group_normalization_grad.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x, inputByteSize);

    std::string dyFile = "./group_normalization_grad_data/float16_dy_t_group_normalization_grad.bin";
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(dyFile, inputByteSize, dy, inputByteSize);

    std::string gammaFile = "./group_normalization_grad_data/float16_gamma_t_group_normalization_grad.bin";
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(gammaFile, inputByteSize, gamma, inputByteSize);

    std::string meanFile = "./group_normalization_grad_data/float16_mean_t_group_normalization_grad.bin";
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    ReadFile(meanFile, scalarByteSize, mean, scalarByteSize);

    std::string rstdFile = "./group_normalization_grad_data/float16_rstd_t_group_normalization_grad.bin";
    uint8_t* rstd = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    ReadFile(rstdFile, scalarByteSize, rstd, scalarByteSize);

    size_t outputByteSize = totalNum * elemByteSize;
    uint8_t* dx = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(GroupNormalizationGradTilingData));

    GroupNormalizationGradTilingData* tilingData = reinterpret_cast<GroupNormalizationGradTilingData*>(tl);
    tilingData->groupElemNum = 64;
    tilingData->groupCount = 4;
    tilingData->smallCoreGroupNum = 4;
    tilingData->bigCoreGroupNum = 5;
    tilingData->finalGroupTileNum = 1;
    tilingData->tileDataNum = 64;
    tilingData->alignedTileDataNum = 64;
    tilingData->tailDataNum = 64;
    tilingData->tailBlockNum = 0;
    tilingData->dataTypeId = 0; // FLOAT16
    tilingData->groupElemNumFloat = 64.0f;
    tilingData->groupElemNumReciprocal = 1.0f / 64.0f;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR dy, GM_ADDR gamma, GM_ADDR mean, GM_ADDR rstd,
                 GM_ADDR dx, GM_ADDR w, GM_ADDR tl) {
        ::group_normalization_grad<half>(x, dy, gamma, mean, rstd, dx, w, tl);
    };
    ICPU_RUN_KF(kf, 1, x, dy, gamma, mean, rstd, dx, ws, tl);

    std::string outFile = "./group_normalization_grad_data/float16_output_t_group_normalization_grad.bin";
    WriteFile(outFile, dx, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)dy);
    AscendC::GmFree((void*)gamma);
    AscendC::GmFree((void*)mean);
    AscendC::GmFree((void*)rstd);
    AscendC::GmFree((void*)dx);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./group_normalization_grad_data", {"float16"});
}

// ============================================================================
// bfloat16 test
// ============================================================================

TEST_F(GroupNormalizationGradTest, test_case_bfloat16_1)
{
    kernel_ut::RunGenData("./group_normalization_grad_data", {"'(2, 2, 64)'", "bfloat16"});

    uint32_t totalNum = 256;
    size_t elemByteSize = sizeof(bfloat16_t);
    size_t inputByteSize = totalNum * elemByteSize;
    size_t scalarByteSize = 4 * elemByteSize;

    std::string xFile = "./group_normalization_grad_data/bfloat16_x_t_group_normalization_grad.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x, inputByteSize);

    std::string dyFile = "./group_normalization_grad_data/bfloat16_dy_t_group_normalization_grad.bin";
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(dyFile, inputByteSize, dy, inputByteSize);

    std::string gammaFile = "./group_normalization_grad_data/bfloat16_gamma_t_group_normalization_grad.bin";
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(gammaFile, inputByteSize, gamma, inputByteSize);

    std::string meanFile = "./group_normalization_grad_data/bfloat16_mean_t_group_normalization_grad.bin";
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    ReadFile(meanFile, scalarByteSize, mean, scalarByteSize);

    std::string rstdFile = "./group_normalization_grad_data/bfloat16_rstd_t_group_normalization_grad.bin";
    uint8_t* rstd = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    ReadFile(rstdFile, scalarByteSize, rstd, scalarByteSize);

    size_t outputByteSize = totalNum * elemByteSize;
    uint8_t* dx = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(GroupNormalizationGradTilingData));

    GroupNormalizationGradTilingData* tilingData = reinterpret_cast<GroupNormalizationGradTilingData*>(tl);
    tilingData->groupElemNum = 64;
    tilingData->groupCount = 4;
    tilingData->smallCoreGroupNum = 4;
    tilingData->bigCoreGroupNum = 5;
    tilingData->finalGroupTileNum = 1;
    tilingData->tileDataNum = 64;
    tilingData->alignedTileDataNum = 64;
    tilingData->tailDataNum = 64;
    tilingData->tailBlockNum = 0;
    tilingData->dataTypeId = 3; // BF16
    tilingData->groupElemNumFloat = 64.0f;
    tilingData->groupElemNumReciprocal = 1.0f / 64.0f;

    ICPU_SET_TILING_KEY(27);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR dy, GM_ADDR gamma, GM_ADDR mean, GM_ADDR rstd,
                 GM_ADDR dx, GM_ADDR w, GM_ADDR tl) {
        ::group_normalization_grad<bfloat16_t>(x, dy, gamma, mean, rstd, dx, w, tl);
    };
    ICPU_RUN_KF(kf, 1, x, dy, gamma, mean, rstd, dx, ws, tl);

    std::string outFile = "./group_normalization_grad_data/bfloat16_output_t_group_normalization_grad.bin";
    WriteFile(outFile, dx, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)dy);
    AscendC::GmFree((void*)gamma);
    AscendC::GmFree((void*)mean);
    AscendC::GmFree((void*)rstd);
    AscendC::GmFree((void*)dx);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    kernel_ut::RunCompareData("./group_normalization_grad_data", {"bfloat16"});
}
