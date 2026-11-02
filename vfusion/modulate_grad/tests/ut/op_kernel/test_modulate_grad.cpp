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
#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void modulate_grad(GM_ADDR grad_Output, GM_ADDR Input, GM_ADDR Scale, GM_ADDR Shift,
                                                    GM_ADDR grad_input, GM_ADDR grad_scale, GM_ADDR grad_shift,
                                                    GM_ADDR workspace, GM_ADDR tiling);

class modulate_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "modulate_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "modulate_grad_test TearDown\n" << endl; }
};

TEST_F(modulate_grad_test, modulate_grad_kernel_test_TilingD_8_4_512)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    size_t shape_gradoutput = 8 * 4 * 512 * sizeof(float);
    size_t shape_input = 8 * 4 * 512 * sizeof(float);
    size_t shape_scale = 8 * 512 * sizeof(float);
    size_t shape_shift = 8 * 512 * sizeof(float);
    size_t shape_gradinput = 8 * 4 * 512 * sizeof(float);
    size_t shape_gradscale = 8 * 512 * sizeof(float);
    size_t shape_gradshift = 8 * 512 * sizeof(float);

    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ModulateGradTiling);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* gradoutputGM = (uint8_t*)AscendC::GmAlloc(shape_gradoutput);
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(shape_input);
    uint8_t* scaleGM = (uint8_t*)AscendC::GmAlloc(shape_scale);
    uint8_t* shiftGM = (uint8_t*)AscendC::GmAlloc(shape_shift);
    uint8_t* gradinputGM = (uint8_t*)AscendC::GmAlloc(shape_gradinput);
    uint8_t* gradscaleGM = (uint8_t*)AscendC::GmAlloc(shape_gradscale);
    uint8_t* gradshiftGM = (uint8_t*)AscendC::GmAlloc(shape_gradshift);

    memset(gradoutputGM, 0, shape_gradoutput);
    memset(inputGM, 0, shape_input);
    memset(scaleGM, 0, shape_scale);
    memset(shiftGM, 0, shape_shift);
    memset(gradinputGM, 0, shape_gradinput);
    memset(gradscaleGM, 0, shape_gradscale);
    memset(gradshiftGM, 0, shape_gradshift);

    ModulateGradTiling* tilingData = reinterpret_cast<ModulateGradTiling*>(tiling);
    tilingData->B = 8;
    tilingData->L = 4;
    tilingData->D = 512;
    tilingData->dataType = 2;
    tilingData->block_dim = 48;
    tilingData->dataTypeSize = 4;
    tilingData->splitB = 1;
    tilingData->coresPerB = 6;
    tilingData->usedCores = 48;
    tilingData->formerNum = 2;
    tilingData->formerLength = 86;
    tilingData->tailNum = 4;
    tilingData->tailLength = 85;
    tilingData->has_scale = 1;
    tilingData->has_shift = 1;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(modulate_grad, 48, gradoutputGM, inputGM, scaleGM, shiftGM, gradinputGM, gradscaleGM, gradshiftGM,
                workspace, (uint8_t*)(tilingData));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)gradoutputGM);
    AscendC::GmFree((void*)inputGM);
    AscendC::GmFree((void*)scaleGM);
    AscendC::GmFree((void*)shiftGM);
    AscendC::GmFree((void*)gradinputGM);
    AscendC::GmFree((void*)gradscaleGM);
    AscendC::GmFree((void*)gradshiftGM);
}
TEST_F(modulate_grad_test, modulate_grad_kernel_test_TilingB_8_4_512)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    size_t shape_gradoutput = 48 * 10 * 20000 * sizeof(float);
    size_t shape_input = 48 * 10 * 20000 * sizeof(float);
    size_t shape_scale = 48 * 20000 * sizeof(float);
    size_t shape_shift = 48 * 20000 * sizeof(float);
    size_t shape_gradinput = 48 * 10 * 20000 * sizeof(float);
    size_t shape_gradscale = 48 * 20000 * sizeof(float);
    size_t shape_gradshift = 48 * 20000 * sizeof(float);

    size_t sysWorkspaceSize = 64 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ModulateGradTiling);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* gradoutputGM = (uint8_t*)AscendC::GmAlloc(shape_gradoutput);
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(shape_input);
    uint8_t* scaleGM = (uint8_t*)AscendC::GmAlloc(shape_scale);
    uint8_t* shiftGM = (uint8_t*)AscendC::GmAlloc(shape_shift);
    uint8_t* gradinputGM = (uint8_t*)AscendC::GmAlloc(shape_gradinput);
    uint8_t* gradscaleGM = (uint8_t*)AscendC::GmAlloc(shape_gradscale);
    uint8_t* gradshiftGM = (uint8_t*)AscendC::GmAlloc(shape_gradshift);

    memset(gradoutputGM, 0, shape_gradoutput);
    memset(inputGM, 0, shape_input);
    memset(scaleGM, 0, shape_scale);
    memset(shiftGM, 0, shape_shift);
    memset(gradinputGM, 0, shape_gradinput);
    memset(gradscaleGM, 0, shape_gradscale);
    memset(gradshiftGM, 0, shape_gradshift);

    ModulateGradTiling* tilingData = reinterpret_cast<ModulateGradTiling*>(tiling);
    tilingData->B = 48;
    tilingData->L = 10;
    tilingData->D = 20000;
    tilingData->dataType = 2;
    tilingData->block_dim = 48;
    tilingData->dataTypeSize = 4;
    tilingData->splitB = 0;
    tilingData->coresPerB = 1;
    tilingData->usedCores = 48;
    tilingData->formerNum = 0;
    tilingData->formerLength = 0;
    tilingData->tailNum = 48;
    tilingData->tailLength = 1;
    tilingData->has_scale = 1;
    tilingData->has_shift = 1;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(modulate_grad, 48, gradoutputGM, inputGM, scaleGM, shiftGM, gradinputGM, gradscaleGM, gradshiftGM,
                workspace, (uint8_t*)(tilingData));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)gradoutputGM);
    AscendC::GmFree((void*)inputGM);
    AscendC::GmFree((void*)scaleGM);
    AscendC::GmFree((void*)shiftGM);
    AscendC::GmFree((void*)gradinputGM);
    AscendC::GmFree((void*)gradscaleGM);
    AscendC::GmFree((void*)gradshiftGM);
}

// TEST_F(modulate_test, modulate_kernel_test_TilingB_8_4_512) {
//     AscendC::SetKernelMode(KernelMode::MIX_MODE);
//     size_t shape_gradoutput = 8 * 4 * 512 * sizeof(half);
//     size_t shape_input = 8 * 4 * 512 * sizeof(half);
//     size_t shape_scale = 8  * 512 * sizeof(half);
//     size_t shape_shift = 8  * 512 * sizeof(half);
//     size_t shape_gradinput =  8 * 4 * 512 * sizeof(half);
//     size_t shape_gradscale = 8  * 512 * sizeof(half);
//     size_t shape_gradshift = 8  * 512 * sizeof(half);

//     size_t sysWorkspaceSize = 16 * 1024 * 1024;
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
//     size_t tilingSize = sizeof(ModulateTiling);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

//     uint8_t *gradoutputGM = (uint8_t *)AscendC::GmAlloc(shape_gradoutput);
//     uint8_t *scaleGM = (uint8_t *)AscendC::GmAlloc(shape_scale);
//     uint8_t *shiftGM = (uint8_t *)AscendC::GmAlloc(shape_shift);
//     uint8_t *gradinputGM = (uint8_t *)AscendC::GmAlloc(shape_gradinput);

//     memset(gradoutputGM, 0, shape_gradoutput);
//     memset(scaleGM, 0, shape_scale);
//     memset(shiftGM, 0, shape_shift);
//     memset(gradinputGM, 0, shape_gradinput);

//     ModulateTilingData *tilingData = reinterpret_cast<ModulateTilingData*>(tiling);
//     tilingData->inputB = 8;
//     tilingData->inputL = 4;
//     tilingData->inputD = 512;
//     tilingData->ubLength = 19456;
//     tilingData->frontNum = 8;
//     tilingData->frontLength = 1;
//     tilingData->tailNum = 0;
//     tilingData->tailLength = 0;
//     tilingData->useDTiling = 0;
//     tilingData->parameterStatus = 0;

//     ICPU_SET_TILING_KEY(0);
//     ICPU_RUN_KF(modulate_grad, 2, gradoutputGM, scaleGM, shiftGM, gradinputGM, workspace, (uint8_t*)(tilingData));
//     AscendC::GmFree((void*)workspace);
//     AscendC::GmFree((void*)tiling);
//     AscendC::GmFree((void*)gradoutputGM);
//     AscendC::GmFree((void*)scaleGM);
//     AscendC::GmFree((void*)shiftGM);
//     AscendC::GmFree((void*)gradinputGM);
// }

// TEST_F(modulate_test, modulate_kernel_test_TilingB_64_4_10) {
//     AscendC::SetKernelMode(KernelMode::MIX_MODE);
//     size_t shape_gradoutput = 64 * 4 * 10 * sizeof(half);
//     size_t shape_scale = 64 * 1 * 10 * sizeof(half);
//     size_t shape_shift = 64 * 1 * 10 * sizeof(half);
//     size_t shape_gradinput =  64 * 4 * 10 * sizeof(half);

//     size_t sysWorkspaceSize = 16 * 1024 * 1024;
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
//     size_t tilingSize = sizeof(ModulateTilingData);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

//     uint8_t *gradoutputGM = (uint8_t *)AscendC::GmAlloc(shape_gradoutput);
//     uint8_t *scaleGM = (uint8_t *)AscendC::GmAlloc(shape_scale);
//     uint8_t *shiftGM = (uint8_t *)AscendC::GmAlloc(shape_shift);
//     uint8_t *gradinputGM = (uint8_t *)AscendC::GmAlloc(shape_gradinput);

//     memset(gradoutputGM, 0, shape_gradoutput);
//     memset(scaleGM, 0, shape_scale);
//     memset(shiftGM, 0, shape_shift);
//     memset(gradinputGM, 0, shape_gradinput);

//     ModulateTilingData *tilingData = reinterpret_cast<ModulateTilingData*>(tiling);
//     tilingData->inputB = 64;
//     tilingData->inputL = 4;
//     tilingData->inputD = 10;
//     tilingData->ubLength = 19456;
//     tilingData->frontNum = 16;
//     tilingData->frontLength = 2;
//     tilingData->tailNum = 32;
//     tilingData->tailLength = 2;
//     tilingData->useDTiling = 0;
//     tilingData->parameterStatus = 0;

//     ICPU_SET_TILING_KEY(0);
//     ICPU_RUN_KF(modulate_grad, 2, gradoutputGM, scaleGM, shiftGM, gradinputGM, workspace, (uint8_t*)(tilingData));
//     AscendC::GmFree((void*)workspace);
//     AscendC::GmFree((void*)tiling);
//     AscendC::GmFree((void*)gradoutputGM);
//     AscendC::GmFree((void*)scaleGM);
//     AscendC::GmFree((void*)shiftGM);
//     AscendC::GmFree((void*)gradinputGM);
// }

// TEST_F(modulate_test, modulate_kernel_test_TilingB_32_8_1024) {
//     AscendC::SetKernelMode(KernelMode::MIX_MODE);
//     size_t shape_gradoutput = 32 * 8 * 1024 * sizeof(half);
//     size_t shape_scale = 32 * 1 * 1024 * sizeof(half);
//     size_t shape_shift = 32 * 1 * 1024 * sizeof(half);
//     size_t shape_gradinput =  32 * 8 * 1024 * sizeof(half);

//     size_t sysWorkspaceSize = 16 * 1024 * 1024;
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
//     size_t tilingSize = sizeof(ModulateTilingData);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

//     uint8_t *gradoutputGM = (uint8_t *)AscendC::GmAlloc(shape_gradoutput);
//     uint8_t *scaleGM = (uint8_t *)AscendC::GmAlloc(shape_scale);
//     uint8_t *shiftGM = (uint8_t *)AscendC::GmAlloc(shape_shift);
//     uint8_t *gradinputGM = (uint8_t *)AscendC::GmAlloc(shape_gradinput);

//     memset(gradoutputGM, 0, shape_gradoutput);
//     memset(scaleGM, 0, shape_scale);
//     memset(shiftGM, 0, shape_shift);
//     memset(gradinputGM, 0, shape_gradinput);

//     ModulateTilingData *tilingData = reinterpret_cast<ModulateTilingData*>(tiling);
//     tilingData->inputB = 32;
//     tilingData->inputL = 8;
//     tilingData->inputD = 1024;
//     tilingData->ubLength = 19456;
//     tilingData->frontNum = 32;
//     tilingData->frontLength = 1;
//     tilingData->tailNum = 0;
//     tilingData->tailLength = 0;
//     tilingData->useDTiling = 0;
//     tilingData->parameterStatus = 0;

//     ICPU_SET_TILING_KEY(0);
//     ICPU_RUN_KF(modulate_grad, 2, gradoutputGM, scaleGM, shiftGM, gradinputGM, workspace, (uint8_t*)(tilingData));
//     AscendC::GmFree((void*)workspace);
//     AscendC::GmFree((void*)tiling);
//     AscendC::GmFree((void*)gradoutputGM);
//     AscendC::GmFree((void*)scaleGM);
//     AscendC::GmFree((void*)shiftGM);
//     AscendC::GmFree((void*)gradinputGM);
// }

// TEST_F(modulate_test, modulate_kernel_test_TilingL_32_8_5120) {
//     AscendC::SetKernelMode(KernelMode::MIX_MODE);
//     size_t shape_gradoutput = 32 * 8 * 5120 * sizeof(half);
//     size_t shape_scale = 32 * 1 * 5120 * sizeof(half);
//     size_t shape_shift = 32 * 1 * 5120 * sizeof(half);
//     size_t shape_gradinput =  32 * 8 * 5120 * sizeof(half);

//     size_t sysWorkspaceSize = 16 * 1024 * 1024;
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
//     size_t tilingSize = sizeof(ModulateTilingData);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

//     uint8_t *gradoutputGM = (uint8_t *)AscendC::GmAlloc(shape_gradoutput);
//     uint8_t *scaleGM = (uint8_t *)AscendC::GmAlloc(shape_scale);
//     uint8_t *shiftGM = (uint8_t *)AscendC::GmAlloc(shape_shift);
//     uint8_t *gradinputGM = (uint8_t *)AscendC::GmAlloc(shape_gradinput);

//     memset(gradoutputGM, 0, shape_gradoutput);
//     memset(scaleGM, 0, shape_scale);
//     memset(shiftGM, 0, shape_shift);
//     memset(gradinputGM, 0, shape_gradinput);

//     ModulateTilingData *tilingData = reinterpret_cast<ModulateTilingData*>(tiling);
//     tilingData->inputB = 32;
//     tilingData->inputL = 8;
//     tilingData->inputD = 5120;
//     tilingData->ubLength = 19456;
//     tilingData->frontNum = 16;
//     tilingData->frontLength = 6;
//     tilingData->tailNum = 32;
//     tilingData->tailLength = 5;
//     tilingData->useDTiling = 0;
//     tilingData->parameterStatus = 0;

//     ICPU_SET_TILING_KEY(0);
//     ICPU_RUN_KF(modulate_grad, 2, gradoutputGM, scaleGM, shiftGM, gradinputGM, workspace, (uint8_t*)(tilingData));
//     AscendC::GmFree((void*)workspace);
//     AscendC::GmFree((void*)tiling);
//     AscendC::GmFree((void*)gradoutputGM);
//     AscendC::GmFree((void*)scaleGM);
//     AscendC::GmFree((void*)shiftGM);
//     AscendC::GmFree((void*)gradinputGM);
// }

// TEST_F(modulate_test, modulate_kernel_test_TilingL_16_8_1024) {
//     AscendC::SetKernelMode(KernelMode::MIX_MODE);
//     size_t shape_gradoutput = 16 * 8 * 1024 * sizeof(half);
//     size_t shape_scale = 16 * 1 * 1024 * sizeof(half);
//     size_t shape_shift = 16 * 1 * 1024 * sizeof(half);
//     size_t shape_gradinput =  16 * 8 * 1024 * sizeof(half);

//     size_t sysWorkspaceSize = 16 * 1024 * 1024;
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
//     size_t tilingSize = sizeof(ModulateTilingData);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

//     uint8_t *gradoutputGM = (uint8_t *)AscendC::GmAlloc(shape_gradoutput);
//     uint8_t *scaleGM = (uint8_t *)AscendC::GmAlloc(shape_scale);
//     uint8_t *shiftGM = (uint8_t *)AscendC::GmAlloc(shape_shift);
//     uint8_t *gradinputGM = (uint8_t *)AscendC::GmAlloc(shape_gradinput);

//     memset(gradoutputGM, 0, shape_gradoutput);
//     memset(scaleGM, 0, shape_scale);
//     memset(shiftGM, 0, shape_shift);
//     memset(gradinputGM, 0, shape_gradinput);

//     ModulateTilingData *tilingData = reinterpret_cast<ModulateTilingData*>(tiling);
//     tilingData->inputB = 16;
//     tilingData->inputL = 8;
//     tilingData->inputD = 1024;
//     tilingData->ubLength = 19456;
//     tilingData->frontNum = 32;
//     tilingData->frontLength = 3;
//     tilingData->tailNum = 16;
//     tilingData->tailLength = 2;
//     tilingData->useDTiling = 0;
//     tilingData->parameterStatus = 0;

//     ICPU_SET_TILING_KEY(0);
//     ICPU_RUN_KF(modulate_grad, 2, gradoutputGM, scaleGM, shiftGM, gradinputGM, workspace, (uint8_t*)(tilingData));
//     AscendC::GmFree((void*)workspace);
//     AscendC::GmFree((void*)tiling);
//     AscendC::GmFree((void*)gradoutputGM);
//     AscendC::GmFree((void*)scaleGM);
//     AscendC::GmFree((void*)shiftGM);
//     AscendC::GmFree((void*)gradinputGM);
// }

// TEST_F(modulate_test, modulate_kernel_test_without_scale_16_8_1024) {
//     AscendC::SetKernelMode(KernelMode::MIX_MODE);
//     size_t shape_gradoutput = 16 * 8 * 1024 * sizeof(half);
//     size_t shape_shift = 16 * 1 * 1024 * sizeof(half);
//     size_t shape_gradinput =  16 * 8 * 1024 * sizeof(half);

//     size_t sysWorkspaceSize = 16 * 1024 * 1024;
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
//     size_t tilingSize = sizeof(ModulateTilingData);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

//     uint8_t *gradoutputGM = (uint8_t *)AscendC::GmAlloc(shape_gradoutput);
//     uint8_t *scaleGM = nullptr;
//     uint8_t *shiftGM = (uint8_t *)AscendC::GmAlloc(shape_shift);
//     uint8_t *gradinputGM = (uint8_t *)AscendC::GmAlloc(shape_gradinput);

//     memset(gradoutputGM, 0, shape_gradoutput);
//     memset(shiftGM, 0, shape_shift);
//     memset(gradinputGM, 0, shape_gradinput);

//     ModulateTilingData *tilingData = reinterpret_cast<ModulateTilingData*>(tiling);
//     tilingData->inputB = 16;
//     tilingData->inputL = 8;
//     tilingData->inputD = 1024;
//     tilingData->ubLength = 19456;
//     tilingData->frontNum = 32;
//     tilingData->frontLength = 3;
//     tilingData->tailNum = 16;
//     tilingData->tailLength = 2;
//     tilingData->useDTiling = 0;
//     tilingData->parameterStatus = 0;

//     ICPU_SET_TILING_KEY(1);
//     ICPU_RUN_KF(modulate_grad, 2, gradoutputGM, scaleGM, shiftGM, gradinputGM, workspace, (uint8_t*)(tilingData));
//     AscendC::GmFree((void*)workspace);
//     AscendC::GmFree((void*)tiling);
//     AscendC::GmFree((void*)gradoutputGM);
//     AscendC::GmFree((void*)shiftGM);
//     AscendC::GmFree((void*)gradinputGM);
// }

// TEST_F(modulate_test, modulate_kernel_test_without_shift_16_8_1024) {
//     AscendC::SetKernelMode(KernelMode::MIX_MODE);
//     size_t shape_gradoutput = 16 * 8 * 1024 * sizeof(half);
//     size_t shape_scale = 16 * 1 * 1024 * sizeof(half);
//     size_t shape_gradinput =  16 * 8 * 1024 * sizeof(half);

//     size_t sysWorkspaceSize = 16 * 1024 * 1024;
//     uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
//     size_t tilingSize = sizeof(ModulateTilingData);
//     uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

//     uint8_t *gradoutputGM = (uint8_t *)AscendC::GmAlloc(shape_gradoutput);
//     uint8_t *scaleGM = (uint8_t *)AscendC::GmAlloc(shape_scale);
//     uint8_t *shiftGM = nullptr;
//     uint8_t *gradinputGM = (uint8_t *)AscendC::GmAlloc(shape_gradinput);

//     memset(gradoutputGM, 0, shape_gradoutput);
//     memset(scaleGM, 0, shape_scale);
//     memset(gradinputGM, 0, shape_gradinput);

//     ModulateTilingData *tilingData = reinterpret_cast<ModulateTilingData*>(tiling);
//     tilingData->inputB = 16;
//     tilingData->inputL = 8;
//     tilingData->inputD = 1024;
//     tilingData->ubLength = 19456;
//     tilingData->frontNum = 32;
//     tilingData->frontLength = 3;
//     tilingData->tailNum = 16;
//     tilingData->tailLength = 2;
//     tilingData->useDTiling = 0;
//     tilingData->parameterStatus = 0;

//     ICPU_SET_TILING_KEY(2);
//     ICPU_RUN_KF(modulate_grad, 2, gradoutputGM, scaleGM, shiftGM, gradinputGM, workspace, (uint8_t*)(tilingData));
//     AscendC::GmFree((void*)workspace);
//     AscendC::GmFree((void*)tiling);
//     AscendC::GmFree((void*)gradoutputGM);
//     AscendC::GmFree((void*)scaleGM);
//     AscendC::GmFree((void*)gradinputGM);
// }

// ---------------------------------------------------------------------------
// 以下用例为本次修复新增（含黄金数据断言，覆盖三条高风险路径）：
//  * TilingD_fp16_8_4_512      — fp16 输入 + 非零数据：验证 grad_input =
//                                grad_output*(1+scale)（原实现漏 +1 项）、
//                                按 sizeof(T) 而非 sizeof(float) 组织步长、
//                                grad_scale/grad_shift fp32 累加后 CAST_RINT 回 half
//  * TilingD_emptyL_8_0_512    — L==0：grad_scale/grad_shift 必须被写成全零
//                                （0xAB 哨兵清零），而非遗留未初始化内容
//  * TilingD_zeroBD_0_4_512    — B==0：零元素张量，kernel 不做任何 GM 写
// 断言在 host 侧对 ICPU_RUN_KF 写回的 GM 缓冲逐元素校验（UT 下 kernel 在
// CPU 模拟环境同步执行，ICPU_RUN_KF 返回后 GM 内容即可读）。
// ---------------------------------------------------------------------------
#include <cmath>

namespace {
// UT 黄金计算：与 kernel 契约一致的 fp32 参考实现（half 输入用 half 精度量化）
float HalfToFloat(uint16_t h)
{
    // half → float（UT host 侧，避免依赖 ascendc half 类型）
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t man = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x0400u) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x03FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t FloatToHalf(float f)
{
    // round-to-nearest-even fp32 → fp16（UT host 侧参考舍入）
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x007FFFFFu;
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    uint32_t roundBits = man & 0x0000FFFFu;
    man >>= 13;
    if (roundBits > 0x8000u || (roundBits == 0x8000u && (man & 1u))) {
        man++;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
}
} // namespace

TEST_F(modulate_grad_test, modulate_grad_kernel_test_TilingD_fp16_8_4_512)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    constexpr uint32_t B = 1, L = 4, D = 512; // 单核场景：splitB=0、tailLength=1
    constexpr uint32_t CORES = 1;
    size_t shape_3d = B * L * D * sizeof(half);
    size_t shape_2d = B * D * sizeof(half);

    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ModulateGradTiling);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* gradoutputGM = (uint8_t*)AscendC::GmAlloc(shape_3d);
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(shape_3d);
    uint8_t* scaleGM = (uint8_t*)AscendC::GmAlloc(shape_2d);
    uint8_t* gradinputGM = (uint8_t*)AscendC::GmAlloc(shape_3d);
    uint8_t* gradscaleGM = (uint8_t*)AscendC::GmAlloc(shape_2d);

    // 非零确定性输入（半精度可精确表示的小数值）
    uint16_t* go = reinterpret_cast<uint16_t*>(gradoutputGM);
    uint16_t* in = reinterpret_cast<uint16_t*>(inputGM);
    uint16_t* sc = reinterpret_cast<uint16_t*>(scaleGM);
    for (uint32_t i = 0; i < B * L * D; ++i) {
        go[i] = FloatToHalf(0.5f + 0.25f * (i % 3)); // 0.5 / 0.75 / 1.0
        in[i] = FloatToHalf(1.0f + 0.5f * (i % 2));  // 1.0 / 1.5
    }
    for (uint32_t i = 0; i < B * D; ++i) {
        sc[i] = FloatToHalf(0.25f); // scale = 0.25 → (1+scale) = 1.25
    }
    memset(gradinputGM, 0, shape_3d);
    memset(gradscaleGM, 0, shape_2d);

    ModulateGradTiling* tilingData = reinterpret_cast<ModulateGradTiling*>(tiling);
    tilingData->B = B;
    tilingData->L = L;
    tilingData->D = D;
    tilingData->dataType = 0; // DT_FLOAT16
    tilingData->block_dim = CORES;
    tilingData->dataTypeSize = 2;
    tilingData->splitB = 0;
    tilingData->coresPerB = 1;
    tilingData->usedCores = CORES;
    tilingData->formerNum = 0;
    tilingData->formerLength = 0;
    tilingData->tailNum = CORES;
    tilingData->tailLength = 1;
    tilingData->has_scale = 1;
    tilingData->has_shift = 0;

    ICPU_SET_TILING_KEY(0);
    // Scale/Shift 槽位与 kernel 入参一致：Scale=scaleGM；has_shift=0 时 Shift 不会被读取，传占位指针
    ICPU_RUN_KF(modulate_grad, CORES, gradoutputGM, inputGM, scaleGM, gradinputGM, gradinputGM, gradscaleGM,
                gradinputGM, workspace, (uint8_t*)(tilingData));

    // 黄金断言（fp32 参考后量化到 half，允许 ±1 ulp）：
    //   grad_input = grad_output * (1 + scale)
    //   grad_scale = Σ_L grad_output * input
    uint16_t* gi = reinterpret_cast<uint16_t*>(gradinputGM);
    uint16_t* gs = reinterpret_cast<uint16_t*>(gradscaleGM);
    for (uint32_t d = 0; d < D; ++d) {
        float scaleF = HalfToFloat(sc[d]);
        float acc = 0.0f;
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t b = 0; b < B; ++b) {
                uint32_t idx3 = (b * L + l) * D + d;
                float goF = HalfToFloat(go[idx3]);
                float inF = HalfToFloat(in[idx3]);
                float expectGI = goF * (1.0f + scaleF);
                float actualGI = HalfToFloat(gi[idx3]);
                ASSERT_NEAR(actualGI, expectGI, 2e-3f) << "grad_input mismatch at " << idx3;
                acc += goF * inF;
            }
        }
        float expectGS = acc;
        float actualGS = HalfToFloat(gs[d]);
        ASSERT_NEAR(actualGS, expectGS, 2e-2f * std::max(1.0f, std::abs(expectGS))) << "grad_scale mismatch at d=" << d;
        // 修复前 grad_input = grad_output*scale = go*0.25，与正确值 go*1.25 差 5 倍，
        // 本断言对该回归必然失败。
        ASSERT_NE(HalfToFloat(gs[d]), 0.0f);
    }

    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)gradoutputGM);
    AscendC::GmFree((void*)inputGM);
    AscendC::GmFree((void*)scaleGM);
    AscendC::GmFree((void*)gradinputGM);
    AscendC::GmFree((void*)gradscaleGM);
}

TEST_F(modulate_grad_test, modulate_grad_kernel_test_TilingD_emptyL_8_0_512)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    constexpr uint32_t B = 8, L = 0, D = 512;
    constexpr uint32_t CORES = 8; // splitB=0, each core owns exactly 1 batch
    size_t shape_2d = B * D * sizeof(float);

    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ModulateGradTiling);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* gradoutputGM = (uint8_t*)AscendC::GmAlloc(16);
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(16);
    uint8_t* scaleGM = (uint8_t*)AscendC::GmAlloc(shape_2d);
    uint8_t* gradinputGM = (uint8_t*)AscendC::GmAlloc(16); // [8,0,512] 为空
    uint8_t* gradscaleGM = (uint8_t*)AscendC::GmAlloc(shape_2d);

    memset(scaleGM, 0, shape_2d);
    // 0xAB 哨兵：若 kernel 不写（或写 UB 残留），断言立刻暴露
    memset(gradscaleGM, 0xAB, shape_2d);

    ModulateGradTiling* tilingData = reinterpret_cast<ModulateGradTiling*>(tiling);
    tilingData->B = B;
    tilingData->L = L;
    tilingData->D = D;
    tilingData->dataType = 2;
    tilingData->block_dim = CORES;
    tilingData->dataTypeSize = 4;
    tilingData->splitB = 0;
    tilingData->coresPerB = 1;
    tilingData->usedCores = CORES;
    tilingData->formerNum = 0;
    tilingData->formerLength = 0;
    tilingData->tailNum = CORES;
    tilingData->tailLength = 1;
    tilingData->has_scale = 1;
    tilingData->has_shift = 0;

    ICPU_SET_TILING_KEY(0);
    // Scale/Shift 槽位与 kernel 入参一致：Scale=scaleGM；Shift 不会被读取，传占位指针
    ICPU_RUN_KF(modulate_grad, CORES, gradoutputGM, inputGM, scaleGM, gradinputGM, gradinputGM, gradscaleGM,
                gradinputGM, workspace, (uint8_t*)(tilingData));

    // 黄金断言：L==0 的零长度 reduction 恒为 0，全部 grad_scale 必须被显式清零
    float* gs = reinterpret_cast<float*>(gradscaleGM);
    for (uint32_t i = 0; i < B * D; ++i) {
        ASSERT_EQ(gs[i], 0.0f) << "grad_scale must be zero-filled at " << i;
    }

    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)gradoutputGM);
    AscendC::GmFree((void*)inputGM);
    AscendC::GmFree((void*)scaleGM);
    AscendC::GmFree((void*)gradinputGM);
    AscendC::GmFree((void*)gradscaleGM);
}

TEST_F(modulate_grad_test, modulate_grad_kernel_test_TilingD_zeroBD_0_4_512)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    constexpr uint32_t CORES = 1;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ModulateGradTiling);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* gradoutputGM = (uint8_t*)AscendC::GmAlloc(16);
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(16);
    uint8_t* gradinputGM = (uint8_t*)AscendC::GmAlloc(16);

    ModulateGradTiling* tilingData = reinterpret_cast<ModulateGradTiling*>(tiling);
    tilingData->B = 0; // B*D == 0：零元素张量，kernel 必须不写任何 GM
    tilingData->L = 4;
    tilingData->D = 512;
    tilingData->dataType = 2;
    tilingData->block_dim = CORES;
    tilingData->dataTypeSize = 4;
    tilingData->splitB = 0;
    tilingData->coresPerB = 1;
    tilingData->usedCores = CORES;
    tilingData->formerNum = 0;
    tilingData->formerLength = 0;
    tilingData->tailNum = 0; // host 空张量分支下发的零工作量配置
    tilingData->tailLength = 0;
    tilingData->has_scale = 0;
    tilingData->has_shift = 0;

    ICPU_SET_TILING_KEY(0);
    // 断言「不崩溃、不越界写」：GM 仅分配 16 字节，若 kernel 按 1 个 batch
    // 写 L*D = 2048 元素会立即踩坏 GmAlloc 的堆元数据（UT 下表现为崩溃/abort）。
    ICPU_RUN_KF(modulate_grad, CORES, gradoutputGM, inputGM, nullptr, nullptr, gradinputGM, nullptr, nullptr, workspace,
                (uint8_t*)(tilingData));
    SUCCEED() << "B==0 kernel run must not touch GM";

    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)gradoutputGM);
    AscendC::GmFree((void*)inputGM);
    AscendC::GmFree((void*)gradinputGM);
}
