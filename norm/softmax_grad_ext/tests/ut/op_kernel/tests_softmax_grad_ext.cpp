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
 * \file test_softmax_grad_ext.cpp
 * \brief
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"
#include "softmax_grad_ext_tiling.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "../data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

using namespace std;

KERNEL_API void softmax_grad_ext(GM_ADDR grad, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling);
class softmax_grad_ext_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", true);
        setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true);
        cout << "softmax_grad_ext_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "0", true);
        setenv("ASCEND_GLOBAL_LOG_LEVEL", "1", true);
        cout << "softmax_grad_ext_test TearDown\n" << endl;
    }
};

TEST_F(softmax_grad_ext_test, test_case_ar_full_load_fp32)
{
    size_t gradByteSize = 4 * sizeof(float);
    size_t tiling_data_size = sizeof(SoftmaxGradExtARRecomputeTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SoftmaxGradExtARRecomputeTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradExtARRecomputeTilingData*>(tiling);

    tilingDatafromBin->a = 2;
    tilingDatafromBin->r = 2;
    tilingDatafromBin->rAligned = 8;
    tilingDatafromBin->ubFactor = 1;
    tilingDatafromBin->aBlockFactor = 1;
    tilingDatafromBin->rLoopCount = 1;
    uint32_t blockDim = (tilingDatafromBin->a + tilingDatafromBin->aBlockFactor - 1) / tilingDatafromBin->aBlockFactor;

    system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/softmax_grad_ext/softmax_grad_ext_data ./");
    system("chmod -R 755 ./softmax_grad_ext_data/");

    system("cd ./softmax_grad_ext_data/ && rm -rf ./*bin");
    system("cd ./softmax_grad_ext_data/ && python3 gen_golden_data.py '[2, 2]' 'float32' 1 ");

    char* path_ = get_current_dir_name();
    std::string path(path_);
    ReadFile(path + "/softmax_grad_ext_data/grad.bin", gradByteSize, grad, gradByteSize);
    ReadFile(path + "/softmax_grad_ext_data/x1.bin", gradByteSize, x1, gradByteSize);
    ReadFile(path + "/softmax_grad_ext_data/x2.bin", gradByteSize, x2, gradByteSize);

    ICPU_SET_TILING_KEY(1000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softmax_grad_ext, blockDim, grad, x1, x2 , y, workspace, (uint8_t*)(tilingDatafromBin));

    WriteFile(path + "/softmax_grad_ext_data/y.bin", y, gradByteSize);

    AscendC::GmFree(grad);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    int res = system("cd ./softmax_grad_ext_data/ && python3 compare_data.py 'float'");
    system("rm -rf softmax_grad_ext_data");
    free(path_);
    ASSERT_EQ(res, 0);
}

TEST_F(softmax_grad_ext_test, test_case_float_ar_recompute)
{
    size_t gradByteSize = 16 * 2000 * sizeof(float);
    size_t tiling_data_size = sizeof(SoftmaxGradExtARTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(gradByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SoftmaxGradExtARTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradExtARTilingData*>(tiling);

    tilingDatafromBin->a = 16;
    tilingDatafromBin->r = 20000;
    tilingDatafromBin->ubFactor = 11104;
    tilingDatafromBin->ubFactorTail = 8896;
    tilingDatafromBin->aBlockFactor = 1;
    tilingDatafromBin->aLoopCountCeil = 2;
    tilingDatafromBin->basicBlockLoop = 1;
    tilingDatafromBin->mainFoldCount = 0;
    uint32_t blockDim = (tilingDatafromBin->a + tilingDatafromBin->aBlockFactor - 1) / tilingDatafromBin->aBlockFactor;

    system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/softmax_grad_ext/softmax_grad_ext_data ./");
    system("chmod -R 755 ./softmax_grad_ext_data/");

    system("cd ./softmax_grad_ext_data/ && rm -rf ./*bin");
    system("cd ./softmax_grad_ext_data/ && python3 gen_golden_data.py '[16, 20000]' 'float32' 1 ");

    char* path_ = get_current_dir_name();
    std::string path(path_);
    ReadFile(path + "/softmax_grad_ext_data/grad.bin", gradByteSize, softmax, gradByteSize);
    ReadFile(path + "/softmax_grad_ext_data/x1.bin", gradByteSize, x1, gradByteSize);
    ReadFile(path + "/softmax_grad_ext_data/x2.bin", gradByteSize, x2, gradByteSize);
    ICPU_SET_TILING_KEY(2000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softmax_grad_ext, blockDim, grad, x1, x2, y, workspace, (uint8_t*)(tilingDatafromBin));

    WriteFile(path + "/softmax_grad_ext_data/y.bin", y, gradByteSize);

    AscendC::GmFree(grad);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    int res = system("cd ./softmax_grad_ext_data/ && python3 compare_data.py 'float'");
    system("rm -rf softmax_grad_ext_data");
    free(path_);
    ASSERT_EQ(res, 0);
}

TEST_F(softmax_grad_test, test_case_ar_small_r)
{
    size_t softmaxByteSize = 16 * 40000 * sizeof(float);
    size_t tiling_data_size = sizeof(SoftmaxGradARSmallRTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SoftmaxGradARSmallRTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARSmallRTilingData*>(tiling);

    tilingDataFromBin->totalRLen = 16;
    tilingDataFromBin->totalA0Len = 40000;
    tilingDataFromBin->totalTiles = 625;
    tilingDataFromBin->tilesPerCore = 10;
    tilingDataFromBin->tileA0Len = 64;
    tilingDataFromBin->tileA0Tail = 64;
    tilingDataFromBin->tileA0Outer = 625;

    system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/softmax_grad_ext/softmax_grad_ext_data ./");
    system("chmod -R 755 ./softmax_grad_ext_data/");

    system("cd ./softmax_grad_ext_data/ && rm -rf ./*bin");
    system("cd ./softmax_grad_ext_data/ && python3 gen_golden_data.py '[40000, 16]' 'float32' 1 ");

    char* path_ = get_current_dir_name();
    std::string path(path_);
    ReadFile(path + "/softmax_grad_data/softmax.bin", gradByteSize, grad, gradByteSize);
    ReadFile(path + "/softmax_grad_data/grad_softmax.bin", gradByteSize, x1, gradByteSize);
    ReadFile(path + "/softmax_grad_data/grad_softmax.bin", gradByteSize, x2, gradByteSize);
    ICPU_SET_TILING_KEY(500);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softmax_grad_ext, blockDim, grad, x1, x2, y, workspace, (uint8_t*)(tilingDatafromBin));

    WriteFile(path + "/softmax_grad_ext_data/y.bin", y, gradByteSize);

    AscendC::GmFree(grad);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    int res = system("cd ./softmax_grad_ext_data/ && python3 compare_data.py 'float'");
    system("rm -rf softmax_grad_ext_data");
    free(path_);
    ASSERT_EQ(res, 0);
}