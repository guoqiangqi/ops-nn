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
 * \file test_confusion_softmax_grad.cpp
 * \brief
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"
#include "confusion_softmax_grad_tiling.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "../data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

using namespace std;

KERNEL_API void confusion_softmax_grad(GM_ADDR grad_softmax, GM_ADDR softmax, GM_ADDR grad_x,
    GM_ADDR workspace, GM_ADDR tiling);
class confusion_softmax_grad_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", true);
        setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true);
        cout << "confusion_softmax_grad_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "0", true);
        setenv("ASCEND_GLOBAL_LOG_LEVEL", "1", true);
        cout << "confusion_softmax_grad_test TearDown\n" << endl;
    }
};

TEST_F(confusion_softmax_grad_test, test_case_ar_full_load_fp32)
{
    size_t softmaxByteSize = 4 * sizeof(float);
    size_t tiling_data_size = sizeof(SoftmaxGradARRecomputeTilingData);

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SoftmaxGradARRecomputeTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARRecomputeTilingData*>(tiling);

    tilingDatafromBin->a = 2;
    tilingDatafromBin->r = 2;
    tilingDatafromBin->rAligned = 8;
    tilingDatafromBin->ubFactor = 1;
    tilingDatafromBin->aBlockFactor = 1;
    tilingDatafromBin->rLoopCount = 1;
    uint32_t blockDim = (tilingDatafromBin->a + tilingDatafromBin->aBlockFactor - 1) / tilingDatafromBin->aBlockFactor;

    system("chmod -R 755 ./consusion_softmax_grad_data/");

    system("cd ./consusion_softmax_grad_data/ && rm -rf ./*bin");
    system("cd ./consusion_softmax_grad_data/ && python3 gen_golden_data.py '[2, 2]' 'float32' ");

    char* path_ = get_current_dir_name();
    std::string path(path_);
    ReadFile(path + "/consusion_softmax_grad_data/softmax.bin", softmaxByteSize, softmax, softmaxByteSize);
    ReadFile(path + "/consusion_softmax_grad_data/grad_softmax.bin", softmaxByteSize, grad_softmax, softmaxByteSize);

    ICPU_SET_TILING_KEY(1000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(consusion_softmax_grad, blockDim, grad_softmax, softmax , grad_x, workspace, (uint8_t*)(tilingDatafromBin));

    WriteFile(path + "/consusion_softmax_grad_data/grad_x.bin", grad_x, softmaxByteSize);

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    int res = system("cd ./consusion_softmax_grad_data/ && python3 compare_data.py 'float'");
    system("rm -rf consusion_softmax_grad_data");
    free(path_);
    ASSERT_EQ(res, 0);
}

TEST_F(confusion_softmax_grad_test, test_case_float_ar_recompute)
{
    size_t softmaxByteSize = 16 * 2000 * sizeof(float);
    size_t tiling_data_size = sizeof(SoftmaxGradARTilingData);

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    SoftmaxGradARTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARTilingData*>(tiling);

    tilingDatafromBin->a = 16;
    tilingDatafromBin->r = 20000;
    tilingDatafromBin->ubFactor = 11104;
    tilingDatafromBin->ubFactorTail = 8896;
    tilingDatafromBin->aBlockFactor = 1;
    tilingDatafromBin->aLoopCountCeil = 2;
    tilingDatafromBin->basicBlockLoop = 1;
    tilingDatafromBin->mainFoldCount = 0;
    uint32_t blockDim = (tilingDatafromBin->a + tilingDatafromBin->aBlockFactor - 1) / tilingDatafromBin->aBlockFactor;

    system("chmod -R 755 ./consusion_softmax_grad_data/");

    system("cd ./consusion_softmax_grad_data/ && rm -rf ./*bin");
    system("cd ./consusion_softmax_grad_data/ && python3 gen_golden_data.py '[16, 20000]' 'float32' ");

    char* path_ = get_current_dir_name();
    std::string path(path_);
    ReadFile(path + "/consusion_softmax_grad_data/softmax.bin", softmaxByteSize, softmax, softmaxByteSize);
    ReadFile(path + "/consusion_softmax_grad_data/grad_softmax.bin", softmaxByteSize, grad_softmax, softmaxByteSize);
    ICPU_SET_TILING_KEY(2000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(consusion_softmax_grad, blockDim,  grad_softmax, softmax, grad_x, workspace, (uint8_t*)(tilingDatafromBin));

    WriteFile(path + "/consusion_softmax_grad_data/grad_x.bin", grad_x, softmaxByteSize);

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    int res = system("cd ./consusion_softmax_grad_data/ && python3 compare_data.py 'float'");
    system("rm -rf consusion_softmax_grad_data");
    free(path_);
    ASSERT_EQ(res, 0);
}