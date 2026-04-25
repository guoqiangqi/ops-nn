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
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "glu_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void glu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class glu_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "glu_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "glu_test TearDown\n" << endl;
    }
};

TEST_F(glu_test, test_glu_case_1)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP32

    size_t inputByteSize = 24 * 2 * 1 * sizeof(float);
    size_t outputByteSize = 24 * 1 * 1 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 24 2 1 1 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    tilingDatafromBin->group = 6144;
    tilingDatafromBin->loopNum = 0;
    tilingDatafromBin->tailLoopNum = 0;
    tilingDatafromBin->nLastTailGroup = 1;
    tilingDatafromBin->lastTailGroup = 0;
    tilingDatafromBin->splitSize = 1;
    tilingDatafromBin->realCoreNum = 24;
    tilingDatafromBin->numPerCore = 1;
    tilingDatafromBin->tilingKey = 1;
    tilingDatafromBin->blockSize = 8;
    tilingDatafromBin->ny = 1;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

TEST_F(glu_test, test_glu_case_2)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP32

    size_t inputByteSize = 1 * 80 * 2560 * sizeof(float);
    size_t outputByteSize = 1 * 80 * 1280 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 80 2560 2 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    tilingDatafromBin->group = 6;
    tilingDatafromBin->loopNum = 0;
    tilingDatafromBin->tailLoopNum = 0;
    tilingDatafromBin->nLastTailGroup = 2;
    tilingDatafromBin->lastTailGroup = 0;
    tilingDatafromBin->splitSize = 1280;
    tilingDatafromBin->realCoreNum = 40;
    tilingDatafromBin->numPerCore = 2;
    tilingDatafromBin->tilingKey = 2;
    tilingDatafromBin->blockSize = 8;
    tilingDatafromBin->ny = 1280;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

TEST_F(glu_test, test_glu_case_3)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP32

    size_t inputByteSize = 1 * 8 * 2560 * sizeof(float);
    size_t outputByteSize = 1 * 4 * 2560 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 8 2560 1 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    tilingDatafromBin->group = 1;
    tilingDatafromBin->loopNum = 2;
    tilingDatafromBin->tailLoopNum = 2048;
    tilingDatafromBin->nLastTailGroup = 0;
    tilingDatafromBin->lastTailGroup = 0;
    tilingDatafromBin->splitSize = 8192;
    tilingDatafromBin->realCoreNum = 40;
    tilingDatafromBin->numPerCore = 0;
    tilingDatafromBin->tilingKey = 3;
    tilingDatafromBin->blockSize = 8;
    tilingDatafromBin->ny = 10240;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(3);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}
// Test 4: SINGLESHAPE - FP16
TEST_F(glu_test, test_case_4_fp16_single_shape)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP16

    size_t inputByteSize = 24 * 2 * 1 * sizeof(half);
    size_t outputByteSize = 24 * 1 * 1 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 24;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 24 2 1 1 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 6144;
    tilingData->loopNum = 0;
    tilingData->tailLoopNum = 0;
    tilingData->nLastTailGroup = 1;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 1;
    tilingData->realCoreNum = 24;
    tilingData->numPerCore = 1;
    tilingData->tilingKey = 1;
    tilingData->blockSize = 16;  // FP16 blockSize
    tilingData->ny = 1;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// Test 5: SINGLESHAPE - BF16
TEST_F(glu_test, test_case_5_bf16_single_shape)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_BF16

    size_t inputByteSize = 24 * 2 * 1 * 2;  // BF16 = 2 bytes
    size_t outputByteSize = 24 * 1 * 1 * 2;
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 24;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 24 2 1 1 bfloat16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 6144;
    tilingData->loopNum = 0;
    tilingData->tailLoopNum = 0;
    tilingData->nLastTailGroup = 1;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 1;
    tilingData->realCoreNum = 24;
    tilingData->numPerCore = 1;
    tilingData->tilingKey = 1;
    tilingData->blockSize = 16;  // BF16 blockSize
    tilingData->ny = 1;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'bfloat16'");
    free(path_);
}

// Test 6: SMALLSHAPE - FP16 aligned (ny%16==0)
TEST_F(glu_test, test_case_6_fp16_small_aligned)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP16

    size_t inputByteSize = 1 * 80 * 2560 * sizeof(half);
    size_t outputByteSize = 1 * 80 * 1280 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 80 2560 2 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 6;
    tilingData->loopNum = 0;
    tilingData->tailLoopNum = 0;
    tilingData->nLastTailGroup = 2;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 1280;
    tilingData->realCoreNum = 40;
    tilingData->numPerCore = 2;
    tilingData->tilingKey = 2;
    tilingData->blockSize = 16;
    tilingData->ny = 1280;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// Test 7: SMALLSHAPE - FP16 non-aligned (ny%16!=0)
TEST_F(glu_test, test_case_7_fp16_small_non_aligned)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP16

    size_t inputByteSize = 1 * 32 * 100 * sizeof(half);
    size_t outputByteSize = 1 * 32 * 50 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 8;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 32 100 2 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 1;
    tilingData->loopNum = 1;
    tilingData->tailLoopNum = 0;
    tilingData->nLastTailGroup = 4;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 50;
    tilingData->realCoreNum = 8;
    tilingData->numPerCore = 4;
    tilingData->tilingKey = 2;
    tilingData->blockSize = 16;
    tilingData->ny = 50;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// Test 8: SMALLSHAPE - BF16 aligned
TEST_F(glu_test, test_case_8_bf16_small_aligned)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_BF16

    size_t inputByteSize = 1 * 80 * 2560 * 2;
    size_t outputByteSize = 1 * 80 * 1280 * 2;
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 80 2560 2 bfloat16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 6;
    tilingData->loopNum = 0;
    tilingData->tailLoopNum = 0;
    tilingData->nLastTailGroup = 2;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 1280;
    tilingData->realCoreNum = 40;
    tilingData->numPerCore = 2;
    tilingData->tilingKey = 2;
    tilingData->blockSize = 16;
    tilingData->ny = 1280;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'bfloat16'");
    free(path_);
}

// Test 9: BIGSHAPE - FP16
TEST_F(glu_test, test_case_9_fp16_big_shape)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP16

    size_t inputByteSize = 1 * 8 * 2560 * sizeof(half);
    size_t outputByteSize = 1 * 4 * 2560 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 8 2560 1 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 1;
    tilingData->loopNum = 2;
    tilingData->tailLoopNum = 2048;
    tilingData->nLastTailGroup = 0;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 8192;
    tilingData->realCoreNum = 40;
    tilingData->numPerCore = 0;
    tilingData->tilingKey = 3;
    tilingData->blockSize = 16;
    tilingData->ny = 10240;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(3);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// Test 10: BIGSHAPE - BF16
TEST_F(glu_test, test_case_10_bf16_big_shape)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_BF16

    size_t inputByteSize = 1 * 8 * 2560 * 2;
    size_t outputByteSize = 1 * 4 * 2560 * 2;
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 8 2560 1 bfloat16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 1;
    tilingData->loopNum = 2;
    tilingData->tailLoopNum = 2048;
    tilingData->nLastTailGroup = 0;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 8192;
    tilingData->realCoreNum = 40;
    tilingData->numPerCore = 0;
    tilingData->tilingKey = 3;
    tilingData->blockSize = 16;
    tilingData->ny = 10240;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(3);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'bfloat16'");
    free(path_);
}

// Test 11: FP32 non-aligned (ny%8!=0) - SMALLSHAPE
TEST_F(glu_test, test_case_11_fp32_small_non_aligned)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP32

    size_t inputByteSize = 1 * 32 * 100 * sizeof(float);
    size_t outputByteSize = 1 * 32 * 50 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 8;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 1 32 100 2 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 1;
    tilingData->loopNum = 1;
    tilingData->tailLoopNum = 0;
    tilingData->nLastTailGroup = 4;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 50;
    tilingData->realCoreNum = 8;
    tilingData->numPerCore = 4;
    tilingData->tilingKey = 2;
    tilingData->blockSize = 8;
    tilingData->ny = 50;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

// Test 12: Tail handling scenario
TEST_F(glu_test, test_case_12_fp32_tail_handling)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP32

    size_t inputByteSize = 2 * 8192 * sizeof(float);
    size_t outputByteSize = 2 * 4096 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 8192 1 1 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 1;
    tilingData->loopNum = 1;
    tilingData->tailLoopNum = 256;
    tilingData->nLastTailGroup = 0;
    tilingData->lastTailGroup = 1;
    tilingData->splitSize = 4096;
    tilingData->realCoreNum = 40;
    tilingData->numPerCore = 0;
    tilingData->tilingKey = 3;
    tilingData->blockSize = 8;
    tilingData->ny = 4096;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(3);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

// Test 13: Minimum shape boundary - ny=1
TEST_F(glu_test, test_case_13_fp32_min_shape)
{
#undef DTYPE_INPUT
#define DTYPE_INPUT DT_FP32

    size_t inputByteSize = 2 * sizeof(float);
    size_t outputByteSize = 1 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024+40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 1 1 0 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingData = reinterpret_cast<GluTilingData*>(tiling);

    tilingData->group = 1;
    tilingData->loopNum = 0;
    tilingData->tailLoopNum = 0;
    tilingData->nLastTailGroup = 1;
    tilingData->lastTailGroup = 0;
    tilingData->splitSize = 1;
    tilingData->realCoreNum = 1;
    tilingData->numPerCore = 1;
    tilingData->tilingKey = 1;
    tilingData->blockSize = 8;
    tilingData->ny = 1;

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingData));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}