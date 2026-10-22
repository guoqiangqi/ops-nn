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
 * \file test_transpose_quant_batch_mat_mul_hifp8_nz.cpp
 * \brief Kernel UT for the Ascend950 HIFP8 fixpipe-quant tensor API path with x2 = FRACTAL_NZ.
 */

#define DTYPE_X1 hifloat8_t
#define DTYPE_X2 hifloat8_t
#define DTYPE_X1_SCALE float
#define DTYPE_X2_SCALE uint64_t
#define DTYPE_Y half
#define FORMAT_FRACTAL_NZ 0x7FFFFFFF
#define FORMAT_X2 FORMAT_FRACTAL_NZ

#include <unistd.h>
#include <array>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#include "../transpose_quant_batch_mat_mul_tiling_def.h"
#include "arch35/transpose_quant_batch_mat_mul.cpp"
#endif

using namespace std;

class transpose_quant_batch_mat_mul_hifp8_nz_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "transpose_quant_batch_mat_mul_hifp8_nz_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "transpose_quant_batch_mat_mul_hifp8_nz_test TearDown\n" << endl; }
};

struct HcclCombinOpParam {
    uint64_t WorkSpace;
    uint64_t WorkSpaceSize;
    uint32_t rankId;
    uint32_t rankDim;
};

// HIFP8 TENSOR_LEVEL, AIC-only, x2 = FRACTAL_NZ (M=64, Batch=1, K=128, N=96, perm_x2=[0,1,2])
TEST_F(transpose_quant_batch_mat_mul_hifp8_nz_test, transpose_quant_batch_mat_mul_hifp8_nz_tensor_level)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    int32_t M = 64;
    int32_t Batch = 1;
    int32_t K = 128;
    int32_t N = 96;

    size_t shape_x1 = M * Batch * K * sizeof(uint8_t);
    // x2 为 FRACTAL_NZ 存储，按 K0=16、N0=32 分形补齐
    size_t shape_x2 = Batch * ((K + 15) / 16 * 16) * ((N + 31) / 32 * 32) * sizeof(uint8_t);
    size_t shape_x1_scale = sizeof(float);
    size_t shape_x2_scale = N * sizeof(uint64_t);
    size_t shape_output = M * Batch * N * sizeof(uint16_t);

    size_t sysWorkspaceSize = 20UL * 1024UL * 1024UL;
    size_t usrWorkspaceSize = shape_x1 + shape_x2;
    size_t allWorkspaceSize = usrWorkspaceSize + sysWorkspaceSize;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(allWorkspaceSize);
    size_t tilingSize = sizeof(BatchMatMulV3TilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* x1GM = (uint8_t*)AscendC::GmAlloc(shape_x1);
    uint8_t* x2GM = (uint8_t*)AscendC::GmAlloc(shape_x2);
    uint8_t* x1_scaleGM = (uint8_t*)AscendC::GmAlloc(shape_x1_scale);
    uint8_t* x2_scaleGM = (uint8_t*)AscendC::GmAlloc(shape_x2_scale);
    uint8_t* outputGM = (uint8_t*)AscendC::GmAlloc(shape_output);
    uint8_t* contextGM = (uint8_t*)AscendC::GmAlloc(sizeof(HcclCombinOpParam));

    memset(x1GM, 0, shape_x1);
    memset(x2GM, 0, shape_x2);
    memset(x1_scaleGM, 0, shape_x1_scale);
    memset(x2_scaleGM, 0, shape_x2_scale);
    memset(outputGM, 0, shape_output);

    system("cp -r "
           "../../../../matmul/transpose_quant_batch_mat_mul/tests/ut/op_kernel/transpose_quant_batch_mat_mul_data ./");
    system("chmod -R 755 ./transpose_quant_batch_mat_mul_data/");
    system("cd ./transpose_quant_batch_mat_mul_data/ && rm -rf ./*bin");
    system("cd ./transpose_quant_batch_mat_mul_data/ && python3 gen_data.py 64 1 128 96 1,0,2 0,1,2 1,0,2 0");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/transpose_quant_batch_mat_mul_data/shape_x1.bin", shape_x1, x1GM, shape_x1);
    ReadFile(path + "/transpose_quant_batch_mat_mul_data/shape_x2.bin", shape_x2, x2GM, shape_x2);
    ReadFile(path + "/transpose_quant_batch_mat_mul_data/shape_output.bin", shape_output, outputGM, shape_output);

    // Golden tiling data produced by the host tiling for this shape
    // (see WeightNzHifp8Success_0 in tests/ut/op_host/test_transpose_quant_batch_mat_mul_tiling.cpp).
    static const int32_t goldenTilingData[] = {
        32, 64, 96, 128, 128, 256, 256, 128, 256, 256, 128, 2,  2,   1,        1,   0, 0, 0, 0, 20480, 24576, 0, 1,
        1,  1,  1,  1,   1,   0,   0,   2,   2,   1,   0,   0,  0,   0,        0,   0, 0, 0, 0, 0,     0,     0, 0,
        0,  0,  0,  0,   1,   1,   1,   1,   1,   0,   0,   0,  4,   0,        1,   1, 1, 1, 1, 1,     1,     1, 1,
        1,  1,  1,  1,   1,   1,   1,   0,   1,   1,   64,  96, 128, 16843264, 256, 1, 0, 1, 1, 4,     4,     1,
    };
    memset(tiling, 0, tilingSize);
    memcpy(tiling, goldenTilingData, sizeof(goldenTilingData));

    auto transpose_quant_batch_mat_mul_hifp8_nz_wrapper = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                             GM_ADDR x2_scale, GM_ADDR y, GM_ADDR workspace,
                                                             GM_ADDR tiling) {
        ::transpose_quant_batch_mat_mul<
            TRANSPOSE_QUANT_BATCH_MAT_MUL_PERM_X1_1_0_2, TRANSPOSE_QUANT_BATCH_MAT_MUL_PERM_X2_0_1_2,
            TRANSPOSE_QUANT_BATCH_MAT_MUL_BATCH_SPLIT_FALSE, TRANSPOSE_QUANT_BATCH_MAT_MUL_HIFP8,
            TRANSPOSE_QUANT_BATCH_MAT_MUL_TENSOR_LEVEL>(x1, x2, bias, x1_scale, x2_scale, y, workspace, tiling);
    };
    ICPU_RUN_KF(transpose_quant_batch_mat_mul_hifp8_nz_wrapper, 4, x1GM, x2GM, nullptr, x1_scaleGM, x2_scaleGM,
                outputGM, workspace, tiling);

    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)x1GM);
    AscendC::GmFree((void*)x2GM);
    AscendC::GmFree((void*)x1_scaleGM);
    AscendC::GmFree((void*)x2_scaleGM);
    AscendC::GmFree((void*)outputGM);
    AscendC::GmFree((void*)contextGM);
    free(path_);
}

// HIFP8 TENSOR_LEVEL with x2 = FRACTAL_NZ, perm_x2=[0,2,1], x1_scale omitted (M=64, Batch=2, K=128, N=96)
TEST_F(transpose_quant_batch_mat_mul_hifp8_nz_test, transpose_quant_batch_mat_mul_hifp8_nz_perm_x2_0_2_1)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    int32_t M = 64;
    int32_t Batch = 2;
    int32_t K = 128;
    int32_t N = 96;

    size_t shape_x1 = M * Batch * K * sizeof(uint8_t);
    // x2 为 FRACTAL_NZ 存储，按 K0=16、N0=32 分形补齐
    size_t shape_x2 = Batch * ((K + 15) / 16 * 16) * ((N + 31) / 32 * 32) * sizeof(uint8_t);
    size_t shape_x2_scale = N * sizeof(uint64_t);
    size_t shape_output = M * Batch * N * sizeof(uint16_t);

    size_t sysWorkspaceSize = 20UL * 1024UL * 1024UL;
    size_t usrWorkspaceSize = shape_x1 + shape_x2;
    size_t allWorkspaceSize = usrWorkspaceSize + sysWorkspaceSize;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(allWorkspaceSize);
    size_t tilingSize = sizeof(BatchMatMulV3TilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* x1GM = (uint8_t*)AscendC::GmAlloc(shape_x1);
    uint8_t* x2GM = (uint8_t*)AscendC::GmAlloc(shape_x2);
    uint8_t* x2_scaleGM = (uint8_t*)AscendC::GmAlloc(shape_x2_scale);
    uint8_t* outputGM = (uint8_t*)AscendC::GmAlloc(shape_output);
    uint8_t* contextGM = (uint8_t*)AscendC::GmAlloc(sizeof(HcclCombinOpParam));

    memset(x1GM, 0, shape_x1);
    memset(x2GM, 0, shape_x2);
    memset(x2_scaleGM, 0, shape_x2_scale);
    memset(outputGM, 0, shape_output);

    system("cp -r "
           "../../../../matmul/transpose_quant_batch_mat_mul/tests/ut/op_kernel/transpose_quant_batch_mat_mul_data ./");
    system("chmod -R 755 ./transpose_quant_batch_mat_mul_data/");
    system("cd ./transpose_quant_batch_mat_mul_data/ && rm -rf ./*bin");
    system("cd ./transpose_quant_batch_mat_mul_data/ && python3 gen_data.py 64 2 128 96 1,0,2 0,2,1 1,0,2 0");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/transpose_quant_batch_mat_mul_data/shape_x1.bin", shape_x1, x1GM, shape_x1);
    ReadFile(path + "/transpose_quant_batch_mat_mul_data/shape_x2.bin", shape_x2, x2GM, shape_x2);
    ReadFile(path + "/transpose_quant_batch_mat_mul_data/shape_output.bin", shape_output, outputGM, shape_output);

    // Golden tiling data produced by the host tiling for this shape
    // (see WeightNzHifp8X1ScaleNullSuccess in tests/ut/op_host/test_transpose_quant_batch_mat_mul_tiling.cpp).
    static const int32_t goldenTilingData[] = {
        32, 64, 96, 128, 128, 256, 256, 128, 256, 256, 128, 2,  2,   1,        1,   0, 0, 0, 0, 20480, 24576, 0, 1,
        1,  1,  1,  1,   1,   0,   0,   2,   2,   1,   0,   0,  0,   0,        0,   0, 0, 0, 0, 0,     0,     0, 0,
        0,  0,  0,  0,   1,   1,   1,   1,   1,   0,   0,   0,  4,   0,        2,   2, 2, 1, 1, 1,     1,     1, 1,
        1,  1,  1,  1,   2,   2,   2,   0,   1,   1,   64,  96, 128, 16843264, 256, 1, 0, 1, 1, 4,     4,     1,
    };
    memset(tiling, 0, tilingSize);
    memcpy(tiling, goldenTilingData, sizeof(goldenTilingData));

    auto transpose_quant_batch_mat_mul_hifp8_nz_wrapper = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                             GM_ADDR x2_scale, GM_ADDR y, GM_ADDR workspace,
                                                             GM_ADDR tiling) {
        ::transpose_quant_batch_mat_mul<
            TRANSPOSE_QUANT_BATCH_MAT_MUL_PERM_X1_1_0_2, TRANSPOSE_QUANT_BATCH_MAT_MUL_PERM_X2_0_2_1,
            TRANSPOSE_QUANT_BATCH_MAT_MUL_BATCH_SPLIT_FALSE, TRANSPOSE_QUANT_BATCH_MAT_MUL_HIFP8,
            TRANSPOSE_QUANT_BATCH_MAT_MUL_TENSOR_LEVEL>(x1, x2, bias, x1_scale, x2_scale, y, workspace, tiling);
    };
    ICPU_RUN_KF(transpose_quant_batch_mat_mul_hifp8_nz_wrapper, 4, x1GM, x2GM, nullptr, nullptr, x2_scaleGM, outputGM,
                workspace, tiling);

    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)x1GM);
    AscendC::GmFree((void*)x2GM);
    AscendC::GmFree((void*)x2_scaleGM);
    AscendC::GmFree((void*)outputGM);
    AscendC::GmFree((void*)contextGM);
    free(path_);
}
