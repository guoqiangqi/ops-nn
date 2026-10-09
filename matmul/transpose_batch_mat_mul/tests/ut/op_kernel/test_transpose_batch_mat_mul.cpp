/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_transpose_batch_mat_mul.cpp
 * \brief Kernel UT for the Ascend950 TENSOR_LEVEL tensor API path.
 */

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
#include "transpose_batch_mat_mul_tiling_def.h"
#include "arch35/transpose_batch_mat_mul.cpp"
#endif

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

using namespace std;

class transpose_batch_mat_mul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "transpose_batch_mat_mul_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "transpose_batch_mat_mul_test TearDown\n" << endl; }
};

struct HcclCombinOpParam {
    uint64_t WorkSpace;
    uint64_t WorkSpaceSize;
    uint32_t rankId;
    uint32_t rankDim;
};

// TBMM TENSOR_LEVEL, M=32, Batch=1, K=128, N=128
TEST_F(transpose_batch_mat_mul_test, transpose_batch_mat_mul_tensor_level)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);

    int32_t M = 32;
    int32_t Batch = 1;
    int32_t K = 128;
    int32_t N = 128;

    size_t shape_a = Batch * M * K * sizeof(uint16_t);
    size_t shape_b = Batch * K * N * sizeof(uint16_t);
    size_t shape_output = Batch * M * N * sizeof(uint16_t);

    size_t sysWorkspaceSize = 20UL * 1024UL * 1024UL;
    size_t usrWorkspaceSize = shape_a + shape_b;
    size_t allWorkspaceSize = usrWorkspaceSize + sysWorkspaceSize;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(allWorkspaceSize);
    size_t tilingSize = sizeof(BatchMatMulV3TilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* aGM = (uint8_t*)AscendC::GmAlloc(shape_a);
    uint8_t* bGM = (uint8_t*)AscendC::GmAlloc(shape_b);
    uint8_t* biasGM = nullptr;
    uint8_t* scalesGM = nullptr;
    uint8_t* outputGM = (uint8_t*)AscendC::GmAlloc(shape_output);
    uint8_t* contextGM = (uint8_t*)AscendC::GmAlloc(sizeof(HcclCombinOpParam));

    memset(aGM, 0, shape_a);
    memset(bGM, 0, shape_b);
    memset(outputGM, 0, shape_output);

    system("cp -r ../../../../matmul/transpose_batch_mat_mul/tests/ut/op_kernel/transpose_batch_mat_mul_data ./");
    system("chmod -R 755 ./transpose_batch_mat_mul_data/");
    system("cd ./transpose_batch_mat_mul_data/ && rm -rf ./*bin");
    system("cd ./transpose_batch_mat_mul_data/ && python3 gen_data.py 1 32 128 128 0");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_a.bin", shape_a, aGM, shape_a);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_b.bin", shape_b, bGM, shape_b);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_output.bin", shape_output, outputGM, shape_output);

    BatchMatMulV3TilingData* tiling_data = reinterpret_cast<BatchMatMulV3TilingData*>(tiling);

    tiling_data->matMulTilingData.tCubeTiling.usedCoreNum = 1;
    tiling_data->matMulTilingData.tCubeTiling.M = M;
    tiling_data->matMulTilingData.tCubeTiling.N = N;
    tiling_data->matMulTilingData.tCubeTiling.Ka = K;
    tiling_data->matMulTilingData.tCubeTiling.Kb = K;
    tiling_data->matMulTilingData.tCubeTiling.singleCoreM = M;
    tiling_data->matMulTilingData.tCubeTiling.singleCoreN = N;
    tiling_data->matMulTilingData.tCubeTiling.singleCoreK = K;
    tiling_data->matMulTilingData.tCubeTiling.baseM = M;
    tiling_data->matMulTilingData.tCubeTiling.baseN = N;
    tiling_data->matMulTilingData.tCubeTiling.baseK = K;
    tiling_data->matMulTilingData.tCubeTiling.stepM = 1;
    tiling_data->matMulTilingData.tCubeTiling.stepN = 1;
    tiling_data->matMulTilingData.tCubeTiling.stepKa = 1;
    tiling_data->matMulTilingData.tCubeTiling.stepKb = 1;
    tiling_data->matMulTilingData.tCubeTiling.isBias = 0;
    tiling_data->matMulTilingData.tCubeTiling.dbL0C = 1;

    tiling_data->matMulTilingData.mTailCnt = 1;
    tiling_data->matMulTilingData.nTailCnt = 1;
    tiling_data->matMulTilingData.mBaseTailSplitCnt = 1;
    tiling_data->matMulTilingData.nBaseTailSplitCnt = 1;
    tiling_data->matMulTilingData.mTailMain = 0;
    tiling_data->matMulTilingData.nTailMain = 0;
    tiling_data->matMulTilingData.mmadParam = 0;

    tiling_data->aBatchDimAll = Batch;
    tiling_data->bBatchDimAll = Batch;
    tiling_data->cBatchDimAll = Batch;
    tiling_data->batchSplitFactor = 1;
    tiling_data->mL1 = M;
    tiling_data->nL1 = N;
    tiling_data->kL1 = K;
    tiling_data->l1BufferNum = 2;
    tiling_data->sliceM = 0;
    tiling_data->srcNdStride = 1;
    tiling_data->innerBatch = 1;

    auto transpose_batch_mat_mul_wrapper = [](GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR scales, GM_ADDR y,
                                              GM_ADDR ws, GM_ADDR tiling) {
        ::transpose_batch_mat_mul<TRANSPOSE_BATCH_MAT_MUL_PERM_X1_0_1_2, TRANSPOSE_BATCH_MAT_MUL_PERM_X2_0_1_2,
                                  TRANSPOSE_BATCH_MAT_MUL_BATCH_SPLIT_FALSE, TRANSPOSE_BATCH_MAT_MUL_TENSOR_LEVEL>(
            a, b, bias, scales, y, ws, tiling);
    };
    ICPU_RUN_KF(transpose_batch_mat_mul_wrapper, 1, aGM, bGM, nullptr, scalesGM, outputGM, workspace, tiling);

    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)aGM);
    AscendC::GmFree((void*)bGM);
    AscendC::GmFree((void*)outputGM);
    AscendC::GmFree((void*)contextGM);
    free(path_);
}
