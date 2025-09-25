/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <unistd.h>
#include <array>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__

#include <iostream>
#include <string>

#include "tikicpulib.h"
#include "data_utils.h"
#include "transpose_batch_mat_mul_tiling_def.h"
#include "string.h"
#endif

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

using namespace std;

extern "C" __global__ __aicore__ void transpose_batch_mat_mul(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
                                            GM_ADDR offsetWGM, GM_ADDR cGM, GM_ADDR workspaceGM, GM_ADDR tilingGM);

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

TEST_F(transpose_batch_mat_mul_test, transpose_batch_mat_mul_test_1) {
    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    size_t shape_a = 2UL * 32UL * 12UL * sizeof(uint16_t);
    size_t shape_b = 2UL * 128UL * 12UL * sizeof(uint16_t);
    size_t shape_output = 2UL * 32UL * 128UL * sizeof(uint16_t);

    size_t sysWorkspaceSize = 20UL * 1024UL * 1024UL;
    size_t usrWorkspaceSize = 2UL * (32UL * 12UL + 128UL * 12UL) * sizeof(uint16_t);
    size_t allWorkspaceSize = usrWorkspaceSize + sysWorkspaceSize;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(allWorkspaceSize);
    size_t tilingSize = sizeof(BatchMatmulTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t *aGM = (uint8_t *)AscendC::GmAlloc(shape_a);
    uint8_t *bGM = (uint8_t *)AscendC::GmAlloc(shape_b);
    uint8_t *biasGM = nullptr;
    uint8_t *offsetWGM = nullptr;
    uint8_t *output = (uint8_t *)AscendC::GmAlloc(shape_output);
    uint8_t *contextGM = (uint8_t *)AscendC::GmAlloc(sizeof(HcclCombinOpParam));
    memset(aGM, 0, shape_a);
    memset(bGM, 0, shape_b);
    memset(output, 0, shape_output);

    system("cp -r ../../../../matmul/transpose_batch_mat_mul/tests/ut/op_kernel/transpose_batch_mat_mul_data ./");
    system("chmod -R 755 ./transpose_batch_mat_mul_data/");
    system("cd ./transpose_batch_mat_mul_data/ && rm -rf ./*bin");
    system("cd ./transpose_batch_mat_mul_data/ && python3 gen_data.py 2 32 12 128");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_a.bin", shape_a, aGM, shape_a);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_b.bin", shape_b, bGM, shape_b);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_output.bin", shape_output, output, shape_output);

    BatchMatmulTilingData *tiling_data = reinterpret_cast<BatchMatmulTilingData*>(tiling);
    tiling_data->matmulTiling.baseAN = 16;
    tiling_data->matmulTiling.baseAD = 16;
    tiling_data->matmulTiling.baseBN = 16;
    tiling_data->matmulTiling.baseBD = 16;
    tiling_data->matmulTiling.matmulTiling.usedCoreNum = 1;
    tiling_data->matmulTiling.matmulTiling.M = 32;
    tiling_data->matmulTiling.matmulTiling.N = 128;
    tiling_data->matmulTiling.matmulTiling.Ka = 12;
    tiling_data->matmulTiling.matmulTiling.Kb = 12;
    tiling_data->matmulTiling.matmulTiling.singleCoreM = 32;
    tiling_data->matmulTiling.matmulTiling.singleCoreN = 256;
    tiling_data->matmulTiling.matmulTiling.singleCoreK = 12;
    tiling_data->matmulTiling.matmulTiling.baseM = 32;
    tiling_data->matmulTiling.matmulTiling.baseN = 1024;
    tiling_data->matmulTiling.matmulTiling.baseK = 16;
    tiling_data->matmulTiling.matmulTiling.depthA1 = 256;
    tiling_data->matmulTiling.matmulTiling.depthB1 = 8;
    tiling_data->matmulTiling.matmulTiling.stepM = 1;
    tiling_data->matmulTiling.matmulTiling.stepN = 1;
    tiling_data->matmulTiling.matmulTiling.isBias = 0;
    tiling_data->matmulTiling.matmulTiling.transLength = 0;
    tiling_data->matmulTiling.matmulTiling.iterateOrder = 0;
    tiling_data->matmulTiling.matmulTiling.shareL1Size = 5120;
    tiling_data->matmulTiling.matmulTiling.shareL0CSize = 16384;
    tiling_data->matmulTiling.matmulTiling.shareUbSize = 0;
    tiling_data->matmulTiling.matmulTiling.batchM = 1;
    tiling_data->matmulTiling.matmulTiling.batchN = 1;
    tiling_data->matmulTiling.matmulTiling.singleBatchM = 1;
    tiling_data->matmulTiling.matmulTiling.singleBatchN = 1;
    tiling_data->matmulTiling.matmulTiling.stepKa = 128;
    tiling_data->matmulTiling.matmulTiling.stepKb = 4;
    tiling_data->matmulTiling.matmulTiling.depthAL1CacheUB = 0;
    tiling_data->matmulTiling.matmulTiling.depthBL1CacheUB = 0;
    tiling_data->matmulTiling.matmulTiling.dbL0A = 2;
    tiling_data->matmulTiling.matmulTiling.dbL0B = 2;
    tiling_data->matmulTiling.matmulTiling.dbL0C = 1;
    tiling_data->matmulTiling.matmulRunInfo.transA = 213;
    tiling_data->matmulTiling.matmulRunInfo.transB = 1;
    tiling_data->matmulTiling.matmulRunInfo.nd2nzA = 1;
    tiling_data->matmulTiling.matmulRunInfo.nd2nzB = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.mTileCntL2 = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.nTileCntL2 = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.mTileBlock = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.nTileBlock = 11;
    tiling_data->multiBatchInfo.batchUsedCoreNum = 24;
    tiling_data->multiBatchInfo.aBatchDimAll = 2;
    tiling_data->multiBatchInfo.bBatchDimAll = 2;
    tiling_data->multiBatchInfo.cBatchDimAll = 2;
    tiling_data->multiBatchInfo.aBatchDim0 = 1;
    tiling_data->multiBatchInfo.bBatchDim0 = 1;
    tiling_data->multiBatchInfo.cBatchDim0 = 1;
    tiling_data->multiBatchInfo.aBatchDim1 = 1;
    tiling_data->multiBatchInfo.bBatchDim1 = 1;
    tiling_data->multiBatchInfo.cBatchDim1 = 1;
    tiling_data->multiBatchInfo.aBatchDim2 = 1;
    tiling_data->multiBatchInfo.bBatchDim2 = 1;
    tiling_data->multiBatchInfo.cBatchDim2 = 1;
    tiling_data->multiBatchInfo.aBatchDim3 = 2;
    tiling_data->multiBatchInfo.bBatchDim3 = 2;
    tiling_data->multiBatchInfo.cBatchDim3 = 2;
    tiling_data->multiBatchInfo.iterBatch = 102;
    ICPU_SET_TILING_KEY(10000000000000001000UL);
    ICPU_RUN_KF(transpose_batch_mat_mul, 24, aGM, bGM, nullptr, contextGM, output, workspace, tiling);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)aGM);
    AscendC::GmFree((void*)bGM);
    AscendC::GmFree((void*)output);
    free(path_);
}

TEST_F(transpose_batch_mat_mul_test, transpose_batch_mat_mul_test_2) {
    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    size_t shape_a = 2UL * 32UL * 12UL * sizeof(uint16_t);
    size_t shape_b = 2UL * 128UL * 12UL * sizeof(uint16_t);
    size_t shape_output = 2UL * 32UL * 128UL * sizeof(uint16_t);

    size_t sysWorkspaceSize = 20UL * 1024UL * 1024UL;
    size_t usrWorkspaceSize = 2UL * (32UL * 12UL + 128UL * 12UL) * sizeof(uint16_t);
    size_t allWorkspaceSize = usrWorkspaceSize + sysWorkspaceSize;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(allWorkspaceSize);
    size_t tilingSize = sizeof(BatchMatmulTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t *aGM = (uint8_t *)AscendC::GmAlloc(shape_a);
    uint8_t *bGM = (uint8_t *)AscendC::GmAlloc(shape_b);
    uint8_t *biasGM = nullptr;
    uint8_t *offsetWGM = nullptr;
    uint8_t *output = (uint8_t *)AscendC::GmAlloc(shape_output);
    uint8_t *contextGM = (uint8_t *)AscendC::GmAlloc(sizeof(HcclCombinOpParam));
    memset(aGM, 0, shape_a);
    memset(bGM, 0, shape_b);
    memset(output, 0, shape_output);

    system("cp -r ../../../../matmul/transpose_batch_mat_mul/tests/ut/op_kernel/transpose_batch_mat_mul_data ./");
    system("chmod -R 755 ./transpose_batch_mat_mul_data/");
    system("cd ./transpose_batch_mat_mul_data/ && rm -rf ./*bin");
    system("cd ./transpose_batch_mat_mul_data/ && python3 gen_data.py 2 32 12 128");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_a.bin", shape_a, aGM, shape_a);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_b.bin", shape_b, bGM, shape_b);
    ReadFile(path + "/transpose_batch_mat_mul_data/shape_output.bin", shape_output, output, shape_output);

    BatchMatmulTilingData *tiling_data = reinterpret_cast<BatchMatmulTilingData*>(tiling);
    tiling_data->matmulTiling.baseAN = 16;
    tiling_data->matmulTiling.baseAD = 16;
    tiling_data->matmulTiling.baseBN = 16;
    tiling_data->matmulTiling.baseBD = 16;
    tiling_data->matmulTiling.matmulTiling.usedCoreNum = 1;
    tiling_data->matmulTiling.matmulTiling.M = 32;
    tiling_data->matmulTiling.matmulTiling.N = 128;
    tiling_data->matmulTiling.matmulTiling.Ka = 12;
    tiling_data->matmulTiling.matmulTiling.Kb = 12;
    tiling_data->matmulTiling.matmulTiling.singleCoreM = 32;
    tiling_data->matmulTiling.matmulTiling.singleCoreN = 256;
    tiling_data->matmulTiling.matmulTiling.singleCoreK = 12;
    tiling_data->matmulTiling.matmulTiling.baseM = 32;
    tiling_data->matmulTiling.matmulTiling.baseN = 1024;
    tiling_data->matmulTiling.matmulTiling.baseK = 16;
    tiling_data->matmulTiling.matmulTiling.depthA1 = 256;
    tiling_data->matmulTiling.matmulTiling.depthB1 = 8;
    tiling_data->matmulTiling.matmulTiling.stepM = 1;
    tiling_data->matmulTiling.matmulTiling.stepN = 1;
    tiling_data->matmulTiling.matmulTiling.isBias = 0;
    tiling_data->matmulTiling.matmulTiling.transLength = 0;
    tiling_data->matmulTiling.matmulTiling.iterateOrder = 0;
    tiling_data->matmulTiling.matmulTiling.shareL1Size = 5120;
    tiling_data->matmulTiling.matmulTiling.shareL0CSize = 16384;
    tiling_data->matmulTiling.matmulTiling.shareUbSize = 0;
    tiling_data->matmulTiling.matmulTiling.batchM = 1;
    tiling_data->matmulTiling.matmulTiling.batchN = 1;
    tiling_data->matmulTiling.matmulTiling.singleBatchM = 1;
    tiling_data->matmulTiling.matmulTiling.singleBatchN = 1;
    tiling_data->matmulTiling.matmulTiling.stepKa = 128;
    tiling_data->matmulTiling.matmulTiling.stepKb = 4;
    tiling_data->matmulTiling.matmulTiling.depthAL1CacheUB = 0;
    tiling_data->matmulTiling.matmulTiling.depthBL1CacheUB = 0;
    tiling_data->matmulTiling.matmulTiling.dbL0A = 2;
    tiling_data->matmulTiling.matmulTiling.dbL0B = 2;
    tiling_data->matmulTiling.matmulTiling.dbL0C = 1;
    tiling_data->matmulTiling.matmulRunInfo.transA = 123;
    tiling_data->matmulTiling.matmulRunInfo.transB = 1;
    tiling_data->matmulTiling.matmulRunInfo.nd2nzA = 1;
    tiling_data->matmulTiling.matmulRunInfo.nd2nzB = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.mTileCntL2 = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.nTileCntL2 = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.mTileBlock = 1;
    tiling_data->matmulTiling.tileL2cacheTiling.nTileBlock = 11;
    tiling_data->multiBatchInfo.batchUsedCoreNum = 24;
    tiling_data->multiBatchInfo.aBatchDimAll = 2;
    tiling_data->multiBatchInfo.bBatchDimAll = 2;
    tiling_data->multiBatchInfo.cBatchDimAll = 2;
    tiling_data->multiBatchInfo.aBatchDim0 = 1;
    tiling_data->multiBatchInfo.bBatchDim0 = 1;
    tiling_data->multiBatchInfo.cBatchDim0 = 1;
    tiling_data->multiBatchInfo.aBatchDim1 = 1;
    tiling_data->multiBatchInfo.bBatchDim1 = 1;
    tiling_data->multiBatchInfo.cBatchDim1 = 1;
    tiling_data->multiBatchInfo.aBatchDim2 = 1;
    tiling_data->multiBatchInfo.bBatchDim2 = 1;
    tiling_data->multiBatchInfo.cBatchDim2 = 1;
    tiling_data->multiBatchInfo.aBatchDim3 = 2;
    tiling_data->multiBatchInfo.bBatchDim3 = 2;
    tiling_data->multiBatchInfo.cBatchDim3 = 2;
    tiling_data->multiBatchInfo.iterBatch = 102;
    ICPU_SET_TILING_KEY(10000000000000001000UL);
    ICPU_RUN_KF(transpose_batch_mat_mul, 24, aGM, bGM, nullptr, contextGM, output, workspace, tiling);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)aGM);
    AscendC::GmFree((void*)bGM);
    AscendC::GmFree((void*)output);
    free(path_);
}
