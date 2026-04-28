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
 * \file test_sync_batch_norm_backward_reduce_apt.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <sstream>
#include <string>
#include "gtest/gtest.h"
#include "sync_batch_norm_backward_reduce_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "register/op_def_registry.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void sync_batch_norm_backward_reduce(
    GM_ADDR sumDy, GM_ADDR sumDyDxPad, GM_ADDR mean, GM_ADDR invertStd, GM_ADDR sumDyXmu, GM_ADDR y, GM_ADDR workspace,
    GM_ADDR tiling);

class sync_batch_norm_backward_reduce_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "sync_batch_norm_backward_reduce_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "sync_batch_norm_backward_reduce_test TearDown\n" << endl;
    }
};

std::string Shape2Str(const std::vector<int64_t>& shape)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        oss << shape[i];
        if (i != shape.size() - 1) {
            oss << ",";
        }
    }
    oss << "]";
    return oss.str();
}

static inline int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void ExcuteTestCase(
    const std::vector<int64_t>& inputShape, const std::string& dtype, uint64_t tilingKey, uint32_t blockNum,
    uint8_t* tiling)
{
    uint32_t typeSize = 4;
    if (dtype != "float") {
        typeSize = 2;
    }

    size_t inputFileSize = GetShapeSize(inputShape) * typeSize;
    size_t workspaceFileSize = 16 * 1024 * 1024;

    uint8_t* sumDy = (uint8_t*)AscendC::GmAlloc((inputFileSize + 31) / 32 * 32);
    uint8_t* sumDyDxPad = (uint8_t*)AscendC::GmAlloc((inputFileSize + 31) / 32 * 32);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc((inputFileSize + 31) / 32 * 32);
    uint8_t* invertStd = (uint8_t*)AscendC::GmAlloc((inputFileSize + 31) / 32 * 32);
    uint8_t* sumDyXmu = (uint8_t*)AscendC::GmAlloc((inputFileSize + 31) / 32 * 32);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc((inputFileSize + 31) / 32 * 32);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(
        sync_batch_norm_backward_reduce, blockNum, sumDy, sumDyDxPad, mean, invertStd, sumDyXmu, y, workspace, tiling);

    AscendC::GmFree(sumDy);
    AscendC::GmFree(sumDyDxPad);
    AscendC::GmFree(mean);
    AscendC::GmFree(invertStd);
    AscendC::GmFree(sumDyXmu);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(sync_batch_norm_backward_reduce_test, test_float32_basic)
{
    std::vector<int64_t> inputShape = {32, 2};
    std::string dtype = "float";
    uint64_t tilingKey = 0;
    uint32_t blockNum = 1;
    size_t tilingSize = sizeof(SyncBatchNormBackwardReduceTilingDataDef);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    SyncBatchNormBackwardReduceTilingDataDef* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormBackwardReduceTilingDataDef*>(tiling);

    tilingDatafromBin->dim0 = 64;
    tilingDatafromBin->coreNum = 1;
    tilingDatafromBin->ubFormer = 64;
    tilingDatafromBin->blockFormer = 64;
    tilingDatafromBin->blockNum = 1;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 0;
    tilingDatafromBin->ubTailOfFormerBlock = 0;
    tilingDatafromBin->ubTailOfTailBlock = 0;
    tilingDatafromBin->elemNum = 64;
    tilingDatafromBin->scheMode = 0;

    ExcuteTestCase(inputShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(sync_batch_norm_backward_reduce_test, test_float32_multi_core)
{
    std::vector<int64_t> inputShape = {128, 4};
    std::string dtype = "float";
    uint64_t tilingKey = 0;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(SyncBatchNormBackwardReduceTilingDataDef);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    SyncBatchNormBackwardReduceTilingDataDef* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormBackwardReduceTilingDataDef*>(tiling);

    tilingDatafromBin->dim0 = 512;
    tilingDatafromBin->coreNum = 2;
    tilingDatafromBin->ubFormer = 256;
    tilingDatafromBin->blockFormer = 256;
    tilingDatafromBin->blockNum = 2;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubTailOfFormerBlock = 0;
    tilingDatafromBin->ubTailOfTailBlock = 0;
    tilingDatafromBin->elemNum = 512;
    tilingDatafromBin->scheMode = 0;

    ExcuteTestCase(inputShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(sync_batch_norm_backward_reduce_test, test_float16_basic)
{
    std::vector<int64_t> inputShape = {16, 8};
    std::string dtype = "float16";
    uint64_t tilingKey = 0;
    uint32_t blockNum = 1;
    size_t tilingSize = sizeof(SyncBatchNormBackwardReduceTilingDataDef);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    SyncBatchNormBackwardReduceTilingDataDef* tilingDatafromBin =
        reinterpret_cast<SyncBatchNormBackwardReduceTilingDataDef*>(tiling);

    tilingDatafromBin->dim0 = 128;
    tilingDatafromBin->coreNum = 1;
    tilingDatafromBin->ubFormer = 128;
    tilingDatafromBin->blockFormer = 128;
    tilingDatafromBin->blockNum = 1;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 0;
    tilingDatafromBin->ubTailOfFormerBlock = 0;
    tilingDatafromBin->ubTailOfTailBlock = 0;
    tilingDatafromBin->elemNum = 128;
    tilingDatafromBin->scheMode = 0;

    ExcuteTestCase(inputShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}