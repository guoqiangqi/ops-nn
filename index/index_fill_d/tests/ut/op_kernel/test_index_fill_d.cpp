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
 * \file test_index_fill_d.cpp
 * \brief
 */

#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "index_fill_d_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void index_fill_d(
    GM_ADDR x, GM_ADDR assist1, GM_ADDR assist2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class index_fill_d_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "index_fill_d_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "index_fill_d_test TearDown\n" << endl; }
};

// TILING_KEY_COMMON = 200, dataType = float, single core
TEST_F(index_fill_d_test, test_tiling_key_common_single_core)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int64_t kDataSize = 1024;
    const int64_t kUbFactor = 256;
    const int64_t kCoreNum = 1;

    size_t dataBytes = kDataSize * sizeof(float);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(IndexFillDTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist1GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist2GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(dataBytes);

    memset(xGM, 0, dataBytes);
    memset(assist1GM, 0, dataBytes);
    memset(assist2GM, 0, dataBytes);
    memset(yGM, 0, dataBytes);

    IndexFillDTilingData* tilingData = reinterpret_cast<IndexFillDTilingData*>(tiling);
    tilingData->normalCoreData = kDataSize;
    tilingData->tailCoreData = 0;
    tilingData->ubFactor = kUbFactor;  // 256 elements per chunk
    tilingData->tailUbFactor = kUbFactor;
    tilingData->tailCoreTailUbFactor = kUbFactor;
    tilingData->normalCoreLoop = kDataSize / kUbFactor;  // 1024/256 = 4
    tilingData->tailCoreLoop = 0;

    ICPU_SET_TILING_KEY(TILING_KEY_COMMON);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_fill_d, kCoreNum, xGM, assist1GM, assist2GM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(assist2GM);
    AscendC::GmFree(assist1GM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// TILING_KEY_COMMON = 200, dataType = float, multi-core
TEST_F(index_fill_d_test, test_tiling_key_common_multi_core)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int64_t kTotalData = 4096;
    const int64_t kCoreNum = 4;
    const int64_t kUbFactor = 128;
    const int64_t kNormalCoreData = kTotalData / kCoreNum;  // 1024 per core
    const int64_t kNormalCoreLoop = kNormalCoreData / kUbFactor;  // 8

    size_t dataBytes = kTotalData * sizeof(float);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(IndexFillDTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist1GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist2GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(dataBytes);

    memset(xGM, 0, dataBytes);
    memset(assist1GM, 0, dataBytes);
    memset(assist2GM, 0, dataBytes);
    memset(yGM, 0, dataBytes);

    IndexFillDTilingData* tilingData = reinterpret_cast<IndexFillDTilingData*>(tiling);
    tilingData->normalCoreData = kNormalCoreData;
    tilingData->tailCoreData = 0;
    tilingData->ubFactor = kUbFactor;
    tilingData->tailUbFactor = kUbFactor;
    tilingData->tailCoreTailUbFactor = kUbFactor;
    tilingData->normalCoreLoop = kNormalCoreLoop;
    tilingData->tailCoreLoop = 0;

    ICPU_SET_TILING_KEY(TILING_KEY_COMMON);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_fill_d, kCoreNum, xGM, assist1GM, assist2GM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(assist2GM);
    AscendC::GmFree(assist1GM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// TILING_KEY_COMMON = 200, dataType = float, with tail core
TEST_F(index_fill_d_test, test_tiling_key_common_with_tail)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int64_t kTotalData = 5000;
    const int64_t kCoreNum = 4;
    const int64_t kUbFactor = 128;
    const int64_t kNormalCoreData = kTotalData / kCoreNum;  // 1250
    const int64_t kTailCoreData = kTotalData - kNormalCoreData * (kCoreNum - 1);  // 5000 - 1250*3 = 1250
    const int64_t kNormalCoreLoop = kNormalCoreData / kUbFactor;  // 9
    const int64_t kTailCoreLoop = kTailCoreData / kUbFactor;  // 9
    const int64_t kTailUbFactor = kNormalCoreData % kUbFactor;  // 1250 % 128 = 98
    const int64_t kTailCoreTailUbFactor = kTailCoreData % kUbFactor;  // 1250 % 128 = 98

    size_t dataBytes = kTotalData * sizeof(float);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(IndexFillDTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist1GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist2GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(dataBytes);

    memset(xGM, 0, dataBytes);
    memset(assist1GM, 0, dataBytes);
    memset(assist2GM, 0, dataBytes);
    memset(yGM, 0, dataBytes);

    IndexFillDTilingData* tilingData = reinterpret_cast<IndexFillDTilingData*>(tiling);
    tilingData->normalCoreData = kNormalCoreData;
    tilingData->tailCoreData = kTailCoreData;
    tilingData->ubFactor = kUbFactor;
    tilingData->tailUbFactor = kTailUbFactor;
    tilingData->tailCoreTailUbFactor = kTailCoreTailUbFactor;
    tilingData->normalCoreLoop = kNormalCoreLoop;
    tilingData->tailCoreLoop = kTailCoreLoop;

    ICPU_SET_TILING_KEY(TILING_KEY_COMMON);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_fill_d, kCoreNum, xGM, assist1GM, assist2GM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(assist2GM);
    AscendC::GmFree(assist1GM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// TILING_KEY_BOOL = 101, dataType = int8_t (for bool handling)
TEST_F(index_fill_d_test, test_tiling_key_bool)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int64_t kDataSize = 512;
    const int64_t kUbFactor = 128;
    const int64_t kCoreNum = 1;

    size_t dataBytes = kDataSize * sizeof(int8_t);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(IndexFillDTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist1GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* assist2GM = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(dataBytes);

    memset(xGM, 0, dataBytes);
    memset(assist1GM, 0, dataBytes);
    memset(assist2GM, 0, dataBytes);
    memset(yGM, 0, dataBytes);

    IndexFillDTilingData* tilingData = reinterpret_cast<IndexFillDTilingData*>(tiling);
    tilingData->normalCoreData = kDataSize;
    tilingData->tailCoreData = 0;
    tilingData->ubFactor = kUbFactor;
    tilingData->tailUbFactor = kUbFactor;
    tilingData->tailCoreTailUbFactor = kUbFactor;
    tilingData->normalCoreLoop = kDataSize / kUbFactor;  // 4
    tilingData->tailCoreLoop = 0;

    ICPU_SET_TILING_KEY(TILING_KEY_BOOL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_fill_d, kCoreNum, xGM, assist1GM, assist2GM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(assist2GM);
    AscendC::GmFree(assist1GM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}