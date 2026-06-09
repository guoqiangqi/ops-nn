/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../../op_kernel/arch35/softsign_struct.h"

using namespace std;

extern "C" __global__ __aicore__ void softsign(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class SoftsignKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "SoftsignKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "SoftsignKernelTest TearDown" << endl; }
};

TEST_F(SoftsignKernelTest, test_fp32_basic)
{
    constexpr size_t numElements = 256;
    size_t dataSize = numElements * sizeof(float);
    size_t tilingSize = sizeof(SoftsignTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    SoftsignTilingData* tilingData = reinterpret_cast<SoftsignTilingData*>(tiling);
    memset(tilingData, 0, tilingSize);

    ICPU_SET_TILING_KEY(103);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softsign, blockDim, x, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SoftsignKernelTest, test_fp32_large)
{
    constexpr size_t numElements = 2048;
    size_t dataSize = numElements * sizeof(float);
    size_t tilingSize = sizeof(SoftsignTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    SoftsignTilingData* tilingData = reinterpret_cast<SoftsignTilingData*>(tiling);
    memset(tilingData, 0, tilingSize);

    ICPU_SET_TILING_KEY(103);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softsign, blockDim, x, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SoftsignKernelTest, test_fp16_basic)
{
    constexpr size_t numElements = 256;
    size_t dataSize = numElements * sizeof(uint16_t);
    size_t tilingSize = sizeof(SoftsignTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    SoftsignTilingData* tilingData = reinterpret_cast<SoftsignTilingData*>(tiling);
    memset(tilingData, 0, tilingSize);

    ICPU_SET_TILING_KEY(101);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softsign, blockDim, x, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SoftsignKernelTest, test_bf16_basic)
{
    constexpr size_t numElements = 256;
    size_t dataSize = numElements * sizeof(uint16_t);
    size_t tilingSize = sizeof(SoftsignTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    SoftsignTilingData* tilingData = reinterpret_cast<SoftsignTilingData*>(tiling);
    memset(tilingData, 0, tilingSize);

    ICPU_SET_TILING_KEY(102);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softsign, blockDim, x, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
