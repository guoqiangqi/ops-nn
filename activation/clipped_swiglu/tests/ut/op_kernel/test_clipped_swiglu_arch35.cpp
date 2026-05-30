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
 * \file test_clipped_swiglu_arch35.cpp
 * \brief Arch35 (Ascend 950) opkernel UT for ClippedSwiglu
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

#include "../../../op_kernel/arch35/clipped_swiglu_tiling_data.h"

using namespace std;
using namespace AscendC;

extern "C" __global__ __aicore__ void clipped_swiglu(
    GM_ADDR xGM, GM_ADDR groupIndexGM, GM_ADDR yGM, GM_ADDR workspace, GM_ADDR tiling);

class ClippedSwigluArch35KernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "ClippedSwigluArch35KernelTest SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "ClippedSwigluArch35KernelTest TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./clipped_swiglu_arch35_data");
    }
};

struct Arch35KernelTestParam {
    int64_t dimH;
    int64_t dimBatchSize;
    int64_t hUbFactor;
    int64_t bUbFactor;
    int64_t isInterleaved;
    int64_t isGroup;
    int64_t groupNum;
    float alpha;
    float limit;
    float bias;
    string dtypeStr;
    size_t dtypeSize;
    uint64_t tilingKey;
};

static void RunArch35KernelTest(const Arch35KernelTestParam& p)
{
    int64_t dim2HTotal = p.dimH * 2;
    int64_t totalInputElems = p.dimBatchSize * dim2HTotal;
    int64_t totalOutputElems = p.dimBatchSize * p.dimH;
    size_t xByteSize = totalInputElems * p.dtypeSize;
    size_t yByteSize = totalOutputElems * p.dtypeSize;
    size_t tilingDataSize = sizeof(ClippedSwigluArch35TilingData);

    uint8_t* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(xByteSize));
    uint8_t* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(yByteSize));
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize));
    uint32_t blockDim = 1;

    string dataDir = "clipped_swiglu_arch35_data";
    kernel_ut::SetupTestEnvironment(
        "activation/clipped_swiglu/tests/ut/op_kernel/clipped_swiglu_arch35_data", dataDir);

    string shapeStr;
    if (p.dimBatchSize == 1) {
        shapeStr = "'(" + to_string(dim2HTotal) + ")'";
    } else {
        shapeStr = "'(" + to_string(p.dimBatchSize) + ", " + to_string(dim2HTotal) + ")'";
    }

    kernel_ut::RunGenData("./" + dataDir,
        {shapeStr, p.dtypeStr, to_string(p.alpha), to_string(p.limit),
         to_string(p.bias), to_string(p.isInterleaved), to_string(p.isGroup),
         to_string(p.groupNum)});

    string path = kernel_ut::GetTestWorkDir();

    ClippedSwigluArch35TilingData* tilingData =
        reinterpret_cast<ClippedSwigluArch35TilingData*>(tiling);
    tilingData->realCoreNum = 1;
    tilingData->dimBatchSize = p.dimBatchSize;
    tilingData->dimH = p.dimH;
    tilingData->groupNum = p.groupNum;
    tilingData->bUbFactor = p.bUbFactor;
    tilingData->hUbFactor = p.hUbFactor;
    tilingData->gluAlpha = p.alpha;
    tilingData->gluLimit = p.limit;
    tilingData->gluBias = p.bias;

    ReadFile(path + "/" + dataDir + "/input_x.bin", xByteSize, x, xByteSize);

    ICPU_SET_TILING_KEY(p.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(clipped_swiglu, blockDim, x, nullptr, y, workspace, tiling);
    WriteFile(path + "/" + dataDir + "/output_y.bin", y, yByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// ===== fp16, interleaved=true, ungrouped (tilingKey=2) =====
TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_interleaved_ungrouped)
{
    RunArch35KernelTest({256, 1, 256, 1, 1, 0, 0, 1.702f, 7.0f, 1.0f, "float16", 2, 2});
}

TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_interleaved_ungrouped_batch)
{
    RunArch35KernelTest({256, 2, 256, 1, 1, 0, 0, 1.702f, 7.0f, 1.0f, "float16", 2, 2});
}

// ===== fp16, interleaved=false, ungrouped (tilingKey=0) =====
TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_half_ungrouped)
{
    RunArch35KernelTest({256, 1, 256, 1, 0, 0, 0, 1.702f, 7.0f, 1.0f, "float16", 2, 0});
}

// ===== fp16, interleaved=true, grouped (tilingKey=3) =====
TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_interleaved_grouped)
{
    RunArch35KernelTest({256, 1, 256, 1, 1, 1, 4, 1.702f, 7.0f, 1.0f, "float16", 2, 3});
}

// ===== fp16, interleaved=false, grouped (tilingKey=1) =====
TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_half_grouped)
{
    RunArch35KernelTest({256, 1, 256, 1, 0, 1, 4, 1.702f, 7.0f, 1.0f, "float16", 2, 1});
}

// ===== fp32 tests =====
TEST_F(ClippedSwigluArch35KernelTest, arch35_fp32_interleaved_ungrouped)
{
    RunArch35KernelTest({128, 1, 128, 1, 1, 0, 0, 1.702f, 7.0f, 1.0f, "float32", 4, 2});
}

TEST_F(ClippedSwigluArch35KernelTest, arch35_fp32_half_ungrouped)
{
    RunArch35KernelTest({128, 1, 128, 1, 0, 0, 0, 1.702f, 7.0f, 1.0f, "float32", 4, 0});
}

TEST_F(ClippedSwigluArch35KernelTest, arch35_fp32_interleaved_grouped)
{
    RunArch35KernelTest({128, 1, 128, 1, 1, 1, 4, 1.702f, 7.0f, 1.0f, "float32", 4, 3});
}

TEST_F(ClippedSwigluArch35KernelTest, arch35_fp32_half_grouped)
{
    RunArch35KernelTest({128, 1, 128, 1, 0, 1, 4, 1.702f, 7.0f, 1.0f, "float32", 4, 1});
}

// ===== bf16 tests =====
TEST_F(ClippedSwigluArch35KernelTest, arch35_bf16_interleaved_ungrouped)
{
    RunArch35KernelTest({256, 1, 256, 1, 1, 0, 0, 1.702f, 7.0f, 1.0f, "bfloat16", 2, 2});
}

TEST_F(ClippedSwigluArch35KernelTest, arch35_bf16_half_ungrouped)
{
    RunArch35KernelTest({256, 1, 256, 1, 0, 0, 0, 1.702f, 7.0f, 1.0f, "bfloat16", 2, 0});
}

// ===== Custom attrs =====
TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_custom_alpha)
{
    RunArch35KernelTest({256, 1, 256, 1, 1, 0, 0, 1.5f, 7.0f, 1.0f, "float16", 2, 2});
}

TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_custom_limit)
{
    RunArch35KernelTest({256, 1, 256, 1, 1, 0, 0, 1.702f, 10.0f, 1.0f, "float16", 2, 2});
}

TEST_F(ClippedSwigluArch35KernelTest, arch35_fp16_custom_bias)
{
    RunArch35KernelTest({256, 1, 256, 1, 1, 0, 0, 1.702f, 7.0f, 0.5f, "float16", 2, 2});
}
