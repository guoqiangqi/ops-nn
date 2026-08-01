/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include <unistd.h>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "apply_gradient_descent_tiling_def.h"
#include "data_utils.h"

// Pulls in the shipped entry `apply_gradient_descent<schMode>`; its element type is DTYPE_VAR,
// which the kernel-UT build fixes to float (see CMakeLists.txt).
#include "../../../op_kernel/apply_gradient_descent.cpp"

using namespace std;

// The shipped entry only exists for DTYPE_VAR. The other dtypes get the same body with T bound
// explicitly, so fp16 / bf16 (Cast + Axpy compute chain, bf16 scalar alpha read) stay covered.
template <typename T, uint32_t schMode>
__global__ __aicore__ void apply_gradient_descent_dtype_entry(GM_ADDR var, GM_ADDR alpha, GM_ADDR delta,
                                                              GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ApplyGradientDescentTilingData, tilingData, tiling);
    AscendC::TPipe pipe;
    ApplyGradientDescentClassic::ApplyGradientDescentKernel<T, schMode> op(&pipe);
    op.Init(var, alpha, delta, var_out, tilingData);
    op.Process();
}

class apply_gradient_descent_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "apply_gradient_descent_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "apply_gradient_descent_test TearDown\n" << std::endl; }
};

static constexpr int64_t TOTAL = 30 * 4 * 2; // 240 elements
static constexpr size_t ALPHA_BUF = 32;      // one 32B block, holds the single alpha element
static constexpr uint64_t BLOCK_ELEMS = 32;
static constexpr uint64_t TILE_LOOP_TILE = 128;   // < TOTAL -> several tiles per core
static constexpr uint64_t SINGLE_TILE_TILE = 256; // >= TOTAL -> the core's whole chunk in one tile

// Locate the checked-in data/scripts dir by walking up from the runtime working directory
// (the UT executable's cwd lives somewhere under the repo build tree), so the copy does not
// depend on a fixed relative depth.
static std::string DataSrcDir()
{
    const std::string rel = "experimental/optim/apply_gradient_descent/tests/ut/op_kernel/apply_gradient_descent_data";
    std::string prefix;
    for (int i = 0; i < 12; i++) {
        std::string cand = prefix + rel;
        if (access(cand.c_str(), F_OK) == 0) {
            return cand;
        }
        prefix += "../";
    }
    return rel;
}

template <typename KernelFn>
static void RunKernelCase(const char* dtypeStr, size_t elemBytes, uint64_t tileDataCount, KernelFn kernel)
{
    std::string cpCmd = std::string("cp -rf ") + DataSrcDir() + " ./";
    system(cpCmd.c_str());
    system("chmod -R 755 ./apply_gradient_descent_data/");
    std::string genCmd = std::string("cd ./apply_gradient_descent_data/ && python3 gen_data.py ") + dtypeStr;
    system(genCmd.c_str());

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    size_t ioSize = static_cast<size_t>(TOTAL) * elemBytes;
    size_t workspaceSize = 16 * 1024 * 1024 + 512;
    size_t tilingSize = sizeof(ApplyGradientDescentTilingData);
    uint32_t blockDim = 1;

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(ioSize);
    uint8_t* alpha = (uint8_t*)AscendC::GmAlloc(ALPHA_BUF);
    uint8_t* delta = (uint8_t*)AscendC::GmAlloc(ioSize);
    uint8_t* varOut = (uint8_t*)AscendC::GmAlloc(ioSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    std::string dataDir = "./apply_gradient_descent_data/";
    ReadFile(dataDir + "var.bin", ioSize, var, ioSize);
    ReadFile(dataDir + "alpha.bin", elemBytes, alpha, elemBytes);
    ReadFile(dataDir + "delta.bin", ioSize, delta, ioSize);

    ApplyGradientDescentTilingData* td = reinterpret_cast<ApplyGradientDescentTilingData*>(tiling);
    td->totalDataCount = static_cast<uint64_t>(TOTAL);
    td->tileDataCount = tileDataCount;
    td->blockElems = static_cast<uint32_t>(BLOCK_ELEMS);
    td->blocksPerCore = (static_cast<uint64_t>(TOTAL) + BLOCK_ELEMS - 1) / BLOCK_ELEMS; // 8
    td->needCoreNum = 1;
    td->remCoreNum = 0;
    td->reserved = 0;

    ICPU_RUN_KF(kernel, blockDim, var, alpha, delta, varOut, workspace, tiling);

    WriteFile(dataDir + "out_var.bin", varOut, ioSize);

    AscendC::GmFree((void*)var);
    AscendC::GmFree((void*)alpha);
    AscendC::GmFree((void*)delta);
    AscendC::GmFree((void*)varOut);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    std::string cmpCmd = std::string("cd ./apply_gradient_descent_data/ && python3 compare_data.py ") + dtypeStr;
    int cmpRet = system(cmpCmd.c_str());
    EXPECT_EQ(cmpRet, 0) << "precision compare failed for dtype " << dtypeStr;
}

template <typename T, uint32_t schMode>
static void RunDtypeCase(const char* dtypeStr, uint64_t tileDataCount)
{
    auto kernel = [](GM_ADDR var, GM_ADDR alpha, GM_ADDR delta, GM_ADDR varOut, GM_ADDR ws, GM_ADDR tiling) {
        ::apply_gradient_descent_dtype_entry<T, schMode>(var, alpha, delta, varOut, ws, tiling);
    };
    RunKernelCase(dtypeStr, sizeof(T), tileDataCount, kernel);
}

// float32 goes through the shipped entry (DTYPE_VAR == float in this UT build).
template <uint32_t schMode>
static void RunOpEntryCase(uint64_t tileDataCount)
{
    auto kernel = [](GM_ADDR var, GM_ADDR alpha, GM_ADDR delta, GM_ADDR varOut, GM_ADDR ws, GM_ADDR tiling) {
        ::apply_gradient_descent<schMode>(var, alpha, delta, varOut, ws, tiling);
    };
    RunKernelCase("float32", sizeof(DTYPE_VAR), tileDataCount, kernel);
}

TEST_F(apply_gradient_descent_test, test_case_float32_tile_loop)
{
    RunOpEntryCase<APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_TILE_LOOP>(TILE_LOOP_TILE);
}

TEST_F(apply_gradient_descent_test, test_case_float32_single_tile)
{
    RunOpEntryCase<APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_SINGLE_TILE>(SINGLE_TILE_TILE);
}

TEST_F(apply_gradient_descent_test, test_case_float16_tile_loop)
{
    RunDtypeCase<half, APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_TILE_LOOP>("float16", TILE_LOOP_TILE);
}

TEST_F(apply_gradient_descent_test, test_case_float16_single_tile)
{
    RunDtypeCase<half, APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_SINGLE_TILE>("float16", SINGLE_TILE_TILE);
}

TEST_F(apply_gradient_descent_test, test_case_bfloat16_tile_loop)
{
    RunDtypeCase<bfloat16_t, APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_TILE_LOOP>("bfloat16", TILE_LOOP_TILE);
}

TEST_F(apply_gradient_descent_test, test_case_bfloat16_single_tile)
{
    RunDtypeCase<bfloat16_t, APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_SINGLE_TILE>("bfloat16", SINGLE_TILE_TILE);
}
