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
 * \file test_apply_ftrl_tiling.cpp
 * \brief ApplyFtrl host tiling UT (arch35 / Ascend950) — RegBase rewrite.
 *
 * Verification model
 * ------------------
 * The RegBase host tiling emits a 3-field ApplyFtrlTilingData
 * {totalElements, blockFactor, ubFactor}. Rather than pinning a raw byte-dump
 * (which is fragile and depends on the platform-reported AIV core count), each
 * case reads the struct back and asserts the algorithmic invariants that fully
 * characterise the "multi-core split first, UB split second" strategy
 * (apply_ftrl_tiling.cpp):
 *
 *   - totalElements == prod(shape)                          (deterministic)
 *   - blockFactor is 512-element aligned and covers all data with
 *     usedCoreNum = ceil(total / blockFactor) cores (== SetBlockDim)
 *   - ubFactor is 256B(=64 fp32 elem) aligned, capped by the 1024-elem tile
 *     target and by blockFactor
 *   - empty tensor (N=0): {0,0,0}, single idle core (blockDim==1)
 *
 * Negative cases exercise the shape/dtype validation guards.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>

#include "../../../../op_host/apply_ftrl_tiling.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
constexpr int64_t BLOCK_ALIGN_ELEM = 512; // multi-core block factor alignment
constexpr int64_t UB_ALIGN_ELEM = 64;     // UB tile alignment (256B / sizeof fp32)
constexpr int64_t TILE_ELEM_NUM_TARGET = 1024;

int64_t CeilDivI64(int64_t a, int64_t b) { return (b == 0) ? 0 : (a + b - 1) / b; }
int64_t CeilAlignI64(int64_t a, int64_t align) { return (align == 0) ? a : CeilDivI64(a, align) * align; }
} // namespace

class TestApplyFtrlTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TestApplyFtrlTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TestApplyFtrlTiling TearDown" << std::endl; }
};

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         map<string, string>& socVersion)
{
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    GetPlatFormInfos(compile_info_string.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platFormInfo.Init();
}

struct ApplyFtrlUtCompileInfo {};

// Run tiling for a uniform (var==accum==linear==grad) shape. Returns the tiling
// status; on success, fills `out` with the parsed TilingData and `blockDim`.
static ge::graphStatus RunApplyFtrlTiling(std::initializer_list<int64_t> inputShape, ge::DataType inputDtype,
                                          ge::Format inputFormat, ApplyFtrlTilingData& out, uint32_t& blockDim)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("ApplyFtrl");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    EXPECT_NE(param, nullptr);

    gert::StorageShape tensorShape = {inputShape, inputShape};
    gert::StorageShape oneShape = {{1}, {1}};

    ApplyFtrlUtCompileInfo compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(8, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&tensorShape, &tensorShape, &tensorShape, &tensorShape, &oneShape, &oneShape,
                                    &oneShape, &oneShape})
                      .OutputShapes({&tensorShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(1, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(2, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(3, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(4, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(5, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(6, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(7, inputDtype, inputFormat, inputFormat)
                      .NodeOutputTd(0, inputDtype, inputFormat, inputFormat)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    ge::graphStatus st = tiling_func(tiling_context);
    if (st == ge::GRAPH_SUCCESS) {
        const auto* rawData = tiling_context->GetRawTilingData();
        EXPECT_NE(rawData, nullptr);
        EXPECT_GE(rawData->GetDataSize(), sizeof(ApplyFtrlTilingData));
        out = *reinterpret_cast<const ApplyFtrlTilingData*>(rawData->GetData());
        blockDim = tiling_context->GetBlockDim();
    }
    return st;
}

// Shared field-correctness assertions for a non-empty tensor.
static void CheckNonEmptyTilingFields(int64_t expectedTotal, const ApplyFtrlTilingData& t, uint32_t blockDim)
{
    // totalElements is deterministic.
    EXPECT_EQ(t.totalElements, expectedTotal);

    // Multi-core split: blockFactor is 512-aligned, positive, and the used core
    // count (== blockDim) is the minimal cover of totalElements.
    EXPECT_GT(t.blockFactor, 0);
    EXPECT_EQ(t.blockFactor % BLOCK_ALIGN_ELEM, 0);
    int64_t usedCore = CeilDivI64(expectedTotal, t.blockFactor);
    EXPECT_EQ(static_cast<int64_t>(blockDim), usedCore);
    EXPECT_GE(static_cast<int64_t>(blockDim) * t.blockFactor, expectedTotal);       // cores cover all data
    EXPECT_LT((static_cast<int64_t>(blockDim) - 1) * t.blockFactor, expectedTotal); // no idle core

    // UB split: ubFactor is 64-aligned, positive, capped by the 1024 tile target
    // and by blockFactor.
    EXPECT_GT(t.ubFactor, 0);
    EXPECT_EQ(t.ubFactor % UB_ALIGN_ELEM, 0);
    EXPECT_LE(t.ubFactor, TILE_ELEM_NUM_TARGET);
    EXPECT_LE(t.ubFactor, t.blockFactor);

    // Exact ubFactor: on Ascend950 the fp32/fp16/bf16 UB budgets all exceed the
    // 1024-element tile target (fp32=3200, half/bf16=3840 >= 1024) and blockFactor
    // is always 512-aligned (=> 64-aligned), so the UB split reduces to
    // ubFactor = min(1024, blockFactor).
    EXPECT_EQ(t.ubFactor, std::min<int64_t>(TILE_ELEM_NUM_TARGET, t.blockFactor));
}

// -----------------------------------------------------------------------------
// Core-path case: normal shape (2,56,7156,2) fp32 -> multi-core + UB split.
// -----------------------------------------------------------------------------
TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_fp32_normal_2_56_7156_2)
{
    ApplyFtrlTilingData t{};
    uint32_t blockDim = 0;
    const int64_t total = 2LL * 56 * 7156 * 2; // 1602944
    ASSERT_EQ(RunApplyFtrlTiling({2, 56, 7156, 2}, ge::DT_FLOAT, ge::FORMAT_ND, t, blockDim), ge::GRAPH_SUCCESS);

    CheckNonEmptyTilingFields(total, t, blockDim);
    // fp32 UB budget: floor(245760/4/19, 64) = 3200 >= 1024, and blockFactor is
    // large (25088), so ubFactor saturates at the 1024-element tile target.
    EXPECT_EQ(t.ubFactor, 1024);
    EXPECT_GT(t.blockFactor, TILE_ELEM_NUM_TARGET);
    std::cout << "[fields] total=" << t.totalElements << " blockFactor=" << t.blockFactor << " ubFactor=" << t.ubFactor
              << " blockDim=" << blockDim << std::endl;
}

TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_fp32)
{
    ApplyFtrlTilingData t{};
    uint32_t blockDim = 0;
    const int64_t total = 16LL * 26 * 16 * 19; // 126464
    ASSERT_EQ(RunApplyFtrlTiling({16, 26, 16, 19}, ge::DT_FLOAT, ge::FORMAT_ND, t, blockDim), ge::GRAPH_SUCCESS);
    CheckNonEmptyTilingFields(total, t, blockDim);
}

TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_float16)
{
    ApplyFtrlTilingData t{};
    uint32_t blockDim = 0;
    const int64_t total = 3761LL * 4 * 44 * 4; // 2647744
    ASSERT_EQ(RunApplyFtrlTiling({3761, 4, 44, 4}, ge::DT_FLOAT16, ge::FORMAT_ND, t, blockDim), ge::GRAPH_SUCCESS);
    CheckNonEmptyTilingFields(total, t, blockDim);
}

// bf16, small total (7840): spread over 64 cores blockFactor collapses to one
// 512-block, so the UB split is capped BY blockFactor (ubFactor==512, not the
// 1024 target). Exercises the ubFactor>blockFactor cap path for a half-width dtype.
TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_bfloat16)
{
    ApplyFtrlTilingData t{};
    uint32_t blockDim = 0;
    const int64_t total = 7LL * 2 * 7 * 8 * 10; // 7840
    ASSERT_EQ(RunApplyFtrlTiling({7, 2, 7, 8, 10}, ge::DT_BF16, ge::FORMAT_ND, t, blockDim), ge::GRAPH_SUCCESS);
    CheckNonEmptyTilingFields(total, t, blockDim);
    EXPECT_LE(t.blockFactor, TILE_ELEM_NUM_TARGET); // cap-by-blockFactor path
}

// -----------------------------------------------------------------------------
// Small shape: blockFactor may equal one 512-aligned block; ubFactor capped by
// blockFactor when blockFactor < 1024.
// -----------------------------------------------------------------------------
TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_small_shape)
{
    ApplyFtrlTilingData t{};
    uint32_t blockDim = 0;
    const int64_t total = 300; // < 512
    ASSERT_EQ(RunApplyFtrlTiling({300}, ge::DT_FLOAT, ge::FORMAT_ND, t, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(t.totalElements, total);
    EXPECT_EQ(t.blockFactor, CeilAlignI64(total, BLOCK_ALIGN_ELEM)); // 512, single core
    EXPECT_EQ(blockDim, 1u);
    EXPECT_GT(t.ubFactor, 0);
    EXPECT_EQ(t.ubFactor % UB_ALIGN_ELEM, 0);
    EXPECT_LE(t.ubFactor, t.blockFactor);
}

// -----------------------------------------------------------------------------
// Empty tensor (N=0): single idle core, all factors zero (Process short-circuits).
// -----------------------------------------------------------------------------
TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_empty_tensor)
{
    ApplyFtrlTilingData t{};
    uint32_t blockDim = 0;
    ASSERT_EQ(RunApplyFtrlTiling({0}, ge::DT_FLOAT, ge::FORMAT_ND, t, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(t.totalElements, 0);
    EXPECT_EQ(t.blockFactor, 0);
    EXPECT_EQ(t.ubFactor, 0);
    EXPECT_EQ(blockDim, 1u);
}

// -----------------------------------------------------------------------------
// Negative: accum shape != var shape -> tiling fails (CheckShapeAndType guard).
// -----------------------------------------------------------------------------
TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_shape_mismatch_fail)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("ApplyFtrl");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape accumShape = {{96, 128}, {96, 128}}; // mismatched
    gert::StorageShape oneShape = {{1}, {1}};

    ApplyFtrlUtCompileInfo compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(8, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&varShape, &accumShape, &varShape, &varShape, &oneShape, &oneShape, &oneShape, &oneShape})
                      .OutputShapes({&varShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_NE(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

// -----------------------------------------------------------------------------
// Negative: unsupported dtype (int32) -> tiling fails (GetShapeInfo guard).
// -----------------------------------------------------------------------------
TEST_F(TestApplyFtrlTiling, apply_ftrl_tiling_unsupported_dtype_fail)
{
    ApplyFtrlTilingData t{};
    uint32_t blockDim = 0;
    EXPECT_NE(RunApplyFtrlTiling({128}, ge::DT_INT32, ge::FORMAT_ND, t, blockDim), ge::GRAPH_SUCCESS);
}
