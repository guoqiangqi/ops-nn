/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "log/log.h"

#include "op_host/tiling_templates_registry.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_tiling.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_reg_base_tiling.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_swat_tiling_solver.h"
#include "../../../op_host/op_tiling/quant_batch_matmul_v4_compile_info.h"
#include "ut_string_utils.h"

using namespace ut_str;
using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling;

namespace {
constexpr uint64_t UB_SIZE_950 = 196352UL;
constexpr uint64_t L1_SIZE_950 = 512UL * 1024UL;
constexpr uint64_t GROUP_SIZE_32 = 32UL;

// The op_host UT target is built with -fno-access-control, so private/protected members of the
// solver classes are reachable from the test. The bub hooks only read the shape/base/platform
// state, so every branch is driven by setting that state directly.
WeightQuantPergroupSwatTilingSolver MakeSolver(uint64_t bufferNum, bool weightNz, uint64_t ubSize)
{
    WeightQuantPergroupSwatTilingSolver solver(bufferNum);
    solver.SetGroupSize(GROUP_SIZE_32);
    solver.weightNz_ = weightNz;
    solver.platform_.ubSize = ubSize;
    solver.platform_.l1Size = L1_SIZE_950;
    solver.runInfo_.baseM = 128;
    solver.runInfo_.baseN = 128;
    return solver;
}
} // namespace

// White-box coverage for the per-group A8W4 SWAT solver bub hooks (FindBubSize QUAD/DB
// branches, the kernel-exact GetBubSize UB model, the L1 slot model) and the RegBase print
// helper.
TEST(QuantBatchMatmulV4RegBaseCovTest, CoverPergroupSwatBubBranches)
{
    uint64_t nBub = 0;
    uint64_t kBub = 0;

    // --- FindBubSize NZ guard: both slot axes off the 64-boundary is rejected ---
    {
        auto solver = MakeSolver(4UL, true, UB_SIZE_950);
        EXPECT_FALSE(solver.FindBubSize(96UL, 96UL, nBub, kBub));
    }

    // --- FindBubSize QUAD branches ---
    // NZ, nBl1 > 32: halve N on the fractal boundary, keep K whole.
    {
        auto solver = MakeSolver(4UL, true, UB_SIZE_950);
        EXPECT_TRUE(solver.FindBubSize(128UL, 128UL, nBub, kBub));
        EXPECT_EQ(nBub, 64UL);
        EXPECT_EQ(kBub, 128UL);
    }
    // NZ, nBl1 <= 32: rejected - halving K would drive the kernel's never-verified two-AIV
    // K-split path; the shape falls through to the single-buffer conservative stage.
    {
        auto solver = MakeSolver(4UL, true, UB_SIZE_950);
        EXPECT_FALSE(solver.FindBubSize(32UL, 128UL, nBub, kBub));
    }
    // ND, nBl1 > 16: halve N on the cube boundary.
    {
        auto solver = MakeSolver(4UL, false, UB_SIZE_950);
        EXPECT_TRUE(solver.FindBubSize(128UL, 128UL, nBub, kBub));
        EXPECT_EQ(nBub, 64UL);
        EXPECT_EQ(kBub, 128UL);
    }
    // ND, nBl1 <= 16: keep N, halve K.
    {
        auto solver = MakeSolver(4UL, false, UB_SIZE_950);
        EXPECT_TRUE(solver.FindBubSize(16UL, 128UL, nBub, kBub));
        EXPECT_EQ(nBub, 16UL);
        EXPECT_EQ(kBub, 64UL);
    }

    // --- FindBubSizeBySize (double-buffer) branches ---
    // NZ single-buffer conservative: the bub N stays on the 32-grid even for a ragged slot.
    {
        auto solver = MakeSolver(1UL, true, UB_SIZE_950);
        EXPECT_TRUE(solver.FindBubSize(24UL, 64UL, nBub, kBub));
        EXPECT_EQ(nBub, 32UL);
        EXPECT_EQ(kBub, 64UL);
    }
    // Early return: the whole slot is under the minimum MTE2 load and fits UB.
    {
        auto solver = MakeSolver(2UL, false, UB_SIZE_950);
        EXPECT_TRUE(solver.FindBubSize(16UL, 16UL, nBub, kBub));
        EXPECT_EQ(nBub, 16UL);
        EXPECT_EQ(kBub, 16UL);
    }
    // UB overflow fallback plus a non-cacheline kBl1: the fallback still computes the
    // minimum-load shape, but a bub that cannot fit the real UB is rejected so the K search
    // falls through to a smaller stepK (the kernel would otherwise overflow UB).
    {
        auto solver = MakeSolver(2UL, false, 10000UL);
        solver.FindBubSizeBySize(256UL, 6000UL, nBub, kBub);
        EXPECT_EQ(nBub, 16UL);
        EXPECT_EQ(kBub, 2048UL);
        EXPECT_FALSE(solver.FindBubSize(256UL, 6000UL, nBub, kBub));
    }
    // Cacheline-aligned kBl1: the ideal divisible pair is found.
    {
        auto solver = MakeSolver(2UL, false, UB_SIZE_950);
        EXPECT_TRUE(solver.FindBubSize(128UL, 512UL, nBub, kBub));
        EXPECT_EQ(nBub, 64UL);
        EXPECT_EQ(kBub, 512UL);
    }
    // Cacheline-aligned kBl1 with a tight UB: every candidate overflows, the default stays
    // computed but the validity gate rejects it for the same UB-safety reason.
    {
        auto solver = MakeSolver(2UL, false, 10000UL);
        solver.FindBubSizeBySize(48UL, 256UL, nBub, kBub);
        EXPECT_EQ(nBub, 16UL);
        EXPECT_EQ(kBub, 256UL);
        EXPECT_FALSE(solver.FindBubSize(48UL, 256UL, nBub, kBub));
    }

    // --- IsL1Feasible: the quad per-half budget vs the double-buffer whole-L1 budget ---
    {
        auto solver = MakeSolver(4UL, false, UB_SIZE_950);
        // aL1 = 128 * 256, bL1 = 128 * 128: 2*(a+b)+yScale = 132096 <= 256KB.
        EXPECT_TRUE(solver.IsL1Feasible(128UL, 256UL));
        // aL1 = 128 * 1024: 2*(a+b)+yScale = 329728 > 256KB but fits the whole L1.
        EXPECT_FALSE(solver.IsL1Feasible(128UL, 1024UL));

        auto dbSolver = MakeSolver(2UL, false, UB_SIZE_950);
        EXPECT_TRUE(dbSolver.IsL1Feasible(128UL, 1024UL));

        // The NZ conservative single-buffer mode: the one B slot then the one A slot.
        auto singleSolver = MakeSolver(2UL, true, UB_SIZE_950);
        singleSolver.targetL1BufferNum_ = 1UL;
        EXPECT_TRUE(singleSolver.IsL1Feasible(128UL, 256UL));
        EXPECT_FALSE(singleSolver.IsL1Feasible(2048UL, 2048UL));
    }

    // --- RegBase print helper (private, reached directly thanks to -fno-access-control) ---
    constexpr int64_t m = 128;
    constexpr int64_t k = 512;
    constexpr int64_t n = 128;
    gert::StorageShape x1Shape;
    gert::StorageShape x2Shape;
    gert::StorageShape outputShape({m, n}, {m, n});
    x1Shape.MutableStorageShape() = gert::Shape({m, k});
    x1Shape.MutableOriginShape() = x1Shape.MutableStorageShape();
    x2Shape.MutableStorageShape() = gert::Shape({n, k});
    x2Shape.MutableOriginShape() = x2Shape.MutableStorageShape();

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::QuantBatchMatmulV4CompileInfo compileInfo;

    auto rawTilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(rawTilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(10, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&x1Shape, &x2Shape, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(int64_t(64))},
                                  {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(int64_t(64))}})
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType("QuantBatchMatmulV4")
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);

    QuantBatchMatmulV4RegBase regbase(tilingContext);
    regbase.inputParams_.opName = "QuantBatchMatmulV4RegBaseCov";
    regbase.tilingData_.m = 128;
    regbase.tilingData_.n = 128;
    regbase.tilingData_.k = 512;
    regbase.tilingData_.baseM = 128;
    regbase.tilingData_.baseN = 128;
    regbase.tilingData_.baseK = 64;
    regbase.PrintTilingData(true);  // OPS_LOG_D branch
    regbase.PrintTilingData(false); // OPS_LOG_E (else) branch
    SUCCEED();
}
