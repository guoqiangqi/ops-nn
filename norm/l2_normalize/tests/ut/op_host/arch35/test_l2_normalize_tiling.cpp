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
 * \file test_l2_normalize_tiling.cpp
 * \brief L2Normalize arch35 (Ascend950) host tiling UT.
 *
 * Scope (PLAN.md wave2.a2, iteration 2 - full-branch coverage, no regression):
 *   1. Dimension collapse (DESIGN.md §3.4 Step 3): negative-axis folding, size-1 A-dim
 *      elimination / size-1 R-dim retention, adjacent same-type merging, R-segment count.
 *   2. TilingKey decision table (DESIGN.md §3.4 Step 3): all 7 priority levels.
 *   3. Out-of-range / illegal rejections (public error contract).
 *   4. eps verbatim passthrough - NO value/range validation (spec red line).
 *   5. AR_FULLLOAD main path: colsAlign2VL / ubFactorN / full-load threshold derivation,
 *      cross-checked against an independent re-implementation of the DESIGN.md §3.10
 *      UB inequalities.
 *   6. Iteration-2 additions (A2): every TilingKey branch in parameter depth -
 *      MULTI_SEG accumulator layout (accStrides 32B-padded slots / alignedAcc /
 *      accTotal / dimCount / endsWithA, issue_20260903_multi-seg-acc-alignment_01.md),
 *      MULTI_SEG AR/ARA inner-block UB solves (row-batch 8-alignment, chunk halving,
 *      rChunk decrement), ARA dtype-aware alignedCols (fp32 8 / fp16 16 elements) and
 *      the two-step rChunkMax formula (DESIGN §3.10 numeric example), AR_SPLIT_D dtype
 *      pair, and the cross-branch TilingData deterministic-reset isolation.
 *
 * Kernel-side numerics are NOT covered here: the device templates were validated by the
 * iteration-0 probes and the iteration-2 cannsim smoke (13/13, INTEGRATION_REPORT.md),
 * and are re-verified on NPU in the joint-debugging stage.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "tiling_parse_context_faker.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/l2_normalize_tiling.h"
#include "../../../../op_kernel/arch35/l2_normalize_tiling_data.h"
#include "../../../../op_kernel/arch35/l2_normalize_tiling_key.h"

using namespace std;
using namespace ge;

class L2NormalizeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L2NormalizeTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "L2NormalizeTiling TearDown" << std::endl; }
};

namespace {
constexpr const char* kOpType = "L2Normalize";

// ---------------------------------------------------------------------------
// Fake platform: DAV_3510 (Ascend950) typical UB 248KB + 64 vector cores.
// Every threshold below is derived at runtime by the tiling itself; these values
// only fix the fake environment so expected numbers are computable (DESIGN §3.10
// uses exactly this 248KB/8KB-reserved calibration for its numeric examples).
// ---------------------------------------------------------------------------
constexpr int64_t kFakeUbSize = 253952;                  // 248KB
constexpr int64_t kUbReserved = 8 * 1024;                // DESIGN §3.10
constexpr int64_t kUbBudget = kFakeUbSize - kUbReserved; // 245760
constexpr int64_t kFakeCoreNum = 64;
constexpr int64_t kVlFp32 = 64;         // fp32 lanes / vector reg
constexpr int64_t kArRowAlign2Vl = 128; // Pattern::Reduce::AR stride

struct UtTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    size_t workspaceSize = static_cast<size_t>(-1);
    std::vector<uint8_t> tilingBytes; // raw copy of the written tiling data
};

// StorageShape built from a dim list (origin == storage).
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

// One tiling invocation: y shares the x shape/dtype contract (y.shape == x.shape).
UtTilingResult RunTiling(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis, float eps,
                         ge::DataType xDt = ge::DT_FLOAT, ge::DataType yDt = ge::DT_FLOAT,
                         ge::Format fmt = ge::FORMAT_ND)
{
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                              "Intrinsic_fix_pipe_l0c2out": false,
                              "Intrinsic_data_move_l12ub": true,
                              "Intrinsic_data_move_l0c2ub": true,
                              "Intrinsic_data_move_out2l1_nd2nz": false,
                              "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                              "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                              "CORE_NUM": 64, "vector_core_cnt": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::L2NormalizeCompileInfo compile_info;

    UtTilingResult result;
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    if (op_impl == nullptr || op_impl->tiling == nullptr) {
        return result;
    }
    auto tiling_func = op_impl->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        return result;
    }
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::StorageShape xShape = MakeShape(shape);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&xShape})
                      .OutputShapes({&xShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDt, fmt, fmt)
                      .NodeOutputTd(0, yDt, fmt, fmt)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(axis)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(eps)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
        return result;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    result.status = tiling_func(tiling_context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.tilingKey = tiling_context->GetTilingKey();
        result.blockDim = tiling_context->GetBlockDim();
        // CreateCap hands back a raw buffer whose head IS the TilingData object.
        auto* td = reinterpret_cast<gert::TilingData*>(param.get());
        const size_t dataSz = td->GetDataSize();
        const uint8_t* raw = static_cast<const uint8_t*>(td->GetData());
        result.tilingBytes.assign(raw, raw + dataSz);
        auto ws = tiling_context->GetWorkspaceSizes(1);
        if (ws != nullptr) {
            result.workspaceSize = ws[0];
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Typed views over the captured tiling bytes (both partitions write plain structs).
// ---------------------------------------------------------------------------
const L2NormalizeReductionTilingData* ReductionOf(const UtTilingResult& r)
{
    EXPECT_GE(r.tilingBytes.size(), sizeof(L2NormalizeReductionTilingData));
    return reinterpret_cast<const L2NormalizeReductionTilingData*>(r.tilingBytes.data());
}

const L2NormalizeElewiseTilingData* ElewiseOf(const UtTilingResult& r)
{
    EXPECT_GE(r.tilingBytes.size(), sizeof(L2NormalizeElewiseTilingData));
    return reinterpret_cast<const L2NormalizeElewiseTilingData*>(r.tilingBytes.data());
}

// Expected TilingKey computed through the same ASCENDC_TPL machinery the operator
// declares (encoding = DECL-list index per dimension; never a hand-picked literal).
uint64_t ExpectedTilingKey(uint64_t partition, uint64_t mode) { return GET_TPL_TILING_KEY(partition, mode); }

// ---------------------------------------------------------------------------
// Independent re-implementation of the DESIGN.md formulas (§3.9/§3.10) used to
// cross-check the produced parameters. Deliberately NOT the production code.
// ---------------------------------------------------------------------------
int64_t CeilDivN(int64_t a, int64_t b) { return (a + b - 1) / b; }

int64_t CeilAlignN(int64_t a, int64_t b) { return CeilDivN(a, b) * b; }

int64_t FloorDivN(int64_t a, int64_t b) { return a / b; }

int64_t FloorAlignN(int64_t a, int64_t b) { return a / b * b; }

// DESIGN §3.9: repeats = ceil(len / 64); bytes = ceil(repeats / 8) * 8 * 4; floor 4096.
int64_t ComputeReduceBufSizeDesign(int64_t len)
{
    int64_t repeats = CeilDivN(len, kVlFp32);
    int64_t bytes = CeilDivN(repeats, static_cast<int64_t>(8)) * 8 * 4;
    return std::max(bytes, static_cast<int64_t>(4096));
}

// DESIGN §3.10 AR_FULLLOAD named-buffer total:
// (2*es + 2*es + 4) * U * B + AlignUp(U, VL) * 4 + max(ComputeReduceBufSize(U*B), 4096)
int64_t ArFullLoadBytesDesign(int64_t u, int64_t colsAlign2Vl, int64_t es)
{
    const int64_t perElemBytes = 4 * es + 4; // in x2 + out x2 + sq (fp32)
    return perElemBytes * u * colsAlign2Vl + CeilAlignN(u, kVlFp32) * 4 + ComputeReduceBufSizeDesign(u * colsAlign2Vl);
}

// The chosen ubFactorN must keep every named buffer inside the UB budget.
void ExpectArFullLoadFitsBudget(uint64_t ubFactorN, uint64_t colsAlign2Vl, int64_t es)
{
    EXPECT_GE(ubFactorN, 1u);
    EXPECT_LE(ArFullLoadBytesDesign(static_cast<int64_t>(ubFactorN), static_cast<int64_t>(colsAlign2Vl), es),
              kUbBudget);
}

// ...and must be maximal: one more row would break the inequality (asserted only at
// calibration points where the design formula and the implementation agree).
void ExpectArFullLoadMaximal(uint64_t ubFactorN, uint64_t colsAlign2Vl, int64_t es)
{
    EXPECT_GT(ArFullLoadBytesDesign(static_cast<int64_t>(ubFactorN) + 1, static_cast<int64_t>(colsAlign2Vl), es),
              kUbBudget);
}

// DESIGN §3.10 AR_SPLIT_D chunkCols bound: (4*es + 4)*C + 4096 + 32 + 4 <= budget, 8-aligned.
int64_t SplitDChunkColsDesign(int64_t es)
{
    int64_t cols = FloorDivN(kUbBudget - 4096 - 32 - 4, 4 * es + 4);
    return std::max(FloorAlignN(cols, static_cast<int64_t>(8)), static_cast<int64_t>(8));
}

// Row split across cores (DESIGN §4.1): blockFactor = ceil(rows / coreNum) etc.
void ExpectRowSplit(uint64_t rows, uint64_t blockFactor, uint64_t usedCoreNum, uint64_t tailCoreTiles)
{
    EXPECT_EQ(blockFactor, static_cast<uint64_t>(std::max(CeilDivN(rows, kFakeCoreNum), static_cast<int64_t>(1))));
    EXPECT_EQ(usedCoreNum, static_cast<uint64_t>(CeilDivN(rows, blockFactor)));
    EXPECT_EQ(tailCoreTiles, rows - (usedCoreNum - 1) * blockFactor);
}
} // namespace

// ---------------------------------------------------------------------------
// Registration smoke
// ---------------------------------------------------------------------------
TEST_F(L2NormalizeTiling, l2_normalize_tiling_registered)
{
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->tiling, nullptr);
    ASSERT_NE(op_impl->tiling_parse, nullptr);
}

// ---------------------------------------------------------------------------
// TilingKey decision table - DESIGN.md §3.4 Step 3, priorities 1..7
// ---------------------------------------------------------------------------

// P1: any zero dim -> EMPTY fallback, blockDim 1, no data access.
TEST_F(L2NormalizeTiling, tilingkey_priority1_empty_tensor)
{
    auto r = RunTiling({0, 4}, {1}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_EMPTY));
    EXPECT_EQ(r.blockDim, 1u);
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->usedCoreNum, 1);
    EXPECT_FLOAT_EQ(red->eps, 1e-4f);
    EXPECT_EQ(r.workspaceSize, 0u);
}

// P1 beats P2: zero totalNum wins even when axis is empty (would otherwise be ELEWISE).
TEST_F(L2NormalizeTiling, tilingkey_priority1_beats_empty_axis)
{
    auto r = RunTiling({0, 4}, {}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_EMPTY));
}

// P1: a zero dim in the middle also routes to EMPTY.
TEST_F(L2NormalizeTiling, tilingkey_priority1_middle_zero_dim)
{
    auto r = RunTiling({2, 0, 3}, {1}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_EMPTY));
}

// P2: empty axis list -> elementwise (s = x*x, no reduction).
TEST_F(L2NormalizeTiling, tilingkey_priority2_elewise_when_axis_empty)
{
    auto r = RunTiling({2, 3}, {}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_ELEMENTWISE, L2NormalizeTpl::MODE_ELEWISE));
    EXPECT_EQ(r.workspaceSize, 0u);
}

// P3: single tail R segment within the full-load threshold -> AR_FULLLOAD.
TEST_F(L2NormalizeTiling, tilingkey_priority3_ar_fullload)
{
    auto r = RunTiling({128, 768}, {-1}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
}

// P4: single tail R segment beyond the threshold -> AR_SPLIT_D.
TEST_F(L2NormalizeTiling, tilingkey_priority4_ar_split_d)
{
    auto r = RunTiling({4, 16384}, {1}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_SPLIT_D));
}

// P5: single non-tail R segment, R <= R_max -> ARA full-load form (rChunk == rSize).
TEST_F(L2NormalizeTiling, tilingkey_priority5_ara_fullload_form)
{
    auto r = RunTiling({4, 64, 32}, {1}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->rSize, 64u);
    EXPECT_EQ(red->rChunk, red->rSize); // full-load form is the explicit rChunk trace
    EXPECT_EQ(red->rChunk, 64u);
}

// P6: R > R_max (repeat bound 255 bites first here) -> ARA row-split form.
TEST_F(L2NormalizeTiling, tilingkey_priority6_ara_rowsplit_form)
{
    auto r = RunTiling({4, 300, 32}, {1}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->rSize, 300u);
    EXPECT_LT(red->rChunk, red->rSize); // row-split form
    EXPECT_EQ(red->rChunk, 255u);       // clamped by the repeatTimes (uint8) bound
    EXPECT_EQ(red->rChunkMax, 255u);
}

// P7: two or more R segments -> MULTI_SEG.
TEST_F(L2NormalizeTiling, tilingkey_priority7_multi_seg)
{
    auto r = RunTiling({2, 3, 4, 5}, {1, 3}, 1e-4f);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
}

// dtype (fp16/fp32) never enters the TilingKey: same routing for both dtypes.
TEST_F(L2NormalizeTiling, tilingkey_dtype_not_in_key)
{
    auto r32 = RunTiling({128, 768}, {-1}, 1e-4f, ge::DT_FLOAT, ge::DT_FLOAT);
    auto r16 = RunTiling({128, 768}, {-1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    EXPECT_EQ(r32.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r16.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r16.tilingKey, r32.tilingKey);
}

// ---------------------------------------------------------------------------
// Dimension collapse (DESIGN.md §3.4 Step 3) - observable via the reduction
// tiling fields: shape[] / strides[] / segCount / a1Size / rSize / a0Size.
// ---------------------------------------------------------------------------

// Negative axis folded by rank: [-1] is fully equivalent to [rank-1].
TEST_F(L2NormalizeTiling, collapse_negative_axis_equivalent)
{
    auto rNeg = RunTiling({2, 3, 4}, {-1}, 1e-4f);
    auto rPos = RunTiling({2, 3, 4}, {2}, 1e-4f);
    ASSERT_EQ(rNeg.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rPos.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rNeg.tilingKey, rPos.tilingKey);

    const auto* red = ReductionOf(rNeg);
    // A(2),A(3) merged -> A(6); R(4): collapsed [A(6), R(4)]
    EXPECT_EQ(red->segCount, 1u);
    EXPECT_EQ(red->a1Size, 6u);
    EXPECT_EQ(red->rSize, 4u);
    EXPECT_EQ(red->a0Size, 1u);
    EXPECT_EQ(red->shape[0], 6u);
    EXPECT_EQ(red->shape[1], 4u);
    EXPECT_EQ(red->strides[0], 4u);
    EXPECT_EQ(red->strides[1], 1u);
    // deep-compare the whole struct against the positive-axis twin
    const auto* redPos = ReductionOf(rPos);
    EXPECT_EQ(memcmp(red, redPos, sizeof(L2NormalizeReductionTilingData)), 0);
}

// Size-1 A dims are eliminated while size-1 R dims are KEPT (disambiguation:
// eliminating R would turn a non-empty axis list into segCount == 0).
TEST_F(L2NormalizeTiling, collapse_size1_adim_eliminated_rdim_kept)
{
    auto r = RunTiling({2, 1, 3}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red = ReductionOf(r);
    // A(2), R(1) kept, A(3) -> collapsed [A(2), R(1), A(3)]
    EXPECT_EQ(red->segCount, 1u);
    EXPECT_EQ(red->a1Size, 2u);
    EXPECT_EQ(red->rSize, 1u);
    EXPECT_EQ(red->a0Size, 3u);
    EXPECT_EQ(red->shape[0], 2u);
    EXPECT_EQ(red->shape[1], 1u);
    EXPECT_EQ(red->shape[2], 3u);
    EXPECT_EQ(red->strides[0], 3u);
    EXPECT_EQ(red->strides[1], 3u);
    EXPECT_EQ(red->strides[2], 1u);
    EXPECT_EQ(red->rChunk, 1u); // size-1 R: single-batch full-load form
}

// Leading size-1 A dim dropped; a size-1 R dim between A dims survives the merge.
TEST_F(L2NormalizeTiling, collapse_leading_size1_adim)
{
    auto r = RunTiling({1, 5, 1, 7}, {2}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    const auto* red = ReductionOf(r);
    // A(1) dropped, A(5), R(1), A(7) -> collapsed [A(5), R(1), A(7)]
    EXPECT_EQ(red->segCount, 1u);
    EXPECT_EQ(red->a1Size, 5u);
    EXPECT_EQ(red->rSize, 1u);
    EXPECT_EQ(red->a0Size, 7u);
    EXPECT_EQ(red->shape[0], 5u);
    EXPECT_EQ(red->shape[1], 1u);
    EXPECT_EQ(red->shape[2], 7u);
    EXPECT_EQ(red->strides[0], 7u);
    EXPECT_EQ(red->strides[1], 7u);
    EXPECT_EQ(red->strides[2], 1u);
}

// Adjacent same-type dims merge: axis=[1,2] collapses R(3),R(4) into R(12) on the tail.
TEST_F(L2NormalizeTiling, collapse_adjacent_rdims_merged)
{
    auto r = RunTiling({2, 3, 4}, {1, 2}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->segCount, 1u);
    EXPECT_EQ(red->a1Size, 2u);
    EXPECT_EQ(red->rSize, 12u); // 3 * 4
    EXPECT_EQ(red->a0Size, 1u);
    EXPECT_EQ(red->shape[0], 2u);
    EXPECT_EQ(red->shape[1], 12u);
}

// Adjacent leading R dims merge into a non-tail R: axis=[0,1] -> [R(6), A(4)] -> ARA.
TEST_F(L2NormalizeTiling, collapse_adjacent_leading_rdims_merged)
{
    auto r = RunTiling({2, 3, 4}, {0, 1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->segCount, 1u);
    EXPECT_EQ(red->a1Size, 1u);
    EXPECT_EQ(red->rSize, 6u); // 2 * 3
    EXPECT_EQ(red->a0Size, 4u);
    EXPECT_EQ(red->shape[0], 6u);
    EXPECT_EQ(red->shape[1], 4u);
}

// Two separated R segments: segCount == 2 -> MULTI_SEG, with row-major strides.
TEST_F(L2NormalizeTiling, collapse_two_r_segments)
{
    auto r = RunTiling({2, 3, 4, 5}, {1, 3}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->segCount, 2u);
    EXPECT_EQ(red->a1Size, 2u);
    EXPECT_EQ(red->rSize, 3u); // first R segment
    EXPECT_EQ(red->a0Size, 4u);
    EXPECT_EQ(red->shape[0], 2u);
    EXPECT_EQ(red->shape[1], 3u);
    EXPECT_EQ(red->shape[2], 4u);
    EXPECT_EQ(red->shape[3], 5u);
    EXPECT_EQ(red->strides[0], 60u);
    EXPECT_EQ(red->strides[1], 20u);
    EXPECT_EQ(red->strides[2], 5u);
    EXPECT_EQ(red->strides[3], 1u);
}

// Duplicate axes are equivalently deduplicated (sorted-unique), mixing negatives.
TEST_F(L2NormalizeTiling, collapse_duplicate_axis_dedup)
{
    auto r = RunTiling({2, 3}, {1, 1}, 1e-4f);
    auto rRef = RunTiling({2, 3}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rRef.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, rRef.tilingKey);
    EXPECT_EQ(memcmp(ReductionOf(r), ReductionOf(rRef), sizeof(L2NormalizeReductionTilingData)), 0);

    auto rMix = RunTiling({2, 3}, {-1, 1}, 1e-4f); // -1 == 1 for rank 2
    ASSERT_EQ(rMix.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rMix.tilingKey, rRef.tilingKey);
}

// All-axes reduction degenerates to a single [R(total)] row group (single core).
TEST_F(L2NormalizeTiling, collapse_all_axes_reduce)
{
    auto r = RunTiling({2, 3}, {0, 1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->segCount, 1u);
    EXPECT_EQ(red->a1Size, 1u);
    EXPECT_EQ(red->rSize, 6u);
    EXPECT_EQ(red->a0Size, 1u);
    EXPECT_EQ(red->shape[0], 6u);
    EXPECT_EQ(r.blockDim, 1u); // one row only
}

// Rank-8 upper bound with a tail-axis reduction: 7 kept A dims merge into A(128).
TEST_F(L2NormalizeTiling, collapse_rank8_tail_axis)
{
    auto r = RunTiling({2, 2, 2, 2, 2, 2, 2, 2}, {7}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->a1Size, 128u);
    EXPECT_EQ(red->rSize, 2u);
    EXPECT_EQ(red->a0Size, 1u);
}

// ---------------------------------------------------------------------------
// AR_FULLLOAD main path: parameter derivation (DESIGN.md §3.4 Step 4 / §3.10)
// ---------------------------------------------------------------------------

// fp32, R=768: colsAlign2VL stays 768 (already 2VL aligned), ubFactorN = 15.
TEST_F(L2NormalizeTiling, arfullload_params_fp32_r768)
{
    auto r = RunTiling({128, 768}, {-1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);

    EXPECT_EQ(red->colsAlign2VL, 768u); // CeilAlign(768, 128)
    EXPECT_EQ(red->ubFactorN, 15u);
    EXPECT_EQ(red->numChunks, 1u); // full-load: one chunk covers the whole row
    EXPECT_EQ(red->chunkCols, 768u);
    EXPECT_EQ(red->lastChunkSize, 768u);
    EXPECT_EQ(red->tilesTotal, 128u); // one work unit per row
    ExpectRowSplit(128, red->blockFactor, red->usedCoreNum, red->tailCoreTiles);
    EXPECT_EQ(red->blockFactor, 2u);
    EXPECT_EQ(red->usedCoreNum, 64u);
    EXPECT_EQ(red->tailCoreTiles, 2u);
    EXPECT_EQ(r.blockDim, 64u);
    EXPECT_EQ(r.workspaceSize, 0u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 4);
    ExpectArFullLoadMaximal(red->ubFactorN, red->colsAlign2VL, 4);
}

// fp32, R=1024: matches the DESIGN §3.10 numeric example (U_max = 11).
TEST_F(L2NormalizeTiling, arfullload_params_fp32_r1024)
{
    auto r = RunTiling({128, 1024}, {-1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->colsAlign2VL, 1024u);
    EXPECT_EQ(red->ubFactorN, 11u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 4);
    ExpectArFullLoadMaximal(red->ubFactorN, red->colsAlign2VL, 4);
}

// fp32, R=4096, fewer rows than cores: U = 2, blockDim follows the row count.
TEST_F(L2NormalizeTiling, arfullload_params_fp32_r4096)
{
    auto r = RunTiling({8, 4096}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->colsAlign2VL, 4096u);
    EXPECT_EQ(red->ubFactorN, 2u);
    EXPECT_EQ(red->usedCoreNum, 8u); // 8 rows only
    EXPECT_EQ(r.blockDim, 8u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 4);
    ExpectArFullLoadMaximal(red->ubFactorN, red->colsAlign2VL, 4);
}

// fp16, R=1024: halved in/out queues raise the row budget to U = 19.
TEST_F(L2NormalizeTiling, arfullload_params_fp16_r1024)
{
    auto r = RunTiling({128, 1024}, {-1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->colsAlign2VL, 1024u);
    EXPECT_EQ(red->ubFactorN, 19u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 2);
    ExpectArFullLoadMaximal(red->ubFactorN, red->colsAlign2VL, 2);
}

// fp16, R=4096: DESIGN §3.10 numeric example (U_max = 4).
TEST_F(L2NormalizeTiling, arfullload_params_fp16_r4096)
{
    auto r = RunTiling({16, 4096}, {1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->colsAlign2VL, 4096u);
    EXPECT_EQ(red->ubFactorN, 4u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 2);
    ExpectArFullLoadMaximal(red->ubFactorN, red->colsAlign2VL, 2);
}

// Non-2VL-aligned rSize pads the row stride up to the next 2VL multiple.
TEST_F(L2NormalizeTiling, arfullload_colsalign_pads_to_2vl)
{
    auto r = RunTiling({4, 100}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->rSize, 100u);
    EXPECT_EQ(red->colsAlign2VL, 128u); // CeilAlign(100, 128)
    EXPECT_GE(red->ubFactorN, 1u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 4);
}

// Reduce-axis size 1 at the tail still routes through AR (rSize=1 <= threshold).
TEST_F(L2NormalizeTiling, arfullload_reduce_axis_size1_tail)
{
    auto r = RunTiling({2, 3, 1}, {2}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    // A(2),A(3) merge -> A(6); R(1) kept
    EXPECT_EQ(red->segCount, 1u);
    EXPECT_EQ(red->a1Size, 6u);
    EXPECT_EQ(red->rSize, 1u);
    EXPECT_EQ(red->a0Size, 1u);
    EXPECT_EQ(red->colsAlign2VL, 128u);
    EXPECT_GE(red->ubFactorN, 1u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 4);
}

// Full-load threshold boundary (fp32, UB 248KB): largest 2VL-aligned R that still
// holds ONE row = 11904 -> AR_FULLLOAD with ubFactorN == 1.
TEST_F(L2NormalizeTiling, arfullload_threshold_boundary_fit)
{
    auto r = RunTiling({2, 11904}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->colsAlign2VL, 11904u);
    EXPECT_EQ(red->ubFactorN, 1u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 4);
    ExpectArFullLoadMaximal(red->ubFactorN, red->colsAlign2VL, 4);
}

// Narrow-band boundary (fp32, UB 248KB): rSize=12032 sits inside (8192, ~12288],
// where the pre-fix conservative ComputeReduceBufSize (CeilAlign(repeats,8)*8*4)
// over-reserved and wrongly routed to AR_SPLIT_D; the DESIGN formula
// (ceil(repeats/8)*8*4) keeps AR_FULLLOAD with U=1 (issue_
// 20260903_reduce-tmpbuf-formula_01.md option 1 regression guard).
TEST_F(L2NormalizeTiling, arfullload_threshold_narrow_band_12032)
{
    auto r = RunTiling({2, 12032}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_FULLLOAD));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->colsAlign2VL, 12032u); // 12032 = 94 * 128, already 2VL-aligned
    EXPECT_EQ(red->ubFactorN, 1u);
    ExpectArFullLoadFitsBudget(red->ubFactorN, red->colsAlign2VL, 4);
    ExpectArFullLoadMaximal(red->ubFactorN, red->colsAlign2VL, 4);
}

// One step beyond the boundary (R = 12288): no row fits -> AR_SPLIT_D.
TEST_F(L2NormalizeTiling, arfullload_threshold_boundary_overflow)
{
    auto r = RunTiling({2, 12288}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_SPLIT_D));
}

// ---------------------------------------------------------------------------
// AR_SPLIT_D parameters (priority 4 path)
// ---------------------------------------------------------------------------

TEST_F(L2NormalizeTiling, splitd_params)
{
    auto r = RunTiling({4, 16384}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_SPLIT_D));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->ubFactorN, 1u); // split-D: row-wise two-pass scan
    EXPECT_EQ(red->colsAlign2VL, 16384u);
    const int64_t expectedChunkCols = std::min(SplitDChunkColsDesign(4), static_cast<int64_t>(16384));
    EXPECT_EQ(red->chunkCols, static_cast<uint64_t>(expectedChunkCols));
    EXPECT_EQ(red->numChunks, static_cast<uint64_t>(CeilDivN(16384, expectedChunkCols)));
    EXPECT_EQ(red->lastChunkSize,
              static_cast<uint64_t>(16384 - (CeilDivN(16384, expectedChunkCols) - 1) * expectedChunkCols));
    EXPECT_EQ(red->usedCoreNum, 4u); // 4 rows
    EXPECT_EQ(r.blockDim, 4u);
    EXPECT_EQ(r.workspaceSize, 0u);
}

// ---------------------------------------------------------------------------
// ARA_STRIDED parameters (priority 5/6 paths)
// ---------------------------------------------------------------------------

TEST_F(L2NormalizeTiling, ara_params_fullload_form)
{
    auto r = RunTiling({4, 64, 32}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->a1Size, 4u);
    EXPECT_EQ(red->rSize, 64u);
    EXPECT_EQ(red->a0Size, 32u);
    EXPECT_EQ(red->tileA0Len, 32);    // A0 fully covered by one tile
    EXPECT_EQ(red->alignedCols, 32u); // 32B aligned columns
    EXPECT_EQ(red->a0Outer, 1u);
    EXPECT_EQ(red->rChunkMax, 64u);
    EXPECT_EQ(red->rChunk, 64u);    // == rSize -> full-load form
    EXPECT_EQ(red->tilesTotal, 4u); // a1Size * a0Outer
    EXPECT_EQ(red->usedCoreNum, 4u);
    EXPECT_EQ(r.blockDim, 4u);
    EXPECT_EQ(r.workspaceSize, 0u);
}

// Spec boundary case [2,1,3] axis=[1]: ARA with a size-1 R segment (rChunk == 1).
TEST_F(L2NormalizeTiling, ara_params_size1_rdim)
{
    auto r = RunTiling({2, 1, 3}, {1}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->rChunkMax, 1u); // max(1, min(rSize, 255, R_ub)) floor
    EXPECT_EQ(red->rChunk, 1u);
    EXPECT_EQ(red->tileA0Len, 3);
    EXPECT_EQ(red->alignedCols, 8u); // CeilAlign(3, 8)
    EXPECT_EQ(red->a0Outer, 1u);
}

// ---------------------------------------------------------------------------
// ELEWISE parameters (priority 2 path)
// ---------------------------------------------------------------------------

TEST_F(L2NormalizeTiling, elewise_params_small)
{
    auto r = RunTiling({1000}, {}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_ELEMENTWISE, L2NormalizeTpl::MODE_ELEWISE));
    const auto* ew = ElewiseOf(r);
    EXPECT_EQ(ew->totalNum, 1000);
    EXPECT_EQ(ew->blockFormer, 1024); // CeilAlign(ceil(1000/1), 512)
    EXPECT_EQ(ew->blockNum, 1);
    EXPECT_EQ(ew->blockTail, 1000);
    EXPECT_EQ(ew->ubFormer, 15360); // (245760*8)/(4*32), 64-element aligned
    EXPECT_EQ(ew->ubLoopOfFormerBlock, 0);
    EXPECT_EQ(ew->ubTailOfFormerBlock, 1024);
    EXPECT_EQ(ew->ubLoopOfTailBlock, 0);
    EXPECT_EQ(ew->ubTailOfTailBlock, 1000);
    EXPECT_EQ(ew->usedCoreNum, 1);
    EXPECT_EQ(r.blockDim, 1u);
    EXPECT_EQ(r.workspaceSize, 0u);
}

TEST_F(L2NormalizeTiling, elewise_params_multicore)
{
    auto r = RunTiling({512, 4096}, {}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    const auto* ew = ElewiseOf(r);
    EXPECT_EQ(ew->totalNum, 2097152);
    EXPECT_EQ(ew->blockFormer, 32768);
    EXPECT_EQ(ew->blockNum, 64);
    EXPECT_EQ(ew->blockTail, 32768);
    EXPECT_EQ(ew->ubLoopOfFormerBlock, 2); // 32768 / 15360
    EXPECT_EQ(ew->ubTailOfFormerBlock, 2048);
    EXPECT_EQ(ew->ubLoopOfTailBlock, 2);
    EXPECT_EQ(ew->ubTailOfTailBlock, 2048);
    EXPECT_EQ(ew->usedCoreNum, 64);
    EXPECT_EQ(r.blockDim, 64u);
}

// fp16 doubles the element budget of one UB tile (es = 2).
TEST_F(L2NormalizeTiling, elewise_params_fp16_ubformer)
{
    auto r = RunTiling({1000}, {}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    const auto* ew = ElewiseOf(r);
    EXPECT_EQ(ew->ubFormer, 30720); // (245760*8)/(4*16), 128-element aligned
}

// ---------------------------------------------------------------------------
// Rejections - public error contract (spec error_codes)
// ---------------------------------------------------------------------------

// dtype outside {FLOAT16, FLOAT} -> dtype_not_supported.
TEST_F(L2NormalizeTiling, reject_invalid_dtype)
{
    EXPECT_EQ(RunTiling({32, 512}, {1}, 1e-4f, ge::DT_INT32, ge::DT_INT32).status, ge::GRAPH_FAILED);
}

// y dtype must equal x dtype (one-in-one-out contract).
TEST_F(L2NormalizeTiling, reject_output_dtype_mismatch)
{
    EXPECT_EQ(RunTiling({32, 512}, {1}, 1e-4f, ge::DT_FLOAT, ge::DT_FLOAT16).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({32, 512}, {1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT).status, ge::GRAPH_FAILED);
}

// rank 0 scalar -> shape_mismatch (spec: rank must be within [1, 8]).
TEST_F(L2NormalizeTiling, reject_rank_zero)
{
    EXPECT_EQ(RunTiling({}, {}, 1e-4f).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({}, {0}, 1e-4f).status, ge::GRAPH_FAILED);
}

// rank 9 exceeds the ND 1D-8D support ceiling -> shape_mismatch.
TEST_F(L2NormalizeTiling, reject_rank_nine)
{
    EXPECT_EQ(RunTiling({1, 1, 1, 1, 1, 1, 1, 1, 1}, {0}, 1e-4f).status, ge::GRAPH_FAILED);
}

// axis out of [-rank, rank) -> attribute_value_out_of_range.
TEST_F(L2NormalizeTiling, reject_axis_out_of_range)
{
    EXPECT_EQ(RunTiling({2, 3}, {2}, 1e-4f).status, ge::GRAPH_FAILED);    // positive OOB
    EXPECT_EQ(RunTiling({2, 3}, {-3}, 1e-4f).status, ge::GRAPH_FAILED);   // negative OOB
    EXPECT_EQ(RunTiling({2, 3}, {0, 2}, 1e-4f).status, ge::GRAPH_FAILED); // one bad member poisons the list
}

// Boundary values -rank and rank-1 are both legal.
TEST_F(L2NormalizeTiling, accept_axis_boundaries)
{
    auto rLow = RunTiling({2, 3}, {-2}, 1e-4f); // == axis 0
    auto rRef = RunTiling({2, 3}, {0}, 1e-4f);
    ASSERT_EQ(rLow.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rRef.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rLow.tilingKey, rRef.tilingKey);
    EXPECT_EQ(memcmp(ReductionOf(rLow), ReductionOf(rRef), sizeof(L2NormalizeReductionTilingData)), 0);

    auto rHigh = RunTiling({2, 3}, {1}, 1e-4f); // rank-1
    EXPECT_EQ(rHigh.status, ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// eps verbatim passthrough - NO value/range validation (spec red line)
// ---------------------------------------------------------------------------

TEST_F(L2NormalizeTiling, eps_zero_accepted_and_passed_through)
{
    auto r = RunTiling({2, 3}, {1}, 0.0f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(ReductionOf(r)->eps, 0.0f);
}

TEST_F(L2NormalizeTiling, eps_negative_accepted_and_passed_through)
{
    auto r = RunTiling({2, 3}, {1}, -1.0f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(ReductionOf(r)->eps, -1.0f);
}

TEST_F(L2NormalizeTiling, eps_large_accepted_and_passed_through)
{
    auto r = RunTiling({2, 3}, {1}, 1e30f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(ReductionOf(r)->eps, 1e30f);
}

// NaN eps must survive bit-exact as well: the host must not even canonicalize it.
TEST_F(L2NormalizeTiling, eps_nan_accepted_bit_exact)
{
    const float nanEps = std::nanf("");
    auto r = RunTiling({2, 3}, {1}, nanEps);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    uint32_t got = 0;
    uint32_t want = 0;
    std::memcpy(&got, &ReductionOf(r)->eps, sizeof(got));
    std::memcpy(&want, &nanEps, sizeof(want));
    EXPECT_EQ(got, want);
}

// The elementwise partition also forwards eps verbatim.
TEST_F(L2NormalizeTiling, eps_passthrough_on_elewise_path)
{
    auto r = RunTiling({2, 3}, {}, -1.0f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(ElewiseOf(r)->eps, -1.0f);
}

// ---------------------------------------------------------------------------
// TilingParse: compile info carries the runtime platform facts (core count / UB
// size), never hardcoded literals (DESIGN.md §3.4 Step 2).
// ---------------------------------------------------------------------------
TEST_F(L2NormalizeTiling, tiling_parse_fills_compile_info_from_platform)
{
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                              "Intrinsic_fix_pipe_l0c2out": false,
                              "Intrinsic_data_move_l12ub": true,
                              "Intrinsic_data_move_l0c2ub": true,
                              "Intrinsic_data_move_out2l1_nd2nz": false,
                              "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                              "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                              "CORE_NUM": 64, "vector_core_cnt": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::L2NormalizeCompileInfo compile_info;

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->tiling_parse, nullptr);
    auto tiling_parse_func = op_impl->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    auto* parse_ctx = kernel_holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parse_ctx, nullptr);
    ASSERT_NE(parse_ctx->GetPlatformInfo(), nullptr);
    parse_ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(compile_info.coreNum, 64u);
    EXPECT_EQ(compile_info.ubSize, 253952u);
}

// ---------------------------------------------------------------------------
// Iteration-2 A2: MULTI_SEG inner cost models - independent re-implementation of
// the DESIGN.md §3.9/§3.10 buffer accounting (evaluated at the batch caps the
// kernel actually allocates; adopted from probe_multi_seg, generalized over es).
// ---------------------------------------------------------------------------
namespace {
constexpr int64_t kVlBytesN = kVlFp32 * 4; // 256B vector-register slack unit

// AR inner block [rowsB, colC]: x rows at the dtype 32B stride, sq rows at the 2VL stride.
int64_t MsCostArBlockDesign(int64_t rowsB, int64_t colC, int64_t alignedAcc, int64_t es)
{
    const int64_t xNumBlock = (es == 4) ? 8 : 16;
    const int64_t xRowStride = CeilAlignN(colC, xNumBlock);
    const int64_t colsAlign2Vl = CeilAlignN(colC, kArRowAlign2Vl);
    int64_t bytes = 0;
    bytes += 4 * (rowsB * xRowStride * es + kVlBytesN);        // in x2 + out x2
    bytes += rowsB * colsAlign2Vl * 4 + kVlBytesN;             // sqBuf (fp32)
    bytes += (CeilAlignN(rowsB, kVlFp32) + kVlFp32) * 4;       // tmpSumBuf
    bytes += (1 + kVlFp32) * 4;                                // partialBuf (AR floor)
    bytes += 2 * (alignedAcc + kVlFp32) * 4;                   // accBuf + denBuf
    bytes += ComputeReduceBufSizeDesign(rowsB * colsAlign2Vl); // tmpBuf (ReduceSum)
    return bytes;
}

// ARA inner tile [rB, cB]: x rows at the dtype 32B stride, sq rows at the fp32 32B stride.
int64_t MsCostAraTileDesign(int64_t rB, int64_t cB, int64_t alignedAcc, int64_t es)
{
    const int64_t xNumBlock = (es == 4) ? 8 : 16;
    const int64_t xRowStride = CeilAlignN(cB, xNumBlock);
    const int64_t alignedCols = CeilAlignN(cB, static_cast<int64_t>(8)); // sq is fp32
    int64_t bytes = 0;
    bytes += 4 * (rB * xRowStride * es + kVlBytesN);       // in x2 + out x2
    bytes += rB * alignedCols * 4 + kVlBytesN;             // sqBuf (fp32)
    bytes += (CeilAlignN(rB, kVlFp32) + kVlFp32) * 4;      // tmpSumBuf
    bytes += (alignedCols + kVlFp32) * 4;                  // partialBuf
    bytes += 2 * (alignedAcc + kVlFp32) * 4;               // accBuf + denBuf
    bytes += ComputeReduceBufSizeDesign(rB * alignedCols); // tmpBuf
    return bytes;
}

// DESIGN §3.4 Step 4 ARA two-step rChunkMax formula (independent re-implementation):
// 1) R_ub from the row-batch UB inequality with tmpBuf at its 4096 floor;
// 2) re-verify with the exact ComputeReduceBufSize, decrement on violation;
// 3) clamp by the repeat bound: max(1, min(rSize, 255, R_ub)).
int64_t AraChunkMaxDesign(int64_t rSize, int64_t alignedCols, int64_t es)
{
    const int64_t perElemBytes = 4 * es + 4;
    int64_t rUb = FloorDivN(kUbBudget - alignedCols * 4 - static_cast<int64_t>(4096), perElemBytes * alignedCols);
    rUb = std::max(rUb, static_cast<int64_t>(1));
    while (rUb >= 1) {
        const int64_t bytes = perElemBytes * rUb * alignedCols + alignedCols * 4 +
                              ComputeReduceBufSizeDesign(rUb * alignedCols);
        if (bytes <= kUbBudget) {
            break;
        }
        rUb--;
    }
    const int64_t rChunkMax = std::min(std::min(rSize, static_cast<int64_t>(255)), rUb);
    return std::max(rChunkMax, static_cast<int64_t>(1));
}

// Every LOOPED even-slot accStrides entry (dims 2 .. lastA-2) must keep the
// segment-merge start offsets on 8-fp32-slot (32B) boundaries; the innermost
// even slot (lastA) is the extent dim, not looped - its stride is the value-1
// placeholder by design (issue multi-seg-acc-alignment item 1).
void ExpectAccStrides32bAligned(const L2NormalizeReductionTilingData& red)
{
    const int32_t dimCount = static_cast<int32_t>(red.dimCount);
    const int32_t lastA = red.endsWithA ? (dimCount - 1) : (dimCount - 2);
    for (int32_t j = 2; j < lastA; j += 2) {
        EXPECT_NE(red.accStrides[j], 0u) << "accStrides[" << j << "] missing";
        EXPECT_EQ(red.accStrides[j] % 8u, 0u) << "accStrides[" << j << "] not 8-slot aligned";
    }
    if (lastA >= 2) {
        EXPECT_EQ(red.accStrides[lastA], 1u); // extent dim placeholder (phys width = alignedAcc)
    }
}
} // namespace

// ---------------------------------------------------------------------------
// MULTI_SEG full branch (priority 7) - iteration-2 TilingData family fields
// (dimCount / endsWithA / accTotal / alignedAcc / accStrides, DESIGN.md §3.4
// Step 4 MULTI_SEG row + issue_20260903_multi-seg-acc-alignment_01.md)
// ---------------------------------------------------------------------------

// Spec boundary case 4 shape [2,3,4] x axis=[0,2] (the issue's 32B-alignment trigger
// case): R-leading sequence gets A[1] prepended -> dimCount 4, ends with R (AR inner).
TEST_F(L2NormalizeTiling, mseg_bc4_alignment_trigger_ar_inner)
{
    auto r = RunTiling({2, 3, 4}, {0, 2}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    // normalized sequence [A(1), R(2), A(3), R(4)]
    EXPECT_EQ(red->dimCount, 4u);
    EXPECT_EQ(red->endsWithA, 0u);
    EXPECT_EQ(red->segCount, 2u);
    EXPECT_EQ(red->a1Size, 1u);
    EXPECT_EQ(red->rSize, 2u);
    EXPECT_EQ(red->a0Size, 3u);
    EXPECT_EQ(red->shape[0], 1u);
    EXPECT_EQ(red->shape[1], 2u);
    EXPECT_EQ(red->shape[2], 3u);
    EXPECT_EQ(red->shape[3], 4u);
    EXPECT_EQ(red->strides[0], 24u);
    EXPECT_EQ(red->strides[1], 12u);
    EXPECT_EQ(red->strides[2], 4u);
    EXPECT_EQ(red->strides[3], 1u);
    // accumulator layout: extent 3 padded to 8 fp32 slots (= 32B)
    EXPECT_EQ(red->accTotal, 3u);
    EXPECT_EQ(red->alignedAcc, 8u);
    EXPECT_EQ(red->accStrides[2], 1u); // extent dim placeholder; blocks are phys[2]-wide
    // AR inner block params: row batch = A(3), cols = R(4)
    EXPECT_EQ(red->ubFactorN, 3u); // rowsB = innerRows, no budget pressure
    EXPECT_EQ(red->chunkCols, 4u);
    EXPECT_EQ(red->tileA0Len, 1);
    EXPECT_EQ(red->rChunkMax, 1u);
    EXPECT_EQ(red->alignedCols, 0u); // ARA family field unused on the AR inner form
    // single group -> single core
    EXPECT_EQ(red->tilesTotal, 1u);
    EXPECT_EQ(red->usedCoreNum, 1);
    EXPECT_EQ(r.blockDim, 1u);
    EXPECT_EQ(r.workspaceSize, 0u);
    ExpectAccStrides32bAligned(*red);

    // fp16/fp32 produce byte-identical MULTI_SEG params on this shape (dtype only
    // enters the cost model, both dtypes fit): whole-struct memcmp.
    auto r16 = RunTiling({2, 3, 4}, {0, 2}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r16.tilingKey, r.tilingKey);
    EXPECT_EQ(memcmp(ReductionOf(r16), red, sizeof(L2NormalizeReductionTilingData)), 0);
}

// A-leading two-R-segment case [2,3,4,5] x axis=[1,3]: no prepend, AR inner block,
// accumulator width = CeilAlign(A(4), 8) = 8 slots.
TEST_F(L2NormalizeTiling, mseg_ar_inner_params)
{
    auto r = RunTiling({2, 3, 4, 5}, {1, 3}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->dimCount, 4u);
    EXPECT_EQ(red->endsWithA, 0u);
    EXPECT_EQ(red->shape[0], 2u);
    EXPECT_EQ(red->shape[1], 3u);
    EXPECT_EQ(red->shape[2], 4u);
    EXPECT_EQ(red->shape[3], 5u);
    EXPECT_EQ(red->strides[0], 60u);
    EXPECT_EQ(red->strides[1], 20u);
    EXPECT_EQ(red->strides[2], 5u);
    EXPECT_EQ(red->strides[3], 1u);
    EXPECT_EQ(red->accTotal, 4u);
    EXPECT_EQ(red->alignedAcc, 8u); // CeilAlign(4, 8): 4 valid + 4 padding slots
    EXPECT_EQ(red->accStrides[2], 1u);
    EXPECT_EQ(red->ubFactorN, 4u); // rowsB = innerRows = A(4)
    EXPECT_EQ(red->chunkCols, 5u); // cols = innerCols = R(5)
    EXPECT_EQ(red->rChunkMax, 1u);
    EXPECT_EQ(red->tileA0Len, 1);
    // two groups spread over 64 cores -> one per core
    EXPECT_EQ(red->tilesTotal, 2u);
    EXPECT_EQ(red->blockFactor, 1u);
    EXPECT_EQ(red->usedCoreNum, 2);
    EXPECT_EQ(red->tailCoreTiles, 1u);
    EXPECT_EQ(r.blockDim, 2u);
    ExpectAccStrides32bAligned(*red);
}

// R-leading [2,3,4,5] x axis=[0,2]: A[1] prepend + endsWithA=1 (ARA inner tile),
// nested accumulator layout: extent 5 -> 8 slots, A(3) stride = 8 slots.
TEST_F(L2NormalizeTiling, mseg_rleading_a1_prepend)
{
    auto r = RunTiling({2, 3, 4, 5}, {0, 2}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    // normalized sequence [A(1), R(2), A(3), R(4), A(5)]
    EXPECT_EQ(red->dimCount, 5u);
    EXPECT_EQ(red->endsWithA, 1u);
    EXPECT_EQ(red->shape[0], 1u); // prepended group dim
    EXPECT_EQ(red->shape[1], 2u);
    EXPECT_EQ(red->shape[2], 3u);
    EXPECT_EQ(red->shape[3], 4u);
    EXPECT_EQ(red->shape[4], 5u);
    EXPECT_EQ(red->strides[0], 120u);
    EXPECT_EQ(red->strides[1], 60u);
    EXPECT_EQ(red->strides[2], 20u);
    EXPECT_EQ(red->strides[3], 5u);
    EXPECT_EQ(red->strides[4], 1u);
    // accumulator: accTotal = 3*5 logical, alignedAcc = 3*8 = 24 physical slots
    EXPECT_EQ(red->accTotal, 15u);
    EXPECT_EQ(red->alignedAcc, 24u);
    EXPECT_EQ(red->accStrides[2], 8u); // A(3) strides over 8-slot padded blocks
    EXPECT_EQ(red->accStrides[4], 1u); // innermost extent placeholder
    // ARA inner tile params: rows = R(4), cols = A0(5)
    EXPECT_EQ(red->rChunkMax, 4u);
    EXPECT_EQ(red->tileA0Len, 5);    // innerCols < 8: kept verbatim
    EXPECT_EQ(red->alignedCols, 8u); // CeilAlign(5, 8) fp32 slots
    EXPECT_EQ(red->ubFactorN, 1u);   // ARA form: row batch carried by rChunkMax
    EXPECT_EQ(red->chunkCols, 1u);   // AR form: unused
    EXPECT_EQ(red->tilesTotal, 1u);  // groupCount = 1
    EXPECT_EQ(r.blockDim, 1u);
    ExpectAccStrides32bAligned(*red);
}

// Deeper nesting [2,3,5,7,3] x axis=[1,3]: alignedAcc = 5 blocks x 8 slots = 40
// (every merge start offset lands on an 8-fp32-slot = 32B boundary).
TEST_F(L2NormalizeTiling, mseg_accstrides_padded_layout_nested)
{
    auto r = RunTiling({2, 3, 5, 7, 3}, {1, 3}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->dimCount, 5u);
    EXPECT_EQ(red->endsWithA, 1u);
    EXPECT_EQ(red->accTotal, 15u);   // 5 * 3 logical accumulator elements
    EXPECT_EQ(red->alignedAcc, 40u); // 5 * CeilAlign(3, 8) physical slots
    EXPECT_EQ(red->accStrides[2], 8u);
    EXPECT_EQ(red->accStrides[4], 1u);
    // ARA inner tile: rows = R(7), cols = A0(3)
    EXPECT_EQ(red->rChunkMax, 7u);
    EXPECT_EQ(red->tileA0Len, 3);
    EXPECT_EQ(red->alignedCols, 8u); // fp32: CeilAlign(3, 8)
    EXPECT_EQ(red->a0Size, 15u);
    EXPECT_EQ(red->rSize, 3u);
    ExpectAccStrides32bAligned(*red);

    // dtype divergence on the same shape: fp16 alignedCols uses the 16-element block.
    auto r16 = RunTiling({2, 3, 5, 7, 3}, {1, 3}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->dimCount, 5u);
    EXPECT_EQ(red16->endsWithA, 1u);
    EXPECT_EQ(red16->alignedAcc, 40u);               // accumulator layout is dtype-independent (fp32 slots)
    EXPECT_EQ(red16->alignedCols, 16u);              // fp16: CeilAlign(3, 16)
    EXPECT_NE(red16->alignedCols, red->alignedCols); // 8 vs 16: dtype-aware row stride
}

// Rank-8 upper bound with 4 R segments: after the A[1] prepend dimCount hits the
// COLLAPSE_CAP=9 ceiling; the recursive accStrides stay on 8-slot multiples
// (72 = 3x24, 24 = 3x8, 8 = CeilAlign(3,8)).
TEST_F(L2NormalizeTiling, mseg_rank8_dimcount9_cap)
{
    auto r = RunTiling({2, 3, 2, 3, 2, 3, 2, 3}, {0, 2, 4, 6}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->segCount, 4u);
    EXPECT_EQ(red->dimCount, 9u); // 8 collapsed + A[1] prepend = COLLAPSE_CAP
    EXPECT_EQ(red->endsWithA, 1u);
    EXPECT_EQ(red->shape[0], 1u);
    EXPECT_EQ(red->shape[8], 3u);
    EXPECT_EQ(red->strides[0], 1296u);
    EXPECT_EQ(red->strides[8], 1u);
    EXPECT_EQ(red->accTotal, 81u);    // 3^4 logical
    EXPECT_EQ(red->alignedAcc, 216u); // 3 * 72 physical slots
    EXPECT_EQ(red->accStrides[2], 72u);
    EXPECT_EQ(red->accStrides[4], 24u);
    EXPECT_EQ(red->accStrides[6], 8u);
    EXPECT_EQ(red->accStrides[8], 1u);
    EXPECT_EQ(red->rChunkMax, 2u); // innermost R(2)
    EXPECT_EQ(red->tileA0Len, 3);
    EXPECT_EQ(red->alignedCols, 8u);
    ExpectAccStrides32bAligned(*red);
}

// Group split across cores: groupCount=100 > 64 cores -> blockFactor=2, 50 cores used.
TEST_F(L2NormalizeTiling, mseg_group_split_multicore)
{
    auto r = RunTiling({100, 3, 4, 5}, {1, 3}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->dimCount, 4u);
    EXPECT_EQ(red->endsWithA, 0u);
    EXPECT_EQ(red->accTotal, 4u);
    EXPECT_EQ(red->alignedAcc, 8u);
    EXPECT_EQ(red->tilesTotal, 100u); // one work unit per group
    EXPECT_EQ(red->blockFactor, 2u);
    EXPECT_EQ(red->usedCoreNum, 50);
    EXPECT_EQ(red->tailCoreTiles, 2u); // 100 - 49*2
    EXPECT_EQ(r.blockDim, 50u);
}

// AR inner block under UB pressure: innerCols=100000 halves down the //2 chain to
// 781 (fp32) / 1562 (fp16) - the dtype enters through the x row stride
// (CeilAlign(c, 8)*4 vs CeilAlign(c, 16)*2 bytes).
TEST_F(L2NormalizeTiling, mseg_ar_inner_budget_shrink_dtype_pair)
{
    auto r32 = RunTiling({2, 3, 8, 100000}, {1, 3}, 1e-4f);
    ASSERT_EQ(r32.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r32.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red32 = ReductionOf(r32);
    EXPECT_EQ(red32->dimCount, 4u);
    EXPECT_EQ(red32->endsWithA, 0u);
    EXPECT_EQ(red32->alignedAcc, 8u);
    EXPECT_EQ(red32->ubFactorN, 8u);   // rowsFull = A(8) fits after the column shrink
    EXPECT_EQ(red32->chunkCols, 781u); // 100000 / 2^7 (halving chain at the row floor)
    EXPECT_LE(MsCostArBlockDesign(static_cast<int64_t>(red32->ubFactorN), static_cast<int64_t>(red32->chunkCols), 8, 4),
              kUbBudget);
    EXPECT_GT(MsCostArBlockDesign(8, 1562, 8, 4), kUbBudget); // one halving step coarser: over

    auto r16 = RunTiling({2, 3, 8, 100000}, {1, 3}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->endsWithA, 0u);
    EXPECT_EQ(red16->ubFactorN, 8u);
    EXPECT_EQ(red16->chunkCols, 1562u);            // 100000 / 2^6: fp16 halves the row bytes
    EXPECT_NE(red16->chunkCols, red32->chunkCols); // dtype divergence
    EXPECT_LE(MsCostArBlockDesign(8, 1562, 8, 2), kUbBudget);
    EXPECT_GT(MsCostArBlockDesign(8, 3125, 8, 2), kUbBudget); // one halving step coarser: over
}

// AR inner row-batch 8-alignment: rowsFull=20 fits the budget directly, the issue
// countermeasure converges ubFactorN down to the 8-multiple 16 (issue item 2).
TEST_F(L2NormalizeTiling, mseg_ar_inner_rows_aligndown_to_8)
{
    auto r = RunTiling({2, 3, 20, 64}, {1, 3}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->dimCount, 4u);
    EXPECT_EQ(red->endsWithA, 0u);
    EXPECT_EQ(red->accTotal, 20u);
    EXPECT_EQ(red->alignedAcc, 24u); // CeilAlign(20, 8)
    EXPECT_EQ(red->ubFactorN, 16u);  // AlignDown(20, 8)
    EXPECT_EQ(red->ubFactorN % 8u, 0u);
    EXPECT_EQ(red->chunkCols, 64u);                           // no column pressure
    EXPECT_LE(MsCostArBlockDesign(20, 64, 24, 4), kUbBudget); // 20 rows fit; alignment is the shaper
}

// AR inner row-batch decrement loop: rowsFull=1000 cannot fit even at the halved
// chunk width -> rowsB walks down to the budget edge, then converges to the
// 8-multiple batch (ubFactorN = 8; the accumulator itself is 1000 slots here).
TEST_F(L2NormalizeTiling, mseg_ar_inner_row_decrement)
{
    auto r = RunTiling({2, 3, 1000, 100000}, {1, 3}, 1e-4f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red = ReductionOf(r);
    EXPECT_EQ(red->dimCount, 4u);
    EXPECT_EQ(red->endsWithA, 0u);
    EXPECT_EQ(red->accTotal, 1000u);
    EXPECT_EQ(red->alignedAcc, 1000u); // A(1000) already an 8-multiple: no padding
    EXPECT_EQ(red->accStrides[2], 1u); // extent placeholder
    EXPECT_EQ(red->shape[2], 1000u);
    EXPECT_EQ(red->strides[0], 300000000u);
    EXPECT_EQ(red->chunkCols, 781u); // same column halving as the 8-row case
    EXPECT_EQ(red->ubFactorN, 8u);   // 1000 -> budget edge -> AlignDown(., 8)
    EXPECT_EQ(red->ubFactorN % 8u, 0u);
    EXPECT_LE(MsCostArBlockDesign(8, 781, 1000, 4), kUbBudget);
    EXPECT_GT(MsCostArBlockDesign(1000, 781, 1000, 4), kUbBudget); // full row batch: over
}

// ARA inner tile under UB pressure: tileA0Len halves (3072 -> 1536) on fp32 while
// fp16 keeps 3072 - both stay 8-multiples; rChunkMax=3 unchanged (no row pressure).
TEST_F(L2NormalizeTiling, mseg_ara_inner_tile_shrink_dtype_pair)
{
    auto r32 = RunTiling({2, 300, 2, 3, 3072}, {1, 3}, 1e-4f);
    ASSERT_EQ(r32.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r32.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red32 = ReductionOf(r32);
    EXPECT_EQ(red32->dimCount, 5u);
    EXPECT_EQ(red32->endsWithA, 1u);
    EXPECT_EQ(red32->accTotal, 6144u);   // 2 * 3072 logical
    EXPECT_EQ(red32->alignedAcc, 6144u); // 3072 already 8-aligned: no padding here
    EXPECT_EQ(red32->accStrides[2], 3072u);
    EXPECT_EQ(red32->rChunkMax, 3u);
    EXPECT_EQ(red32->tileA0Len, 1536); // (3072/2/8)*8: one shrink step
    EXPECT_EQ(red32->alignedCols, 1536u);
    EXPECT_LE(MsCostAraTileDesign(3, 1536, 6144, 4), kUbBudget);
    EXPECT_GT(MsCostAraTileDesign(3, 3072, 6144, 4), kUbBudget); // unshrunk: over

    auto r16 = RunTiling({2, 300, 2, 3, 3072}, {1, 3}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->endsWithA, 1u);
    EXPECT_EQ(red16->accTotal, 6144u);
    EXPECT_EQ(red16->accStrides[2], 3072u);
    EXPECT_EQ(red16->rChunkMax, 3u);
    EXPECT_EQ(red16->tileA0Len, 3072);    // fp16 row bytes halve: no shrink needed
    EXPECT_EQ(red16->alignedCols, 3072u); // CeilAlign(3072, 16) stays 3072
    EXPECT_LE(MsCostAraTileDesign(3, 3072, 6144, 2), kUbBudget);
    EXPECT_EQ(red16->tileA0Len, 2 * red32->tileA0Len); // dtype divergence trace
}

// ARA inner rChunk decrement loop: innermost R=255 with tile [255-cap, 64] exceeds
// the budget on fp32 - rChunkMax decrements to the exact fit 185 (186 violates);
// fp16 keeps the full 255 repeat cap (budget not binding).
TEST_F(L2NormalizeTiling, mseg_ara_rchunk_decrement_dtype_pair)
{
    auto r32 = RunTiling({2, 3, 2, 255, 64}, {1, 3}, 1e-4f);
    ASSERT_EQ(r32.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r32.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    const auto* red32 = ReductionOf(r32);
    EXPECT_EQ(red32->dimCount, 5u);
    EXPECT_EQ(red32->endsWithA, 1u);
    EXPECT_EQ(red32->accTotal, 128u);
    EXPECT_EQ(red32->alignedAcc, 128u);
    EXPECT_EQ(red32->accStrides[2], 64u);
    EXPECT_EQ(red32->tileA0Len, 64);
    EXPECT_EQ(red32->alignedCols, 64u);
    EXPECT_EQ(red32->ubFactorN, 1u);
    EXPECT_EQ(red32->chunkCols, 1u);
    EXPECT_EQ(red32->rChunkMax, 185u); // budget-derived, below the 255 repeat cap
    EXPECT_LE(MsCostAraTileDesign(185, 64, 128, 4), kUbBudget);
    EXPECT_GT(MsCostAraTileDesign(186, 64, 128, 4), kUbBudget); // strict maximality

    auto r16 = RunTiling({2, 3, 2, 255, 64}, {1, 3}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->rChunkMax, 255u); // repeat cap reached; UB not binding
    EXPECT_LE(MsCostAraTileDesign(255, 64, 128, 2), kUbBudget);
    EXPECT_NE(red16->rChunkMax, red32->rChunkMax); // dtype divergence: 255 vs 185
}

// eps verbatim on the MULTI_SEG path (spec boundary eps=0): no validation anywhere.
TEST_F(L2NormalizeTiling, mseg_eps_zero_passthrough)
{
    auto r = RunTiling({2, 3, 4, 5}, {1, 3}, 0.0f);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_MULTI_SEG));
    EXPECT_FLOAT_EQ(ReductionOf(r)->eps, 0.0f);
}

// Cross-branch TilingData isolation: every Fill* resets the whole struct, so the
// MULTI_SEG family is zero on single-segment branches and vice versa (the raw-byte
// write / GET_TILING_DATA_WITH_STRUCT memcpy pairing is deterministic).
TEST_F(L2NormalizeTiling, mseg_family_fields_isolated_across_branches)
{
    // single-segment AR family branches: MULTI_SEG family stays zeroed
    auto rFull = RunTiling({128, 768}, {-1}, 1e-4f);
    ASSERT_EQ(rFull.status, ge::GRAPH_SUCCESS);
    const auto* redFull = ReductionOf(rFull);
    EXPECT_EQ(redFull->dimCount, 0u);
    EXPECT_EQ(redFull->endsWithA, 0u);
    EXPECT_EQ(redFull->accTotal, 0u);
    EXPECT_EQ(redFull->alignedAcc, 0u);
    for (int32_t i = 0; i < 9; i++) {
        EXPECT_EQ(redFull->accStrides[i], 0u) << "accStrides[" << i << "]";
    }

    auto rAra = RunTiling({4, 64, 32}, {1}, 1e-4f);
    ASSERT_EQ(rAra.status, ge::GRAPH_SUCCESS);
    const auto* redAra = ReductionOf(rAra);
    EXPECT_EQ(redAra->dimCount, 0u);
    EXPECT_EQ(redAra->accTotal, 0u);
    EXPECT_EQ(redAra->alignedAcc, 0u);

    // MULTI_SEG branch: the single-segment AR/ARA fields stay zeroed/unused
    auto rMs = RunTiling({2, 3, 4, 5}, {1, 3}, 1e-4f);
    ASSERT_EQ(rMs.status, ge::GRAPH_SUCCESS);
    const auto* redMs = ReductionOf(rMs);
    EXPECT_EQ(redMs->colsAlign2VL, 0u);
    EXPECT_EQ(redMs->numChunks, 0u);
    EXPECT_EQ(redMs->lastChunkSize, 0u);
    EXPECT_EQ(redMs->a0Outer, 0u);
    EXPECT_EQ(redMs->rChunk, 0u);
    EXPECT_EQ(redMs->alignedCols, 0u); // AR inner form
    EXPECT_EQ(redMs->ubFactorN, 4u);   // carries the AR row batch instead

    // EMPTY fallback: everything zero except eps / usedCoreNum=1
    auto rEmpty = RunTiling({0, 4}, {1}, -1.0f);
    ASSERT_EQ(rEmpty.status, ge::GRAPH_SUCCESS);
    const auto* redEmpty = ReductionOf(rEmpty);
    EXPECT_FLOAT_EQ(redEmpty->eps, -1.0f);
    EXPECT_EQ(redEmpty->usedCoreNum, 1);
    EXPECT_EQ(redEmpty->dimCount, 0u);
    EXPECT_EQ(redEmpty->accTotal, 0u);
    EXPECT_EQ(redEmpty->alignedAcc, 0u);
    EXPECT_EQ(redEmpty->tilesTotal, 0u);
    EXPECT_EQ(redEmpty->shape[0], 0u);
}

// Layout guard (INTEGRATION_REPORT.md "不扰动既有字段偏移"): the MULTI_SEG family was
// appended AFTER the legacy fields, so iteration-1 whole-struct memcmp comparisons
// keep their meaning.
TEST_F(L2NormalizeTiling, tilingdata_multiseg_fields_appended_after_legacy)
{
    EXPECT_GE(offsetof(L2NormalizeReductionTilingData, dimCount),
              offsetof(L2NormalizeReductionTilingData, rChunk) + sizeof(uint64_t));
    EXPECT_GE(offsetof(L2NormalizeReductionTilingData, accStrides),
              offsetof(L2NormalizeReductionTilingData, alignedAcc) + sizeof(uint64_t));
    EXPECT_EQ(sizeof(L2NormalizeReductionTilingData),
              offsetof(L2NormalizeReductionTilingData, accStrides) + 9 * sizeof(uint64_t));
}

// ---------------------------------------------------------------------------
// ARA_STRIDED deep cases (iteration 2): dtype-aware alignedCols (fp32 8 / fp16 16
// element blocks) and the two-step rChunkMax formula (DESIGN §3.10 numeric example).
// ---------------------------------------------------------------------------

// Same shape, divergent dtype row strides: alignedCols = CeilAlign(20, 8)=24 on fp32
// vs CeilAlign(20, 16)=32 on fp16 (issue multi-seg-acc-alignment item 3: host budget
// must match the kernel's dtype-aware buffer width exactly).
TEST_F(L2NormalizeTiling, ara_aligned_cols_dtype_divergence)
{
    auto r32 = RunTiling({2, 64, 20}, {1}, 1e-4f);
    ASSERT_EQ(r32.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r32.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red32 = ReductionOf(r32);
    EXPECT_EQ(red32->a0Size, 20u);
    EXPECT_EQ(red32->tileA0Len, 20);    // a0Size below both dtype UB caps
    EXPECT_EQ(red32->alignedCols, 24u); // CeilAlign(20, 8)
    EXPECT_EQ(red32->a0Outer, 1u);
    EXPECT_EQ(red32->rChunk, red32->rSize); // full-load form
    EXPECT_EQ(red32->rChunk, 64u);
    EXPECT_EQ(red32->tilesTotal, 2u); // a1Size * a0Outer

    auto r16 = RunTiling({2, 64, 20}, {1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->tileA0Len, 20);
    EXPECT_EQ(red16->alignedCols, 32u);                // CeilAlign(20, 16)
    EXPECT_NE(red16->alignedCols, red32->alignedCols); // explicit dtype divergence
    EXPECT_EQ(red16->rChunk, 64u);
}

// tileA0Len hits the dtype-dependent UB column cap: fp32 10064 vs fp16 15104
// (FloorAlign((budget-4096)/(4*es+8), 8)); a0Outer = ceil(20000 / cap) = 2 for both;
// at the maximal tile only a single rChunk row fits -> rChunkMax floor 1.
TEST_F(L2NormalizeTiling, ara_tile_cols_ub_cap_dtype_pair)
{
    auto r32 = RunTiling({2, 64, 20000}, {1}, 1e-4f);
    ASSERT_EQ(r32.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r32.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red32 = ReductionOf(r32);
    EXPECT_EQ(red32->tileA0Len, 10064); // FloorAlign(FloorDiv(245760-4096, 24), 8)
    EXPECT_EQ(red32->alignedCols, 10064u);
    EXPECT_EQ(red32->a0Outer, 2u); // CeilDiv(20000, 10064)
    EXPECT_EQ(red32->tilesTotal, 4u);
    EXPECT_EQ(red32->rChunkMax, 1u); // one row at the maximal tile
    EXPECT_EQ(red32->rChunk, 1u);
    EXPECT_LT(red32->rChunk, red32->rSize); // row-split form at the column cap

    auto r16 = RunTiling({2, 64, 20000}, {1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->tileA0Len, 15104); // FloorAlign(FloorDiv(245760-4096, 16), 8)
    EXPECT_EQ(red16->alignedCols, 15104u);
    EXPECT_EQ(red16->a0Outer, 2u);
    EXPECT_EQ(red16->rChunkMax, 1u);
    EXPECT_GT(red16->tileA0Len, red32->tileA0Len); // fp16 halves the per-element cost
}

// DESIGN §3.10 two-step rChunkMax numeric example, C = 64 minimal tile:
// fp32 R_ub = 188 (UB bound bites BEFORE the 255 repeat bound);
// fp16 R_ub = 314 (repeat bound 255 bites, UB not binding).
TEST_F(L2NormalizeTiling, ara_rchunkmax_two_step_formula_dtype_pair)
{
    auto r32 = RunTiling({2, 300, 64}, {1}, 1e-4f);
    ASSERT_EQ(r32.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r32.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_ARA_STRIDED));
    const auto* red32 = ReductionOf(r32);
    EXPECT_EQ(red32->rSize, 300u);
    EXPECT_EQ(red32->alignedCols, 64u);
    EXPECT_EQ(red32->rChunkMax, 188u); // UB-derived, < 255
    EXPECT_EQ(red32->rChunk, 188u);    // row-split form
    EXPECT_LT(red32->rChunk, red32->rSize);
    // cross-check: the independent two-step formula agrees, and 189 rows would not fit
    EXPECT_EQ(AraChunkMaxDesign(300, 64, 4), 188);
    EXPECT_GT(20 * 189 * 64 + 64 * 4 + ComputeReduceBufSizeDesign(189 * 64), kUbBudget);
    EXPECT_LE(20 * 188 * 64 + 64 * 4 + ComputeReduceBufSizeDesign(188 * 64), kUbBudget);

    auto r16 = RunTiling({2, 300, 64}, {1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->rChunkMax, 255u); // repeat bound bites (UB bound 314 not binding)
    EXPECT_EQ(red16->rChunk, 255u);
    EXPECT_EQ(AraChunkMaxDesign(300, 64, 2), 255);
    EXPECT_LE(12 * 255 * 64 + 64 * 4 + ComputeReduceBufSizeDesign(255 * 64), kUbBudget);
    EXPECT_NE(red16->rChunkMax, red32->rChunkMax); // 188 vs 255: dtype divergence
}

// ---------------------------------------------------------------------------
// AR_SPLIT_D dtype pair (iteration 2): fp16 halves the per-element cost of the
// two-pass chunk scan -> chunkCols 20128 vs 12080, numChunks 2 vs 3.
// ---------------------------------------------------------------------------

TEST_F(L2NormalizeTiling, splitd_params_dtype_pair)
{
    auto r32 = RunTiling({2, 32768}, {1}, 1e-4f);
    ASSERT_EQ(r32.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r32.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_SPLIT_D));
    const auto* red32 = ReductionOf(r32);
    EXPECT_EQ(red32->ubFactorN, 1u);
    EXPECT_EQ(red32->chunkCols, static_cast<uint64_t>(SplitDChunkColsDesign(4))); // 12080
    EXPECT_EQ(red32->chunkCols, 12080u);
    EXPECT_EQ(red32->numChunks, 3u);
    EXPECT_EQ(red32->lastChunkSize, 8608u); // 32768 - 2*12080
    EXPECT_EQ(red32->usedCoreNum, 2u);
    EXPECT_EQ(r32.workspaceSize, 0u);

    auto r16 = RunTiling({2, 32768}, {1}, 1e-4f, ge::DT_FLOAT16, ge::DT_FLOAT16);
    ASSERT_EQ(r16.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(r16.tilingKey, ExpectedTilingKey(L2NormalizeTpl::PARTITION_REDUCTION, L2NormalizeTpl::MODE_AR_SPLIT_D));
    const auto* red16 = ReductionOf(r16);
    EXPECT_EQ(red16->chunkCols, static_cast<uint64_t>(SplitDChunkColsDesign(2))); // 20128
    EXPECT_EQ(red16->chunkCols, 20128u);
    EXPECT_EQ(red16->numChunks, 2u);
    EXPECT_EQ(red16->lastChunkSize, 12640u);       // 32768 - 20128
    EXPECT_NE(red16->chunkCols, red32->chunkCols); // explicit dtype divergence
    EXPECT_NE(red16->numChunks, red32->numChunks);
    EXPECT_EQ(r16.workspaceSize, 0u);
}
