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
 * \file test_inplace_apply_adam_with_amsgrad_tiling.cpp
 * \brief Tiling UT for InplaceApplyAdamWithAmsgrad, adapted from the source
 *        project's three tiling UT files (public + branch-0 + branch-1,
 *        56 cases total). Independent oracle functions re-implement the
 *        DESIGN §9/§8 formulas without calling the tiling function.
 */

#include "optim/inplace_apply_adam_with_amsgrad/op_host/arch35/inplace_apply_adam_with_amsgrad_tiling_arch35.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <string>
#include <vector>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

namespace {

constexpr const char *kOpType = "InplaceApplyAdamWithAmsgrad";
constexpr int64_t kMockCoreNum = 64;
constexpr int64_t kMockUbSize = 262144;
constexpr size_t kWorkspaceBytes = 16 * 1024 * 1024;
constexpr uint64_t kTilingKeyRank4 = 0;
constexpr uint64_t kTilingKeyRank8 = 1;
constexpr int64_t kSlotHyperFirst = 4;
constexpr int64_t kSlotHyperLast = 9;

// =====================================================================
// INDEPENDENT ORACLE — hand-written re-implementation of DESIGN §9/§8
// formulas. These functions never call the tiling function under test.
// =====================================================================

static vector<int64_t> OracleEffectiveShape(const vector<int64_t> &state)
{
    vector<int64_t> eff;
    for (int64_t d : state) {
        if (d != 1) {
            eff.push_back(d);
        }
    }
    if (eff.empty()) {
        eff.push_back(1);
    }
    return eff;
}

static int64_t OraclePerBufBytes(int64_t ubSize)
{
    return (ubSize / PHYS_NODES) & ~31LL;
}

static SplitResult OracleFindSplitAxis(const vector<int64_t> &eff, int64_t perBufElems)
{
    SplitResult out{0, 0, 0, 0};
    int64_t rank = static_cast<int64_t>(eff.size());
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; k--) {
        if (eff[k] * inner > perBufElems) {
            out.aI = perBufElems / inner;
            out.aO = (eff[k] + out.aI - 1) / out.aI;
            int64_t rem = eff[k] % out.aI;
            out.aITail = (rem == 0) ? out.aI : rem;
            out.axis = k;
            return out;
        }
        if (k == 0) {
            out.axis = 0;
            out.aI = eff[0];
            out.aO = 1;
            out.aITail = eff[0];
            return out;
        }
        inner *= eff[k];
    }
    return out;
}

static MultiCoreResult OracleMultiCoreSplit(const vector<int64_t> &eff, const SplitResult &sp, int64_t maxCores)
{
    MultiCoreResult out{0, 0, 0, 0};
    int64_t outerProd = 1;
    for (int64_t j = 0; j < sp.axis; j++) {
        outerProd *= eff[j];
    }
    out.totalTiles = outerProd * sp.aO;
    out.numCores = (out.totalTiles < maxCores) ? out.totalTiles : maxCores;
    out.tilesMain = out.totalTiles / out.numCores;
    out.coresTail = out.totalTiles % out.numCores;
    return out;
}

static vector<int64_t> OracleRowMajorStrides(const vector<int64_t> &s)
{
    int64_t rank = static_cast<int64_t>(s.size());
    vector<int64_t> st(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) {
            st[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++) {
            prod *= s[j];
        }
        st[d] = prod;
    }
    return st;
}

struct Expected {
    int64_t rank = 0;
    int64_t rankTier = 4;
    uint64_t tilingKey = 0;
    int64_t perBufBytes = 0;
    SplitResult split{};
    MultiCoreResult multicore{};
    vector<int64_t> maxBroShape;
    uint32_t blockDim = 1;
};

static Expected OracleComputeExpected(const vector<int64_t> &state, DataType dtype,
                                      int64_t ubSize, int64_t maxCores)
{
    Expected e;
    vector<int64_t> eff = OracleEffectiveShape(state);
    e.rank = static_cast<int64_t>(eff.size());
    e.rankTier = (e.rank <= 4) ? 4 : 8;
    e.tilingKey = (e.rankTier == 4) ? kTilingKeyRank4 : kTilingKeyRank8;
    e.perBufBytes = OraclePerBufBytes(ubSize);
    int64_t dtypeSize = (dtype == DT_FLOAT) ? 4 : 2;
    int64_t perBufElems = e.perBufBytes / dtypeSize;
    SplitResult raw = OracleFindSplitAxis(eff, perBufElems);
    e.multicore = OracleMultiCoreSplit(eff, raw, maxCores);
    int64_t delta = e.rankTier - e.rank;
    e.split = raw;
    e.split.axis += delta;
    e.maxBroShape.assign(e.rankTier, 1);
    for (int64_t d = 0; d < e.rank; d++) {
        e.maxBroShape[delta + d] = eff[d];
    }
    e.blockDim = static_cast<uint32_t>(e.multicore.numCores);
    return e;
}

// =====================================================================
// Helpers
// =====================================================================

static gert::StorageShape MakeShape(const vector<int64_t> &dims)
{
    gert::StorageShape s;
    for (int64_t d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

using TD = gert::TilingContextPara::TensorDescription;

static vector<TD> MakeInputs(const vector<int64_t> &state, const vector<int64_t> &hyper,
                             DataType dtype)
{
    vector<TD> inputs;
    for (int i = 0; i < 4; i++) {
        inputs.emplace_back(MakeShape(state), dtype, FORMAT_ND);
    }
    for (int i = 4; i <= 9; i++) {
        inputs.emplace_back(MakeShape(hyper), dtype, FORMAT_ND);
    }
    inputs.emplace_back(MakeShape(state), dtype, FORMAT_ND);
    return inputs;
}

static vector<TD> MakeOutputs(const vector<int64_t> &state, DataType dtype)
{
    vector<TD> outputs;
    for (int i = 0; i < 4; i++) {
        outputs.emplace_back(MakeShape(state), dtype, FORMAT_ND);
    }
    return outputs;
}

static optiling::InplaceApplyAdamWithAmsgradCompileInfo MakeCi()
{
    optiling::InplaceApplyAdamWithAmsgradCompileInfo ci{};
    ci.coreNum = static_cast<uint64_t>(kMockCoreNum);
    ci.ubSize = static_cast<uint64_t>(kMockUbSize);
    return ci;
}

static gert::TilingContextPara MakePara(const vector<int64_t> &state,
                                        const vector<int64_t> &hyper,
                                        DataType dtype,
                                        optiling::InplaceApplyAdamWithAmsgradCompileInfo &ci)
{
    return gert::TilingContextPara(kOpType, MakeInputs(state, hyper, dtype),
                                   MakeOutputs(state, dtype), &ci,
                                   kMockCoreNum, kMockUbSize);
}

template <int64_t RANK>
static void VerifyFields(const uint8_t *data, const Expected &e)
{
    auto *td = reinterpret_cast<const InplaceApplyAdamWithAmsgradTilingData<RANK> *>(data);
    EXPECT_EQ(td->split.axis, e.split.axis);
    EXPECT_EQ(td->split.aI, e.split.aI);
    EXPECT_EQ(td->split.aO, e.split.aO);
    EXPECT_EQ(td->split.aITail, e.split.aITail);
    EXPECT_EQ(td->multicore.numCores, e.multicore.numCores);
    EXPECT_EQ(td->multicore.totalTiles, e.multicore.totalTiles);
    EXPECT_EQ(td->multicore.tilesMain, e.multicore.tilesMain);
    EXPECT_EQ(td->multicore.coresTail, e.multicore.coresTail);
    EXPECT_EQ(td->rank, e.rank);
    EXPECT_EQ(td->perBufBytes, e.perBufBytes);
    EXPECT_EQ(td->numInputs, MAX_INPUT_SLOTS);
    EXPECT_EQ(td->numOutputs, MAX_OUTPUT_SLOTS);
    for (int64_t d = 0; d < RANK; d++) {
        EXPECT_EQ(td->maxBroShape[d], e.maxBroShape[d]) << "maxBroShape[" << d << "]";
    }
}

static void RunSuccess(const vector<int64_t> &state, const vector<int64_t> &hyper,
                       DataType dtype)
{
    auto ci = MakeCi();
    auto para = MakePara(state, hyper, dtype, ci);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));

    auto e = OracleComputeExpected(state, dtype, kMockUbSize, kMockCoreNum);
    EXPECT_EQ(info.tilingKey, e.tilingKey);
    EXPECT_EQ(info.blockNum, e.blockDim);
    ASSERT_EQ(info.workspaceSizes.size(), 1);
    EXPECT_EQ(info.workspaceSizes[0], kWorkspaceBytes);
    if (e.rankTier == 4) {
        VerifyFields<4>(info.tilingData.get(), e);
    } else {
        VerifyFields<8>(info.tilingData.get(), e);
    }
}

static void RunReject(const vector<int64_t> &state, const vector<int64_t> &hyper,
                      DataType dtype)
{
    auto ci = MakeCi();
    auto para = MakePara(state, hyper, dtype, ci);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

} // namespace

class InplaceApplyAdamWithAmsgradTilingTest : public testing::Test {};

// =====================================================================
// Public tiling cases (test_tiling.cpp: 17 success + 6 reject = 23)
// =====================================================================

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, pad_standard_2x3)
{
    RunSuccess({2, 3}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, pad_rank0_scalar_state)
{
    RunSuccess({}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, pad_empty_0x3_kept)
{
    RunSuccess({0, 3}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, pad_hyper_rank1_not_in_split_coord)
{
    RunSuccess({2, 3, 4}, {1}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, pad_all_ones_shape)
{
    RunSuccess({1, 1}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, split_main_block_single_tile)
{
    RunSuccess({4, 5}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, split_tail_divisible)
{
    RunSuccess({26208}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, split_tail_nondivisible)
{
    RunSuccess({20000}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, split_multicore_cap_balance)
{
    RunSuccess({1310400}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, split_fp16_dtype_size)
{
    RunSuccess({40000}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, accept_bf16_standard_2x3)
{
    RunSuccess({2, 3}, {}, DT_BF16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, split_bf16_dtype_size)
{
    RunSuccess({40000}, {}, DT_BF16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, split_empty_aI0_blockdim1)
{
    RunSuccess({0, 3}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, route_rank4_to_key0)
{
    RunSuccess({2, 3, 4, 5}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, route_rank5_to_key1)
{
    RunSuccess({2, 2, 2, 2, 2}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, route_rank8_to_key1)
{
    RunSuccess({2, 2, 2, 2, 2, 2, 2, 3}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, route_bf16_rank5_to_key1)
{
    RunSuccess({2, 2, 2, 2, 2}, {}, DT_BF16);
}

// --- Rejection cases (§4.2 N1/N2/N3) ---

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, reject_N1_five_tensor_shape_mismatch)
{
    auto ci = MakeCi();
    vector<int64_t> state = {2, 3};
    vector<int64_t> gradShape = {2, 4};
    vector<TD> inputs = MakeInputs(state, {}, DT_FLOAT);
    inputs[10] = TD(MakeShape(gradShape), DT_FLOAT, FORMAT_ND);
    vector<TD> outputs = MakeOutputs(state, DT_FLOAT);
    gert::TilingContextPara para(kOpType, inputs, outputs, &ci, kMockCoreNum, kMockUbSize);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, reject_N2_dtype_fp64_unsupported)
{
    RunReject({2, 3}, {}, DT_DOUBLE);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, reject_N2_dtype_int32_unsupported)
{
    RunReject({2, 3}, {}, DT_INT32);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, reject_N2_dtype_inconsistent_across_inputs)
{
    auto ci = MakeCi();
    vector<int64_t> state = {2, 3};
    vector<TD> inputs = MakeInputs(state, {}, DT_FLOAT);
    inputs[1] = TD(MakeShape(state), DT_FLOAT16, FORMAT_ND);
    vector<TD> outputs = MakeOutputs(state, DT_FLOAT);
    gert::TilingContextPara para(kOpType, inputs, outputs, &ci, kMockCoreNum, kMockUbSize);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, reject_N3_hyperparam_rank_gt_1)
{
    RunReject({2, 3}, {1, 1}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, reject_N3_hyperparam_rank1_dim_ne_1)
{
    RunReject({2, 3}, {2}, DT_FLOAT);
}

// =====================================================================
// Branch-0 cases (test_tiling_branch0.cpp: 14 success)
// =====================================================================

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_main_single_tile_2x3_fp32)
{
    RunSuccess({2, 3}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_main_single_tile_2x3_fp16)
{
    RunSuccess({2, 3}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_tail_nondivisible_1d_fp32)
{
    RunSuccess({16896}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_tail_divisible_1d_fp32)
{
    RunSuccess({26208}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_tail_unaligned_127_fp32)
{
    RunSuccess({127}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_tail_unaligned_129_fp16)
{
    RunSuccess({129}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_rank0_scalar_normalized_fp32)
{
    RunSuccess({}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_all_ones_normalized_fp32)
{
    RunSuccess({1, 1}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_empty_0x3_fp32)
{
    RunSuccess({0, 3}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_empty_0x3_fp16)
{
    RunSuccess({0, 3}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_multicore_balance_1d_fp32)
{
    RunSuccess({1310400}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_rank4_delta0_2x3x4x5_fp32)
{
    RunSuccess({2, 3, 4, 5}, {1}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_split_inner_axis_fp32)
{
    RunSuccess({2, 100, 200}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b0_fp16_large_1d)
{
    RunSuccess({40000}, {}, DT_FLOAT16);
}

// =====================================================================
// Branch-1 cases (test_tiling_branch1.cpp: 19 success)
// =====================================================================

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b1_high_rank_main_rank8_fp32)
{
    RunSuccess({2, 2, 2, 2, 2, 2, 2, 65536}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b1_high_rank_main_rank8_fp16)
{
    RunSuccess({2, 2, 2, 2, 2, 2, 2, 65536}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b1_high_rank_main_rank8_bf16)
{
    RunSuccess({2, 2, 2, 2, 2, 2, 2, 65536}, {}, DT_BF16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b2_effective_rank5_lower_fp32)
{
    RunSuccess({3, 3, 3, 3, 20000}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b2_effective_rank5_lower_fp16)
{
    RunSuccess({3, 3, 3, 3, 20000}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b2_effective_rank5_lower_bf16)
{
    RunSuccess({3, 3, 3, 3, 20000}, {}, DT_BF16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b3_nddma_outer_loop_k2_fp32)
{
    RunSuccess({2, 2, 8, 2, 2, 2, 2, 256}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b3_nddma_outer_loop_k2_fp16)
{
    RunSuccess({2, 2, 8, 2, 2, 2, 2, 256}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b3_nddma_outer_loop_k2_bf16)
{
    RunSuccess({2, 2, 8, 2, 2, 2, 2, 256}, {}, DT_BF16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b4_tail_nonaligned_fp32)
{
    RunSuccess({2, 2, 2, 2, 65537}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b4_tail_nonaligned_fp16)
{
    RunSuccess({2, 2, 2, 2, 65537}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b4_tail_nonaligned_bf16)
{
    RunSuccess({2, 2, 2, 2, 65537}, {}, DT_BF16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b5_high_rank_empty_fp32)
{
    RunSuccess({0, 2, 2, 2, 2, 2}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b5_high_rank_empty_fp16)
{
    RunSuccess({0, 2, 2, 2, 2, 2}, {}, DT_FLOAT16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b5_high_rank_empty_bf16)
{
    RunSuccess({0, 2, 2, 2, 2, 2}, {}, DT_BF16);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b6_multicore_balance_fp32)
{
    RunSuccess({3, 3, 3, 3, 3, 65536}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b7_rank8_delta0_single_tile_fp32)
{
    RunSuccess({2, 2, 2, 2, 2, 2, 2, 3}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b8_tail_divisible_rank8_fp32)
{
    RunSuccess({2, 2, 2, 2, 2, 2, 2, 26208}, {}, DT_FLOAT);
}

TEST_F(InplaceApplyAdamWithAmsgradTilingTest, b9_rank6_delta2_inner_split_fp32)
{
    RunSuccess({2, 2, 2, 2, 2, 20000}, {}, DT_FLOAT);
}
