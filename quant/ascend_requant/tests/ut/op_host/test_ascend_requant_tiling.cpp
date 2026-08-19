/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// ascend_requant_package/tests/ut/op_host/test_ascend_requant_tiling.cpp
// =============================================================================
//
// ROLE: Unified TilingUT for AscendRequant — merges the former
//   test_ascend_requant_public_tiling.cpp + test_ascend_requant_branch0_tiling.cpp
//   + test_ascend_requant_branch1_tiling.cpp into a single test binary.
//
// SAME-SOURCE COMPILATION:
//   This UT #includes "ascend_requant_tiling_arch35.cpp" directly (with
//   -DASCEND_REQUANT_TILING_UT to exclude the CANN IMPL_OP_OPTILING registration
//   and orchestrator code). This ensures the UT tests the real implementation,
//   not a copy.
//
// ALGORITHMS COVERED:
//   1. public_api (DESIGN §9, int64_t return):
//      - PadAndSqueeze — pad 1 / squeeze 1 / scalar normalize
//      - CheckBroadcastShape — broadcast validation (incl. #15/#16 shape_mismatch)
//      - ValidateDtype / ValidateFormat / ValidateDimensions / ValidateAttr
//      - FindSplitAxis — UB split (maxDtypeSize=8, empty tensor short circuit)
//      - MultiCoreSplit — multi-core split (dynamic cores)
//      - MapRankToTemplate — RANK fork (rank≤4→4, rank>4→8)
//   2. branch_api::ComputeBranchTiling<RANK> (DESIGN-BRANCH-0/1.md §2):
//      - RANK=4: rank 1-4 (delta 3/2/1/0), fits-in-one-tile vs split, tail block,
//        empty tensor, relu_flag, single/multi core, inner/outer axis split
//      - RANK=8: rank 5-8 (delta 3/2/1/0), NDDMA ND=5 outer flat loop (axis≥3
//        vs axis<3), empty tensor, relu_flag, single/multi core, non-aligned tail
//
// INDEPENDENT ORACLE:
//   All oracles are pure C++ reimplementations of DESIGN §9 / §2 formulas.
//   They do NOT call any public_api / branch_api function.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

#include "graph/types.h" // ge::DataType, ge::Format

// Same-source: compile arch35.cpp directly.
// ASCEND_REQUANT_TILING_UT excludes IMPL_OP_OPTILING + orchestrator (CANN deps).
#define ASCEND_REQUANT_TILING_UT
#include "ascend_requant_tiling_arch35.cpp"

using optiling::ascend_requant::branch_api::BranchInputs;
using optiling::ascend_requant::branch_api::ComputeBranchTiling;
using optiling::ascend_requant::public_api::CheckBroadcastShape;
using optiling::ascend_requant::public_api::FindSplitAxis;
using optiling::ascend_requant::public_api::MapRankToTemplate;
using optiling::ascend_requant::public_api::MultiCoreSplit;
using optiling::ascend_requant::public_api::PadAndSqueeze;
using optiling::ascend_requant::public_api::ValidateAttr;
using optiling::ascend_requant::public_api::ValidateDimensions;
using optiling::ascend_requant::public_api::ValidateDtype;
using optiling::ascend_requant::public_api::ValidateFormat;

// ===========================================================================
// §9 / §2 CONSTANTS (hand-copied from DESIGN §9 / DESIGN-BRANCH-0/1.md §2)
// ===========================================================================
namespace {

constexpr int64_t UT_MAX_DTYPE_SIZE = 8;    // max(int32=4, uint64=8, int8=1) = 8
constexpr int64_t UT_UB_ALIGN_MASK = ~31LL; // 32B alignment
constexpr int64_t UT_UB_PER_CORE = 262144;  // 256KB typical Ascend950 UB
// PHYS_NODES comes from ascend_requant_tiling_data.h (= 3)

// Derived (§9 formula):
//   perBufBytes = (UB_PER_CORE / PHYS_NODES) & ~31 = 87360
//   perBufElems = perBufBytes / MAX_DTYPE_SIZE = 10920
constexpr int64_t ORACLE_PER_BUF_BYTES = (UT_UB_PER_CORE / PHYS_NODES) & UT_UB_ALIGN_MASK;
constexpr int64_t ORACLE_PER_BUF_ELEMS = ORACLE_PER_BUF_BYTES / UT_MAX_DTYPE_SIZE;

inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// ===========================================================================
// INDEPENDENT ORACLE — pure C++ reimplementation of DESIGN §9 / §2 formulas.
//   Does NOT call any public_api / branch_api function.
// ===========================================================================

// ---- Oracle: PadAndSqueeze (§9 "输入预处理") ----
struct OraclePadSqueeze {
    int64_t ret = 0;
    std::vector<int64_t> maxBroShape;
    std::vector<std::vector<int64_t>> normalIn;
    std::vector<std::vector<int64_t>> normalOut;
};

OraclePadSqueeze OracleDoPadAndSqueeze(const std::vector<std::vector<int64_t>>& inputShapes,
                                       const std::vector<std::vector<int64_t>>& outputShapes)
{
    OraclePadSqueeze r;
    int64_t numIn = (int64_t)inputShapes.size();
    int64_t numOut = (int64_t)outputShapes.size();
    int64_t maxRank = 0;
    for (auto& s : inputShapes)
        maxRank = std::max(maxRank, (int64_t)s.size());
    for (auto& s : outputShapes)
        maxRank = std::max(maxRank, (int64_t)s.size());

    auto pad = [&](const std::vector<int64_t>& s) {
        std::vector<int64_t> p;
        p.assign(maxRank - (int64_t)s.size(), 1);
        p.insert(p.end(), s.begin(), s.end());
        return p;
    };
    std::vector<std::vector<int64_t>> paddedIn(numIn), paddedOut(numOut);
    for (int64_t i = 0; i < numIn; i++)
        paddedIn[i] = pad(inputShapes[i]);
    for (int64_t i = 0; i < numOut; i++)
        paddedOut[i] = pad(outputShapes[i]);

    for (int64_t d = 0; d < maxRank; d++) {
        int64_t ref = -1;
        for (auto& g : {paddedIn, paddedOut}) {
            for (size_t i = 0; i < g.size(); i++) {
                if (g[i][d] != 1) {
                    if (ref == -1)
                        ref = g[i][d];
                    else if (g[i][d] != ref) {
                        r.ret = -1;
                        return r;
                    }
                }
            }
        }
    }

    r.maxBroShape.clear();
    r.normalIn.assign(numIn, {});
    r.normalOut.assign(numOut, {});
    for (int64_t d = 0; d < maxRank; d++) {
        bool allOne = true;
        int64_t maxDim = 0;
        for (auto& s : paddedIn) {
            if (s[d] != 1)
                allOne = false;
            maxDim = std::max(maxDim, s[d]);
        }
        for (auto& s : paddedOut) {
            if (s[d] != 1)
                allOne = false;
            maxDim = std::max(maxDim, s[d]);
        }
        if (!allOne) {
            r.maxBroShape.push_back(maxDim);
            for (int64_t i = 0; i < numIn; i++)
                r.normalIn[i].push_back(paddedIn[i][d]);
            for (int64_t i = 0; i < numOut; i++)
                r.normalOut[i].push_back(paddedOut[i][d]);
        }
    }
    if (r.maxBroShape.empty()) {
        r.maxBroShape.push_back(1);
        for (int64_t i = 0; i < numIn; i++)
            r.normalIn[i].push_back(1);
        for (int64_t i = 0; i < numOut; i++)
            r.normalOut[i].push_back(1);
    }
    r.ret = 0;
    return r;
}

// ---- Oracle: CheckBroadcastShape (§9 "校验") ----
int64_t OracleCheckBroadcastShape(const std::vector<std::vector<int64_t>>& paddedIn,
                                  const std::vector<std::vector<int64_t>>& paddedOut, int64_t maxRank)
{
    for (int64_t d = 0; d < maxRank; d++) {
        int64_t ref = -1;
        for (auto& g : {paddedIn, paddedOut}) {
            for (size_t i = 0; i < g.size(); i++) {
                if (g[i][d] != 1) {
                    if (ref == -1)
                        ref = g[i][d];
                    else if (g[i][d] != ref)
                        return -1;
                }
            }
        }
    }
    return 0;
}

// ---- Oracle: FindSplitAxis (public version, 4 params) ----
SplitResult OracleFindSplitAxis(const std::vector<int64_t>& maxBroShape, int64_t maxDtypeSize, int64_t ubPerCore,
                                int64_t physNodes)
{
    SplitResult out{};
    int64_t perBufBytes = (ubPerCore / physNodes) & UT_UB_ALIGN_MASK;
    int64_t perBufElems = perBufBytes / maxDtypeSize;
    int64_t rank = (int64_t)maxBroShape.size();
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; k--) {
        if (maxBroShape[k] * inner > perBufElems) {
            out.aI = perBufElems / inner;
            if (out.aI < 1)
                out.aI = 1;
            out.aO = CeilDiv(maxBroShape[k], out.aI);
            int64_t rem = maxBroShape[k] % out.aI;
            out.aITail = (rem == 0) ? out.aI : rem;
            out.axis = k;
            return out;
        }
        if (k == 0) {
            out.axis = 0;
            out.aI = maxBroShape[0];
            out.aO = 1;
            out.aITail = maxBroShape[0];
            return out;
        }
        inner *= maxBroShape[k];
    }
    return out;
}

// ---- Oracle: FindSplitAxis (branch version, 1 param, uses ORACLE_PER_BUF_ELEMS) ----
SplitResult OracleFindSplitAxisBranch(const std::vector<int64_t>& maxBroShape)
{
    SplitResult out{};
    int64_t perBufElems = ORACLE_PER_BUF_ELEMS;
    int64_t r = (int64_t)maxBroShape.size();
    int64_t inner = 1;
    for (int64_t k = r - 1; k >= 0; k--) {
        if (maxBroShape[k] * inner > perBufElems) {
            out.aI = perBufElems / inner;
            if (out.aI < 1)
                out.aI = 1;
            out.aO = CeilDiv(maxBroShape[k], out.aI);
            int64_t rem = maxBroShape[k] % out.aI;
            out.aITail = (rem == 0) ? out.aI : rem;
            out.axis = k;
            return out;
        }
        if (k == 0) {
            out.axis = 0;
            out.aI = maxBroShape[0];
            out.aO = 1;
            out.aITail = maxBroShape[0];
            return out;
        }
        inner *= maxBroShape[k];
    }
    return out;
}

// ---- Oracle: MultiCoreSplit (unified, §9 + §2 — identical algorithm) ----
MultiCoreResult OracleMultiCoreSplit(const std::vector<int64_t>& maxBroShape, const SplitResult& ubSplit,
                                     int64_t maxCores)
{
    MultiCoreResult out{};
    int64_t k = ubSplit.axis, outerProd = 1;
    for (int64_t j = 0; j < k; j++)
        outerProd *= maxBroShape[j];
    out.totalTiles = outerProd * ubSplit.aO;
    if (out.totalTiles == 0) { // empty-tensor short circuit
        out.numCores = 0;
        out.tilesMain = 0;
        out.coresTail = 0;
        return out;
    }
    out.numCores = (out.totalTiles < maxCores) ? out.totalTiles : maxCores;
    if (out.numCores < 1)
        out.numCores = 1;
    out.tilesMain = out.totalTiles / out.numCores;
    out.coresTail = out.totalTiles % out.numCores;
    return out;
}

// ---- Oracle: MapRankToTemplate (§9) ----
int64_t OracleMapRankToTemplate(int64_t rank) { return (rank <= 4) ? 4 : 8; }

// ---- Oracle: ValidateDtype (§9 校验表) ----
int64_t OracleValidateDtype(ge::DataType xDtype, ge::DataType scaleDtype)
{
    if (xDtype == ge::DT_INT32 && scaleDtype == ge::DT_UINT64)
        return 0;
    return -2;
}

// ---- Oracle: ValidateFormat (§9 校验表) ----
int64_t OracleValidateFormat(ge::Format x, ge::Format s, ge::Format y)
{
    if (x == ge::FORMAT_ND && s == ge::FORMAT_ND && y == ge::FORMAT_ND)
        return 0;
    return -3;
}

// ---- Oracle: ValidateDimensions (§9 校验表) ----
int64_t OracleValidateDimensions(int64_t xRank, int64_t scaleRank)
{
    if (xRank < 1 || xRank > 8)
        return -4;
    if (scaleRank < 0 || scaleRank > 8)
        return -4;
    if (scaleRank > xRank)
        return -5;
    return 0;
}

// ---- Oracle: ValidateAttr (§9 校验表) ----
int64_t OracleValidateAttr(bool /*reluFlag*/)
{
    return 0; // bool always valid
}

// ---- Oracle: row-major strides (replicates PrecomputeStrides, §2 stride) ----
std::vector<int64_t> OracleStrides(const std::vector<int64_t>& s)
{
    int64_t r = (int64_t)s.size();
    std::vector<int64_t> st(r, 0);
    for (int64_t d = r - 1; d >= 0; d--) {
        if (s[d] == 1) {
            st[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < r; j++)
            prod *= s[j];
        st[d] = prod;
    }
    return st;
}

// ---- Oracle: full AscendRequantTilingData<RANK> (§2 + delta padding) ----
template <int64_t RANK>
void OracleCompute(const BranchInputs<RANK>& in, AscendRequantTilingData<RANK>& out)
{
    std::memset(&out, 0, sizeof(out));
    int64_t rank = (int64_t)in.maxBroShape.size();
    int64_t delta = RANK - rank;

    int64_t perBufBytes = (in.ubPerCore / PHYS_NODES) & UT_UB_ALIGN_MASK;

    SplitResult split = OracleFindSplitAxisBranch(in.maxBroShape);
    MultiCoreResult mc = OracleMultiCoreSplit(in.maxBroShape, split, in.maxCores);

    out.split.axis = split.axis + delta;
    out.split.aI = split.aI;
    out.split.aO = split.aO;
    out.split.aITail = split.aITail;
    out.multicore = mc;
    out.rank = rank;
    out.perBufBytes = perBufBytes;
    out.numInputs = (int64_t)in.normalInputShapes.size();
    out.numOutputs = (int64_t)in.normalOutputShapes.size();
    out.reluFlag = in.reluFlag;

    for (int64_t d = 0; d < delta; d++)
        out.maxBroShape[d] = 1;
    for (int64_t d = 0; d < rank; d++)
        out.maxBroShape[d + delta] = in.maxBroShape[d];

    for (int64_t i = 0; i < MAX_INPUT_SLOTS; i++) {
        for (int64_t d = 0; d < RANK; d++) {
            out.inputShapes[i][d] = 1;
            out.inputStrides[i][d] = 0;
        }
    }
    for (int64_t i = 0; i < (int64_t)in.normalInputShapes.size(); i++) {
        auto st = OracleStrides(in.normalInputShapes[i]);
        for (int64_t d = 0; d < delta; d++) {
            out.inputShapes[i][d] = 1;
            out.inputStrides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank; d++) {
            out.inputShapes[i][d + delta] = in.normalInputShapes[i][d];
            out.inputStrides[i][d + delta] = st[d];
        }
    }

    for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; i++) {
        for (int64_t d = 0; d < RANK; d++) {
            out.outputShapes[i][d] = 1;
            out.outputStrides[i][d] = 0;
        }
    }
    for (int64_t i = 0; i < (int64_t)in.normalOutputShapes.size(); i++) {
        auto st = OracleStrides(in.normalOutputShapes[i]);
        for (int64_t d = 0; d < delta; d++) {
            out.outputShapes[i][d] = 1;
            out.outputStrides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank; d++) {
            out.outputShapes[i][d + delta] = in.normalOutputShapes[i][d];
            out.outputStrides[i][d + delta] = st[d];
        }
    }
}

// ---- Helper: compare AscendRequantTilingData<RANK> field-by-field ----
template <int64_t RANK>
::testing::AssertionResult TilingDataEq(const char*, const char*, const AscendRequantTilingData<RANK>& exp,
                                        const AscendRequantTilingData<RANK>& act)
{
    if (std::memcmp(&exp, &act, sizeof(exp)) == 0)
        return ::testing::AssertionSuccess();
    auto fail = [&](const char* field, auto ev, auto av) {
        return ::testing::AssertionFailure() << field << " mismatch: exp=" << ev << " act=" << av;
    };
    if (exp.split.axis != act.split.axis)
        return fail("split.axis", exp.split.axis, act.split.axis);
    if (exp.split.aI != act.split.aI)
        return fail("split.aI", exp.split.aI, act.split.aI);
    if (exp.split.aO != act.split.aO)
        return fail("split.aO", exp.split.aO, act.split.aO);
    if (exp.split.aITail != act.split.aITail)
        return fail("split.aITail", exp.split.aITail, act.split.aITail);
    if (exp.multicore.numCores != act.multicore.numCores)
        return fail("mc.numCores", exp.multicore.numCores, act.multicore.numCores);
    if (exp.multicore.totalTiles != act.multicore.totalTiles)
        return fail("mc.totalTiles", exp.multicore.totalTiles, act.multicore.totalTiles);
    if (exp.multicore.tilesMain != act.multicore.tilesMain)
        return fail("mc.tilesMain", exp.multicore.tilesMain, act.multicore.tilesMain);
    if (exp.multicore.coresTail != act.multicore.coresTail)
        return fail("mc.coresTail", exp.multicore.coresTail, act.multicore.coresTail);
    if (exp.rank != act.rank)
        return fail("rank", exp.rank, act.rank);
    if (exp.perBufBytes != act.perBufBytes)
        return fail("perBufBytes", exp.perBufBytes, act.perBufBytes);
    if (exp.numInputs != act.numInputs)
        return fail("numInputs", exp.numInputs, act.numInputs);
    if (exp.numOutputs != act.numOutputs)
        return fail("numOutputs", exp.numOutputs, act.numOutputs);
    if (exp.reluFlag != act.reluFlag)
        return fail("reluFlag", exp.reluFlag, act.reluFlag);
    for (int64_t d = 0; d < RANK; d++)
        if (exp.maxBroShape[d] != act.maxBroShape[d])
            return fail("maxBroShape", exp.maxBroShape[d], act.maxBroShape[d]);
    for (int64_t i = 0; i < MAX_INPUT_SLOTS; i++)
        for (int64_t d = 0; d < RANK; d++) {
            if (exp.inputShapes[i][d] != act.inputShapes[i][d])
                return fail("inputShapes", exp.inputShapes[i][d], act.inputShapes[i][d]);
            if (exp.inputStrides[i][d] != act.inputStrides[i][d])
                return fail("inputStrides", exp.inputStrides[i][d], act.inputStrides[i][d]);
        }
    for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; i++)
        for (int64_t d = 0; d < RANK; d++) {
            if (exp.outputShapes[i][d] != act.outputShapes[i][d])
                return fail("outputShapes", exp.outputShapes[i][d], act.outputShapes[i][d]);
            if (exp.outputStrides[i][d] != act.outputStrides[i][d])
                return fail("outputStrides", exp.outputStrides[i][d], act.outputStrides[i][d]);
        }
    return ::testing::AssertionFailure() << "memcmp differs but no field mismatch found";
}

} // anonymous namespace

// ===========================================================================
// PUBLIC API TESTS (DESIGN §9) — 28 tests
// ===========================================================================

// --- TEST 1: PadAndSqueeze — pad 1 (低 rank 补 1 拉齐) ---
TEST(PadAndSqueezeTest, PadFrontLowRank)
{
    std::vector<std::vector<int64_t>> inShapes = {{3, 5}, {5}};
    std::vector<std::vector<int64_t>> outShapes = {{3, 5}};
    auto exp = OracleDoPadAndSqueeze(inShapes, outShapes);

    std::vector<int64_t> actMbs;
    std::vector<std::vector<int64_t>> actNormIn, actNormOut;
    auto ret = PadAndSqueeze(inShapes, outShapes, actMbs, actNormIn, actNormOut);

    EXPECT_EQ(ret, exp.ret);
    EXPECT_EQ(actMbs, exp.maxBroShape);
    EXPECT_EQ(actNormIn, exp.normalIn);
    EXPECT_EQ(actNormOut, exp.normalOut);
}

// --- TEST 2: PadAndSqueeze — squeeze 1 (全 1 维消废维) ---
TEST(PadAndSqueezeTest, SqueezeAllOneDim)
{
    std::vector<std::vector<int64_t>> inShapes = {{1, 3, 1, 1}, {1, 3, 1, 1}};
    std::vector<std::vector<int64_t>> outShapes = {{1, 3, 1, 1}};
    auto exp = OracleDoPadAndSqueeze(inShapes, outShapes);

    std::vector<int64_t> actMbs;
    std::vector<std::vector<int64_t>> actNormIn, actNormOut;
    auto ret = PadAndSqueeze(inShapes, outShapes, actMbs, actNormIn, actNormOut);

    EXPECT_EQ(ret, exp.ret);
    EXPECT_EQ(actMbs, exp.maxBroShape);
    EXPECT_EQ(actNormIn, exp.normalIn);
    EXPECT_EQ(actNormOut, exp.normalOut);
}

// --- TEST 3: PadAndSqueeze — scalar normalize (rank=0 标量归一) ---
TEST(PadAndSqueezeTest, ScalarNormalize)
{
    std::vector<std::vector<int64_t>> inShapes = {{8}, {}};
    std::vector<std::vector<int64_t>> outShapes = {{8}};
    auto exp = OracleDoPadAndSqueeze(inShapes, outShapes);

    std::vector<int64_t> actMbs;
    std::vector<std::vector<int64_t>> actNormIn, actNormOut;
    auto ret = PadAndSqueeze(inShapes, outShapes, actMbs, actNormIn, actNormOut);

    EXPECT_EQ(ret, exp.ret);
    EXPECT_EQ(actMbs, exp.maxBroShape);
    EXPECT_EQ(actNormIn, exp.normalIn);
    EXPECT_EQ(actNormOut, exp.normalOut);
}

// --- TEST 4: PadAndSqueeze — 4D broadcast (逐通道 size-1) ---
TEST(PadAndSqueezeTest, Broadcast4D)
{
    std::vector<std::vector<int64_t>> inShapes = {{2, 3, 5, 5}, {1, 3, 1, 1}};
    std::vector<std::vector<int64_t>> outShapes = {{2, 3, 5, 5}};
    auto exp = OracleDoPadAndSqueeze(inShapes, outShapes);

    std::vector<int64_t> actMbs;
    std::vector<std::vector<int64_t>> actNormIn, actNormOut;
    auto ret = PadAndSqueeze(inShapes, outShapes, actMbs, actNormIn, actNormOut);

    EXPECT_EQ(ret, exp.ret);
    EXPECT_EQ(actMbs, exp.maxBroShape);
    EXPECT_EQ(actNormIn, exp.normalIn);
    EXPECT_EQ(actNormOut, exp.normalOut);
}

// --- TEST 5: CheckBroadcastShape — compatible (pass) ---
TEST(CheckBroadcastShapeTest, Compatible)
{
    std::vector<std::vector<int64_t>> paddedIn = {{3, 5}, {1, 5}};
    std::vector<std::vector<int64_t>> paddedOut = {{3, 5}};
    int64_t maxRank = 2;
    auto exp = OracleCheckBroadcastShape(paddedIn, paddedOut, maxRank);
    auto act = CheckBroadcastShape(paddedIn, paddedOut, maxRank);
    EXPECT_EQ(act, exp);
}

// --- TEST 6: CheckBroadcastShape — #15 shape_mismatch (末维冲突) ---
TEST(CheckBroadcastShapeTest, ShapeMismatchDim15)
{
    std::vector<std::vector<int64_t>> paddedIn = {{2, 3}, {2, 4}};
    std::vector<std::vector<int64_t>> paddedOut = {{2, 3}};
    int64_t maxRank = 2;
    auto exp = OracleCheckBroadcastShape(paddedIn, paddedOut, maxRank);
    auto act = CheckBroadcastShape(paddedIn, paddedOut, maxRank);
    EXPECT_EQ(act, exp);
}

// --- TEST 7: CheckBroadcastShape — padded-compatible after rank pad ---
TEST(CheckBroadcastShapeTest, PaddedCompatibleAfterRankPad)
{
    std::vector<std::vector<int64_t>> paddedIn = {{1, 3}, {2, 3}};
    std::vector<std::vector<int64_t>> paddedOut = {{1, 3}};
    int64_t maxRank = 2;
    auto exp = OracleCheckBroadcastShape(paddedIn, paddedOut, maxRank);
    auto act = CheckBroadcastShape(paddedIn, paddedOut, maxRank);
    EXPECT_EQ(act, exp);
}

// --- TEST 8: ValidateDtype — valid (int32 + uint64) ---
TEST(ValidateDtypeTest, ValidInt32Uint64)
{
    auto exp = OracleValidateDtype(ge::DT_INT32, ge::DT_UINT64);
    auto act = ValidateDtype(ge::DT_INT32, ge::DT_UINT64);
    EXPECT_EQ(act, exp);
}

// --- TEST 9: ValidateDtype — invalid (float + uint64) ---
TEST(ValidateDtypeTest, InvalidFloat)
{
    auto exp = OracleValidateDtype(ge::DT_FLOAT, ge::DT_UINT64);
    auto act = ValidateDtype(ge::DT_FLOAT, ge::DT_UINT64);
    EXPECT_EQ(act, exp);
}

// --- TEST 10: ValidateFormat — valid (all ND) ---
TEST(ValidateFormatTest, AllND)
{
    auto exp = OracleValidateFormat(ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND);
    auto act = ValidateFormat(ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND);
    EXPECT_EQ(act, exp);
}

// --- TEST 11: ValidateFormat — invalid (NCHW) ---
TEST(ValidateFormatTest, InvalidNCHW)
{
    auto exp = OracleValidateFormat(ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_ND);
    auto act = ValidateFormat(ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_ND);
    EXPECT_EQ(act, exp);
}

// --- TEST 12: ValidateDimensions — valid (rank x=4, scale=1) ---
TEST(ValidateDimensionsTest, ValidRank)
{
    auto exp = OracleValidateDimensions(4, 1);
    auto act = ValidateDimensions(4, 1);
    EXPECT_EQ(act, exp);
}

// --- TEST 13: ValidateDimensions — invalid (rank x=0) ---
TEST(ValidateDimensionsTest, XRankTooLow)
{
    auto exp = OracleValidateDimensions(0, 0);
    auto act = ValidateDimensions(0, 0);
    EXPECT_EQ(act, exp);
}

// --- TEST 14: ValidateDimensions — #16 rank(scale) > rank(x) ---
TEST(ValidateDimensionsTest, RankScaleExceedsX16)
{
    auto exp = OracleValidateDimensions(1, 2);
    auto act = ValidateDimensions(1, 2);
    EXPECT_EQ(act, exp);
}

// --- TEST 15: ValidateAttr — true ---
TEST(ValidateAttrTest, TrueValid)
{
    auto exp = OracleValidateAttr(true);
    auto act = ValidateAttr(true);
    EXPECT_EQ(act, exp);
}

// --- TEST 16: ValidateAttr — false ---
TEST(ValidateAttrTest, FalseValid)
{
    auto exp = OracleValidateAttr(false);
    auto act = ValidateAttr(false);
    EXPECT_EQ(act, exp);
}

// --- TEST 17: FindSplitAxis — 1D small (fits in one tile) ---
TEST(FindSplitAxisTest, OneDSmallFitsInTile)
{
    std::vector<int64_t> mbs = {1024};
    auto exp = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);

    SplitResult act{};
    auto ret = FindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.axis, exp.axis);
    EXPECT_EQ(act.aI, exp.aI);
    EXPECT_EQ(act.aO, exp.aO);
    EXPECT_EQ(act.aITail, exp.aITail);
}

// --- TEST 18: FindSplitAxis — 2D large (split at inner axis) ---
TEST(FindSplitAxisTest, TwoDLargeSplitInner)
{
    std::vector<int64_t> mbs = {4, 100000};
    auto exp = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);

    SplitResult act{};
    auto ret = FindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.axis, exp.axis);
    EXPECT_EQ(act.aI, exp.aI);
    EXPECT_EQ(act.aO, exp.aO);
    EXPECT_EQ(act.aITail, exp.aITail);
}

// --- TEST 19: FindSplitAxis — 1D large (split at axis 0) ---
TEST(FindSplitAxisTest, OneDLargeSplitAxis0)
{
    std::vector<int64_t> mbs = {65536};
    auto exp = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);

    SplitResult act{};
    auto ret = FindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.axis, exp.axis);
    EXPECT_EQ(act.aI, exp.aI);
    EXPECT_EQ(act.aO, exp.aO);
    EXPECT_EQ(act.aITail, exp.aITail);
}

// --- TEST 20: MultiCoreSplit — normal (totalTiles=40, maxCores=32) ---
TEST(MultiCoreSplitTest, NormalDistribution)
{
    std::vector<int64_t> mbs = {4, 100000};
    auto split = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);
    int64_t maxCores = 32;
    auto exp = OracleMultiCoreSplit(mbs, split, maxCores);

    MultiCoreResult act{};
    auto ret = MultiCoreSplit(mbs, split, maxCores, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.totalTiles, exp.totalTiles);
    EXPECT_EQ(act.numCores, exp.numCores);
    EXPECT_EQ(act.tilesMain, exp.tilesMain);
    EXPECT_EQ(act.coresTail, exp.coresTail);
}

// --- TEST 21: MultiCoreSplit — few tiles (totalTiles < maxCores) ---
TEST(MultiCoreSplitTest, FewTilesLessThanCores)
{
    std::vector<int64_t> mbs = {2, 100};
    auto split = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);
    int64_t maxCores = 32;
    auto exp = OracleMultiCoreSplit(mbs, split, maxCores);

    MultiCoreResult act{};
    auto ret = MultiCoreSplit(mbs, split, maxCores, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.totalTiles, exp.totalTiles);
    EXPECT_EQ(act.numCores, exp.numCores);
    EXPECT_EQ(act.tilesMain, exp.tilesMain);
    EXPECT_EQ(act.coresTail, exp.coresTail);
}

// --- TEST 22: MultiCoreSplit — empty tensor short circuit (totalTiles=0) ---
TEST(MultiCoreSplitTest, EmptyTensorTotalTilesZero)
{
    std::vector<int64_t> mbs = {0, 100000};
    auto split = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);
    int64_t maxCores = 32;
    auto exp = OracleMultiCoreSplit(mbs, split, maxCores);

    MultiCoreResult act{};
    auto ret = MultiCoreSplit(mbs, split, maxCores, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.totalTiles, exp.totalTiles);
    EXPECT_EQ(act.numCores, exp.numCores);
    EXPECT_EQ(act.tilesMain, exp.tilesMain);
    EXPECT_EQ(act.coresTail, exp.coresTail);
}

// --- TEST 23: MapRankToTemplate — rank=1 → 4 ---
TEST(MapRankToTemplateTest, Rank1MapsTo4)
{
    auto exp = OracleMapRankToTemplate(1);
    auto act = MapRankToTemplate(1);
    EXPECT_EQ(act, exp);
}

// --- TEST 24: MapRankToTemplate — rank=4 → 4 (boundary) ---
TEST(MapRankToTemplateTest, Rank4MapsTo4)
{
    auto exp = OracleMapRankToTemplate(4);
    auto act = MapRankToTemplate(4);
    EXPECT_EQ(act, exp);
}

// --- TEST 25: MapRankToTemplate — rank=5 → 8 (boundary) ---
TEST(MapRankToTemplateTest, Rank5MapsTo8)
{
    auto exp = OracleMapRankToTemplate(5);
    auto act = MapRankToTemplate(5);
    EXPECT_EQ(act, exp);
}

// --- TEST 26: MapRankToTemplate — rank=8 → 8 ---
TEST(MapRankToTemplateTest, Rank8MapsTo8)
{
    auto exp = OracleMapRankToTemplate(8);
    auto act = MapRankToTemplate(8);
    EXPECT_EQ(act, exp);
}

// --- TEST 27: FindSplitAxis — 4D broadcast shape (all fit) ---
TEST(FindSplitAxisTest, FourDBroadcastFitsAll)
{
    std::vector<int64_t> mbs = {2, 3, 5, 5};
    auto exp = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);

    SplitResult act{};
    auto ret = FindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.axis, exp.axis);
    EXPECT_EQ(act.aI, exp.aI);
    EXPECT_EQ(act.aO, exp.aO);
    EXPECT_EQ(act.aITail, exp.aITail);
}

// --- TEST 28: MultiCoreSplit — large 2D (totalTiles > maxCores) ---
TEST(MultiCoreSplitTest, Large2DLoadBalance)
{
    std::vector<int64_t> mbs = {1024, 1024};
    auto split = OracleFindSplitAxis(mbs, UT_MAX_DTYPE_SIZE, UT_UB_PER_CORE, PHYS_NODES);
    int64_t maxCores = 32;
    auto exp = OracleMultiCoreSplit(mbs, split, maxCores);

    MultiCoreResult act{};
    auto ret = MultiCoreSplit(mbs, split, maxCores, act);
    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_EQ(act.totalTiles, exp.totalTiles);
    EXPECT_EQ(act.numCores, exp.numCores);
    EXPECT_EQ(act.tilesMain, exp.tilesMain);
    EXPECT_EQ(act.coresTail, exp.coresTail);
}

// ===========================================================================
// BRANCH-0 TESTS (RANK=4, DESIGN-BRANCH-0.md §2) — 13 tests
// ===========================================================================
struct Branch0Case {
    const char* name;
    std::vector<int64_t> maxBroShape;
    std::vector<std::vector<int64_t>> normalIn;
    std::vector<std::vector<int64_t>> normalOut;
    int64_t cores;
    int64_t relu;
};

class Branch0TilingTest : public testing::TestWithParam<Branch0Case> {};

TEST_P(Branch0TilingTest, FormulaMatchesOracle)
{
    const auto& p = GetParam();
    BranchInputs<4> in;
    in.maxBroShape = p.maxBroShape;
    in.normalInputShapes = p.normalIn;
    in.normalOutputShapes = p.normalOut;
    in.maxCores = p.cores;
    in.ubPerCore = UT_UB_PER_CORE;
    in.reluFlag = p.relu;

    AscendRequantTilingData<4> exp{};
    OracleCompute<4>(in, exp);

    AscendRequantTilingData<4> act{};
    std::memset(&act, 0, sizeof(act));
    auto ret = ComputeBranchTiling<4>(in, act);

    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_PRED_FORMAT2(TilingDataEq<4>, exp, act);
}

INSTANTIATE_TEST_SUITE_P(
    Branch0Section, Branch0TilingTest,
    testing::Values(
        Branch0Case{"rank1_scalar_bcast", {16}, {{16}, {1}}, {{16}}, 32, 0},
        Branch0Case{"rank2_size1_bcast", {4, 8}, {{4, 8}, {1, 8}}, {{4, 8}}, 32, 0},
        Branch0Case{"rank4_nd_bcast", {2, 3, 5, 5}, {{2, 3, 5, 5}, {1, 3, 1, 1}}, {{2, 3, 5, 5}}, 32, 0},
        Branch0Case{"rank2_nobcast", {3, 4}, {{3, 4}, {3, 4}}, {{3, 4}}, 32, 0},
        Branch0Case{"rank2_relu_true", {2, 4}, {{2, 4}, {1, 4}}, {{2, 4}}, 32, 1},
        Branch0Case{"rank2_empty_shortcircuit", {0, 100000}, {{0, 100000}, {1, 100000}}, {{0, 100000}}, 32, 0},
        Branch0Case{"rank1_large_65536", {65536}, {{65536}, {1}}, {{65536}}, 32, 0},
        Branch0Case{"rank2_large_1024x1024", {1024, 1024}, {{1024, 1024}, {1, 1024}}, {{1024, 1024}}, 32, 0},
        Branch0Case{"rank4_nonaligned_tail", {4, 7, 3, 5}, {{4, 7, 3, 5}, {1, 7, 1, 1}}, {{4, 7, 3, 5}}, 32, 0},
        Branch0Case{"rank2_nonaligned_tail", {5, 9}, {{5, 9}, {1, 9}}, {{5, 9}}, 32, 0},
        Branch0Case{"rank3_delta1", {2, 3, 5}, {{2, 3, 5}, {1, 1, 5}}, {{2, 3, 5}}, 32, 0},
        Branch0Case{"rank1_large_fewcores", {65536}, {{65536}, {1}}, {{65536}}, 4, 0},
        Branch0Case{
            "rank4_split_inner_axis", {2, 3, 5, 30000}, {{2, 3, 5, 30000}, {1, 3, 1, 1}}, {{2, 3, 5, 30000}}, 32, 0}));

// ===========================================================================
// BRANCH-1 TESTS (RANK=8, DESIGN-BRANCH-1.md §2) — 14 tests
// ===========================================================================
struct Branch1Case {
    const char* name;
    std::vector<int64_t> maxBroShape;
    std::vector<std::vector<int64_t>> normalIn;
    std::vector<std::vector<int64_t>> normalOut;
    int64_t cores;
    int64_t relu;
};

class Branch1TilingTest : public testing::TestWithParam<Branch1Case> {};

TEST_P(Branch1TilingTest, FormulaMatchesOracle)
{
    const auto& p = GetParam();
    BranchInputs<8> in;
    in.maxBroShape = p.maxBroShape;
    in.normalInputShapes = p.normalIn;
    in.normalOutputShapes = p.normalOut;
    in.maxCores = p.cores;
    in.ubPerCore = UT_UB_PER_CORE;
    in.reluFlag = p.relu;

    AscendRequantTilingData<8> exp{};
    OracleCompute<8>(in, exp);

    AscendRequantTilingData<8> act{};
    std::memset(&act, 0, sizeof(act));
    auto ret = ComputeBranchTiling<8>(in, act);

    EXPECT_EQ(ret, (int64_t)0);
    EXPECT_PRED_FORMAT2(TilingDataEq<8>, exp, act);
}

INSTANTIATE_TEST_SUITE_P(Branch1Section, Branch1TilingTest,
                         testing::Values(Branch1Case{"rank5_scalar_bcast",
                                                     {2, 3, 4, 5, 6},
                                                     {{2, 3, 4, 5, 6}, {1, 1, 1, 1, 1}},
                                                     {{2, 3, 4, 5, 6}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank6_size1_bcast",
                                                     {2, 3, 4, 5, 6, 7},
                                                     {{2, 3, 4, 5, 6, 7}, {1, 1, 1, 1, 1, 7}},
                                                     {{2, 3, 4, 5, 6, 7}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank7_size1_bcast",
                                                     {2, 3, 4, 5, 6, 7, 8},
                                                     {{2, 3, 4, 5, 6, 7, 8}, {1, 1, 1, 1, 1, 1, 8}},
                                                     {{2, 3, 4, 5, 6, 7, 8}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_size1_bcast",
                                                     {2, 3, 4, 5, 6, 7, 8, 9},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 1, 1, 1, 1, 1, 9}},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_nobcast",
                                                     {2, 3, 4, 5, 6, 7, 8, 9},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}, {2, 3, 4, 5, 6, 7, 8, 9}},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_relu_true",
                                                     {2, 3, 4, 5, 6, 7, 8, 9},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 1, 1, 1, 1, 1, 9}},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}},
                                                     32,
                                                     1},
                                         Branch1Case{"rank8_empty_shortcircuit",
                                                     {0, 3, 4, 5, 6, 7, 8, 9},
                                                     {{0, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 1, 1, 1, 1, 1, 9}},
                                                     {{0, 3, 4, 5, 6, 7, 8, 9}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_large_inner_split",
                                                     {2, 3, 4, 5, 6, 7, 8, 30000},
                                                     {{2, 3, 4, 5, 6, 7, 8, 30000}, {1, 1, 1, 1, 1, 1, 1, 30000}},
                                                     {{2, 3, 4, 5, 6, 7, 8, 30000}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_nonaligned_tail",
                                                     {2, 3, 4, 5, 6, 7, 8, 7},
                                                     {{2, 3, 4, 5, 6, 7, 8, 7}, {1, 1, 1, 1, 1, 1, 1, 7}},
                                                     {{2, 3, 4, 5, 6, 7, 8, 7}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_axis_lt3",
                                                     {2, 2, 228, 3, 2, 2, 2, 2},
                                                     {{2, 2, 228, 3, 2, 2, 2, 2}, {1, 1, 1, 1, 1, 1, 1, 2}},
                                                     {{2, 2, 228, 3, 2, 2, 2, 2}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_fewcores",
                                                     {2, 3, 4, 5, 6, 7, 8, 9},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 1, 1, 1, 1, 1, 9}},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}},
                                                     4,
                                                     0},
                                         Branch1Case{"rank5_split",
                                                     {2, 3, 4, 5, 30000},
                                                     {{2, 3, 4, 5, 30000}, {1, 1, 1, 1, 30000}},
                                                     {{2, 3, 4, 5, 30000}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank6_allfit_axis_lt3",
                                                     {2, 3, 4, 5, 6, 7},
                                                     {{2, 3, 4, 5, 6, 7}, {1, 1, 1, 1, 1, 7}},
                                                     {{2, 3, 4, 5, 6, 7}},
                                                     32,
                                                     0},
                                         Branch1Case{"rank8_scalar_bcast",
                                                     {2, 3, 4, 5, 6, 7, 8, 9},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 1, 1, 1, 1, 1, 1}},
                                                     {{2, 3, 4, 5, 6, 7, 8, 9}},
                                                     32,
                                                     0}));

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
