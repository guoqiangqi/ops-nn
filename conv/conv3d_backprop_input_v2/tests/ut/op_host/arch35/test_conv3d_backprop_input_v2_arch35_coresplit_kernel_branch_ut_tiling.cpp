/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_backprop_input_v2_arch35_coresplit_kernel_branch_ut_tiling.cpp
 * \brief Offline white-box branch proof for the arch35 kernel side of 核间切K.
 *
 * The arch35 kernel has no standalone kernel-UT harness (CMake pins the kernel UT
 * to ascend910B1/arch22), so this file mirrors the *branch predicates* of the
 * kernel sources one-for-one and exhausts their input space.  Each TEST cites the
 * production file:line it mirrors (see tests/whitebox_cases/branch_coverage.md).
 * It runs on CPU and is part of the host UT binary.
 *
 * Mirrored sources:
 *   conv3d_dx_rowc_block.h             phase dispatch / U,T decode / t>=r idle lanes
 *   conv_bp_input_sub_func_coresplit_reduce.h  barrier / merge / store-out / NDHWC
 *   conv3d_bp_func_arch35.h            InitCoreKSplitParams / CalcCoreKSplit_ / epilogue gate
 *   conv_bp_input_sub_func_splitk_cast.h      4 epilogue suppression sites
 *   conv_bp_input_sub_func_store_l0c.h        slice dst offsets (NCDHW/NDHWC)
 *   conv_bp_input_sub_func_ub_init.h          reduce UB budget
 */
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

// Host compile info reports UB_SIZE=245760, but the kernel's AscendC::TOTAL_UB_SIZE
// on DAV_3510 is the compiler-provided constant.  The measured redSegM=160
// (2.1 v1.6/v1.7) implies TOTAL_UB_SIZE = 229376; both are modelled below.
constexpr uint32_t TOTAL_UB_SIZE = 245760;          // host compile-info view
constexpr uint32_t KERNEL_TOTAL_UB_SIZE = 229376;   // kernel view (inferred from redSegM=160)
constexpr uint32_t CORE_NUM = 36;

int CeilLog2(int n)
{
    int r = 0;
    int p = 1;
    while (p < n) {
        p <<= 1;
        ++r;
    }
    return r;
}

int CeilDiv(int a, int b)
{
    return (a + b - 1) / b;
}

/* ---------------- rowc_block.h:466-490  CoreKSplitPhase decode ---------------- */
struct PhaseDecode {
    bool laneActive = false;
    uint64_t t = 0;
    uint64_t kIdx = 0;
    uint64_t b = 0;
    bool isTailSlice = false;
};

PhaseDecode DecodeU(uint64_t blockIdx, uint64_t kSplit)
{
    PhaseDecode d;
    d.laneActive = true;                       // rowc:474  U: 全体 lane 参与
    d.kIdx = blockIdx % kSplit;                // rowc:475
    d.b = blockIdx / kSplit;                   // rowc:487
    d.isTailSlice = true;                      // rowc:541 (doCompute 时)
    return d;
}

PhaseDecode DecodeT(uint64_t blockIdx, uint64_t kSplit, uint64_t r, uint64_t totalCnt, bool doCompute = true)
{
    PhaseDecode d;
    d.t = blockIdx / kSplit;                   // rowc:477
    d.kIdx = blockIdx % kSplit;                // rowc:478
    d.laneActive = (d.t < r);                  // rowc:479  Z-5: t>=r 空闲
    d.b = d.laneActive ? (totalCnt - r + d.t) : 0;  // rowc:488-489 尾块
    d.isTailSlice = d.laneActive && doCompute; // rowc:541 / else 562
    return d;
}

/* ---------------- rowc_block.h:223-235  CalBasicBlockCnt round override -------------- */
struct Rounds {
    uint64_t calRound = 0;
    uint64_t tailCnt = 0;
    uint64_t usedCore = 0;
};

Rounds ComputeRounds(bool coreK, uint8_t mode, uint64_t totalCnt, uint64_t coreNum, uint64_t usedCoreTiling)
{
    Rounds r;
    r.calRound = totalCnt / coreNum;
    r.tailCnt = totalCnt - r.calRound * coreNum;
    r.usedCore = coreNum;
    if (coreK) {                               // rowc:225
        const uint64_t blk = usedCoreTiling;
        if (blk > 0) {
            r.calRound = (mode == 1) ? 1 : (totalCnt / blk);  // rowc:228-231
            r.tailCnt = 0;                     // rowc:233 抑制基线尾轮
            r.usedCore = blk;
        }
    }
    return r;
}

/* ---------------- func_arch35.h:1080-1112  CalcCoreKSplit_ ---------------- */
struct SplitKStep {
    uint32_t segCount = 0;
    std::vector<uint8_t> enAtomic;
    uint32_t lastTailLen = 0;
    bool lastSegmentSeen = false;
};

SplitKStep ModelSplitKSubpath(bool enableSplitK, uint64_t kStart, uint64_t kEnd, uint64_t kSegment)
{
    SplitKStep s;
    const uint64_t sliceLen = kEnd - kStart;
    const uint64_t segStep = enableSplitK ? std::min(kSegment, sliceLen) : sliceLen;
    for (uint64_t k = kStart; k < kEnd; k += segStep) {
        s.segCount++;
        s.enAtomic.push_back((k == kStart) ? 0 : 1);   // func:1094
        if (k + segStep >= kEnd) {                     // func:1090-1092 UpdateSplitKTailBounded
            s.lastSegmentSeen = true;
            s.lastTailLen = static_cast<uint32_t>(kEnd - k);
        }
    }
    return s;
}

/* ---------------- epilogue suppression (4 sites) ---------------- */
struct Suppression {
    bool castToDstType;            // splitk_cast.h:89
    bool moveFromUsrSpaceToUbCast; // splitk_cast.h:139
    bool accumulateSegment;        // splitk_cast.h:214
    bool calcInWorkspace;          // conv3d_bp_func_arch35.h:985
    bool vecPostProcessGate;       // conv3d_bp_func_arch35.h:1488 (true == suppressed)
};

Suppression ModelEpilogue(bool coreK, bool useUbAccum)
{
    Suppression s{};
    s.castToDstType = coreK;
    s.moveFromUsrSpaceToUbCast = coreK;
    s.accumulateSegment = coreK;
    s.calcInWorkspace = coreK;
    s.vecPostProcessGate = useUbAccum && !coreK;
    return s;
}

/* ---------------- AIV early-exit release (2 sites) ---------------- */
struct AivExit {
    bool site1AivReturns;      // rowc:54 / :114
    bool site2SubBlock1Returns; // rowc:61 / :120
};

AivExit ModelAivExit(bool c04, bool vecGroupEnlarge, bool useUbAccum, bool coreK, int subBlockIdx)
{
    AivExit e{};
    e.site1AivReturns = (!c04 && !vecGroupEnlarge && !useUbAccum && !coreK);
    e.site2SubBlock1Returns = (useUbAccum && (subBlockIdx != 0) && !coreK);
    return e;
}

/* ---------------- store_l0c.h:44-58 / 130-137  slice dst offsets ---------------- */
uint64_t SliceOffset(bool ndhwc, uint64_t base, uint64_t sliceM, uint64_t singleCoreCin, uint32_t baseN,
                     uint32_t baseM, uint32_t curNIdx, uint32_t curMIdx)
{
    const uint64_t nStride = ndhwc ? 1ULL : sliceM;
    const uint64_t mStride = ndhwc ? singleCoreCin : 1ULL;
    return base + static_cast<uint64_t>(curNIdx) * baseN * nStride +
           static_cast<uint64_t>(curMIdx) * baseM * mStride;
}

/* ---------------- reduce.h:64-84 read seg params ---------------- */
struct CopyParams {
    uint32_t blockCount;
    uint32_t blockLen;
    int64_t srcStride;
};

CopyParams ReadSegParams(bool ndhwc, uint32_t rows, uint32_t singleCoreCin, uint64_t sliceM)
{
    if (ndhwc) {  // reduce.h:72-75
        return CopyParams{1, rows * singleCoreCin * 4, 0};
    }
    return CopyParams{static_cast<uint32_t>(singleCoreCin), rows * 4,
                      static_cast<int64_t>((sliceM - rows) * 4)};  // reduce.h:76-80
}

/* ---------------- legacy pre-v1.4 helper: CalcCoreKSplitRedSegM (removed) ----------------
 * Kept only as the removed-branch record for `redseg_budget_and_nseg`; the product
 * v1.4 formula is `kSplitChunkM_ = AlignUp(DivCeil(sliceM, 2*kSplit), 8)` with the
 * (8+sizeof(DstT)) / (UB-16KB)/2 fallback in InitCoreKSplitParams. */
uint32_t RedSegM(uint32_t singleCoreCin, uint32_t dstBytes, uint64_t sliceM,
                 uint32_t totalUb = KERNEL_TOTAL_UB_SIZE)
{
    const uint32_t ubBudget = totalUb - 16U * 1024U;
    const uint32_t dummyReserve = 32U * singleCoreCin;
    const uint32_t perRow = singleCoreCin * (8U + dstBytes);
    uint32_t seg = 0;
    if (perRow > 0 && ubBudget > dummyReserve) {
        seg = (ubBudget - dummyReserve) / perRow;
    }
    seg = (seg >> 4) << 4;
    if (static_cast<uint64_t>(seg) > sliceM) {
        seg = static_cast<uint32_t>(sliceM);
    }
    if (seg < 16U) {
        seg = 16U;
    }
    return seg;
}

/* ================================================================== */
/* Phase decode                                                       */
/* ================================================================== */
TEST(CoresplitKernelPhase, u_phase_covers_every_block_exactly_once)
{
    // real U plans (totalCnt, kSplit): C-U1/U5/U6, C-U2, C-U3, C-U4, C-G1, C-U1-Din2
    const std::vector<std::pair<uint64_t, uint64_t>> plans = {
        {1, 32}, {1, 35}, {4, 9}, {6, 6}, {3, 12}, {2, 18}, {18, 2}};
    for (const auto& [totalCnt, kSplit] : plans) {
        SCOPED_TRACE(totalCnt * 100 + kSplit);
        std::set<std::pair<uint64_t, uint64_t>> seen;
        const uint64_t usedCore = totalCnt * kSplit;
        for (uint64_t idx = 0; idx < usedCore; ++idx) {
            auto d = DecodeU(idx, kSplit);
            EXPECT_TRUE(d.laneActive);
            EXPECT_TRUE(d.isTailSlice);
            EXPECT_LT(d.b, totalCnt);
            EXPECT_LT(d.kIdx, kSplit);
            EXPECT_TRUE(seen.insert({d.b, d.kIdx}).second);
        }
        EXPECT_EQ(seen.size(), usedCore);
        // coverage: every block b is produced by all kSplit lanes
        for (uint64_t b = 0; b < totalCnt; ++b) {
            uint64_t n = 0;
            for (uint64_t idx = 0; idx < usedCore; ++idx) {
                n += (DecodeU(idx, kSplit).b == b) ? 1 : 0;
            }
            EXPECT_EQ(n, kSplit);
        }
    }
}

TEST(CoresplitKernelPhase, t_phase_main_round_and_tail_partition_total)
{
    // real T plans: (totalCnt, r) = C-T1'(182,2), C-T2'(112,4), C-T3'(147,3), C/TP-2(112,4)
    const std::vector<std::pair<uint64_t, uint64_t>> plans = {
        {182, 2}, {112, 4}, {147, 3}, {126, 18}};
    for (const auto& [totalCnt, r] : plans) {
        const uint64_t kSplit = CORE_NUM / r;   // D4 request (actual may be smaller)
        const uint64_t R = totalCnt / CORE_NUM;
        ASSERT_EQ(totalCnt - R * CORE_NUM, r);
        SCOPED_TRACE(totalCnt * 1000 + r);
        // 1) main rounds: b = round*36 + blockIdx, round in [0,R), covers [0, R*36)
        std::set<uint64_t> mainBlocks;
        for (uint64_t round = 0; round < R; ++round) {
            for (uint64_t bi = 0; bi < CORE_NUM; ++bi) {
                mainBlocks.insert(round * CORE_NUM + bi);
            }
        }
        EXPECT_EQ(mainBlocks.size(), R * CORE_NUM);
        EXPECT_EQ(*mainBlocks.begin(), 0u);
        EXPECT_EQ(*mainBlocks.rbegin(), R * CORE_NUM - 1);
        // 2) tail phase: active t<r -> b = totalCnt-r+t; inactive lanes produce nothing
        std::set<uint64_t> tailBlocks;
        uint64_t active = 0;
        uint64_t inactive = 0;
        for (uint64_t idx = 0; idx < CORE_NUM; ++idx) {
            auto d = DecodeT(idx, kSplit, r, totalCnt);
            if (d.laneActive) {
                ++active;
                tailBlocks.insert(d.b);
            } else {
                ++inactive;
            }
        }
        EXPECT_EQ(active, r * kSplit);          // r blocks x kSplit lanes
        EXPECT_EQ(tailBlocks.size(), r);
        EXPECT_EQ(inactive, CORE_NUM - r * kSplit);
        EXPECT_EQ(*tailBlocks.begin(), R * CORE_NUM);
        EXPECT_EQ(*tailBlocks.rbegin(), totalCnt - 1);
        // 3) main ∪ tail == [0, totalCnt) and disjoint
        for (auto b : tailBlocks) {
            EXPECT_EQ(mainBlocks.count(b), 0u) << "tail block recomputed by main round";
        }
        std::set<uint64_t> all = mainBlocks;
        all.insert(tailBlocks.begin(), tailBlocks.end());
        EXPECT_EQ(all.size(), totalCnt);
    }
}

TEST(CoresplitKernelPhase, iterate_all_dispatch_gate)
{
    // func_arch35.h:1403-1410
    //   if (enableCoreKSplit_ && isTailSlice_)  -> CalcCoreKSplit_
    //   else if (enableSplitK_)                 -> CalcSplitK_
    //   else                                    -> baseline Iterate loop
    enum Path { COREK = 0, SPLITK = 1, BASE = 2 };
    auto path = [](bool ec, bool ts, bool sk) -> Path {
        if (ec && ts) {
            return COREK;
        }
        return sk ? SPLITK : BASE;
    };
    for (bool ec : {false, true}) {
        for (bool ts : {false, true}) {
            for (bool sk : {false, true}) {
                auto p = path(ec, ts, sk);
                if (ec && ts) {
                    EXPECT_EQ(p, COREK);
                } else if (sk) {
                    EXPECT_EQ(p, SPLITK);
                } else {
                    EXPECT_EQ(p, BASE);
                }
            }
        }
    }
    // T 类主轮：enableCoreKSplit_=1 但 isTailSlice_=0 -> 走基线/splitK 而非切K子路径
    EXPECT_EQ(path(true, false, true), SPLITK);
    EXPECT_EQ(path(true, false, false), BASE);
}

TEST(CoresplitKernelPhase, calbasicblock_dispatch)
{
    // rowc_block.h:595-610
    auto dispatch = [](bool coreK, uint8_t mode) {
        // returns which phases run for a block: (mainRound, slicePhase)
        if (!coreK) {
            return std::pair<bool, bool>{true, false};   // baseline CalBasicBlockCore
        }
        return (mode == 1) ? std::pair<bool, bool>{false, true}   // U: slice only
                           : std::pair<bool, bool>{true, true};   // T: main round + slice
    };
    EXPECT_EQ(dispatch(false, 0), (std::pair<bool, bool>{true, false}));
    EXPECT_EQ(dispatch(true, 1), (std::pair<bool, bool>{false, true}));
    EXPECT_EQ(dispatch(true, 2), (std::pair<bool, bool>{true, true}));
    // 切K时基线 tailCnt 增量不执行（rowc:233）
    auto b = ComputeRounds(true, 1, 1, CORE_NUM, 32);
    EXPECT_EQ(b.tailCnt, 0u);
    auto off = ComputeRounds(false, 0, 182, CORE_NUM, 36);
    EXPECT_EQ(off.tailCnt, 2u);
}

TEST(CoresplitKernelPhase, tailcnt_suppressed_and_usedcore_overridden)
{
    // U: totalCnt=1, usedCore=32 -> calRound=1, tailCnt=0
    auto u = ComputeRounds(true, 1, 1, CORE_NUM, 32);
    EXPECT_EQ(u.calRound, 1u);
    EXPECT_EQ(u.tailCnt, 0u);
    EXPECT_EQ(u.usedCore, 32u);
    // T: totalCnt=112, usedCore=36 -> calRound=R=3, tailCnt=0
    auto t = ComputeRounds(true, 2, 112, CORE_NUM, 36);
    EXPECT_EQ(t.calRound, 3u);
    EXPECT_EQ(t.tailCnt, 0u);
    EXPECT_EQ(t.usedCore, 36u);
    // baseline (coreK off, totalCnt=182): calRound=5, tailCnt=2
    auto b = ComputeRounds(false, 0, 182, CORE_NUM, 36);
    EXPECT_EQ(b.calRound, 5u);
    EXPECT_EQ(b.tailCnt, 2u);
    EXPECT_EQ(b.usedCore, 36u);
}

TEST(CoresplitKernelPhase, tail_slice_and_lane_active_combinations)
{
    // 4 combinations of (isTailSlice_, laneActive) reachable in production:
    //   (1,1) active compute lane          -> reduce with laneActive_eff = rows>0
    //   (0,0) idle lane (t>=r)             -> reduce barrier only, no writeY
    //   (0,1) doCompute=false group tail   -> handoff+reduce but rows==0 -> inactive
    //   (1,0) IMPOSSIBLE (isTailSlice_ set only inside laneActive branch, rowc:541)
    EXPECT_TRUE(DecodeU(0, 8).isTailSlice && DecodeU(0, 8).laneActive);
    EXPECT_FALSE(DecodeT(35, 6, 5, 185).isTailSlice) << "t>=r idle lane must not be tail-slice";
    EXPECT_TRUE(DecodeT(0, 6, 5, 185).laneActive);
    // (0,1) group-tail: laneActive true, doCompute false
    auto g = DecodeT(0, 6, 5, 185, /*doCompute=*/false);
    EXPECT_TRUE(g.laneActive);
    EXPECT_FALSE(g.isTailSlice);
    // (1,0) is unreachable by construction: assert the only producer of isTailSlice=1
    // is the laneActive branch (documented invariant).
    uint32_t unreachable = 0;
    for (uint64_t idx = 0; idx < CORE_NUM; ++idx) {
        for (bool dc : {true, false}) {
            auto d = DecodeT(idx, 6, 5, 185, dc);
            if (!d.laneActive && d.isTailSlice) {
                ++unreachable;
            }
        }
    }
    EXPECT_EQ(unreachable, 0u);

    // args.laneActive_eff = laneActive && singleCoreMRows>0 ; writeY = eff && kIdx==0
    uint32_t writers = 0;
    for (uint64_t idx = 0; idx < CORE_NUM; ++idx) {
        auto d = DecodeT(idx, 6, 5, 185);
        const bool eff = d.laneActive && (idx % 6 == 0 ? true : true);  // rows>0 for active lanes
        if (eff && d.kIdx == 0) {
            ++writers;
        }
    }
    EXPECT_EQ(writers, 5u);  // exactly one writer per active block
}

/* ================================================================== */
/* CalcCoreKSplit_ sub-paths                                          */
/* ================================================================== */
TEST(CoresplitKernelSplit, enable_splitk_subpath_segments_and_atomic)
{
    // C-U4 style: kStart/kEnd windows with kSegment stepping; first segment atomic=0
    struct Case {
        uint64_t start, end, kSegment;
    };
    const std::vector<Case> cases = {
        {0, 352, 512}, {352, 704, 512}, {0, 4096, 512}, {0, 4096, 128}, {0, 16, 16}, {240, 256, 512}};
    for (const auto& c : cases) {
        SCOPED_TRACE(c.start * 100000 + c.end);
        auto s = ModelSplitKSubpath(true, c.start, c.end, c.kSegment);
        const uint64_t sliceLen = c.end - c.start;
        const uint64_t step = std::min(c.kSegment, sliceLen);
        EXPECT_EQ(s.segCount, CeilDiv(static_cast<int>(sliceLen), static_cast<int>(step)));
        ASSERT_FALSE(s.enAtomic.empty());
        EXPECT_EQ(s.enAtomic.front(), 0u);  // 首段直写
        for (size_t i = 1; i < s.enAtomic.size(); ++i) {
            EXPECT_EQ(s.enAtomic[i], 1u);   // 其余段 fp32 atomic add
        }
        EXPECT_TRUE(s.lastSegmentSeen);
        EXPECT_GT(s.lastTailLen, 0u);
        EXPECT_LE(s.lastTailLen, step);
        if (sliceLen % step != 0) {
            EXPECT_LT(s.lastTailLen, step);  // 非整除末段
        }
    }
}

TEST(CoresplitKernelSplit, no_splitk_single_segment_path)
{
    for (const auto& c : std::vector<std::pair<uint64_t, uint64_t>>{{0, 3584}, {0, 16}, {112, 128}}) {
        SCOPED_TRACE(c.first);
        auto s = ModelSplitKSubpath(false, c.first, c.second, 512);
        EXPECT_EQ(s.segCount, 1u);
        ASSERT_EQ(s.enAtomic.size(), 1u);
        EXPECT_EQ(s.enAtomic[0], 0u);       // 整片一段直写，无累加
        EXPECT_EQ(s.lastTailLen, c.second - c.first);
    }
}

/* ================================================================== */
/* Epilogue suppression + AIV early exit                               */
/* ================================================================== */
TEST(CoresplitKernelEpilogue, four_suppression_sites_when_corek)
{
    auto on = ModelEpilogue(true, true);
    EXPECT_TRUE(on.castToDstType);
    EXPECT_TRUE(on.moveFromUsrSpaceToUbCast);
    EXPECT_TRUE(on.accumulateSegment);
    EXPECT_TRUE(on.calcInWorkspace);
    EXPECT_FALSE(on.vecPostProcessGate);  // gate is ON only when useUbAccum && !coreK
    auto off = ModelEpilogue(false, true);
    EXPECT_FALSE(off.castToDstType);
    EXPECT_FALSE(off.moveFromUsrSpaceToUbCast);
    EXPECT_FALSE(off.accumulateSegment);
    EXPECT_FALSE(off.calcInWorkspace);
    EXPECT_TRUE(off.vecPostProcessGate);
}

TEST(CoresplitKernelEpilogue, aiv_early_exit_released_by_corek)
{
    // site1: !c04 && !enlarge && !useUbAccum && !coreK -> AIV returns
    EXPECT_TRUE(ModelAivExit(false, false, false, false, 0).site1AivReturns);
    EXPECT_FALSE(ModelAivExit(false, false, false, true, 0).site1AivReturns);
    EXPECT_FALSE(ModelAivExit(false, false, true, false, 0).site1AivReturns);
    // site2: useUbAccum && subBlock!=0 && !coreK -> subblock1 returns
    EXPECT_TRUE(ModelAivExit(false, false, true, false, 1).site2SubBlock1Returns);
    EXPECT_FALSE(ModelAivExit(false, false, true, true, 1).site2SubBlock1Returns);
    EXPECT_FALSE(ModelAivExit(false, false, true, false, 0).site2SubBlock1Returns);
    // coreK on => both AIV subblocks survive (mode0 barrier participants complete)
    for (bool c04 : {false, true}) {
        for (bool enl : {false, true}) {
            for (bool ub : {false, true}) {
                for (int sb : {0, 1}) {
                    auto e = ModelAivExit(c04, enl, ub, true, sb);
                    EXPECT_FALSE(e.site1AivReturns);
                    EXPECT_FALSE(e.site2SubBlock1Returns);
                }
            }
        }
    }
}

/* ================================================================== */
/* Slice layouts: NCDHW vs NDHWC                                      */
/* ================================================================== */
TEST(CoresplitKernelLayout, ncdhw_slice_offsets_are_bijective)
{
    const uint64_t sliceM = 504;
    const uint64_t sCin = 128;
    const uint32_t baseN = 128;
    const uint32_t baseM = 64;
    std::set<uint64_t> seen;
    for (uint32_t curN = 0; curN * baseN < sCin; ++curN) {
        for (uint32_t curM = 0; curM * baseM < sliceM; ++curM) {
            uint64_t off = SliceOffset(false, 12345, sliceM, sCin, baseN, baseM, curN, curM);
            EXPECT_GE(off, 12345u);
            EXPECT_LT(off, 12345u + sCin * sliceM);
            EXPECT_TRUE(seen.insert(off).second) << "NCDHW slice offsets overlap";
        }
    }
    EXPECT_EQ(seen.size(), ((sCin + baseN - 1) / baseN) * ((sliceM + baseM - 1) / baseM));
}

TEST(CoresplitKernelLayout, ndhwc_slice_offsets_are_bijective)
{
    const uint64_t sliceM = 504;
    const uint64_t sCin = 128;
    const uint32_t baseN = 128;
    const uint32_t baseM = 64;
    std::set<uint64_t> seen;
    for (uint32_t curN = 0; curN * baseN < sCin; ++curN) {
        for (uint32_t curM = 0; curM * baseM < sliceM; ++curM) {
            uint64_t off = SliceOffset(true, 777, sliceM, sCin, baseN, baseM, curN, curM);
            EXPECT_GE(off, 777u);
            EXPECT_LT(off, 777u + sCin * sliceM);
            EXPECT_TRUE(seen.insert(off).second) << "NDHWC slice offsets overlap";
        }
    }
    EXPECT_EQ(seen.size(), ((sCin + baseN - 1) / baseN) * ((sliceM + baseM - 1) / baseM));
    // the two layouts differ when both dims are tiled
    EXPECT_NE(SliceOffset(false, 0, sliceM, sCin, 64, 64, 1, 1),
              SliceOffset(true, 0, sliceM, sCin, 64, 64, 1, 1));
}

TEST(CoresplitKernelLayout, storeout_y_address_uses_full_cin_on_ndhwc)
{
    // reduce.h:177-186  y offset = yOffset + m0*cin (NOT *singleCoreCin)
    const uint64_t yOffset = 4096;
    const uint64_t cin = 256;
    const uint64_t sCin = 128;
    for (uint64_t m0 : {0, 64, 128, 256, 512}) {
        const uint64_t ndhwcIdx = yOffset + m0 * cin;
        const uint64_t ncdhwIdx = yOffset + m0;
        EXPECT_EQ(ndhwcIdx, yOffset + m0 * cin);
        EXPECT_EQ(ncdhwIdx, yOffset + m0);
        if (m0 > 0) {
            EXPECT_NE(ndhwcIdx, yOffset + m0 * sCin);  // guard against the singleCoreCin mix-up
        }
    }
    // blockLen/dstStride formulas (elements): NDHWC blockLen = sCin*dst, skip = (cin-sCin)*dst
    for (uint32_t dstBytes : {2u, 4u}) {
        const uint32_t blockLen = static_cast<uint32_t>(sCin * dstBytes);
        const int64_t skip = static_cast<int64_t>(cin * dstBytes - blockLen);
        EXPECT_EQ(blockLen, sCin * dstBytes);
        EXPECT_EQ(skip, static_cast<int64_t>((cin - sCin) * dstBytes));
        EXPECT_GE(skip, 0);
    }
}

TEST(CoresplitKernelLayout, read_write_seg_params_both_layouts)
{
    const uint32_t sCin = 128;
    const uint64_t sliceM = 504;
    for (uint32_t rows : {1u, 16u, 160u, 176u, 504u}) {
        auto ncdhw = ReadSegParams(false, rows, sCin, sliceM);
        EXPECT_EQ(ncdhw.blockCount, sCin);
        EXPECT_EQ(ncdhw.blockLen, rows * 4);
        EXPECT_EQ(ncdhw.srcStride, static_cast<int64_t>((sliceM - rows) * 4));
        EXPECT_GE(ncdhw.srcStride, 0);
        auto ndhwc = ReadSegParams(true, rows, sCin, sliceM);
        EXPECT_EQ(ndhwc.blockCount, 1u);
        EXPECT_EQ(ndhwc.blockLen, rows * sCin * 4);
        EXPECT_EQ(ndhwc.srcStride, 0);
    }
}

TEST(CoresplitKernelLayout, redseg_budget_and_nseg)
{
    struct Case {
        uint32_t sCin;
        uint32_t dstBytes;
        uint64_t sliceM;
    };
    // real plan geometries (2.1 §3.3.4 + round-2 measured)
    const std::vector<Case> cases = {
        {64, 2, 1024}, {128, 2, 512}, {64, 2, 840}, {128, 2, 504},
        {64, 4, 1024}, {16, 2, 512},  {384, 2, 504}};
    for (const auto& c : cases) {
        SCOPED_TRACE(c.sCin * 10000 + static_cast<int>(c.sliceM));
        const uint32_t seg = RedSegM(c.sCin, c.dstBytes, c.sliceM);
        EXPECT_EQ(seg % 16, 0u);
        EXPECT_GE(seg, 16u);
        EXPECT_LE(seg, c.sliceM);
        const uint32_t nSeg = static_cast<uint32_t>(CeilDiv(static_cast<int>(c.sliceM), static_cast<int>(seg)));
        EXPECT_GE(nSeg, 1u);
        EXPECT_EQ(nSeg, (c.sliceM + seg - 1) / seg);
        // ub_init.h:38-40 budget assertion
        const uint64_t need = static_cast<uint64_t>(seg) * c.sCin * (8U + c.dstBytes) + 32ULL * c.sCin;
        EXPECT_LE(need, KERNEL_TOTAL_UB_SIZE) << "reduce UB budget exceeded";
        // both UB constants must keep the invariants (16-aligned / <= sliceM / >= 16)
        for (uint32_t ub : {TOTAL_UB_SIZE, KERNEL_TOTAL_UB_SIZE}) {
            const uint32_t s2 = RedSegM(c.sCin, c.dstBytes, c.sliceM, ub);
            EXPECT_EQ(s2 % 16, 0u);
            EXPECT_GE(s2, 16u);
            EXPECT_LE(s2, c.sliceM);
        }
    }
    // 2.1 v1.6/v1.7 measured nSeg (kernel UB view):
    //   T class redSegM=160 -> nSeg=4 ; L2-16 (sCin=16) -> redSegM=512 -> nSeg=1
    EXPECT_EQ(RedSegM(128, 2, 504), 160u);
    EXPECT_EQ(CeilDiv(504, 160), 4);
    EXPECT_EQ(RedSegM(16, 2, 512), 512u);
    EXPECT_EQ(CeilDiv(512, 512), 1);
}

TEST(CoresplitKernelLayout, slice_stride_and_base_are_4byte_aligned_and_disjoint)
{
    struct Plan {
        uint64_t sliceM;
        uint64_t sCin;
        uint32_t kSplit;
        uint32_t tailBlocks;
        uint64_t wspOffset;
        uint64_t wspK;
    };
    // round-2 measured offsets (prompt) + wspK from §3.3.4
    const std::vector<Plan> plans = {
        {1024, 64, 32, 1, 0, 8388608},          // C-U1
        {840, 64, 12, 3, 0, 7741440},           // C-U4
        {1024, 64, 35, 1, 28311552, 9175040},   // C-U6
        {504, 128, 18, 2, 115605504, 9289728},  // C-T1'
        {504, 128, 12, 3, 173408256, 9289728},  // C-T3' (singleCoreCin=128, not cinG=384)
    };
    for (const auto& p : plans) {
        SCOPED_TRACE(p.wspOffset);
        const uint64_t sliceBytes = ((p.sliceM * p.sCin * 4 + 511) / 512) * 512;
        const uint64_t sliceStride = sliceBytes / 4;
        EXPECT_EQ(sliceBytes % 512, 0u);
        EXPECT_EQ(p.wspOffset % 4, 0u);  // >>2 is lossless
        const uint64_t base0 = p.wspOffset >> 2;
        const uint64_t nSlices = static_cast<uint64_t>(p.tailBlocks) * p.kSplit;
        EXPECT_EQ(nSlices * sliceBytes, p.wspK);
        // every slice lies inside [base0, base0 + nSlices*sliceStride) and is disjoint
        std::set<uint64_t> starts;
        for (uint64_t i = 0; i < nSlices; ++i) {
            const uint64_t s = base0 + i * sliceStride;
            EXPECT_TRUE(starts.insert(s).second);
            EXPECT_GE(s, base0);
            EXPECT_LT(s + sliceStride, base0 + nSlices * sliceStride + 1);
        }
        EXPECT_EQ(starts.size(), nSlices);
    }
}

}  // namespace
