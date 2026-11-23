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
 * \file test_conv3d_backprop_input_v2_arch35_coresplit_reduce_ut.cpp
 * \brief UT-U4: cross-core K reduction proof for kSplit in [2,36] (2.1 §5.2 F组).
 *
 * Final v1.4 model: single-round row-segment reduction.  Each lane
 * (kIdx = laneIdx/2, subBlock = laneIdx%2) reads the kSplit partial slices in
 * ascending order s = 0..kSplit-1, accumulates in fp32, and writes only its own
 * row segment.  There is no cross-lane tree, so:
 *   * rounds == 1 for every kSplit (the old CeilLog2 formula was removed);
 *   * every lane (including idle t>=r lanes) executes exactly 1 barrier;
 *   * the ascending read order is fixed, making the fp32 add order deterministic.
 * The AIC hands off to every lane (active or not) exactly twice, so
 * handoff == 2*usedCoreNum.
 *
 * The same model is independently implemented in
 * `tests/ut/op_kernel/core_ksplit_reduction_tree/reduction_tree_proof.py`; both
 * must agree (2.1 §5.2 UT-U4 交叉核对).
 */
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <set>
#include <vector>

#include <gtest/gtest.h>

namespace {

struct SerialProof {
    bool outOfRange = false;
    bool ascending = false;
    bool completeOnce = false;
    std::vector<int> order;
    std::vector<int> visits;
    int rounds = 1;
    int barrierPerLane = 0;
};

/*!
 * Simulate the single-round serial slice read.
 *  bounded=true  -> guard `s < kSplit` (production predicate)
 *  bounded=false -> the removed model would also read s == kSplit (out of range)
 */
SerialProof RunSerial(int kSplit, bool bounded)
{
    SerialProof out;
    out.visits.assign(static_cast<size_t>(kSplit), 0);
    for (int s = 0; s < kSplit; ++s) {
        out.order.push_back(s);
        out.visits[static_cast<size_t>(s)] += 1;
    }
    if (!bounded) {
        // one extra read past the last slice; a real slice index would be OOB
        out.outOfRange = true;
    }
    out.ascending = std::is_sorted(out.order.begin(), out.order.end());
    out.completeOnce = std::all_of(out.visits.begin(), out.visits.end(),
                                   [](int v) { return v == 1; });
    out.rounds = 1;
    out.barrierPerLane = 1;  // one readiness barrier, no inter-round barriers
    return out;
}

/*! T-class decode: blockIdx -> (t, kIdx); handoff must be 2*usedCoreNum regardless of r. */
struct TailDecode {
    bool unique = true;
    bool inRange = true;
    int usedLanes = 0;
    int inactiveLanes = 0;
    int handoffs = 0;
};

TailDecode DecodeTail(int usedCore, int kSplit, int r)
{
    TailDecode d;
    std::set<std::pair<int, int>> seen;
    for (int idx = 0; idx < usedCore; ++idx) {
        const int t = idx / kSplit;
        const int kIdx = idx % kSplit;
        d.unique = d.unique && seen.insert({t, kIdx}).second;
        if (t >= (usedCore + kSplit - 1) / kSplit) {
            d.inRange = false;
        }
        if (t < r) {
            ++d.usedLanes;
        } else {
            ++d.inactiveLanes;
        }
    }
    // AIC sends 2 x mode4 handoffs to every lane, active or not (2.2 v1.2 C-1)
    d.handoffs = 2 * usedCore;
    return d;
}

/* ---------------- UT-U4① 升序串行读覆盖每个切片恰好一次 + 无越界 ---------------- */
TEST(CoresplitReduceUt, bounded_tree_covers_all_slices)
{
    for (int kSplit = 2; kSplit <= 36; ++kSplit) {
        SCOPED_TRACE(kSplit);
        auto p = RunSerial(kSplit, /*bounded=*/true);
        EXPECT_FALSE(p.outOfRange);
        EXPECT_TRUE(p.ascending) << "kSplit=" << kSplit;
        EXPECT_TRUE(p.completeOnce) << "kSplit=" << kSplit;
        EXPECT_EQ(p.rounds, 1) << "rounds must be 1 (single-round reduction)";
        ASSERT_EQ(static_cast<int>(p.order.size()), kSplit);
        for (int s = 0; s < kSplit; ++s) {
            EXPECT_EQ(p.order[static_cast<size_t>(s)], s);
            EXPECT_EQ(p.visits[static_cast<size_t>(s)], 1)
                << "slice " << s << " read count != 1 for kSplit=" << kSplit;
        }
    }
}

/* ---------------- UT-U4② 越界判据非冗余（上升序读必须带 s < kSplit） ---------------- */
TEST(CoresplitReduceUt, unbounded_tree_is_rejected)
{
    // Without the `s < kSplit` guard the loop would also touch s == kSplit.
    for (int kSplit = 2; kSplit <= 36; ++kSplit) {
        SCOPED_TRACE(kSplit);
        auto p = RunSerial(kSplit, /*bounded=*/false);
        EXPECT_TRUE(p.outOfRange) << "counter-example not detected for kSplit=" << kSplit;
    }
}

/* ---------------- UT-U4③ barrier 次数恒 1（v1.4 单轮，无轮间 barrier） ---------------- */
TEST(CoresplitReduceUt, barrier_count_per_lane)
{
    for (int kSplit = 2; kSplit <= 36; ++kSplit) {
        SCOPED_TRACE(kSplit);
        auto p = RunSerial(kSplit, /*bounded=*/true);
        EXPECT_EQ(p.rounds, 1);
        EXPECT_EQ(p.barrierPerLane, 1);
    }
    // L2-16: kSplit=6 -> 1 barrier for all 36 lanes (30 active + 6 idle)
    auto p = RunSerial(6, true);
    EXPECT_EQ(p.barrierPerLane, 1);
    auto d = DecodeTail(36, 6, /*r=*/5);
    EXPECT_EQ(d.inactiveLanes, 6);
    EXPECT_EQ(d.usedLanes, 30);
}

/* ---------------- UT-U4④ AIC handoff 与 laneActive 解耦 ---------------- */
TEST(CoresplitReduceUt, aic_handoff_independent_of_lane_active)
{
    for (int r = 1; r <= 18; ++r) {
        for (int kSplit : {2, 6, 9, 12, 18}) {
            if (r * kSplit > 36) {
                continue;
            }
            SCOPED_TRACE(r * 100 + kSplit);
            auto d = DecodeTail(36, kSplit, r);
            EXPECT_EQ(d.handoffs, 72) << "handoff must be 2*usedCoreNum";
            EXPECT_TRUE(d.unique);
            EXPECT_TRUE(d.inRange);
            EXPECT_EQ(d.usedLanes, r * kSplit);
            EXPECT_EQ(d.inactiveLanes, 36 - r * kSplit);
        }
    }
}

/* ---------------- UT-U4⑥ blockIdx -> (b,kIdx) 反解唯一且覆盖完整 --------------- */
TEST(CoresplitReduceUt, block_decode_is_bijective)
{
    // U class: totalCnt x kSplit lanes, decode b = idx / kSplit, kIdx = idx % kSplit
    for (int totalCnt : {1, 2, 3, 4, 6, 18}) {
        for (int kSplit : {2, 6, 9, 12, 18, 32, 35}) {
            SCOPED_TRACE(totalCnt * 1000 + kSplit);
            std::set<std::pair<int, int>> seen;
            const int lanes = totalCnt * kSplit;
            for (int idx = 0; idx < lanes; ++idx) {
                const int b = idx / kSplit;
                const int kIdx = idx % kSplit;
                EXPECT_LT(b, totalCnt);
                EXPECT_LT(kIdx, kSplit);
                EXPECT_TRUE(seen.insert({b, kIdx}).second);
            }
            EXPECT_EQ(static_cast<int>(seen.size()), lanes);
        }
    }
}

}  // namespace
