/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_weight_quant_swat_tiling_solver.h
 * \brief Weight-quant SWAT tiling: the shared SWAT tail mechanism plus the scenario solvers
 *        (MX and per-group A8W4 T-CG).
 */

#pragma once

#include <cstdint>
#include <string>

#include "graph/types.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v4_tiling_data_apt.h"

namespace optiling {
struct WeightQuantMxSwatPlatformParam {
    uint64_t aicNum = 0UL;
    uint64_t ubSize = 0UL;
    uint64_t l1Size = 0UL;
    uint64_t l0aSize = 0UL;
    uint64_t l0bSize = 0UL;
    uint64_t l0cSize = 0UL;
};

struct WeightQuantMxSwatShapeParam {
    uint64_t m = 0UL;
    uint64_t n = 0UL;
    uint64_t k = 0UL;
};

// Shared SWAT tail mechanism for the weight-quant tiling paths: the MX SWAT solver and
// the per-group A8W4 path (QuantBatchMatmulV4BasicBlockTiling) both inherit it. It is a
// host mirror of the device BlockSchedulerMatmulSwatWithTailSplit tail logic (tensor
// repo): the tail merge/split params and the launch core count must reproduce the
// scheduler's windowed tile counting exactly. Callers set the shape, the solved base
// block and aicNum, run CalcTailCounters, then the two stages; the layout knobs carry
// the N-axis constraints (defaults are the ND/MX values: 16-aligned N merge, N splits
// allowed; the per-group NZ layout sets 32 / no N splits).
class QuantBatchMatmulV4SwatTailTiling {
protected:
    // Tail merge: repack the trailing window rows at a smaller aligned pitch so
    // near-empty tail rows waste less padded compute.
    void OptimizeEdgeBasicBlock();

    // Tail split: split the global tail tiles into mTailTile x nTileTile sub-tiles to
    // keep idle cores busy, growing the factors while the tile count stays within aicNum.
    void CalcTailBasicBlock();

    // Launch core count: every AIC when the base tiles cover them, otherwise the
    // split-aware tail tile total (the device scheduler's GetTileCount).
    uint32_t CalcLaunchCoreNum() const;

    // Derives the base tile counters from the shape and the solved base block; call
    // whenever the shape or runInfo_.baseM/runInfo_.baseN changes.
    void CalcTailCounters();

    // Original solver state bag moved up from the MX class so the shared mechanism can
    // reach it; the MX-specific fields (baseK/tileShapeKL1/tileShapeScaleKL1/bub sizes)
    // stay in the same struct to keep the MX flow code untouched.
    struct RunInfo {
        uint64_t baseM = 0UL;
        uint64_t baseN = 0UL;
        uint64_t baseK = 0UL;
        uint64_t tileShapeKL1 = 0UL;
        uint64_t tileShapeScaleKL1 = 0UL;
        uint64_t nBubSize = 0UL;
        uint64_t kBubSize = 0UL;
        uint64_t mBlockCnt = 0UL;
        uint64_t nBlockCnt = 0UL;
        uint64_t totalBlockCnt = 0UL;
        uint64_t tailBlockCnt = 0UL;
        uint64_t mTailSize = 0UL;
        uint64_t nTailSize = 0UL;
        uint64_t mTailTile = 1UL;
        uint64_t nTailTile = 1UL;
        uint64_t mBaseTailSplitCnt = 1UL;
        uint64_t nBaseTailSplitCnt = 1UL;
        uint64_t mTailMain = 0UL;
        uint64_t nTailMain = 0UL;
    };

    WeightQuantMxSwatShapeParam shape_;
    WeightQuantMxSwatPlatformParam platform_;
    RunInfo runInfo_;

    // Layout knobs: N merge alignment granularity (ND 16, NZ 32 - the fractal boundary)
    // and whether the N axis may split at all (NZ may not: sub-tile origins are
    // 16-aligned only).
    uint64_t nMergeAlign_{16UL};
    bool nSplitAllowed_{true};

    // Tail merge/split master switch. The MX flow always keeps it on; the per-group
    // scenario may stage it off (degenerate natural-remainder tails) for stepwise
    // bring-up without touching the shared Solve flow.
    bool tailOptEnabled_{true};

private:
    uint64_t CalUsedCoreNum(uint64_t mTile, uint64_t nTile) const;
    uint64_t CalcValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN, uint64_t mTile, uint64_t nTile) const;
    void GetLogicalTileCoord(uint64_t tileIdx, uint64_t& mTileIdx, uint64_t& nTileIdx) const;
    uint64_t GetSingleCoreM(uint64_t mTileIdx) const;
    uint64_t GetSingleCoreN(uint64_t nTileIdx) const;
};

class WeightQuantMxSwatTilingSolver : public QuantBatchMatmulV4SwatTailTiling {
public:
    explicit WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback = false);
    virtual ~WeightQuantMxSwatTilingSolver() = default;

    bool Solve(const WeightQuantMxSwatPlatformParam& platform, const WeightQuantMxSwatShapeParam& shape,
               uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale, bool weightNz, ge::DataType yDtype,
               qbmmv4_tiling::QuantBatchMatmulV4WeightQuantSwatTilingData& tilingData, std::string& reason);

protected:
    bool Init(const WeightQuantMxSwatPlatformParam& platform, const WeightQuantMxSwatShapeParam& shape,
              std::string& reason);
    // Runs after Solve has assigned the scenario attrs (weightNz_) and before the tail
    // stages, so the per-group scenario derives its N-axis tail knobs here.
    virtual bool CalcBasicBlock(std::string& reason);
    // Scenario capacity hooks: the per-group A8W4 solver overrides these (its UB holds the
    // per-group scale + VF mask instead of the MX bias, its L1 holds the AL1/BL1 ping-pong
    // slots plus the trailing yScale row, and NZ carries the 32-alignment constraints).
    virtual bool CalcConservativeTiling(std::string& reason);
    virtual bool IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const;
    virtual bool FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize, uint64_t& kBubSize) const;
    virtual uint64_t GetBubSize(uint64_t bufferNum, uint64_t nDimSize, uint64_t kDimSize) const;
    // Base-block alignment knobs (MX values): baseN on the 16 cube grid, baseK on the
    // MX K granularity, and the K-refinement granularity inside AdjustBasicBlock.
    virtual uint64_t GetBaseNAlign() const;
    virtual uint64_t GetBaseKAlign() const;
    virtual uint64_t GetAdjustKGranularity() const;

    void AdjustBasicBlock();
    bool CalcPathSpecificL1(std::string& reason);
    uint64_t CalcMaxScaleFactor(uint64_t stepK) const;
    bool ValidateTilingResult() const;
    bool IsL0Feasible(uint64_t baseM, uint64_t baseN, uint64_t baseK) const;
    bool IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const;
    void BuildTilingData(uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale, bool weightNz,
                         ge::DataType yDtype,
                         qbmmv4_tiling::QuantBatchMatmulV4WeightQuantSwatTilingData& tilingData) const;
    uint64_t FindKOnlyBubSize(uint64_t nBubSize, uint64_t kBl1Size) const;
    static uint64_t GetBiasDataSize(ge::DataType yDtype);

    uint64_t targetL1BufferNum_ = 2UL;
    bool allowConservativeFallback_ = false;
    bool hasBias_ = false;
    bool weightNz_ = false;
    uint64_t biasDataSize_ = 0UL;
};

// Per-group A8W4 (T-CG) scenario solver: reuses the MX solve flow (base block search, SWAT
// tail stages, K/scale-factor L1 search, conservative fallback, tiling data build) with the
// per-group capacity models. Field mapping on the device side: kBL1 = tileShapeKL1,
// kAL1 = tileShapeScaleKL1 (one A L1 generation spans tileShapeScaleKL1/tileShapeKL1 B
// generations), AL1Pingpong = BL1Pingpong = l1BufferNum, vecCoreParallel = 0, dbL0C = 1.
class WeightQuantPergroupSwatTilingSolver : public WeightQuantMxSwatTilingSolver {
public:
    WeightQuantPergroupSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback = false,
                                        bool tailOptEnabled = true);

    // The per-group bub construction needs the quant group size; the shared Solve signature
    // only forwards it to BuildTilingData, so the caller sets it before Solve.
    void SetGroupSize(uint64_t groupSize) { groupSize_ = groupSize; }

private:
    bool CalcBasicBlock(std::string& reason) override;
    bool CalcConservativeTiling(std::string& reason) override;
    bool IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const override;
    bool FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize, uint64_t& kBubSize) const override;
    uint64_t GetBubSize(uint64_t bufferNum, uint64_t nDimSize, uint64_t kDimSize) const override;
    uint64_t GetBaseNAlign() const override;
    uint64_t GetBaseKAlign() const override;
    uint64_t GetAdjustKGranularity() const override;

    // Non-QUAD (double-buffer) bub search: the BySize port of the former reg-base rules
    // (minimum MTE2 load, cache-line-divisible ideal solutions).
    void FindBubSizeBySize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize, uint64_t& kBubSize) const;

    uint64_t groupSize_ = 0UL;
};
} // namespace optiling
