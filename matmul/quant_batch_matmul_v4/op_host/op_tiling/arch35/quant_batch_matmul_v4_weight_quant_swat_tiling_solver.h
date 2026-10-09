/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_weight_quant_swat_tiling_solver.h
 * \brief Weight-quant SWAT tiling: the shared solve flow (base solver) plus the scenario
 *        solvers (MX and per-group A8W4 T-CG) as sibling specializations.
 */

#pragma once

#include <cstdint>
#include <string>

#include "graph/types.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v4_tiling_data_apt.h"

namespace optiling {
struct WeightQuantSwatPlatformParam {
    uint64_t aicNum = 0UL;
    uint64_t ubSize = 0UL;
    uint64_t l1Size = 0UL;
    uint64_t l0aSize = 0UL;
    uint64_t l0bSize = 0UL;
    uint64_t l0cSize = 0UL;
};

struct WeightQuantSwatShapeParam {
    uint64_t m = 0UL;
    uint64_t n = 0UL;
    uint64_t k = 0UL;
};

// Scenario-agnostic weight-quant SWAT solve flow, shared by the MX and the per-group A8W4
// (T-CG) solvers as a common base. It owns the whole flow - input validation, base block
// search, the SWAT tail stages (a host mirror of the device BlockSchedulerMatmulSwatWithTailSplit
// tail logic: the tail merge/split params and the launch core count must reproduce the
// scheduler's windowed tile counting exactly), the K/scale-factor L1 search, the conservative
// fallback and the tiling data build - and calls the scenario capacity hooks where the two
// kernels' memory layouts differ. The layout knobs carry the N-axis tail constraints
// (defaults are the ND/MX values: 16-aligned N merge, N splits allowed; the per-group NZ
// layout sets 32 / no N splits).
class WeightQuantSwatTilingSolver {
public:
    WeightQuantSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback);
    virtual ~WeightQuantSwatTilingSolver() = default;

    bool Solve(const WeightQuantSwatPlatformParam& platform, const WeightQuantSwatShapeParam& shape, uint64_t groupSize,
               bool hasBias, bool hasX1Scale, bool hasX2Scale, bool weightNz, ge::DataType yDtype,
               qbmmv4_tiling::QuantBatchMatmulV4WeightQuantSwatTilingData& tilingData, std::string& reason);

    // Shared rebalance base-block selection, a MatMulV3TilingHelper::GetRebalanceBlock port
    // adapted to the weight-quant scenarios: batch-1 shapes, fp8 A, no L0 bias table, no K
    // split (the MN buffer limit is L0C alone) and the scenario N grid from GetBaseNAlign.
    // Candidates are searched below the GetMaxBaseWithLimit capacity caps for the best
    // tail-aware load balance rate under the cube-bound model; l1ReserveSize is taken off
    // the L1 budget (the per-group scenario passes its trailing yScale row) and baseMStart
    // caps the M candidates. Platform constants are the v100 values.
    void RebalanceBasicBlock(uint64_t baseMStart, uint64_t l1ReserveSize);

protected:
    // ---- Shared solve flow internals (scenario-agnostic) ----
    bool Init(const WeightQuantSwatPlatformParam& platform, const WeightQuantSwatShapeParam& shape,
              std::string& reason);
    // Virtual for the per-group scenario only: it derives its N-axis tail knobs from
    // weightNz_ (Solve assigns them before this call) and replaces the shared geometry
    // search with the rebalance selection. MX runs the shared body as-is.
    virtual bool CalcBasicBlock(std::string& reason);
    // Shared post-selection gate: base shape sanity, L0 capacity, then the tail counters.
    bool FinalizeBasicBlock(std::string& reason);
    void AdjustBasicBlock();
    bool CalcPathSpecificL1(std::string& reason);
    uint64_t CalcMaxScaleFactor(uint64_t stepK) const;
    bool ValidateTilingResult() const;
    bool IsL0Feasible(uint64_t baseM, uint64_t baseN, uint64_t baseK) const;
    bool IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const;
    void BuildTilingData(uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale, bool weightNz,
                         ge::DataType yDtype,
                         qbmmv4_tiling::QuantBatchMatmulV4WeightQuantSwatTilingData& tilingData) const;
    static uint64_t GetBiasDataSize(ge::DataType yDtype);

    // ---- SWAT tail mechanism ----
    // Tail merge: repack the trailing window rows at a smaller aligned pitch so
    // near-empty tail rows waste less padded compute.
    void OptimizeEdgeBasicBlock();

    // Tail split: split the global tail tiles into mTailTile x nTailTile sub-tiles to
    // keep idle cores busy, growing the factors while the tile count stays within aicNum.
    void CalcTailBasicBlock();

    // Launch core count: every AIC when the base tiles cover them, otherwise the
    // split-aware tail tile total (the device scheduler's GetTileCount).
    uint32_t CalcLaunchCoreNum() const;

    // Derives the base tile counters from the shape and the solved base block; call
    // whenever the shape or runInfo_.baseM/runInfo_.baseN changes.
    void CalcTailCounters();

    // ---- Scenario capacity hooks (each scenario implements its own) ----
    // Conservative fallback base search (minimum base shape + the path-specific L1/UB
    // re-validation).
    virtual bool CalcConservativeTiling(std::string& reason) = 0;
    // L1 feasibility of the (tileShapeKL1, tileShapeScaleKL1) K window pair under the
    // scenario's L1 layout.
    virtual bool IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const = 0;
    // Bub (UB block) construction from the BL1 slot extents.
    virtual bool FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize, uint64_t& kBubSize) const = 0;
    // UB footprint of the bub pipeline under the scenario's UB contents.
    virtual uint64_t GetBubSize(uint64_t bufferNum, uint64_t nDimSize, uint64_t kDimSize) const = 0;
    // Base-block alignment rules: the baseN grid, the baseK grid, and the K-refinement
    // granularity inside AdjustBasicBlock.
    virtual uint64_t GetBaseNAlign() const = 0;
    virtual uint64_t GetBaseKAlign() const = 0;
    virtual uint64_t GetAdjustKGranularity() const = 0;

    // Solver state: shape, platform and the per-stage results, shared by the flow and
    // the scenario hooks (the bub sizes and the K windows are staged here before
    // BuildTilingData serializes them).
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

    WeightQuantSwatShapeParam shape_;
    WeightQuantSwatPlatformParam platform_;
    RunInfo runInfo_;

    // Layout knobs: N merge alignment granularity (ND 16, NZ 32 - the fractal boundary)
    // and whether the N axis may split at all (NZ may not: sub-tile origins are
    // 16-aligned only).
    uint64_t nMergeAlign_{16UL};
    bool nSplitAllowed_{true};

    // Scenario attrs cached by Solve for the hooks: only the MX bub model reads the bias
    // pair, both scenarios' models read weightNz_.
    uint64_t targetL1BufferNum_ = 2UL;
    bool allowConservativeFallback_ = false;
    bool hasBias_ = false;
    bool weightNz_ = false;
    uint64_t biasDataSize_ = 0UL;

private:
    // Rebalance capacity bound for one MN side (the matmul_v3 GetMaxBaseWithLimit port):
    // L0, L0C and the K-inner L1 budget (minus the scenario reserve).
    uint64_t GetMaxBaseWithLimit(bool isRightMatrix, uint64_t baseMNBufferLimit, uint64_t baseAlignUnit,
                                 bool isMemoryBound, uint64_t l1ReserveSize) const;
    // Tail-round-aware load balance rate over a fixed core count (the matmul_v3 batch-1
    // form: the padded last round is discounted by its core split).
    double GetBalanceRateWithTail(uint64_t usedCoreNum, uint64_t baseM, uint64_t baseN) const;
    uint64_t CalUsedCoreNum(uint64_t mTile, uint64_t nTile) const;
    uint64_t CalcValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN, uint64_t mTile, uint64_t nTile) const;
    void GetLogicalTileCoord(uint64_t tileIdx, uint64_t& mTileIdx, uint64_t& nTileIdx) const;
    uint64_t GetSingleCoreM(uint64_t mTileIdx) const;
    uint64_t GetSingleCoreN(uint64_t nTileIdx) const;
};

// MX scenario solver: the MX capacity models (bias region in UB, scale windows and bias in
// L1, MX alignment rules) over the shared flow.
class WeightQuantMxSwatTilingSolver : public WeightQuantSwatTilingSolver {
public:
    explicit WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback = false);

private:
    bool CalcConservativeTiling(std::string& reason) override;
    bool IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const override;
    bool FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize, uint64_t& kBubSize) const override;
    uint64_t GetBubSize(uint64_t bufferNum, uint64_t nDimSize, uint64_t kDimSize) const override;
    uint64_t GetBaseNAlign() const override;
    uint64_t GetBaseKAlign() const override;
    uint64_t GetAdjustKGranularity() const override;

    uint64_t FindKOnlyBubSize(uint64_t nBubSize, uint64_t kBl1Size) const;
};

// Per-group A8W4 (T-CG) scenario solver: the per-group capacity models (per-group scale +
// VF mask in UB instead of the MX bias, AL1/BL1 ping-pong slots plus the trailing yScale
// row in L1, the NZ 32-alignment constraints) over the shared flow. Field mapping on the
// device side: kBL1 = tileShapeKL1, kAL1 = tileShapeScaleKL1 (one A L1 generation spans
// tileShapeScaleKL1/tileShapeKL1 B generations), AL1Pingpong = BL1Pingpong = l1BufferNum,
// vecCoreParallel = 0, dbL0C = 1.
class WeightQuantPergroupSwatTilingSolver : public WeightQuantSwatTilingSolver {
public:
    WeightQuantPergroupSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback = false);

    // The per-group bub construction needs the quant group size; the shared Solve signature
    // only forwards it to BuildTilingData, so the caller sets it before Solve.
    void SetGroupSize(uint64_t groupSize) { groupSize_ = groupSize; }

private:
    // Replaces the shared geometry search: derives the N-axis tail knobs from weightNz_
    // (Solve assigns it before this call), then runs the rebalance selection with the TCG
    // knobs - the 240 M start and the trailing yScale row reserved off the L1 budget.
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
