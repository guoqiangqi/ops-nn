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
 * \file quant_batch_matmul_v4_weight_quant_mx_swat_tiling_helper.h
 * \brief Dataflow model and candidate search for the MXA8W4 SWAT solver.
 */
#pragma once

#include <vector>
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"

namespace optiling {
// One stack-local search session per Solve(). The solver owns input/resource
// state and the SWAT layout/capacity primitives; this helper owns the model,
// candidate work and search policy. Using the solver's scratch state avoids
// copying a second mutable tiling configuration or adding virtual callbacks.
// The solver must finish Init() and set layout/bias information before use.
class WeightQuantMxSwatTilingHelper {
public:
    explicit WeightQuantMxSwatTilingHelper(WeightQuantMxSwatTilingSolver& solver) : solver_(solver) {}

    // Build the model, place the forward seed, search resources and neighboring
    // geometries, then leave only the winning configuration in the solver.
    // The established large-grid/ND and conservative fallback paths are retained.
    bool SelectTiling(std::string& reason);

private:
    using RunInfo = WeightQuantMxSwatTilingSolver::RunInfo;

    struct GeometryWork {
        uint64_t maxTileCount = 0UL;
        uint64_t maxWeightN = 0UL;
        // Largest actual SWAT fragment, for the one-time M1 stream startup.
        uint64_t maxSingleWeightN = 0UL;
        uint64_t maxSingleActivationM = 0UL;
        uint64_t maxMNArea = 0UL;
        double maxSerialCubeReadCycles = 0.0;
        uint64_t maxActivationM = 0UL;
        uint64_t totalWeightN = 0UL;
        uint64_t totalActivationM = 0UL;
        uint64_t totalMNArea = 0UL;
        uint64_t usedCores = 0UL;
        uint64_t lastRoundCores = 0UL;
        uint64_t maxL0OperandMN = 0UL;
        // Actual per-core issue counts when KL256 enables merge/N-split.
        // These are descriptor counts, not reductions in operand payload.
        uint64_t maxK256Mmads = 0UL;
        uint64_t maxK256Issues = 0UL;
        float maxK256StageCycles = 0.0F;
    };

    struct Geometry {
        RunInfo info;
        // Zero usedCores marks an uncompleted logical grid. Tail fields and
        // work are consumed only after CompleteGeometry fills this entry.
        GeometryWork work;
    };

    // Quantities invariant while KL1/scaleKL1 and buffer rings are searched
    // for one completed geometry. Keep their float evaluation order identical
    // to the score; only move repeated work outside the resource loops.
    struct ScoreInvariant {
        float cubeMacCycles;
        float mte1Cycles;
        float firstL0Cycles;
        float fixpipeCycles;
        float reads;
        float uniqueReads;
        float repeatedWeightReads;
        float outputWrites;
        bool cached;
    };

    struct CandidateScore {
        float cycles = 0.0F;
        uint64_t commands = 0UL;
    };

    struct Candidate {
        RunInfo info{};
        GeometryWork work{};
        CandidateScore score{};
        uint64_t buffers = 2UL;
        bool valid = false;
        uint64_t ubBuffers = 2UL;
    };

    enum class Bound { MEMORY, CONVERSION, CUBE };
    struct DataflowModel {
        Bound bound = Bound::MEMORY;
        float hbmBytesPerCycle = 0.0F;
        float l2BytesPerCycle = 0.0F;
        float vectorElementsPerCycle = 0.0F;
    };
    // Normalize platform rates to Cube cycles and identify the seed tile's limiting pipe.
    void InitDataflowModel();
    // Check the complete A/B/scale footprint; partial B caching is handled separately.
    bool InputsFitL2() const;
    // Accumulate physical SWAT fragment work per core, including merged/split tails.
    GeometryWork GetGeometryWork() const;
    // Cache geometry-only traffic and operand work across all resource candidates.
    ScoreInvariant GetScoreInvariant(const GeometryWork& work) const;
    // Estimate steady-state bottleneck plus exposed transitions and pipeline startup.
    // minimumAivWork is an optimistic pruning bound; fourUbScore reuses the same
    // byte/command counts while changing only the independent UB credit depth.
    CandidateScore GetCandidateScore(const GeometryWork& work, bool minimumAivWork = false,
                                     CandidateScore* fourUbScore = nullptr,
                                     const ScoreInvariant* invariant = nullptr) const;
    // For one placed geometry, enumerate feasible KL1/scaleKL1 and L1/UB rings.
    // Commits the best candidate to the shared solver scratch state on success.
    bool SelectResources(const GeometryWork& work, Candidate& selected);
    // One float ordering for both searches: cycles, then commands/traffic/capacity ties.
    bool IsBetterCandidate(const Candidate& candidate, const Candidate& baseline) const;
    // Bound physical L0 K by both operand capacities and validate L0C.
    uint64_t GetFeasibleBaseK(uint64_t baseM, uint64_t baseN, uint64_t preferredK) const;
    // Lazily apply SWAT tail balancing and collect work once per M/N geometry.
    void CompleteGeometry(Geometry& geometry);
    // Enumerate legal N16 boundaries in the established descending order.
    std::vector<uint64_t> GetBaseNCandidates(uint64_t maxN) const;
    // Generate capacity-bounded M/N/K candidates; defer expensive SWAT placement.
    std::vector<Geometry> CollectBasicBlocks();
    // Count issued work for the kernel path selected by the candidate.
    uint64_t GetPipelineCommandCount(const Candidate& candidate) const;
    // Optimistic K64 command bound used to prune candidates before resource search.
    uint64_t GetMinimumPipelineCommandCount(const Geometry& geometry) const;
    // Search the seed M first, then other M values; reuse placement across K candidates.
    // Traversal and tie order are part of the validated policy and must stay stable.
    void SearchBasicBlocks(Candidate& selected);
    // Try the established minimal geometry when search fails and fallback is enabled.
    bool SolveFallback(Candidate& selected, std::string& reason);
    // Build the forward seed from the modeled bottleneck and L0 capacities.
    bool CalcBasicBlock(std::string& reason);

    WeightQuantMxSwatTilingSolver& solver_;
    DataflowModel model_{};
};
} // namespace optiling
