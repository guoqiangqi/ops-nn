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
 * \file quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h
 * \brief
 */

#pragma once

#include <cstdint>
#include <vector>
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
    uint64_t l2Size = 0UL; // Zero means the platform capacity is unavailable.
    // Whole-device bytes per Cube cycle; zero uses the documented generic fallback.
    double hbmBytesPerCycle = 0.0;
    double l2BytesPerCycle = 0.0;
    double coreFreqGHz = 1.65;
    double vectorFreqGHz = 1.65;
    uint32_t platformModelFallbackMask = 0U;
};

struct WeightQuantMxSwatShapeParam {
    uint64_t m = 0UL;
    uint64_t n = 0UL;
    uint64_t k = 0UL;
};

class WeightQuantMxSwatTilingSolver {
public:
    // Zero selects resources and fallback internally. Explicit 2/4 values are
    // useful for comparing a fixed buffer count with the automatic policy.
    explicit WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum = 0UL, bool allowConservativeFallback = true,
                                         uint64_t targetUbBufferNum = 0UL);

    bool Solve(const WeightQuantMxSwatPlatformParam& platform, const WeightQuantMxSwatShapeParam& shape,
               uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale, bool weightNz, ge::DataType yDtype,
               qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData& tilingData, std::string& reason);

private:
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

    struct GeometryWork {
        uint64_t maxTileCount = 0UL;
        uint64_t maxWeightN = 0UL;
        // Largest actual SWAT fragment, for the one-time M1 stream startup.
        uint64_t maxSingleWeightN = 0UL;
        uint64_t maxMNArea = 0UL;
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
    void InitDataflowModel();
    bool InputsFitL2() const;
    bool UsesWeightL2Bypass(const RunInfo& info) const;
    uint32_t GetWeightCachePolicy(const RunInfo& info) const;
    void RebuildBasicBlock(uint64_t baseM, uint64_t baseN, uint64_t baseK);
    GeometryWork GetGeometryWork() const;
    ScoreInvariant GetScoreInvariant(const GeometryWork& work) const;
    CandidateScore GetCandidateScore(const GeometryWork& work, bool minimumAivWork = false,
                                     CandidateScore* fourUbScore = nullptr,
                                     const ScoreInvariant* invariant = nullptr) const;
    bool SelectResources(const GeometryWork& work, Candidate& selected);
    bool IsBetterCandidate(const Candidate& candidate, const Candidate& baseline) const;
    uint64_t GetFeasibleBaseK(uint64_t baseM, uint64_t baseN, uint64_t preferredK) const;
    void CompleteGeometry(Geometry& geometry);
    std::vector<uint64_t> GetBaseNCandidates(uint64_t baseM, uint64_t maxN, const Candidate& initial) const;
    std::vector<Geometry> CollectBasicBlocks(const Candidate& initial);
    uint64_t GetPipelineCommandCount(const Candidate& candidate) const;
    uint64_t GetMinimumPipelineCommandCount(const Geometry& geometry) const;
    void SearchBasicBlocks(Candidate& selected);
    bool SolveFallback(Candidate& selected, std::string& reason);
    bool Init(const WeightQuantMxSwatPlatformParam& platform, const WeightQuantMxSwatShapeParam& shape,
              std::string& reason);
    bool CalcBasicBlock(std::string& reason);
    bool CalcConservativeTiling(std::string& reason);
    void AdjustBasicBlock();
    void OptimizeEdgeBasicBlock();
    void CalcTailBasicBlock();
    bool CalcPathSpecificL1(std::string& reason);
    uint64_t CalcMaxScaleFactor(uint64_t stepK) const;
    bool ValidateTilingResult() const;
    bool IsL0Feasible(uint64_t baseM, uint64_t baseN, uint64_t baseK) const;
    bool IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const;
    bool IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const;
    void BuildTilingData(uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale, bool weightNz,
                         ge::DataType yDtype,
                         qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData& tilingData) const;
    bool FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize, uint64_t& kBubSize) const;
    uint64_t FindKOnlyBubSize(uint64_t nBubSize, uint64_t kBl1Size) const;
    uint64_t GetBubSize(uint64_t bufferNum, uint64_t nDimSize, uint64_t kDimSize) const;
    uint64_t CalUsedCoreNum(uint64_t mTile, uint64_t nTile) const;
    uint64_t CalcValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN, uint64_t mTile, uint64_t nTile) const;
    void GetLogicalTileCoord(uint64_t tileIdx, uint64_t& mTileIdx, uint64_t& nTileIdx) const;
    uint64_t GetSingleCoreM(uint64_t mTileIdx) const;
    uint64_t GetSingleCoreN(uint64_t nTileIdx) const;
    static uint64_t GetBiasDataSize(ge::DataType yDtype);

    WeightQuantMxSwatShapeParam shape_;
    WeightQuantMxSwatPlatformParam platform_;
    RunInfo runInfo_;
    DataflowModel model_;
    const uint64_t configuredL1BufferNum_;
    uint64_t l1BufferNum_ = 2UL;
    const uint64_t configuredUbBufferNum_;
    uint64_t ubBufferNum_ = 2UL;
    bool allowConservativeFallback_ = false;
    bool hasBias_ = false;
    bool weightNz_ = false;
    uint64_t biasDataSize_ = 0UL;
};
} // namespace optiling
