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
 * \file quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp
 * \brief
 */

#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include "quant_batch_matmul_v4_tiling.h"

namespace {
constexpr uint64_t BLOCK_CUBE_SIZE = 16UL;
constexpr uint64_t NUM_TWO = 2UL;
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
constexpr uint64_t STEPK_THRESHOLD = 4UL;
constexpr uint64_t BASEM_BASEN_RATIO = 2UL;
constexpr uint64_t BASEK_LIMIT = 4095UL;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t MTE2_CACHELINE_SIZE = 128UL;
constexpr uint64_t TAIL_WINDOW_LEN = 4UL;
constexpr uint64_t SCALE_FACTOR_MAX = 4UL;
constexpr uint64_t L1_HALF_SIZE = 256UL * 1024UL;
constexpr uint64_t DATA_SIZE_UINT8 = 1UL;
constexpr uint64_t DATA_SIZE_FP32 = 4UL;
constexpr uint64_t VECTOR_REG_BYTES = 256UL;
constexpr uint64_t INT4_PACK_NUM = 2UL;
constexpr uint64_t K_ALIGN_SIZE_MX_L1 = 64UL;
constexpr uint64_t K_ALIGN_SIZE_MX_BLOCK = 32UL;
constexpr uint32_t ORDER_N = 1U;
constexpr uint64_t MAX_GEOMETRY_TILE_COUNT = 4096UL;
constexpr uint64_t LOW_WAVE_SEARCH_LIMIT = 4UL;
// Throughput estimates are used only to compare candidate pipeline work.
constexpr uint64_t CUBE_MACS_PER_CYCLE = 8192UL;
constexpr double VF_ELEMENTS_PER_CYCLE = 96.0;
constexpr double SCALAR_CYCLES_PER_INSTRUCTION = 1.0;
// Completion latency and descriptor initiation are separate: extra buffers
// can cover round-trip latency, but do not remove per-DMA submission work.
// These estimates are sensitivity parameters, not documented ISA latencies.
constexpr double DMA_START_CYCLES = 32.0;
constexpr double K_STAGE_TRANSITION_CYCLES = 16.0;
constexpr double N_TILE_TRANSITION_CYCLES = 1536.0;
constexpr double L2_COMPLETION_LATENCY = 400.0;
constexpr double HBM_COMPLETION_LATENCY = 800.0;
constexpr double MMAD_LAUNCH_CYCLES = 32.0;
constexpr double AIC_MTE2_BYTES_PER_CYCLE = 128.0;
constexpr double FIXPIPE_BYTES_PER_CYCLE = 128.0;
constexpr double MTE1_BYTES_PER_CYCLE = 256.0;
constexpr double AIV_MTE2_BYTES_PER_CYCLE = 32.0;
constexpr double AIV_MTE3_BYTES_PER_CYCLE = 128.0;
constexpr uint64_t AIC_STEP_SCALAR_INSTRUCTIONS = 97UL;
constexpr uint64_t AIC_STEP_OTHER_ISSUES = 17UL;
constexpr uint64_t AIV_STAGE_SCALAR_INSTRUCTIONS = 152UL;
constexpr uint64_t AIV_SHORT_STAGE_SCALAR_INSTRUCTIONS = 150UL;
constexpr uint64_t AIV_EMPTY_STAGE_SCALAR_INSTRUCTIONS = 19UL;
constexpr uint64_t AIV_STAGE_OTHER_ISSUES = 17UL;
constexpr uint64_t AIV_EMPTY_STAGE_OTHER_ISSUES = 2UL;
constexpr double SCORE_EPS = 1e-9;
constexpr double MODEL_CLOCK_MHZ = 1650.0;
// PR and DT bandwidth assumptions provide conservative candidate comparisons.
// These scores are neither DT measurements nor a scaling of measured PR time.
constexpr double HBM_PR_BYTES_PER_CYCLE = 1.6e6 / MODEL_CLOCK_MHZ;
constexpr double HBM_DT_BYTES_PER_CYCLE = 4.0e6 / MODEL_CLOCK_MHZ;
constexpr double L2_BYTES_PER_CYCLE = 5.2e6 / MODEL_CLOCK_MHZ;

static uint64_t CeilDiv(uint64_t lhs, uint64_t rhs) { return rhs == 0UL ? 0UL : (lhs + rhs - 1UL) / rhs; }

static uint64_t Align(uint64_t value, uint64_t align) { return align == 0UL ? value : CeilDiv(value, align) * align; }

static uint64_t FloorAlign(uint64_t value, uint64_t align) { return align == 0UL ? value : value / align * align; }
} // namespace

namespace optiling {
using SwatTilingData = qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData;

WeightQuantMxSwatTilingSolver::WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback)
    : configuredL1BufferNum_(targetL1BufferNum), l1BufferNum_(targetL1BufferNum),
      allowConservativeFallback_(allowConservativeFallback)
{}

bool WeightQuantMxSwatTilingSolver::Solve(const WeightQuantMxSwatPlatformParam& platform,
                                          const WeightQuantMxSwatShapeParam& shape, uint64_t groupSize, bool hasBias,
                                          bool hasX1Scale, bool hasX2Scale, bool weightNz, ge::DataType yDtype,
                                          SwatTilingData& tilingData, std::string& reason)
{
    if (!Init(platform, shape, reason)) {
        return false;
    }
    hasBias_ = hasBias;
    weightNz_ = weightNz;
    biasDataSize_ = GetBiasDataSize(yDtype);
    Candidate selected;
    const bool foundBasicBlock = CalcBasicBlock(reason);
    if (foundBasicBlock) {
        OptimizeEdgeBasicBlock();
        CalcTailBasicBlock();
        const bool searchGeometry = weightNz_ && !hasBias_ && runInfo_.totalBlockCnt <= MAX_GEOMETRY_TILE_COUNT;
        if (searchGeometry) {
            if (SelectResources(GetGeometryWork(), selected)) {
                SearchBasicBlocks(selected);
            }
        } else if (CalcPathSpecificL1(reason) && ValidateTilingResult()) {
            // Preserve the established ND/bias and large-grid path without
            // collecting work proportional to the number of logical tiles.
            selected.info = runInfo_;
            selected.buffers = l1BufferNum_;
            selected.valid = true;
        }
    }
    if (!selected.valid && !SolveFallback(selected, reason)) {
        reason = "no feasible SWAT tiling for the available L0/L1/UB resources";
        return false;
    }
    runInfo_ = selected.info;
    l1BufferNum_ = selected.buffers;
    BuildTilingData(groupSize, hasBias, hasX1Scale, hasX2Scale, weightNz, yDtype, tilingData);
    return true;
}

bool WeightQuantMxSwatTilingSolver::InputsFitL2() const
{
    const uint64_t bBytes = Align(shape_.n, BLOCK_CUBE_SIZE) *
        (Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
         Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    const uint64_t aBytes = shape_.m * shape_.k;
    const uint64_t aScaleBytes = shape_.m * (Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    // Subtractions keep the capacity check safe for very large input shapes.
    return bBytes <= platform_.l2Size && aBytes <= platform_.l2Size - bBytes &&
           aScaleBytes <= platform_.l2Size - bBytes - aBytes;
}

bool WeightQuantMxSwatTilingSolver::UsesWeightL2Bypass(const RunInfo& info) const
{
    const bool singleM = info.mBlockCnt == 1UL && info.mTailTile <= 1UL;
    if (!weightNz_ || hasBias_ || !singleM || platform_.l2Size == 0UL) {
        return false;
    }
    const uint64_t bytes = Align(shape_.n, BLOCK_CUBE_SIZE) * (Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM) +
        shape_.n * (Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    return bytes > platform_.l2Size && bytes - platform_.l2Size > platform_.l2Size;
}

void WeightQuantMxSwatTilingSolver::RebuildBasicBlock(uint64_t baseM, uint64_t baseN, uint64_t baseK)
{
    const auto cached = geometryCache_.find({baseM, baseN});
    if (cached != geometryCache_.end()) {
        runInfo_ = cached->second.info;
        runInfo_.baseK = baseK;
        return;
    }

    // Edge-merge and tail-split fields belong to this geometry, not the previous candidate.
    runInfo_ = {};
    runInfo_.baseM = baseM;
    runInfo_.baseN = baseN;
    runInfo_.baseK = baseK;
    runInfo_.mBlockCnt = CeilDiv(shape_.m, baseM);
    runInfo_.nBlockCnt = CeilDiv(shape_.n, baseN);
    runInfo_.totalBlockCnt = runInfo_.mBlockCnt * runInfo_.nBlockCnt;
    runInfo_.tailBlockCnt = runInfo_.totalBlockCnt % platform_.aicNum;
    runInfo_.mTailSize = shape_.m - (runInfo_.mBlockCnt - 1UL) * baseM;
    runInfo_.nTailSize = shape_.n - (runInfo_.nBlockCnt - 1UL) * baseN;
    OptimizeEdgeBasicBlock();
    CalcTailBasicBlock();
}

WeightQuantMxSwatTilingSolver::GeometryWork WeightQuantMxSwatTilingSolver::GetGeometryWork() const
{
    const auto cached = geometryCache_.find({runInfo_.baseM, runInfo_.baseN});
    if (cached != geometryCache_.end()) {
        return cached->second.work;
    }

    struct CoreWork {
        uint64_t tileCount = 0UL;
        uint64_t weightN = 0UL;
        uint64_t activationM = 0UL;
        uint64_t mnArea = 0UL;
        uint64_t l0OperandMN = 0UL;
    };
    struct TailTile {
        uint64_t m;
        uint64_t n;
    };
    const uint64_t logicalTailStart = runInfo_.totalBlockCnt / platform_.aicNum * platform_.aicNum;
    std::array<TailTile, 64UL> tailStorage{};
    std::vector<TailTile> largeTail;
    const uint64_t tailCount = runInfo_.totalBlockCnt - logicalTailStart;
    if (tailCount > tailStorage.size()) {
        largeTail.resize(tailCount);
    }
    TailTile* tail = tailCount > tailStorage.size() ? largeTail.data() : tailStorage.data();
    uint64_t compactTailTiles = 0UL;
    uint64_t mSplit = runInfo_.mTailTile;
    uint64_t nSplit = runInfo_.nTailTile;
    for (uint64_t i = 0UL; i < tailCount; ++i) {
        uint64_t mi = 0UL;
        uint64_t ni = 0UL;
        GetLogicalTileCoord(logicalTailStart + i, mi, ni);
        tail[i] = {GetSingleCoreM(mi), GetSingleCoreN(ni)};
        compactTailTiles += CalcValidSplitCount(tail[i].m, tail[i].n, mSplit, nSplit);
    }
    const uint64_t cores = runInfo_.totalBlockCnt >= platform_.aicNum ? platform_.aicNum : compactTailTiles;
    const uint64_t fullTiles = runInfo_.totalBlockCnt / cores * cores;
    if (compactTailTiles > cores) {
        mSplit = nSplit = 1UL;
    }
    std::array<CoreWork, 64UL> coreStorage{};
    std::vector<CoreWork> largeWork;
    if (cores > coreStorage.size()) {
        largeWork.resize(cores);
    }
    CoreWork* work = cores > coreStorage.size() ? largeWork.data() : coreStorage.data();
    uint64_t scheduled = 0UL;
    uint64_t coreIdx = 0UL;
    auto add = [&](uint64_t core, uint64_t m, uint64_t n, uint64_t count) {
        auto& c = work[core];
        c.tileCount += count;
        c.weightN += count * Align(n, BLOCK_CUBE_SIZE);
        c.activationM += count * m;
        c.mnArea += count * Align(m, BLOCK_CUBE_SIZE) * Align(n, BLOCK_CUBE_SIZE);
        c.l0OperandMN += count * (Align(m, BLOCK_CUBE_SIZE) + Align(n, BLOCK_CUBE_SIZE));
    };
    auto addRepeated = [&](uint64_t m, uint64_t n, uint64_t count) {
        const uint64_t rounds = count / cores;
        const uint64_t extra = count % cores;
        uint64_t core = coreIdx;
        for (uint64_t i = 0UL; i < std::min(count, cores); ++i) {
            add(core, m, n, rounds + (i < extra));
            if (++core == cores) {
                core = 0UL;
            }
        }
        coreIdx = (coreIdx + count) % cores;
        scheduled += count;
    };
    // An axis has normal, merged-main and final lengths. Group consecutive
    // equal N columns before assigning their periodic M pattern to cores.
    struct NSegment {
        uint64_t count;
        uint64_t n;
    };
    std::array<NSegment, 3UL> segments{};
    uint64_t segmentCount = 0UL;
    uint64_t nStart = 0UL;
    for (const uint64_t count : {runInfo_.nBlockCnt - runInfo_.nBaseTailSplitCnt,
                                runInfo_.nBaseTailSplitCnt - 1UL, 1UL}) {
        if (count == 0UL) {
            continue;
        }
        const uint64_t n = GetSingleCoreN(nStart);
        if (segmentCount != 0UL && segments[segmentCount - 1UL].n == n) {
            segments[segmentCount - 1UL].count += count;
        } else {
            segments[segmentCount++] = {count, n};
        }
        nStart += count;
    }
    const uint64_t windowM = std::min(TAIL_WINDOW_LEN, runInfo_.mBlockCnt);
    const uint64_t mainWindows = runInfo_.mBlockCnt / windowM - 1UL;
    const uint64_t lastWindowM = runInfo_.mBlockCnt - mainWindows * windowM;
    for (uint64_t window = 0UL; window <= mainWindows && scheduled < fullTiles; ++window) {
        const uint64_t rows = window < mainWindows ? windowM : lastWindowM;
        std::array<uint64_t, TAIL_WINDOW_LEN * 2UL - 1UL> ms{};
        bool uniform = true;
        for (uint64_t row = 0UL; row < rows; ++row) {
            ms[row] = GetSingleCoreM(window * windowM + row);
            uniform = uniform && ms[row] == ms[0];
        }
        for (uint64_t si = 0UL; si < segmentCount && scheduled < fullTiles; ++si) {
            const auto& segment = segments[(window & 1UL) == 0UL ? si : segmentCount - 1UL - si];
            const uint64_t count = std::min(segment.count * rows, fullTiles - scheduled);
            if (uniform) {
                addRepeated(ms[0], segment.n, count);
                continue;
            }
            const uint64_t columns = count / rows;
            const uint64_t partial = count % rows;
            uint64_t a = cores;
            uint64_t b = rows;
            while (b != 0UL) {
                const uint64_t next = a % b;
                a = b;
                b = next;
            }
            const uint64_t period = cores / a;
            const uint64_t repeats = columns / period;
            const uint64_t extra = columns % period;
            // For a fixed M row, successive columns advance by rows mod cores.
            // A complete period visits each reachable core exactly once.
            for (uint64_t row = 0UL; row < rows; ++row) {
                uint64_t core = (coreIdx + row) % cores;
                for (uint64_t i = 0UL; i < std::min(columns, period); ++i) {
                    add(core, ms[row], segment.n, repeats + (i < extra));
                    core = (core + rows) % cores;
                }
                if (row < partial) {
                    add((coreIdx + columns * rows + row) % cores, ms[row], segment.n, 1UL);
                }
            }
            coreIdx = (coreIdx + count) % cores;
            scheduled += count;
        }
    }
    for (uint64_t i = fullTiles; i < runInfo_.totalBlockCnt; ++i) {
        // Partition this logical tile before updating core work. These scalar
        // values are invariant across all of its fragments; keeping them
        // separate avoids repeated divisions through potentially aliasing
        // tail/work pointers when strict alias analysis is disabled.
        const uint64_t tileM = tail[i - logicalTailStart].m;
        const uint64_t tileN = tail[i - logicalTailStart].n;
        if (mSplit == 1UL && nSplit == 1UL) {
            // The identity partition contributes the original logical tile.
            add(coreIdx, tileM, tileN, 1UL);
            if (++coreIdx == cores) {
                coreIdx = 0UL;
            }
            ++scheduled;
            continue;
        }
        const uint64_t splitM = Align(CeilDiv(tileM, mSplit), BLOCK_CUBE_SIZE);
        const uint64_t splitN = Align(CeilDiv(tileN, nSplit), BLOCK_CUBE_SIZE);
        const uint64_t mFragments = std::min(mSplit, CeilDiv(tileM, splitM));
        const uint64_t nFragments = std::min(nSplit, CeilDiv(tileN, splitN));
        for (uint64_t j = 0UL; j < nFragments; ++j) {
            const uint64_t curN = std::min(splitN, tileN - j * splitN);
            for (uint64_t k = 0UL; k < mFragments; ++k) {
                add(coreIdx, std::min(splitM, tileM - k * splitM), curN, 1UL);
                if (++coreIdx == cores) {
                    coreIdx = 0UL;
                }
                ++scheduled;
            }
        }
    }
    GeometryWork result;
    result.usedCores = cores;
    result.lastRoundCores = scheduled % cores == 0UL ? cores : scheduled % cores;
    for (uint64_t i = 0UL; i < cores; ++i) {
        const auto& core = work[i];
        result.maxTileCount = std::max(result.maxTileCount, core.tileCount);
        result.maxWeightN = std::max(result.maxWeightN, core.weightN);
        result.maxActivationM = std::max(result.maxActivationM, core.activationM);
        result.totalActivationM += core.activationM;
        result.totalWeightN += core.weightN;
        result.totalMNArea += core.mnArea;
        result.maxMNArea = std::max(result.maxMNArea, core.mnArea);
        result.maxL0OperandMN = std::max(result.maxL0OperandMN, core.l0OperandMN);
    }
    // Resource staging does not affect the normalized M/N schedule. Keep
    // only the geometry that RebuildBasicBlock would have produced.
    RunInfo geometry = runInfo_;
    geometry.tileShapeKL1 = geometry.tileShapeScaleKL1 = 0UL;
    geometry.nBubSize = geometry.kBubSize = 0UL;
    geometryCache_.emplace(std::make_pair(geometry.baseM, geometry.baseN), CachedGeometry{geometry, result});
    return result;
}

WeightQuantMxSwatTilingSolver::CandidateScore WeightQuantMxSwatTilingSolver::GetCandidateScore(
    const GeometryWork& work, bool minimumAivWork, bool compareGeometry) const
{
    uint64_t vfK0 = Align(CeilDiv(shape_.k, DB_SIZE), K_ALIGN_SIZE_MX_BLOCK);
    uint64_t vfK1 = vfK0;
    const uint64_t kL1 = runInfo_.tileShapeKL1;
    const uint64_t mmads = CeilDiv(shape_.k, runInfo_.baseK);
    uint64_t stages = 1UL;
    uint64_t scaleWindows = 1UL;
    double aivIssue = 0.0;
    double fillDrain = 0.0;
    if (!minimumAivWork) {
        const uint64_t full = shape_.k / kL1;
        const uint64_t tail = shape_.k % kL1;
        const uint64_t first = std::min(kL1, runInfo_.kBubSize);
        const uint64_t second = kL1 - first;
        const uint64_t firstTail = std::min(tail, runInfo_.kBubSize);
        const uint64_t secondTail = tail - firstTail;
        vfK0 = full * Align(first, K_ALIGN_SIZE_MX_BLOCK) + Align(firstTail, K_ALIGN_SIZE_MX_BLOCK);
        vfK1 = full * Align(second, K_ALIGN_SIZE_MX_BLOCK) + Align(secondTail, K_ALIGN_SIZE_MX_BLOCK);
        stages = full + (tail != 0UL);
        scaleWindows = CeilDiv(shape_.k, runInfo_.tileShapeScaleKL1);
        auto stageIssue = [&](bool shortStage, bool emptyStage) {
            const uint64_t scalar = emptyStage ? AIV_EMPTY_STAGE_SCALAR_INSTRUCTIONS :
                (shortStage ? AIV_SHORT_STAGE_SCALAR_INSTRUCTIONS : AIV_STAGE_SCALAR_INSTRUCTIONS);
            const uint64_t other = emptyStage ? AIV_EMPTY_STAGE_OTHER_ISSUES : AIV_STAGE_OTHER_ISSUES;
            return scalar * SCALAR_CYCLES_PER_INSTRUCTION + other;
        };
        double issue0 = full * stageIssue(second == 0UL, false);
        double issue1 = full * stageIssue(false, second == 0UL);
        if (tail != 0UL) {
            issue0 += stageIssue(secondTail == 0UL, false);
            issue1 += stageIssue(false, secondTail == 0UL);
        }
        aivIssue = work.maxTileCount * std::max(issue0, issue1);
        // A tile's first conversion and final UB-to-L1 copy are outside the
        // ideal steady-state throughput bound. This is a latency estimate,
        // not a claim that every Scalar instruction consumes one cycle.
        const double firstElements = static_cast<double>(work.maxWeightN) *
                                     std::min(shape_.k, runInfo_.kBubSize);
        const double firstVector = firstElements / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE +
            firstElements / VF_ELEMENTS_PER_CYCLE + firstElements / AIV_MTE3_BYTES_PER_CYCLE;
        const double firstAScaleBytes = static_cast<double>(work.maxActivationM) * std::min(shape_.k, kL1) +
            static_cast<double>(work.maxActivationM + work.maxWeightN) *
                Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
        const double firstL0Bytes = static_cast<double>(work.maxL0OperandMN) *
            (std::min(Align(shape_.k, K_ALIGN_SIZE_MX_L1), runInfo_.baseK) * 1.03125);
        const double outputBytes = static_cast<double>(work.maxMNArea) * 2.0;
        // One L0C accumulator is reused at N boundaries. Include the first
        // operand transfers, output payload and fixed transition work there.
        // Actual SWAT tail dimensions are accumulated above; baseM*tileCount
        // would overcharge the compact M-tail tasks.
        fillDrain = std::max(firstVector, firstAScaleBytes / AIC_MTE2_BYTES_PER_CYCLE) +
            firstL0Bytes / MTE1_BYTES_PER_CYCLE + outputBytes / FIXPIPE_BYTES_PER_CYCLE +
            work.maxTileCount * (N_TILE_TRANSITION_CYCLES + scaleWindows * NUM_TWO * DMA_START_CYCLES);

    }
    const double cube = static_cast<double>(work.maxMNArea) * Align(shape_.k, K_ALIGN_SIZE_MX_L1) /
                        CUBE_MACS_PER_CYCLE + work.maxTileCount * mmads * MMAD_LAUNCH_CYCLES;
    const double aivElements = static_cast<double>(work.maxWeightN) * std::max(vfK0, vfK1);
    const double aiv = std::max({aivElements / VF_ELEMENTS_PER_CYCLE,
        aivElements / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE,
        aivElements / AIV_MTE3_BYTES_PER_CYCLE, aivIssue});
    const double aicIssue = work.maxTileCount * (mmads *
        (AIC_STEP_SCALAR_INSTRUCTIONS * SCALAR_CYCLES_PER_INSTRUCTION + AIC_STEP_OTHER_ISSUES) +
        stages + NUM_TWO * scaleWindows + 1UL);
    const double mte1Bytes = static_cast<double>(work.maxL0OperandMN) *
        (Align(shape_.k, K_ALIGN_SIZE_MX_L1) + Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    // Operand descriptors issue before their transfers. Treat their combined
    // pressure as an AIC feed bound, overlapped with the previous MMAD.
    const double aicFeed = aicIssue + mte1Bytes / MTE1_BYTES_PER_CYCLE;
    const double reads = static_cast<double>(work.totalActivationM) * shape_.k +
        static_cast<double>(work.totalWeightN) * Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
        static_cast<double>(work.totalActivationM + work.totalWeightN) *
            Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
    const double uniqueReads = static_cast<double>(shape_.m) * shape_.k +
        static_cast<double>(Align(shape_.n, BLOCK_CUBE_SIZE)) * Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
        static_cast<double>(shape_.m + Align(shape_.n, BLOCK_CUBE_SIZE)) *
            Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
    const bool cached = InputsFitL2();
    const double repeatedWeightReads = std::max(0.0, static_cast<double>(work.totalWeightN) - Align(shape_.n, BLOCK_CUBE_SIZE)) *
        (Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / static_cast<double>(INT4_PACK_NUM) +
         Align(shape_.k, K_ALIGN_SIZE_MX_L1) / static_cast<double>(matmul_v4::MX_GROUP_SIZE));
    // A streaming B that does not fit L2 is charged to HBM on every M reuse.
    const double coldReads = cached ? 0.0 : uniqueReads + repeatedWeightReads;
    const double cachedReads = cached ? reads : std::max(0.0, reads - coldReads);
    const double stageCount = static_cast<double>(work.maxTileCount) * stages;
    const double dmaSubmissions = minimumAivWork ? 0.0 : stageCount * DMA_START_CYCLES;
    const double memoryPr = coldReads / HBM_PR_BYTES_PER_CYCLE + cachedReads / L2_BYTES_PER_CYCLE + dmaSubmissions;
    const double memoryDt = coldReads / HBM_DT_BYTES_PER_CYCLE + cachedReads / L2_BYTES_PER_CYCLE + dmaSubmissions;
    auto depthBound = [&](double bandwidth, double l2Latency = L2_COMPLETION_LATENCY,
                          double hbmLatency = HBM_COMPLETION_LATENCY) {
        if (minimumAivWork) {
            return 0.0;
        }
        const double perAivBandwidth = std::min(AIV_MTE2_BYTES_PER_CYCLE,
            (cached ? L2_BYTES_PER_CYCLE : bandwidth) / (DB_SIZE * work.usedCores));
        const double latency = cached ? l2Latency : hbmLatency;
        // The packed input slot cannot be reused until its VF read completes.
        // Bytes determine initiation throughput; completion latency consumes
        // buffer credits even while other DMA requests remain in flight.
        const double inputCycle = stageCount * latency +
            aivElements / INT4_PACK_NUM / perAivBandwidth + aivElements / VF_ELEMENTS_PER_CYCLE;
        const double outputCycle = aivElements / VF_ELEMENTS_PER_CYCLE + aivElements / AIV_MTE3_BYTES_PER_CYCLE;
        return std::max(inputCycle, outputCycle) / l1BufferNum_;
    };
    const double stageTransition = minimumAivWork ? 0.0 : stageCount * K_STAGE_TRANSITION_CYCLES;
    CandidateScore score;
    score.prCycles = std::max({cube, aicFeed, aiv, memoryPr, depthBound(HBM_PR_BYTES_PER_CYCLE)}) + fillDrain + stageTransition;
    score.dtCycles = std::max({cube, aicFeed, aiv, memoryDt, depthBound(HBM_DT_BYTES_PER_CYCLE)}) + fillDrain + stageTransition;
    if (minimumAivWork) {
        return score;
    }
    // Commands break throughput ties only. AIC has four operand loads and one
    // MMAD per L0 step; each AIV has fetch, conversion and copy-out per stage.
    const uint64_t commandsPerTile = cube >= aiv ? 5UL * mmads + stages + 2UL * scaleWindows + 1UL :
                                                                  3UL * stages + 1UL;
    score.commands = work.maxTileCount * commandsPerTile;
    // Resource choices at the same M/N never compare geometry scenarios.
    // Materialize that shared uncertainty matrix only for the selected resource.
    if (!compareGeometry) {
        return score;
    }
    // Compare geometry changes under common uncertainty, not separately tuned
    // coefficients for each shape. The same scenario is used on both sides.
    struct Scenario { double stage, tile, launch, l2Latency, hbmLatency; };
    static constexpr Scenario scenarios[] = {
        {K_STAGE_TRANSITION_CYCLES, N_TILE_TRANSITION_CYCLES, MMAD_LAUNCH_CYCLES,
         L2_COMPLETION_LATENCY, HBM_COMPLETION_LATENCY},
        {0.0, N_TILE_TRANSITION_CYCLES, MMAD_LAUNCH_CYCLES, L2_COMPLETION_LATENCY, HBM_COMPLETION_LATENCY},
        {32.0, N_TILE_TRANSITION_CYCLES, MMAD_LAUNCH_CYCLES, L2_COMPLETION_LATENCY, HBM_COMPLETION_LATENCY},
        {K_STAGE_TRANSITION_CYCLES, 512.0, MMAD_LAUNCH_CYCLES, L2_COMPLETION_LATENCY, HBM_COMPLETION_LATENCY},
        {K_STAGE_TRANSITION_CYCLES, 1024.0, MMAD_LAUNCH_CYCLES, L2_COMPLETION_LATENCY, HBM_COMPLETION_LATENCY},
        {K_STAGE_TRANSITION_CYCLES, N_TILE_TRANSITION_CYCLES, 16.0, L2_COMPLETION_LATENCY, HBM_COMPLETION_LATENCY},
        {K_STAGE_TRANSITION_CYCLES, N_TILE_TRANSITION_CYCLES, 64.0, L2_COMPLETION_LATENCY, HBM_COMPLETION_LATENCY},
        {K_STAGE_TRANSITION_CYCLES, N_TILE_TRANSITION_CYCLES, MMAD_LAUNCH_CYCLES, 200.0, 400.0},
        {K_STAGE_TRANSITION_CYCLES, N_TILE_TRANSITION_CYCLES, MMAD_LAUNCH_CYCLES, 800.0, 1600.0},
    };
    const double cubePayload = cube - work.maxTileCount * mmads * MMAD_LAUNCH_CYCLES;
    const double fillPayload = fillDrain - work.maxTileCount * N_TILE_TRANSITION_CYCLES;
    for (uint64_t i = 0UL; i < 9UL; ++i) {
        const auto& model = scenarios[i];
        const double scenarioCube = cubePayload + work.maxTileCount * mmads * model.launch;
        const double scenarioFill = fillPayload + work.maxTileCount * model.tile + stageCount * model.stage;
        score.geometryScenarioCycles[i][0] = std::max({scenarioCube, aicFeed, aiv, memoryPr,
            depthBound(HBM_PR_BYTES_PER_CYCLE, model.l2Latency, model.hbmLatency)}) + scenarioFill;
        score.geometryScenarioCycles[i][1] = std::max({scenarioCube, aicFeed, aiv, memoryDt,
            depthBound(HBM_DT_BYTES_PER_CYCLE, model.l2Latency, model.hbmLatency)}) + scenarioFill;
    }
    return score;
}

bool WeightQuantMxSwatTilingSolver::IsBetterCandidate(const Candidate& candidate, const Candidate& baseline) const
{
    if (!candidate.valid) {
        return false;
    }
    if (!baseline.valid) {
        return true;
    }
    const auto& cur = candidate.score;
    const auto& old = baseline.score;
    const bool changedGeometry = candidate.info.baseM != baseline.info.baseM ||
                                 candidate.info.baseN != baseline.info.baseN;
    if (changedGeometry) {
        for (uint64_t i = 0UL; i < 9UL; ++i) {
            if (cur.geometryScenarioCycles[i][0] > old.geometryScenarioCycles[i][0] + SCORE_EPS ||
                cur.geometryScenarioCycles[i][1] > old.geometryScenarioCycles[i][1] + SCORE_EPS) {
                return false;
            }
        }
    }
    if (cur.prCycles > old.prCycles + SCORE_EPS || cur.dtCycles > old.dtCycles + SCORE_EPS) {
        return false;
    }
    if (cur.prCycles + SCORE_EPS < old.prCycles || cur.dtCycles + SCORE_EPS < old.dtCycles) {
        return true;
    }
    if (cur.commands != old.commands) {
        return cur.commands < old.commands;
    }
    if (candidate.work.maxTileCount != baseline.work.maxTileCount) {
        return candidate.work.maxTileCount < baseline.work.maxTileCount;
    }
    const double curTraffic = static_cast<double>(candidate.work.totalActivationM) +
                             static_cast<double>(candidate.work.totalWeightN) * 1.5;
    const double oldTraffic = static_cast<double>(baseline.work.totalActivationM) +
                             static_cast<double>(baseline.work.totalWeightN) * 1.5;
    return curTraffic + SCORE_EPS < oldTraffic;
}

bool WeightQuantMxSwatTilingSolver::SelectResources(const GeometryWork& work, Candidate& selected)
{
    const RunInfo geometry = runInfo_;
    selected = {};
    // Geometry is invariant through this KL/buffer loop. FindBubSize below
    // already produces the exact expected UB values; each scale factor is
    // positive and L1-validated before scoring. Avoid recomputing those same
    // checks through ValidateTilingResult for every resource candidate.
    if (geometry.baseM == 0UL || geometry.baseN == 0UL || geometry.baseK == 0UL ||
        geometry.baseK % matmul_v4::K_ALIGN_SIZE_MX != 0UL ||
        !IsL0Feasible(geometry.baseM, geometry.baseN, geometry.baseK)) {
        return false;
    }
    for (const uint64_t buffers : {DB_SIZE, L1_FOUR_BUFFER}) {
        if (configuredL1BufferNum_ != 0UL && configuredL1BufferNum_ != buffers) {
            continue;
        }
        l1BufferNum_ = buffers;
        const uint64_t halfLimit = platform_.l1Size > L1_HALF_SIZE ?
            std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE) : 0UL;
        const uint64_t mn = geometry.baseM + geometry.baseN;
        const uint64_t resourceSteps = halfLimit / (buffers / DB_SIZE) / mn / geometry.baseK;
        const uint64_t maxStep = std::min(CeilDiv(shape_.k, geometry.baseK), resourceSteps);
        Candidate bufferBest;
        for (uint64_t step = maxStep; step > 0UL; --step) {
            runInfo_ = geometry;
            const uint64_t kl = step * geometry.baseK;
            uint64_t nUb = 0UL;
            uint64_t kUb = 0UL;
            if (!FindBubSize(std::min(shape_.n, geometry.baseN), std::min(shape_.k, kl), nUb, kUb)) {
                continue;
            }
            const uint64_t factor = CalcMaxScaleFactor(step);
            if (factor == 0UL || !IsL1Feasible(kl, kl * factor)) {
                continue;
            }
            runInfo_.tileShapeKL1 = kl;
            runInfo_.tileShapeScaleKL1 = kl * factor;
            runInfo_.nBubSize = nUb;
            runInfo_.kBubSize = kUb;
            Candidate cur{runInfo_, work, GetCandidateScore(work, false, false), buffers, true};
            if (IsBetterCandidate(cur, bufferBest)) {
                bufferBest = cur;
            }
        }
        // Buffer completion latency is part of the score. If two and four
        // buffers tie, keep the smaller allocation instead of a shape ratio.
        if (IsBetterCandidate(bufferBest, selected)) {
            selected = bufferBest;
        }
    }
    if (selected.valid) {
        runInfo_ = selected.info;
        l1BufferNum_ = selected.buffers;
        selected.score = GetCandidateScore(work);
    }
    return selected.valid;
}

bool WeightQuantMxSwatTilingSolver::RebuildFeasibleBasicBlock(uint64_t baseM, uint64_t baseN, uint64_t preferredK)
{
    const uint64_t maxK = std::min(platform_.l0aSize / DB_SIZE / baseM,
                                   platform_.l0bSize / DB_SIZE / baseN);
    uint64_t baseK = std::min(preferredK, maxK);
    baseK = FloorAlign(baseK, std::min(shape_.k, K_ALIGN_SIZE_MX_L1));
    if (baseK == 0UL || !IsL0Feasible(baseM, baseN, baseK)) {
        return false;
    }
    RebuildBasicBlock(baseM, baseN, baseK);
    return true;
}

bool WeightQuantMxSwatTilingSolver::EvaluateBasicBlock(uint64_t baseM, uint64_t baseN, uint64_t preferredK,
                                                     Candidate& candidate, const Candidate* incumbent)
{
    if (!RebuildFeasibleBasicBlock(baseM, baseN, preferredK)) {
        return false;
    }
    const GeometryWork work = GetGeometryWork();
    if (incumbent != nullptr) {
        // Optimistically balance the complete K conversion between the AIVs.
        // If this lower bound loses, no KL1 or buffer choice can recover it.
        const CandidateScore bound = GetCandidateScore(work, true);
        if (bound.prCycles > incumbent->score.prCycles + SCORE_EPS ||
            bound.dtCycles > incumbent->score.dtCycles + SCORE_EPS) {
            return false;
        }
    }
    return SelectResources(work, candidate);
}

uint64_t WeightQuantMxSwatTilingSolver::GetMaximumAivElements(const Candidate& candidate) const
{
    const auto& info = candidate.info;
    const uint64_t full = shape_.k / info.tileShapeKL1;
    const uint64_t tail = shape_.k % info.tileShapeKL1;
    const uint64_t first = std::min(info.tileShapeKL1, info.kBubSize);
    const uint64_t firstTail = std::min(tail, info.kBubSize);
    const uint64_t firstK = full * Align(first, K_ALIGN_SIZE_MX_BLOCK) + Align(firstTail, K_ALIGN_SIZE_MX_BLOCK);
    const uint64_t secondK = full * Align(info.tileShapeKL1 - first, K_ALIGN_SIZE_MX_BLOCK) +
        Align(tail - firstTail, K_ALIGN_SIZE_MX_BLOCK);
    return candidate.work.maxWeightN * std::max(firstK, secondK);
}

uint64_t WeightQuantMxSwatTilingSolver::GetPipelineCommandCount(const Candidate& candidate) const
{
    const auto& info = candidate.info;
    const uint64_t full = shape_.k / info.tileShapeKL1;
    const uint64_t tail = shape_.k % info.tileShapeKL1;
    const uint64_t fragments = full * (info.tileShapeKL1 > info.kBubSize ? NUM_TWO : 1UL) +
        (tail == 0UL ? 0UL : (tail > info.kBubSize ? NUM_TWO : 1UL));
    // Per tile: four L1-to-L0 operands plus MMAD; one A load per KL;
    // two scale loads per window; fetch/VF/store for each nonempty AIV
    // fragment; one output copy. This counts commands, not elapsed cycles.
    return candidate.work.maxTileCount * (5UL * CeilDiv(shape_.k, info.baseK) +
        CeilDiv(shape_.k, info.tileShapeKL1) + NUM_TWO * CeilDiv(shape_.k, info.tileShapeScaleKL1) +
        3UL * fragments + 1UL);
}

bool WeightQuantMxSwatTilingSolver::IsCriticalWorkDominated(const Candidate& candidate,
                                                          const Candidate& reference) const
{
    const uint64_t currentAiv = GetMaximumAivElements(candidate);
    const uint64_t referenceAiv = GetMaximumAivElements(reference);
    // K padding is common to both Cube work amounts. Reject only a choice
    // that improves neither critical compute pipeline and worsens one.
    // Traffic/startup estimates alone cannot displace this complete fallback.
    return candidate.work.maxMNArea >= reference.work.maxMNArea && currentAiv >= referenceAiv &&
        (candidate.work.maxMNArea > reference.work.maxMNArea || currentAiv > referenceAiv);
}

WeightQuantMxSwatTilingSolver::Candidate WeightQuantMxSwatTilingSolver::BuildConservativeReference(
    const Candidate& initial)
{
    Candidate reference = initial;
    // Preserve the established conservative scope: resident A/B/scales and
    // an initial M tile at least as large as N. This is a bounded reuse and
    // arithmetic-intensity proxy, not a measured Cube-bound classification.
    // Streaming/small-M inputs retain their complete initial candidate.
    if (!InputsFitL2() || initial.info.baseM < initial.info.baseN) {
        return reference;
    }
    const uint64_t buffers = configuredL1BufferNum_ == 0UL ? DB_SIZE : configuredL1BufferNum_;
    l1BufferNum_ = buffers;
    runInfo_ = initial.info;
    std::string reason;
    if (CalcPathSpecificL1(reason) && ValidateTilingResult()) {
        reference = {runInfo_, initial.work, {}, buffers, true};
    }
    const uint64_t initialAiv = GetMaximumAivElements(initial);
    // A fallback must not introduce more MMAD steps by shrinking baseK.
    // Keep the initial K and derive both M/N ranges from the existing L0
    // double-buffer slots. The main model search still derives other K's.
    const uint64_t referenceK = initial.info.baseK;
    const uint64_t maxM = Align(std::min(shape_.m, platform_.l0aSize / DB_SIZE / referenceK), BLOCK_CUBE_SIZE);
    const uint64_t maxNByL0B = FloorAlign(std::min(Align(shape_.n, BLOCK_CUBE_SIZE),
        platform_.l0bSize / DB_SIZE / referenceK), BLOCK_CUBE_SIZE);
    const uint64_t rounds = initial.work.maxTileCount == 1UL ? 1UL :
        std::max(initial.work.maxTileCount + 1UL, LOW_WAVE_SEARCH_LIMIT);
    // The reference also searches M and N jointly. Both dimensions follow
    // physical L0 limits at the preserved K and 16-element alignment.
    for (uint64_t m = maxM; m >= BLOCK_CUBE_SIZE; m -= BLOCK_CUBE_SIZE) {
        const uint64_t maxN = std::min(maxNByL0B,
            FloorAlign(platform_.l0cSize / DATA_SIZE_FP32 / m, BLOCK_CUBE_SIZE));
        for (uint64_t n = maxN; n >= BLOCK_CUBE_SIZE; n -= BLOCK_CUBE_SIZE) {
            if (CeilDiv(CeilDiv(shape_.m, m) * CeilDiv(shape_.n, n), platform_.aicNum) > rounds) {
                break;
            }
            if (!IsL0Feasible(m, n, referenceK)) {
                continue;
            }
            RebuildBasicBlock(m, n, referenceK);
            const GeometryWork work = GetGeometryWork();
            if (work.maxMNArea > reference.work.maxMNArea || work.maxWeightN > initial.work.maxWeightN ||
                !CalcPathSpecificL1(reason) || !ValidateTilingResult()) {
                continue;
            }
            const Candidate current{runInfo_, work, {}, buffers, true};
            const uint64_t currentAiv = GetMaximumAivElements(current);
            if (currentAiv > initialAiv) {
                continue;
            }
            const uint64_t referenceAiv = GetMaximumAivElements(reference);
            if (work.maxMNArea < reference.work.maxMNArea || currentAiv < referenceAiv ||
                (currentAiv == referenceAiv && GetPipelineCommandCount(current) < GetPipelineCommandCount(reference))) {
                reference = current;
            }
        }
    }
    runInfo_ = reference.info;
    l1BufferNum_ = reference.buffers;
    reference.score = GetCandidateScore(reference.work);
    runInfo_ = initial.info;
    l1BufferNum_ = initial.buffers;
    return reference;
}

void WeightQuantMxSwatTilingSolver::SearchBasicBlocks(Candidate& selected)
{
    const Candidate initial = selected;
    if (!weightNz_ || hasBias_ || initial.info.totalBlockCnt > MAX_GEOMETRY_TILE_COUNT) {
        return;
    }
    const Candidate reference = BuildConservativeReference(initial);
    const uint64_t minK = std::min(shape_.k, K_ALIGN_SIZE_MX_L1);
    const bool cachedInputs = InputsFitL2();
    const bool preserveBypass = UsesWeightL2Bypass(initial.info);
    const uint64_t maxM = Align(std::min(shape_.m, platform_.l0aSize / DB_SIZE / minK), BLOCK_CUBE_SIZE);
    const uint64_t maxNByL0B = FloorAlign(std::min(Align(shape_.n, BLOCK_CUBE_SIZE),
                                                 platform_.l0bSize / DB_SIZE / minK), BLOCK_CUBE_SIZE);
    // The N-only anchor may trade a partial second/third wave for up to four
    // waves when actual Cube/AIV work falls. This preserves A8W4 gains that a
    // strict count of logical tiles would reject. One additional tail wave
    // is also considered for larger grids; compare actual per-core work
    // before accepting the extra logical round.
    const uint64_t anchorRounds = initial.work.maxTileCount == 1UL ? 1UL :
        std::max(initial.work.maxTileCount + 1UL, LOW_WAVE_SEARCH_LIMIT);
    const uint64_t anchorM = initial.info.baseM;
    const uint64_t anchorMaxN = std::min(maxNByL0B,
        FloorAlign(platform_.l0cSize / DATA_SIZE_FP32 / anchorM, BLOCK_CUBE_SIZE));
    for (uint64_t n = anchorMaxN; n >= BLOCK_CUBE_SIZE; n -= BLOCK_CUBE_SIZE) {
        const uint64_t tiles = CeilDiv(shape_.m, anchorM) * CeilDiv(shape_.n, n);
        if (CeilDiv(tiles, platform_.aicNum) > anchorRounds) {
            break;
        }
        Candidate cur;
        if (EvaluateBasicBlock(anchorM, n, initial.info.baseK, cur, &selected) &&
            (cachedInputs || cur.work.totalWeightN <= initial.work.totalWeightN) &&
            (!preserveBypass || UsesWeightL2Bypass(cur.info)) && IsBetterCandidate(cur, selected)) {
            selected = cur;
        }
    }
    const Candidate anchor = selected;
    // A split in M repeats FP4 conversion even when packed B hits L2. Every
    // joint candidate therefore retains the explicit AIV throughput bound.
    for (uint64_t m = maxM; m >= BLOCK_CUBE_SIZE; m -= BLOCK_CUBE_SIZE) {
        if (m == anchorM) {
            continue;
        }
        const uint64_t maxN = std::min(maxNByL0B,
            FloorAlign(platform_.l0cSize / DATA_SIZE_FP32 / m, BLOCK_CUBE_SIZE));
        for (uint64_t n = maxN; n >= BLOCK_CUBE_SIZE; n -= BLOCK_CUBE_SIZE) {
            const uint64_t tiles = CeilDiv(shape_.m, m) * CeilDiv(shape_.n, n);
            if (CeilDiv(tiles, platform_.aicNum) > anchor.work.maxTileCount) {
                break;
            }
            if (!cachedInputs && CeilDiv(shape_.m, m) > initial.info.mBlockCnt) {
                continue;
            }
            Candidate cur;
            if (!EvaluateBasicBlock(m, n, initial.info.baseK, cur, &selected)) {
                continue;
            }
            if ((!cachedInputs && cur.work.totalWeightN > initial.work.totalWeightN) ||
                (preserveBypass && !UsesWeightL2Bypass(cur.info))) {
                continue;
            }
            const bool noTailGain = cur.work.maxTileCount == anchor.work.maxTileCount &&
                cur.work.lastRoundCores < anchor.work.lastRoundCores;
            if (noTailGain || !IsBetterCandidate(cur, selected)) {
                continue;
            }
            selected = cur;
        }
    }
    if (IsCriticalWorkDominated(selected, reference)) {
        selected = reference;
    }
    runInfo_ = selected.info;
    l1BufferNum_ = selected.buffers;
}

bool WeightQuantMxSwatTilingSolver::SolveFallback(Candidate& selected, std::string& reason)
{
    if (!allowConservativeFallback_) {
        return false;
    }
    for (const uint64_t buffers : {DB_SIZE, L1_FOUR_BUFFER}) {
        if (configuredL1BufferNum_ != 0UL && configuredL1BufferNum_ != buffers) {
            continue;
        }
        l1BufferNum_ = buffers;
        if (CalcConservativeTiling(reason)) {
            selected.info = runInfo_;
            selected.buffers = buffers;
            selected.valid = true;
            return true;
        }
    }
    return false;
}

bool WeightQuantMxSwatTilingSolver::CalcConservativeTiling(std::string& reason)
{
    runInfo_ = {};
    runInfo_.baseM = BLOCK_CUBE_SIZE;
    runInfo_.baseN = BLOCK_CUBE_SIZE;
    runInfo_.baseK = std::min(shape_.k, K_ALIGN_SIZE_MX_L1);
    if (!IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK)) {
        reason = "minimum SWAT base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    runInfo_.mBlockCnt = CeilDiv(shape_.m, runInfo_.baseM);
    runInfo_.nBlockCnt = CeilDiv(shape_.n, runInfo_.baseN);
    runInfo_.totalBlockCnt = runInfo_.mBlockCnt * runInfo_.nBlockCnt;
    runInfo_.tailBlockCnt = runInfo_.totalBlockCnt % platform_.aicNum;
    runInfo_.mTailSize = shape_.m - (runInfo_.mBlockCnt - 1UL) * runInfo_.baseM;
    runInfo_.nTailSize = shape_.n - (runInfo_.nBlockCnt - 1UL) * runInfo_.baseN;
    CalcTailBasicBlock();
    if (!CalcPathSpecificL1(reason) || !ValidateTilingResult()) {
        reason = "minimum SWAT base shape cannot satisfy L1/UB capacity";
        return false;
    }
    return true;
}

bool WeightQuantMxSwatTilingSolver::Init(const WeightQuantMxSwatPlatformParam& platform,
                                         const WeightQuantMxSwatShapeParam& shape, std::string& reason)
{
    geometryCache_.clear();
    l1BufferNum_ = configuredL1BufferNum_ == 0UL ? DB_SIZE : configuredL1BufferNum_;
    if (configuredL1BufferNum_ != 0UL && configuredL1BufferNum_ != DB_SIZE && configuredL1BufferNum_ != L1_FOUR_BUFFER) {
        reason = "target L1 buffer count must be automatic (0), 2 or 4";
        return false;
    }
    if (shape.m == 0UL || shape.n == 0UL || shape.k == 0UL) {
        reason = "m, n, and k must be greater than zero";
        return false;
    }
    if ((shape.k % matmul_v4::K_ALIGN_SIZE_MX) != 0UL) {
        reason = "k must be aligned to 8";
        return false;
    }
    if (shape.m > std::numeric_limits<uint32_t>::max() || shape.n > std::numeric_limits<uint32_t>::max() ||
        shape.k > std::numeric_limits<uint32_t>::max()) {
        reason = "m, n, and k must not exceed UINT32_MAX";
        return false;
    }

    if (platform.aicNum == 0UL) {
        reason = "AI Core count must be greater than zero";
        return false;
    }
    if (platform.ubSize == 0UL || platform.l1Size == 0UL || platform.l0aSize == 0UL || platform.l0bSize == 0UL ||
        platform.l0cSize == 0UL) {
        reason = "UB, L1, L0A, L0B, and L0C sizes must be greater than zero";
        return false;
    }

    shape_ = shape;
    platform_ = platform;
    runInfo_ = {};
    return true;
}

bool WeightQuantMxSwatTilingSolver::CalcBasicBlock(std::string& reason)
{
    runInfo_.baseM = Align(std::min(shape_.m, BASIC_BLOCK_SIZE_256), BLOCK_CUBE_SIZE);
    runInfo_.baseN = Align(std::min(shape_.n, BASIC_BLOCK_SIZE_256), BLOCK_CUBE_SIZE);
    runInfo_.baseK = Align(std::min(shape_.k, BASIC_BLOCK_SIZE_128), matmul_v4::K_ALIGN_SIZE_MX);

    uint64_t blockNum = CeilDiv(shape_.m, runInfo_.baseM) * CeilDiv(shape_.n, runInfo_.baseN);
    if (blockNum < platform_.aicNum) {
        AdjustBasicBlock();
    }

    if (runInfo_.baseM == 0UL || runInfo_.baseN == 0UL || runInfo_.baseK == 0UL) {
        reason = "baseM, baseN, and baseK must be non-zero";
        return false;
    }
    if (!IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK)) {
        reason = "base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    runInfo_.mBlockCnt = CeilDiv(shape_.m, runInfo_.baseM);
    runInfo_.nBlockCnt = CeilDiv(shape_.n, runInfo_.baseN);
    runInfo_.totalBlockCnt = runInfo_.mBlockCnt * runInfo_.nBlockCnt;
    runInfo_.tailBlockCnt = runInfo_.totalBlockCnt % platform_.aicNum;
    runInfo_.mTailSize = shape_.m - (runInfo_.mBlockCnt - 1UL) * runInfo_.baseM;
    runInfo_.nTailSize = shape_.n - (runInfo_.nBlockCnt - 1UL) * runInfo_.baseN;
    return true;
}

void WeightQuantMxSwatTilingSolver::AdjustBasicBlock()
{
    uint64_t mMaxTile = CeilDiv(shape_.m, BLOCK_CUBE_SIZE);
    uint64_t nMaxTile = CeilDiv(shape_.n, BLOCK_CUBE_SIZE);
    uint64_t tempBaseM = runInfo_.baseM;
    uint64_t tempBaseN = runInfo_.baseN;

    uint64_t mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, runInfo_.baseM));
    uint64_t nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, runInfo_.baseN));
    if (mMaxTile > nMaxTile) {
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
        mCnt = std::max<uint64_t>(1UL, platform_.aicNum / nCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
    } else {
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, platform_.aicNum / mCnt);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
    }

    mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
    nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    while (tempBaseN > tempBaseM * BASEM_BASEN_RATIO && nCnt < platform_.aicNum / NUM_TWO &&
           tempBaseN != BLOCK_CUBE_SIZE) {
        nCnt *= NUM_TWO;
        mCnt = std::max<uint64_t>(1UL, platform_.aicNum / nCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    }
    while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO && mCnt < platform_.aicNum / NUM_TWO &&
           tempBaseM != BLOCK_CUBE_SIZE) {
        mCnt *= NUM_TWO;
        nCnt = std::max<uint64_t>(1UL, platform_.aicNum / mCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    }

    uint64_t kAlignValue = Align(shape_.k, BASIC_BLOCK_SIZE_128);
    uint64_t kMaxValue = (platform_.l0aSize / DB_SIZE) / std::max(tempBaseM, tempBaseN);
    kMaxValue = FloorAlign(kMaxValue, BASIC_BLOCK_SIZE_128);
    if (kMaxValue >= BASIC_BLOCK_SIZE_128 && IsL0Feasible(tempBaseM, tempBaseN, std::min(kAlignValue, kMaxValue))) {
        runInfo_.baseM = tempBaseM;
        runInfo_.baseN = tempBaseN;
        runInfo_.baseK = std::min(kAlignValue, kMaxValue);
        runInfo_.baseK = runInfo_.baseK > BASEK_LIMIT ? Align(runInfo_.baseK / NUM_TWO, BASIC_BLOCK_SIZE_256) :
                                                        runInfo_.baseK;
    }
}

void WeightQuantMxSwatTilingSolver::OptimizeEdgeBasicBlock()
{
    if (runInfo_.mBlockCnt == 1UL && runInfo_.nBlockCnt == 1UL) {
        return;
    }

    bool isInnerAxisAlign = (shape_.k * DATA_SIZE_UINT8) % MTE2_CACHELINE_SIZE == 0UL;
    uint64_t mTailSize = shape_.m % runInfo_.baseM;
    if (runInfo_.mBlockCnt > 1UL && mTailSize > 0UL && isInnerAxisAlign) {
        uint64_t baseTailCntMax = std::min((runInfo_.baseM - mTailSize) / BLOCK_CUBE_SIZE, runInfo_.mBlockCnt);
        uint64_t windowSize = std::min(TAIL_WINDOW_LEN, runInfo_.mBlockCnt);
        uint64_t mainWindowNum = runInfo_.mBlockCnt / windowSize - 1UL;
        uint64_t tailWindowSize = runInfo_.mBlockCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * runInfo_.baseM;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = Align(CeilDiv(mergeLen * runInfo_.baseM + mTailSize, mergeLen + 1UL),
                                         BLOCK_CUBE_SIZE);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * runInfo_.baseM + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                runInfo_.mTailMain = newTailMain;
                runInfo_.mBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }

    uint64_t nTailSize = shape_.n % runInfo_.baseN;
    if (runInfo_.nBlockCnt > 1UL && nTailSize > 0UL && isInnerAxisAlign) {
        uint64_t baseTailCntMax = std::min((runInfo_.baseN - nTailSize) / BLOCK_CUBE_SIZE, runInfo_.nBlockCnt);
        uint64_t windowSize = std::min(TAIL_WINDOW_LEN, runInfo_.nBlockCnt);
        uint64_t mainWindowNum = runInfo_.nBlockCnt / windowSize - 1UL;
        uint64_t tailWindowSize = runInfo_.nBlockCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * runInfo_.baseN;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = Align(CeilDiv(mergeLen * runInfo_.baseN + nTailSize, mergeLen + 1UL),
                                         BLOCK_CUBE_SIZE);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * runInfo_.baseN + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                runInfo_.nTailMain = newTailMain;
                runInfo_.nBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }
}

void WeightQuantMxSwatTilingSolver::CalcTailBasicBlock()
{
    if (runInfo_.tailBlockCnt == 0UL) {
        return;
    }

    struct TailShape {
        uint64_t m = 0UL;
        uint64_t n = 0UL;
        uint64_t count = 0UL;
    };
    // Each axis has at most normal, merged-main and final-tail lengths.
    std::array<TailShape, 9UL> tailShapes{};
    uint64_t shapeCount = 0UL;
    const uint64_t firstTail = runInfo_.totalBlockCnt - runInfo_.tailBlockCnt;
    for (uint64_t idx = firstTail; idx < runInfo_.totalBlockCnt; ++idx) {
        uint64_t mi = 0UL;
        uint64_t ni = 0UL;
        GetLogicalTileCoord(idx, mi, ni);
        const uint64_t m = GetSingleCoreM(mi);
        const uint64_t n = GetSingleCoreN(ni);
        uint64_t entry = 0UL;
        while (entry < shapeCount && (tailShapes[entry].m != m || tailShapes[entry].n != n)) {
            ++entry;
        }
        if (entry == shapeCount) {
            tailShapes[shapeCount++] = {m, n, 0UL};
        }
        ++tailShapes[entry].count;
    }
    auto usedCores = [&](uint64_t splitM, uint64_t splitN) {
        uint64_t used = 0UL;
        for (uint64_t idx = 0UL; idx < shapeCount; ++idx) {
            const auto& tail = tailShapes[idx];
            used += tail.count * CalcValidSplitCount(tail.m, tail.n, splitM, splitN);
        }
        return used;
    };

    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    uint64_t& preSplitValid = runInfo_.mTailSize >= runInfo_.nTailSize ? mTile : nTile;
    uint64_t& secSplitValid = runInfo_.mTailSize >= runInfo_.nTailSize ? nTile : mTile;
    uint64_t mTileMax = CeilDiv(runInfo_.baseM, BLOCK_CUBE_SIZE);
    uint64_t nTileMax = CeilDiv(runInfo_.baseN, BLOCK_CUBE_SIZE);
    uint64_t preSplitMax = runInfo_.mTailSize >= runInfo_.nTailSize ? mTileMax : nTileMax;
    uint64_t secSplitMax = runInfo_.mTailSize >= runInfo_.nTailSize ? nTileMax : mTileMax;
    bool splitMFirst = runInfo_.mTailSize >= runInfo_.nTailSize;
    bool updated = true;
    while (updated) {
        updated = false;
        uint64_t currentUsedCoreNum = usedCores(mTile, nTile);
        uint64_t preCandidateM = splitMFirst ? preSplit + 1UL : secSplit;
        uint64_t preCandidateN = splitMFirst ? secSplit : preSplit + 1UL;
        uint64_t preCandidateUsedCoreNum = usedCores(preCandidateM, preCandidateN);
        if (preSplit < preSplitMax && preCandidateUsedCoreNum <= platform_.aicNum &&
            preCandidateUsedCoreNum > currentUsedCoreNum) {
            preSplitValid = ++preSplit;
            updated = true;
            currentUsedCoreNum = preCandidateUsedCoreNum;
        }
        uint64_t secCandidateM = splitMFirst ? preSplit : secSplit + 1UL;
        uint64_t secCandidateN = splitMFirst ? secSplit + 1UL : preSplit;
        uint64_t secCandidateUsedCoreNum = usedCores(secCandidateM, secCandidateN);
        if (secSplit < secSplitMax && secCandidateUsedCoreNum <= platform_.aicNum &&
            secCandidateUsedCoreNum > currentUsedCoreNum) {
            secSplitValid = ++secSplit;
            updated = true;
        }
    }

    runInfo_.mTailTile = mTile;
    runInfo_.nTailTile = nTile;
}

bool WeightQuantMxSwatTilingSolver::CalcPathSpecificL1(std::string& reason)
{
    const uint64_t maxStepK = std::min(STEPK_THRESHOLD, CeilDiv(shape_.k, runInfo_.baseK));
    RunInfo selected = runInfo_;
    uint64_t bestCommands = std::numeric_limits<uint64_t>::max();
    for (uint64_t stepK = maxStepK; stepK > 0UL; --stepK) {
        const uint64_t kl = stepK * runInfo_.baseK;
        uint64_t nUb = 0UL, kUb = 0UL;
        if (!FindBubSize(std::min(shape_.n, runInfo_.baseN), std::min(shape_.k, kl), nUb, kUb)) {
            continue;
        }
        const uint64_t factor = CalcMaxScaleFactor(stepK);
        if (factor == 0UL || !IsL1Feasible(kl, kl * factor)) {
            continue;
        }
        // Count A data and A/B scale GM-to-L1 commands. This ranks staging
        // choices for large M without fitting a device-time coefficient.
        const uint64_t commands = CeilDiv(shape_.k, kl) + NUM_TWO * CeilDiv(shape_.k, kl * factor);
        if (commands < bestCommands) {
            selected.tileShapeKL1 = kl;
            selected.tileShapeScaleKL1 = kl * factor;
            selected.nBubSize = nUb;
            selected.kBubSize = kUb;
            bestCommands = commands;
        }
        if (!weightNz_ || hasBias_ || runInfo_.baseM < runInfo_.baseN) {
            break;
        }
    }
    if (bestCommands == std::numeric_limits<uint64_t>::max()) {
        reason = "cannot satisfy L1 and path-specific UB capacity constraints";
        return false;
    }
    runInfo_ = selected;
    return true;
}

uint64_t WeightQuantMxSwatTilingSolver::CalcMaxScaleFactor(uint64_t stepK) const
{
    const uint64_t kL1Size = stepK * runInfo_.baseK;
    if (platform_.l1Size <= L1_HALF_SIZE || kL1Size == 0UL) {
        return 0UL;
    }
    const uint64_t halfLimit = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE);
    const uint64_t mn = runInfo_.baseM + runInfo_.baseN;
    const uint64_t biasBytes = hasBias_ ? Align(runInfo_.baseN, BLOCK_CUBE_SIZE) * biasDataSize_ : 0UL;
    const uint64_t dataBytes = (l1BufferNum_ / NUM_TWO) *
                               (mn * Align(kL1Size, K_ALIGN_SIZE_MX_L1) + biasBytes);
    if (dataBytes >= halfLimit || mn == 0UL) {
        return 0UL;
    }
    // Scale remains double-buffered: one scale A/B pair per fixed L1 half.
    const uint64_t scaleKCapacity = FloorAlign((halfLimit - dataBytes) * matmul_v4::MX_GROUP_SIZE / mn,
                                              K_ALIGN_SIZE_MX_L1);
    const uint64_t capacityFactor = std::min(CeilDiv(shape_.k, kL1Size), scaleKCapacity / kL1Size);
    return weightNz_ && !hasBias_ ? capacityFactor : std::min(SCALE_FACTOR_MAX, capacityFactor);
}

bool WeightQuantMxSwatTilingSolver::ValidateTilingResult() const
{
    bool hasValidTileShape = runInfo_.baseM > 0UL && runInfo_.baseN > 0UL && runInfo_.baseK > 0UL &&
                             runInfo_.baseK % matmul_v4::K_ALIGN_SIZE_MX == 0UL && runInfo_.tileShapeKL1 > 0UL &&
                             runInfo_.tileShapeKL1 % runInfo_.baseK == 0UL && runInfo_.tileShapeScaleKL1 > 0UL &&
                             runInfo_.tileShapeScaleKL1 % runInfo_.tileShapeKL1 == 0UL;
    if (!hasValidTileShape) {
        return false;
    }
    uint64_t nBl1Size = std::min(shape_.n, runInfo_.baseN);
    uint64_t kBl1Size = std::min(shape_.k, runInfo_.tileShapeKL1);
    uint64_t expectedN = 0UL;
    uint64_t expectedK = 0UL;
    bool hasValidBub = FindBubSize(nBl1Size, kBl1Size, expectedN, expectedK);
    return IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK) &&
           IsL1Feasible(runInfo_.tileShapeKL1, runInfo_.tileShapeScaleKL1) && hasValidBub &&
           runInfo_.nBubSize == expectedN && runInfo_.kBubSize == expectedK;
}

bool WeightQuantMxSwatTilingSolver::IsL0Feasible(uint64_t baseM, uint64_t baseN, uint64_t baseK) const
{
    uint64_t a2Size = baseM * baseK * DB_SIZE;
    uint64_t b2Size = baseN * baseK * DB_SIZE;
    uint64_t cSize = baseM * baseN * DATA_SIZE_FP32;
    return a2Size <= platform_.l0aSize && b2Size <= platform_.l0bSize && cSize <= platform_.l0cSize;
}

bool WeightQuantMxSwatTilingSolver::IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const
{
    if (platform_.l1Size < L1_HALF_SIZE) {
        return false;
    }
    uint64_t kL1SizeAligned = Align(tileShapeKL1, K_ALIGN_SIZE_MX_L1);
    uint64_t scaleKL1SizeAligned = Align(tileShapeScaleKL1, K_ALIGN_SIZE_MX_L1);
    uint64_t aL1Size = runInfo_.baseM * kL1SizeAligned * DATA_SIZE_UINT8;
    uint64_t bL1Size = runInfo_.baseN * kL1SizeAligned * DATA_SIZE_UINT8;
    uint64_t scaleAL1Size = runInfo_.baseM * scaleKL1SizeAligned * DATA_SIZE_UINT8 / matmul_v4::MX_GROUP_SIZE;
    uint64_t scaleBL1Size = runInfo_.baseN * scaleKL1SizeAligned * DATA_SIZE_UINT8 / matmul_v4::MX_GROUP_SIZE;
    uint64_t biasL1Size = hasBias_ ? Align(runInfo_.baseN, BLOCK_CUBE_SIZE) * biasDataSize_ : 0UL;
    uint64_t buffersPerHalf = l1BufferNum_ / NUM_TWO;
    uint64_t halfL1Use = buffersPerHalf * (aL1Size + bL1Size + biasL1Size) + scaleAL1Size + scaleBL1Size;
    // Kernel buffer 1 starts at the fixed 256 KiB boundary, so the shorter physical half sets the limit.
    uint64_t halfL1Limit = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE);
    return halfL1Use <= halfL1Limit;
}

bool WeightQuantMxSwatTilingSolver::IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const
{
    return nBubSize > 0UL && kBubSize > 0UL && kBubSize % matmul_v4::K_ALIGN_SIZE_MX == 0UL &&
           GetBubSize(l1BufferNum_, nBubSize, kBubSize) <= platform_.ubSize;
}

void WeightQuantMxSwatTilingSolver::BuildTilingData(uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale,
                                                    bool weightNz, ge::DataType yDtype,
                                                    SwatTilingData& tilingData) const
{
    tilingData = {};
    tilingData.m = static_cast<uint32_t>(shape_.m);
    tilingData.n = static_cast<uint32_t>(shape_.n);
    tilingData.k = static_cast<uint32_t>(shape_.k);
    tilingData.baseM = static_cast<uint32_t>(runInfo_.baseM);
    tilingData.baseN = static_cast<uint32_t>(runInfo_.baseN);
    tilingData.baseK = static_cast<uint32_t>(runInfo_.baseK);
    tilingData.tileShapeKL1 = static_cast<uint32_t>(runInfo_.tileShapeKL1);
    tilingData.tileShapeScaleKL1 = static_cast<uint32_t>(runInfo_.tileShapeScaleKL1);
    tilingData.usedCoreNum = static_cast<uint32_t>(runInfo_.totalBlockCnt >= platform_.aicNum ?
                                                       platform_.aicNum :
                                                       CalUsedCoreNum(runInfo_.mTailTile, runInfo_.nTailTile));
    tilingData.cubeNumBlocksM = static_cast<uint32_t>(runInfo_.mBlockCnt);
    tilingData.cubeNumBlocksN = static_cast<uint32_t>(runInfo_.nBlockCnt);
    tilingData.iterateOrder = ORDER_N;
    tilingData.mTailTile = static_cast<uint32_t>(runInfo_.mTailTile);
    tilingData.nTailTile = static_cast<uint32_t>(runInfo_.nTailTile);
    tilingData.mBaseTailSplitCnt = static_cast<uint32_t>(runInfo_.mBaseTailSplitCnt);
    tilingData.nBaseTailSplitCnt = static_cast<uint32_t>(runInfo_.nBaseTailSplitCnt);
    tilingData.mTailMain = static_cast<uint32_t>(runInfo_.mTailMain);
    tilingData.nTailMain = static_cast<uint32_t>(runInfo_.nTailMain);
    tilingData.nBubSize = static_cast<uint32_t>(runInfo_.nBubSize);
    tilingData.kBubSize = static_cast<uint32_t>(runInfo_.kBubSize);
    tilingData.groupSize = static_cast<uint32_t>(groupSize);
    tilingData.hasBias = static_cast<uint32_t>(hasBias);
    tilingData.hasX1Scale = static_cast<uint32_t>(hasX1Scale);
    tilingData.hasX2Scale = static_cast<uint32_t>(hasX2Scale);
    tilingData.weightNz = static_cast<uint32_t>(weightNz);
    tilingData.yDtype = static_cast<uint32_t>(yDtype);
    tilingData.l1BufferNum = static_cast<uint32_t>(l1BufferNum_);

    const bool singleMTile = runInfo_.mBlockCnt == 1UL && runInfo_.mTailTile == 1UL;
    if (weightNz && !hasBias && singleMTile && platform_.l2Size != 0UL) {
        const uint64_t packedWeightBytes =
            (Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM) * Align(shape_.n, BLOCK_CUBE_SIZE);
        const uint64_t scaleBBytes =
            (Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE) * shape_.n * DATA_SIZE_UINT8;
        const uint64_t weightWorkingSetBytes = packedWeightBytes + scaleBBytes;
        if (weightWorkingSetBytes > platform_.l2Size) {
            // Subtraction avoids overflowing 2 * l2Size.
            if (weightWorkingSetBytes - platform_.l2Size > platform_.l2Size) {
                tilingData.weightCachePolicy = 1U;
            } else {
                // Use at most half L2 for the packed-weight K prefix. Align the
                // boundary to KL1 so neither AIV DMA crosses the cache policy.
                const uint64_t packedBytesPerK = Align(shape_.n, BLOCK_CUBE_SIZE) / INT4_PACK_NUM;
                const uint64_t cachedK = FloorAlign((platform_.l2Size / NUM_TWO) / packedBytesPerK,
                                                    runInfo_.tileShapeKL1);
                if (runInfo_.tileShapeKL1 % K_ALIGN_SIZE_MX_BLOCK == 0UL &&
                    cachedK != 0UL && cachedK < shape_.k) {
                    tilingData.weightCachePolicy = static_cast<uint32_t>(cachedK);
                }
                // Retain normal caching if a complete K32-aligned KL1 cannot fit.
            }
        }
    }
}

bool WeightQuantMxSwatTilingSolver::FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize,
                                                uint64_t& kBubSize) const
{
    nBubSize = nBl1Size;
    if (weightNz_) {
        kBubSize = FindKOnlyBubSize(nBubSize, kBl1Size);
        return kBubSize > 0UL;
    }

    kBubSize = kBl1Size;
    if (l1BufferNum_ == L1_FOUR_BUFFER && nBl1Size > BLOCK_CUBE_SIZE) {
        nBubSize = Align(CeilDiv(nBl1Size, NUM_TWO), BLOCK_CUBE_SIZE);
    }
    return IsBubTilingValid(nBubSize, kBubSize);
}

uint64_t WeightQuantMxSwatTilingSolver::FindKOnlyBubSize(uint64_t nBubSize, uint64_t kBl1Size) const
{
    if (kBl1Size <= K_ALIGN_SIZE_MX_L1) {
        return IsBubTilingValid(nBubSize, kBl1Size) ? kBl1Size : 0UL;
    }
    uint64_t minK = Align(CeilDiv(kBl1Size, NUM_TWO), K_ALIGN_SIZE_MX_L1);
    if (minK >= kBl1Size || (minK % matmul_v4::K_ALIGN_SIZE_MX) != 0UL) {
        return 0UL;
    }
    return IsBubTilingValid(nBubSize, minK) ? minK : 0UL;
}

uint64_t WeightQuantMxSwatTilingSolver::GetBubSize(uint64_t bufferNum, uint64_t nDimSize, uint64_t kDimSize) const
{
    uint64_t nDimAlign = Align(nDimSize, BLOCK_CUBE_SIZE);
    uint64_t kDimBlockAlign = Align(kDimSize, K_ALIGN_SIZE_MX_BLOCK);
    uint64_t kDimL1Align = Align(kDimSize, K_ALIGN_SIZE_MX_L1);
    uint64_t sizeWeightIn = 0UL;
    uint64_t sizeWeightOut = 0UL;
    if (weightNz_) {
        sizeWeightIn = bufferNum * DATA_SIZE_UINT8 * nDimAlign * kDimBlockAlign / INT4_PACK_NUM;
        sizeWeightOut = bufferNum * DATA_SIZE_UINT8 * nDimAlign * kDimL1Align;
    } else {
        sizeWeightIn = bufferNum * DATA_SIZE_UINT8 * nDimSize * kDimL1Align / INT4_PACK_NUM;
        sizeWeightOut = bufferNum * DATA_SIZE_UINT8 * (nDimAlign + 1UL) * kDimL1Align;
    }
    uint64_t sizeBias = 0UL;
    if (hasBias_) {
        uint64_t biasVectorElements = VECTOR_REG_BYTES / biasDataSize_;
        // The prologue keeps a complete baseN bias tile even when ND weight conversion is split along N.
        uint64_t singleBiasBufferSize = Align(runInfo_.baseN, biasVectorElements) * biasDataSize_;
        sizeBias = NUM_TWO * bufferNum * singleBiasBufferSize;
    }
    return sizeWeightIn + sizeWeightOut + sizeBias;
}

uint64_t WeightQuantMxSwatTilingSolver::GetBiasDataSize(ge::DataType yDtype)
{
    switch (yDtype) {
        case ge::DT_FLOAT:
            return DATA_SIZE_FP32;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return DATA_SIZE_UINT8 * NUM_TWO;
        default:
            return DATA_SIZE_FP32;
    }
}

uint64_t WeightQuantMxSwatTilingSolver::CalUsedCoreNum(uint64_t mTile, uint64_t nTile) const
{
    uint64_t usedCoreNum = 0UL;
    uint64_t baseRoundTileNum = runInfo_.totalBlockCnt - runInfo_.tailBlockCnt;
    for (uint64_t tailIdx = 0UL; tailIdx < runInfo_.tailBlockCnt; ++tailIdx) {
        uint64_t mTileIdx = 0UL;
        uint64_t nTileIdx = 0UL;
        GetLogicalTileCoord(baseRoundTileNum + tailIdx, mTileIdx, nTileIdx);
        usedCoreNum += CalcValidSplitCount(GetSingleCoreM(mTileIdx), GetSingleCoreN(nTileIdx), mTile, nTile);
    }
    return usedCoreNum;
}

uint64_t WeightQuantMxSwatTilingSolver::CalcValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN,
                                                            uint64_t mTile, uint64_t nTile) const
{
    // ceil(ceil(d / t) / 16) == ceil(ceil(d / 16) / t).
    // Compute in cube blocks, and avoid division for an unsplit or saturated axis.
    auto valid = [](uint64_t dim, uint64_t tiles) {
        const uint64_t blocks = CeilDiv(dim, BLOCK_CUBE_SIZE);
        if (blocks == 0UL || tiles == 0UL) {
            return 0UL;
        }
        if (tiles == 1UL) {
            return 1UL;
        }
        if (tiles >= blocks) {
            return blocks;
        }
        if (blocks <= std::numeric_limits<uint32_t>::max()) {
            const uint32_t b = static_cast<uint32_t>(blocks);
            const uint32_t t = static_cast<uint32_t>(tiles);
            const uint32_t perTile = (b - 1U) / t + 1U;
            return static_cast<uint64_t>((b - 1U) / perTile + 1U);
        }
        return CeilDiv(blocks, CeilDiv(blocks, tiles));
    };
    return valid(singleCoreM, mTile) * valid(singleCoreN, nTile);
}

void WeightQuantMxSwatTilingSolver::GetLogicalTileCoord(uint64_t tileIdx, uint64_t& mTileIdx,
                                                        uint64_t& nTileIdx) const
{
    // Callers enumerate valid logical tiles. A single M window is forward
    // ordered and needs no window-number or redundant modulo-N division.
    if (runInfo_.mBlockCnt == 1UL) {
        mTileIdx = 0UL;
        nTileIdx = tileIdx;
        return;
    }
    if (runInfo_.mBlockCnt <= TAIL_WINDOW_LEN) {
        mTileIdx = tileIdx % runInfo_.mBlockCnt;
        nTileIdx = tileIdx / runInfo_.mBlockCnt;
        return;
    }
    const uint64_t mainRow = runInfo_.mBlockCnt / TAIL_WINDOW_LEN - 1UL;
    const uint64_t mainTiles = mainRow * TAIL_WINDOW_LEN * runInfo_.nBlockCnt;
    uint64_t rowIdx = mainRow;
    if (tileIdx < mainTiles) {
        const uint64_t windowTiles = TAIL_WINDOW_LEN * runInfo_.nBlockCnt;
        rowIdx = tileIdx / windowTiles;
        const uint64_t local = tileIdx - rowIdx * windowTiles;
        mTileIdx = rowIdx * TAIL_WINDOW_LEN + local % TAIL_WINDOW_LEN;
        nTileIdx = local / TAIL_WINDOW_LEN;
    } else {
        const uint64_t rows = runInfo_.mBlockCnt - mainRow * TAIL_WINDOW_LEN;
        const uint64_t local = tileIdx - mainTiles;
        mTileIdx = mainRow * TAIL_WINDOW_LEN + local % rows;
        nTileIdx = local / rows;
    }
    if ((rowIdx & 1UL) != 0UL) {
        nTileIdx = runInfo_.nBlockCnt - 1UL - nTileIdx;
    }
}

uint64_t WeightQuantMxSwatTilingSolver::GetSingleCoreM(uint64_t mTileIdx) const
{
    uint64_t mBaseNormCnt = runInfo_.mBlockCnt - runInfo_.mBaseTailSplitCnt;
    if (mTileIdx >= mBaseNormCnt) {
        uint64_t mMergeSize = shape_.m - mBaseNormCnt * runInfo_.baseM;
        uint64_t mBaseTailMain = runInfo_.mBaseTailSplitCnt == 1UL ? mMergeSize : runInfo_.mTailMain;
        uint64_t mBaseTailLast = mMergeSize - (runInfo_.mBaseTailSplitCnt - 1UL) * mBaseTailMain;
        return mTileIdx < runInfo_.mBlockCnt - 1UL ? mBaseTailMain : mBaseTailLast;
    }
    return runInfo_.baseM;
}

uint64_t WeightQuantMxSwatTilingSolver::GetSingleCoreN(uint64_t nTileIdx) const
{
    uint64_t nBaseNormCnt = runInfo_.nBlockCnt - runInfo_.nBaseTailSplitCnt;
    if (nTileIdx >= nBaseNormCnt) {
        uint64_t nMergeSize = shape_.n - nBaseNormCnt * runInfo_.baseN;
        uint64_t nBaseTailMain = runInfo_.nBaseTailSplitCnt == 1UL ? nMergeSize : runInfo_.nTailMain;
        uint64_t nBaseTailLast = nMergeSize - (runInfo_.nBaseTailSplitCnt - 1UL) * nBaseTailMain;
        return nTileIdx < runInfo_.nBlockCnt - 1UL ? nBaseTailMain : nBaseTailLast;
    }
    return runInfo_.baseN;
}
} // namespace optiling
