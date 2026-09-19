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
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include "quant_batch_matmul_v4_tiling.h"

namespace {
constexpr uint64_t BLOCK_CUBE_SIZE = 16UL;
constexpr uint64_t NUM_TWO = 2UL;
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
constexpr uint64_t STEPK_THRESHOLD = 4UL;
constexpr uint64_t MAX_L1_STEPS = 8UL;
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
// Leave one quarter of the remaining L2 capacity outside the M1 weight
// prefix. This is cache headroom, not a hardware associativity assumption.
constexpr uint64_t M1_L2_HEADROOM_DIVISOR = 4UL;
// Throughput estimates are used only to compare candidate pipeline work.
constexpr uint64_t CUBE_MACS_PER_CYCLE = 8192UL;
constexpr float VF_ELEMENTS_PER_CYCLE = 96.0F;
constexpr float SCALAR_CYCLES_PER_INSTRUCTION = 1.0F;
// Completion latency and descriptor initiation are separate: extra buffers
// can cover round-trip latency, but do not remove per-DMA submission work.
// These estimates are sensitivity parameters, not documented ISA latencies.
constexpr float DMA_START_CYCLES = 32.0F;
// The L1 handoff includes producer publication and consumer release. These
// dependencies expose a protocol floor even when payload pipelines overlap.
// The score discounts the remaining handoff work when Cube has spare time.
constexpr float K_STAGE_TRANSITION_CYCLES = 48.0F;
constexpr float N_TILE_TRANSITION_CYCLES = 1536.0F;
// Empirical ranking costs for overlapping two accumulators and issuing
// strided ND output rows. They are not hardware peak/ISA latency claims.
constexpr float DOUBLE_ACCUMULATOR_TRANSITION_CYCLES = 256.0F;
constexpr float FIXPIPE_ND_ROW_CYCLES = 16.0F;
constexpr float ND_WEIGHT_ROW_CYCLES = 12.0F;
constexpr float L2_COMPLETION_LATENCY = 400.0F;
constexpr float HBM_COMPLETION_LATENCY = 1200.0F;
constexpr float MMAD_LAUNCH_CYCLES = 32.0F;
constexpr float AIC_MTE2_BYTES_PER_CYCLE = 128.0F;
// Sustained ND-to-NZ service is a separate per-core resource from the
// aggregate HBM/L2 fabric. Use an effective rate for ranking, not a claim
// about the hardware peak; same-ELF long-K sweeps validate this bound.
constexpr float AIC_ND_TO_NZ_BYTES_PER_CYCLE = 64.0F;
constexpr uint64_t L1_OPERAND_ALIGNMENT = 512UL;
constexpr float FIXPIPE_BYTES_PER_CYCLE = 128.0F;
constexpr float MTE1_BYTES_PER_CYCLE = 256.0F;
constexpr float AIV_MTE2_BYTES_PER_CYCLE = 32.0F;
constexpr float AIV_MTE3_BYTES_PER_CYCLE = 128.0F;
constexpr uint64_t AIC_STEP_SCALAR_INSTRUCTIONS = 97UL;
constexpr uint64_t AIC_STEP_OTHER_ISSUES = 17UL;
constexpr uint64_t AIV_STAGE_SCALAR_INSTRUCTIONS = 152UL;
constexpr uint64_t AIV_SHORT_STAGE_SCALAR_INSTRUCTIONS = 150UL;
constexpr uint64_t AIV_EMPTY_STAGE_SCALAR_INSTRUCTIONS = 19UL;
constexpr uint64_t AIV_STAGE_OTHER_ISSUES = 17UL;
constexpr uint64_t AIV_EMPTY_STAGE_OTHER_ISSUES = 2UL;
// One FP32 ULP at the scale of the score is the comparison tolerance.
// Capacity and work counters stay integral; only latency estimates use float.

static uint64_t CeilDiv(uint64_t lhs, uint64_t rhs) { return rhs == 0UL ? 0UL : (lhs + rhs - 1UL) / rhs; }

static uint64_t Align(uint64_t value, uint64_t align) { return align == 0UL ? value : CeilDiv(value, align) * align; }

static uint64_t FloorAlign(uint64_t value, uint64_t align) { return align == 0UL ? value : value / align * align; }
} // namespace

namespace optiling {
using SwatTilingData = qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData;

WeightQuantMxSwatTilingSolver::WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback,
                                                               uint64_t targetUbBufferNum)
    : configuredL1BufferNum_(targetL1BufferNum), l1BufferNum_(targetL1BufferNum),
      configuredUbBufferNum_(targetUbBufferNum), allowConservativeFallback_(allowConservativeFallback)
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
    InitDataflowModel();
    Candidate selected;
    const bool foundBasicBlock = CalcBasicBlock(reason);
    if (foundBasicBlock) {
        OptimizeEdgeBasicBlock();
        CalcTailBasicBlock();
        const bool searchNdDecode = !weightNz_ && shape_.m <= BASIC_BLOCK_SIZE_256;
        const bool searchGeometry = (weightNz_ || searchNdDecode) &&
                                    runInfo_.totalBlockCnt <= MAX_GEOMETRY_TILE_COUNT;
        if (searchGeometry) {
            if (SelectResources(GetGeometryWork(), selected)) {
                SearchBasicBlocks(selected);
            }
        } else if (CalcPathSpecificL1(reason) && ValidateTilingResult()) {
            // Preserve the established ND and large-grid path without
            // collecting work proportional to the number of logical tiles.
            selected.info = runInfo_;
            selected.buffers = l1BufferNum_;
            selected.ubBuffers = ubBufferNum_;
            selected.valid = true;
        }
    }
    if (!selected.valid && !SolveFallback(selected, reason)) {
        reason = "no feasible SWAT tiling for the available L0/L1/UB resources";
        return false;
    }
    runInfo_ = selected.info;
    l1BufferNum_ = selected.buffers;
    ubBufferNum_ = selected.ubBuffers;
    BuildTilingData(groupSize, hasBias, hasX1Scale, hasX2Scale, weightNz, yDtype, tilingData);
    return true;
}

void WeightQuantMxSwatTilingSolver::InitDataflowModel()
{
    // Platform rates are bytes/core/cycle in the SDK, accumulated over AICs.
    // The generic fallback matches the platform reader, without inferring a SKU.
    model_.hbmBytesPerCycle = platform_.hbmBytesPerCycle > 0.0F ? static_cast<float>(platform_.hbmBytesPerCycle) : platform_.aicNum * 31.0F;
    model_.l2BytesPerCycle = platform_.l2BytesPerCycle > 0.0F ? static_cast<float>(platform_.l2BytesPerCycle) : platform_.aicNum * 100.0F;
    const float coreGHz = platform_.coreFreqGHz > 0.0F ? static_cast<float>(platform_.coreFreqGHz) : 1.65F;
    const float vectorGHz = platform_.vectorFreqGHz > 0.0F ? static_cast<float>(platform_.vectorFreqGHz) : coreGHz;
    model_.vectorElementsPerCycle = VF_ELEMENTS_PER_CYCLE * vectorGHz / coreGHz;
    const float k = Align(shape_.k, K_ALIGN_SIZE_MX_L1);
    const float cores = platform_.aicNum;
    // W4 is packed in GM (1/2 byte), expanded to FP8 in UB/L1 (1 byte).
    // MX adds one scale byte per 32 elements; two AIVs share each AIC's B.
    const float reads = k * (shape_.m * 1.03125F + shape_.n * 0.53125F);
    const float memory = reads / (InputsFitL2() ? model_.l2BytesPerCycle : model_.hbmBytesPerCycle);
    const float conversion = k * shape_.n / (cores * NUM_TWO * model_.vectorElementsPerCycle);
    const float cube = k * shape_.m * shape_.n / (cores * CUBE_MACS_PER_CYCLE);
    model_.bound = cube >= std::max(memory, conversion) ? Bound::CUBE :
        (memory >= conversion ? Bound::MEMORY : Bound::CONVERSION);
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

void WeightQuantMxSwatTilingSolver::RebuildBasicBlock(uint64_t baseM, uint64_t baseN, uint64_t baseK)
{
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
    struct CoreWork {
        uint64_t tileCount = 0UL;
        uint64_t weightN = 0UL;
        uint64_t activationM = 0UL;
        uint64_t mnArea = 0UL;
        uint64_t l0OperandMN = 0UL;
        double serialCubeReadCycles = 0.0;
        uint64_t mergeTiles = 0UL;
        uint64_t splitTiles = 0UL;
        float splitPrefeedOverlap = 0.0F;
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
    uint64_t maxSingleWeightN = 0UL;
    uint64_t maxSingleActivationM = 0UL;
    auto add = [&](uint64_t core, uint64_t m, uint64_t n, uint64_t count) {
        auto& c = work[core];
        if (count != 0UL) {
            maxSingleWeightN = std::max(maxSingleWeightN, Align(n, BLOCK_CUBE_SIZE));
            maxSingleActivationM = std::max(maxSingleActivationM, Align(m, BLOCK_CUBE_SIZE));
        }
        c.tileCount += count;
        c.weightN += count * Align(n, BLOCK_CUBE_SIZE);
        c.activationM += count * m;
        c.mnArea += count * Align(m, BLOCK_CUBE_SIZE) * Align(n, BLOCK_CUBE_SIZE);
        // Different SWAT fragments execute sequentially on this AIC. A large
        // compute-bound tile cannot hide the A reads of a later narrow tail.
        // Reuse the existing Cube and AIC read rates; no fitted coefficient.
        const double alignedK = static_cast<double>(Align(shape_.k, K_ALIGN_SIZE_MX_L1));
        const double tileCube = static_cast<double>(Align(m, BLOCK_CUBE_SIZE)) *
            Align(n, BLOCK_CUBE_SIZE) * alignedK / CUBE_MACS_PER_CYCLE;
        const double tileARead = (static_cast<double>(m) +
            static_cast<double>(m + Align(n, BLOCK_CUBE_SIZE)) / matmul_v4::MX_GROUP_SIZE) *
            alignedK / AIC_ND_TO_NZ_BYTES_PER_CYCLE;
        c.serialCubeReadCycles += count * std::max(tileCube, tileARead);
        c.l0OperandMN += count * (Align(m, BLOCK_CUBE_SIZE) + Align(n, BLOCK_CUBE_SIZE));
        // Kernel predicates use the actual SWAT fragment, including N tails.
        if (Align(m, BLOCK_CUBE_SIZE) <= BASIC_BLOCK_SIZE_128) {
            c.mergeTiles += n <= BASIC_BLOCK_SIZE_128 ? count : 0UL;
            // N-split is reserved for two full N128 fragments and complete
            // K256 stages; otherwise the generic path avoids mode switches
            // and a short second MMAD. Match the kernel predicate exactly.
            if (!hasBias_ && n == BASIC_BLOCK_SIZE_256 && shape_.k % BASIC_BLOCK_SIZE_256 == 0UL) {
                c.splitTiles += count;
                // N-split issues A/scaleA MTE1 before its converted-B wait.
                // This service can cover part of the producer/consumer handoff;
                // retain a fixed protocol floor and never subtract payload twice.
                constexpr float PROTOCOL_FLOOR_CYCLES = 16.0F;
                const float aPrefeed = Align(m, BLOCK_CUBE_SIZE) * BASIC_BLOCK_SIZE_256 *
                    1.03125F / MTE1_BYTES_PER_CYCLE;
                c.splitPrefeedOverlap += count * std::min(aPrefeed,
                    K_STAGE_TRANSITION_CYCLES - PROTOCOL_FLOOR_CYCLES);
            }
        }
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
    result.maxSingleWeightN = maxSingleWeightN;
    result.maxSingleActivationM = maxSingleActivationM;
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
        result.maxSerialCubeReadCycles = std::max(result.maxSerialCubeReadCycles, core.serialCubeReadCycles);
        result.maxL0OperandMN = std::max(result.maxL0OperandMN, core.l0OperandMN);
        const uint64_t genericMmads = core.tileCount * CeilDiv(shape_.k, BASIC_BLOCK_SIZE_128);
        const uint64_t fullK256 = shape_.k / BASIC_BLOCK_SIZE_256;
        // Merge replaces ten generic load/MMAD issues by five. N-split
        // shares A/scaleA descriptors: ten issues become eight, payload unchanged.
        result.maxK256Mmads = std::max(result.maxK256Mmads, genericMmads - core.mergeTiles * fullK256);
        result.maxK256Issues = std::max(result.maxK256Issues,
            5UL * genericMmads - (5UL * core.mergeTiles + 2UL * core.splitTiles) * fullK256);
        result.maxK256StageCycles = std::max(result.maxK256StageCycles,
            core.tileCount * CeilDiv(shape_.k, BASIC_BLOCK_SIZE_256) * K_STAGE_TRANSITION_CYCLES -
            fullK256 * core.splitPrefeedOverlap);
    }
    return result;
}

WeightQuantMxSwatTilingSolver::ScoreInvariant WeightQuantMxSwatTilingSolver::GetScoreInvariant(
    const GeometryWork& work) const
{
    const float reads = static_cast<float>(work.totalActivationM) * shape_.k +
        static_cast<float>(work.totalWeightN) * Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
        static_cast<float>(work.totalActivationM + work.totalWeightN) *
            Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
    const float uniqueReads = static_cast<float>(shape_.m) * shape_.k +
        static_cast<float>(Align(shape_.n, BLOCK_CUBE_SIZE)) * Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
        static_cast<float>(shape_.m + Align(shape_.n, BLOCK_CUBE_SIZE)) *
            Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
    const bool cached = InputsFitL2();
    const float repeatedWeightReads = std::max(0.0F, static_cast<float>(work.totalWeightN) - Align(shape_.n, BLOCK_CUBE_SIZE)) *
        (Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / static_cast<float>(INT4_PACK_NUM) +
         Align(shape_.k, K_ALIGN_SIZE_MX_L1) / static_cast<float>(matmul_v4::MX_GROUP_SIZE));
    const float mte1Bytes = static_cast<float>(work.maxL0OperandMN) *
        (Align(shape_.k, K_ALIGN_SIZE_MX_L1) + Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    const float firstL0Bytes = static_cast<float>(work.maxL0OperandMN) *
            (std::min(Align(shape_.k, K_ALIGN_SIZE_MX_L1), runInfo_.baseK) * 1.03125F);
    const float outputBytes = static_cast<float>(work.maxMNArea) * 2.0F;
    const float cubeMacCycles = static_cast<float>(work.maxMNArea) * Align(shape_.k, K_ALIGN_SIZE_MX_L1) /
        CUBE_MACS_PER_CYCLE;
    const float outputWrites = static_cast<float>(shape_.m) * shape_.n * 2.0F;
    return {cubeMacCycles, mte1Bytes / MTE1_BYTES_PER_CYCLE,
        firstL0Bytes / MTE1_BYTES_PER_CYCLE, outputBytes / FIXPIPE_BYTES_PER_CYCLE,
        reads, uniqueReads, repeatedWeightReads, outputWrites, cached};
}

WeightQuantMxSwatTilingSolver::CandidateScore WeightQuantMxSwatTilingSolver::GetCandidateScore(
    const GeometryWork& work, bool minimumAivWork, CandidateScore* fourUbScore,
    const ScoreInvariant* invariant) const
{
    ScoreInvariant local{};
    if (invariant == nullptr) {
        local = GetScoreInvariant(work);
        invariant = &local;
    }
    // 1. Recover the two AIV slices from the actual KL1/UB tile, including
    //    K32 padding and an empty second slice on a short final stage.
    uint64_t vfK0 = Align(CeilDiv(shape_.k, DB_SIZE), K_ALIGN_SIZE_MX_BLOCK);
    uint64_t vfK1 = vfK0;
    const uint64_t kL1 = runInfo_.tileShapeKL1;
    const uint64_t mmads = CeilDiv(shape_.k, runInfo_.baseK);
    uint64_t stages = 1UL;
    uint64_t scaleWindows = 1UL;
    float aivIssue = 0.0F;
    float fillDrain = 0.0F;
    float aicBoundary = 0.0F;
    const bool singleRowStream = shape_.m == 1UL && weightNz_ && !hasBias_ && !InputsFitL2();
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
        float issue0 = full * stageIssue(second == 0UL, false);
        float issue1 = full * stageIssue(false, second == 0UL);
        if (tail != 0UL) {
            issue0 += stageIssue(secondTail == 0UL, false);
            issue1 += stageIssue(false, secondTail == 0UL);
        }
        aivIssue = work.maxTileCount * std::max(issue0, issue1);
    }
    // Count the selected kernel path before estimating issue service. During
    // geometry pruning, assume the optimized path is available: this is an
    // optimistic lower bound, not a generic cost that could reject merge.
    const bool useK256 = weightNz_ && runInfo_.baseK == BASIC_BLOCK_SIZE_128 &&
        (minimumAivWork || (kL1 == BASIC_BLOCK_SIZE_256 &&
         runInfo_.tileShapeScaleKL1 >= BASIC_BLOCK_SIZE_256 &&
         runInfo_.tileShapeScaleKL1 % BASIC_BLOCK_SIZE_256 == 0UL));
    // A merged first step transfers K256 operands before its first MMAD.
    // Use that physical startup payload when every actual N fragment fits
    // the generic merge path; baseK remains K128 only for tail scheduling.
    const uint64_t firstL0K = useK256 && shape_.k >= BASIC_BLOCK_SIZE_256 &&
        work.maxSingleActivationM <= BASIC_BLOCK_SIZE_128 && work.maxSingleWeightN <= BASIC_BLOCK_SIZE_128 ?
        BASIC_BLOCK_SIZE_256 : runInfo_.baseK;
    const float firstL0Cycles = invariant->firstL0Cycles * static_cast<float>(firstL0K) / runInfo_.baseK;
    const uint64_t coreMmads = useK256 ? work.maxK256Mmads : work.maxTileCount * mmads;
    const uint64_t coreIssues = useK256 ? work.maxK256Issues : 5UL * work.maxTileCount * mmads;
    // 2. Steady-state pipelines overlap: Cube, operand feed, vector unpack,
    //    and GM reads compete through their maximum, not their sum.
    const float cube = invariant->cubeMacCycles + coreMmads * MMAD_LAUNCH_CYCLES;
    float aivElements = static_cast<float>(work.maxWeightN) * std::max(vfK0, vfK1);
    float ndRows = 0.0F;
    if (!weightNz_) {
        // ND double buffering assigns alternating complete K stages to the
        // AIVs; four buffers split each stage along N. Count both producer
        // paths instead of interpreting an ND slice as an NZ K split.
        const float perAivN = l1BufferNum_ == DB_SIZE ? work.maxWeightN / 2.0F :
            (work.maxWeightN + work.maxTileCount * BLOCK_CUBE_SIZE) / 2.0F;
        aivElements = perAivN * Align(shape_.k, K_ALIGN_SIZE_MX_L1);
        ndRows = perAivN * stages;
        if (l1BufferNum_ == DB_SIZE) {
            aivIssue /= 2.0F;
            // A final unpaired stage can add one complete physical slice.
            aivElements += (stages % DB_SIZE) * work.maxSingleWeightN *
                           std::min(shape_.k, kL1) / 2.0F;
        }
    }
    const float aivRead = aivElements / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE +
                          ndRows * ND_WEIGHT_ROW_CYCLES;
    const float aiv = std::max({aivElements / model_.vectorElementsPerCycle,
        aivRead, aivElements / AIV_MTE3_BYTES_PER_CYCLE, aivIssue});
    // Preserve the existing generic per-step estimate, distributing it over
    // four operand descriptors and one MMAD issue. It is a ranking proxy,
    // not a claim that all five instructions have identical hardware latency.
    const float issueCost = (AIC_STEP_SCALAR_INSTRUCTIONS * SCALAR_CYCLES_PER_INSTRUCTION +
                            AIC_STEP_OTHER_ISSUES) / 5.0F;
    const float aicIssue = coreIssues * issueCost + work.maxTileCount *
        (stages + NUM_TWO * scaleWindows + 1UL);
    // Operand descriptors issue before their transfers. Treat their combined
    // pressure as an AIC feed bound, overlapped with the previous MMAD.
    const float aicFeed = aicIssue + invariant->mte1Cycles;
    // A and MX scales serialize on each AIC MTE2 pipe even when their
    // repeated reads hit L2. Aggregate bandwidth alone misses this limit.
    const float aicReadBytes = static_cast<float>(work.maxActivationM) * Align(shape_.k, K_ALIGN_SIZE_MX_L1) +
        static_cast<float>(work.maxActivationM + work.maxWeightN) * Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
    const float aicRead = aicReadBytes / AIC_ND_TO_NZ_BYTES_PER_CYCLE;
    // Strided ND output pays row initiation as well as payload service.
    const float fixpipe = invariant->fixpipeCycles + FIXPIPE_ND_ROW_CYCLES * work.maxActivationM;
    // 3. GM traffic uses packed W4; UB-to-L1 traffic above uses expanded FP8.
    //    SWAT's per-core schedule supplies repeated A/B work and tail sizes.
    const bool cached = invariant->cached;
    // A streaming B that does not fit L2 is charged to HBM on every M reuse.
    // Match the kernel's warm-cache policy, including a bounded K prefix.
    // Charging that prefix to HBM would hide extra AIC issue work behind a
    // fictitious memory bottleneck. This models repeated calls, not cold-start IO.
    RunInfo cacheInfo = runInfo_;
    if (minimumAivWork) {
        cacheInfo.tileShapeKL1 = K_ALIGN_SIZE_MX_BLOCK; // optimistic alignment for pruning
    }
    const uint32_t cachePolicy = cached ? 0U : GetWeightCachePolicy(cacheInfo);
    const float prefixBytes = cachePolicy > 1U ?
        static_cast<float>(Align(shape_.n, BLOCK_CUBE_SIZE)) * cachePolicy / INT4_PACK_NUM : 0.0F;
    const float coldReads = cached ? 0.0F : std::max(0.0F, invariant->uniqueReads + invariant->repeatedWeightReads - prefixBytes);
    const float cachedReads = cached ? invariant->reads : std::max(0.0F, invariant->reads - coldReads);
    const float stageCount = static_cast<float>(work.maxTileCount) * stages;
    const float dmaSubmissions = minimumAivWork ? 0.0F : stageCount * DMA_START_CYCLES;
    // Fixpipe shares the memory fabric with reads. The output is written once,
    // regardless of SWAT tile count; it must also satisfy the local Fixpipe rate.
    const float memory = (coldReads + invariant->outputWrites) / model_.hbmBytesPerCycle +
        cachedReads / model_.l2BytesPerCycle + dmaSubmissions;
    // 4. Completion latency may exhaust credits before throughput saturates.
    //    UB and L1 own separate resources and therefore separate depth bounds.
    auto depthBound = [&](uint64_t ubBuffers, float bandwidth, float l2Latency = L2_COMPLETION_LATENCY,
                          float hbmLatency = HBM_COMPLETION_LATENCY) {
        if (minimumAivWork) {
            return 0.0F;
        }
        const float perAivBandwidth = std::min(AIV_MTE2_BYTES_PER_CYCLE,
            (cached ? model_.l2BytesPerCycle : bandwidth) / (DB_SIZE * work.usedCores));
        const float latency = cached ? l2Latency : hbmLatency;
        // The packed input slot cannot be reused until its VF read completes.
        // Bytes determine initiation throughput; completion latency consumes
        // buffer credits even while other DMA requests remain in flight.
        // The single-row producer carries UB credits across N
        // tasks, with or without bias on the AIC consumer. The cached prefix
        // is already charged to L2 in aggregate
        // traffic; use the same byte split for UB input-credit service.
        // Keep the conservative bound on other paths: averaged cache
        // service does not model their AIC backpressure and buffer stalls.
        // When both fabrics saturate the local AIV MTE2 pipe, the correction
        // is exactly zero, preserving the validated high-bandwidth schedule.
        float cachedServiceCredit = 0.0F;
        const float perAivL2Bandwidth = std::min(AIV_MTE2_BYTES_PER_CYCLE,
            model_.l2BytesPerCycle / (DB_SIZE * work.usedCores));
        if (shape_.m == 1UL && weightNz_ && cachePolicy > 1U && perAivBandwidth < perAivL2Bandwidth) {
            const float cachedFraction = std::min(1.0F,
                static_cast<float>(cachePolicy) / Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK));
            cachedServiceCredit = aivElements / INT4_PACK_NUM * cachedFraction *
                (1.0F / perAivBandwidth - 1.0F / perAivL2Bandwidth);
        }
        const float inputCycle = stageCount * latency +
            aivElements / INT4_PACK_NUM / perAivBandwidth + aivElements / model_.vectorElementsPerCycle -
            cachedServiceCredit;
        const float outputCycle = aivElements / model_.vectorElementsPerCycle + aivElements / AIV_MTE3_BYTES_PER_CYCLE;
        // UB input/output credits cover DMA->VF and VF->MTE3 respectively.
        // L1 is released after MTE1 reads it, not after the final MMAD.
        // Operand feed includes issue and L1->L0 service; Cube backpressure
        // is already bounded separately by cube in the steady-state maximum.
        const float ubDepth = std::max(inputCycle, outputCycle) / ubBuffers;
        const float l1Depth = (aivElements / AIV_MTE3_BYTES_PER_CYCLE + aicFeed) / l1BufferNum_;
        return std::max(ubDepth, l1Depth);
    };
    // The short pipeline can keep its K slices resident while the next N
    // task fills the other accumulator. Cached compute-bound schedules can
    // also sustain this overlap. Other long-K streams retain the measured
    // conservative boundary cost; capacity alone does not establish overlap.
    const bool doubleAccumulator = weightNz_ &&
        runInfo_.baseM * runInfo_.baseN * DATA_SIZE_FP32 <= platform_.l0cSize / DB_SIZE &&
        (minimumAivWork || CeilDiv(shape_.k, kL1) <= l1BufferNum_ ||
         (cached && cube >= std::max({aicFeed, aiv, memory, aicRead})));
    // Retain fill/drain for the two accumulator slots. Discounting every
    // N boundary would incorrectly favor extra waves on short decode tasks.
    const float nTransitionCycles = doubleAccumulator ?
        work.maxTileCount * DOUBLE_ACCUMULATOR_TRANSITION_CYCLES +
            std::min(work.maxTileCount, DB_SIZE) *
                (N_TILE_TRANSITION_CYCLES - DOUBLE_ACCUMULATOR_TRANSITION_CYCLES) :
        work.maxTileCount * N_TILE_TRANSITION_CYCLES;
    const float cachedLongAStartup = !minimumAivWork && doubleAccumulator && cached &&
        stages > l1BufferNum_ ?
        std::max(0.0F, static_cast<float>(work.maxActivationM) -
            static_cast<float>(std::min(work.maxTileCount, DB_SIZE) * std::min(shape_.m, runInfo_.baseM))) *
            std::min(shape_.k, kL1) / AIC_MTE2_BYTES_PER_CYCLE *
            static_cast<float>(stages - l1BufferNum_) / stages : 0.0F;
    if (!minimumAivWork) {
        // A tile's first conversion and final UB-to-L1 copy are outside the
        // ideal steady-state throughput bound. This is a latency estimate,
        // not a claim that every Scalar instruction consumes one cycle.
        const float firstElements = static_cast<float>(work.maxWeightN) *
                                     std::min(shape_.k, runInfo_.kBubSize);
        const float firstVector = firstElements / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE +
            firstElements / model_.vectorElementsPerCycle + firstElements / AIV_MTE3_BYTES_PER_CYCLE;
        const float firstAScaleBytes = static_cast<float>(work.maxActivationM) * std::min(shape_.k, kL1) +
            static_cast<float>(work.maxActivationM + work.maxWeightN) *
                Align(std::min(shape_.k, runInfo_.tileShapeScaleKL1), K_ALIGN_SIZE_MX_L1) /
                    matmul_v4::MX_GROUP_SIZE;
        // One L0C accumulator is reused at N boundaries. Include the first
        // operand transfers, output payload and fixed transition work there.
        // Actual SWAT tail dimensions are accumulated above; baseM*tileCount
        // would overcharge the compact M-tail tasks.
        fillDrain = std::max(firstVector, firstAScaleBytes / AIC_MTE2_BYTES_PER_CYCLE) +
            firstL0Cycles + invariant->fixpipeCycles +
            nTransitionCycles + work.maxTileCount * scaleWindows * NUM_TWO * DMA_START_CYCLES;

        if (singleRowStream || doubleAccumulator || (weightNz_ && stages <= l1BufferNum_)) {
            // AIV UB/L1 credits persist across N tasks; the first converted
            // slice fills this producer stream once, not once per N task.
            // Use an actual SWAT fragment upper bound, including merged tails.
            const float firstN = static_cast<float>(work.maxSingleWeightN);
            const float firstSlice = firstN * std::min(shape_.k, runInfo_.kBubSize);
            const float vectorStartup = firstSlice / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE +
                firstSlice / model_.vectorElementsPerCycle + firstSlice / AIV_MTE3_BYTES_PER_CYCLE;
            const float firstM = std::min(shape_.m, NUM_TWO * runInfo_.baseM);
            const float aScaleStartup = firstM * std::min(shape_.k, kL1) + (firstM + firstN) *
                Align(std::min(shape_.k, runInfo_.tileShapeScaleKL1), K_ALIGN_SIZE_MX_L1) /
                    matmul_v4::MX_GROUP_SIZE;
            const float firstL0 = (Align(std::min(shape_.m, NUM_TWO * runInfo_.baseM), BLOCK_CUBE_SIZE) + firstN) *
                (std::min(Align(shape_.k, K_ALIGN_SIZE_MX_L1), firstL0K) * 1.03125F) /
                    MTE1_BYTES_PER_CYCLE;
            fillDrain = std::max(vectorStartup, aScaleStartup / AIC_MTE2_BYTES_PER_CYCLE) + firstL0;
            // Scale windows and L0C/Fixpipe boundaries still serialize the AIC
            // consumer. They may overlap independent AIV conversion/GM reads.
            // Retain the existing empirical N-transition proxy unchanged; it
            // is not measured hardware latency. Scale bytes below constrain a
            // local AIC pipe; GM traffic already contains them and is unchanged.
            const float scaleBytes = static_cast<float>(work.maxActivationM + work.maxWeightN) *
                Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
            aicBoundary = (doubleAccumulator ? 0.0F : invariant->fixpipeCycles) + scaleBytes / AIC_MTE2_BYTES_PER_CYCLE +
                nTransitionCycles + cachedLongAStartup +
                work.maxTileCount * scaleWindows * NUM_TWO * DMA_START_CYCLES;
        }
    }
    const float stageTransition = minimumAivWork ? 0.0F :
        (useK256 ? work.maxK256StageCycles : stageCount * K_STAGE_TRANSITION_CYCLES);
    // 5. Add pipeline fill/drain once per scheduled tile. These empirical
    //    issue/latency estimates rank candidates; they are not measured cycles.
    // The previous Cube may execute while the next KL handoff is issued.
    // Consider all producer resources, including the selected UB credit bound:
    // AIC feed alone cannot establish spare Cube time when AIV/GM is limiting.
    auto pipelineCycles = [&](uint64_t ubBuffers) {
        const float producer = std::max({aicFeed, aiv, memory, aicRead, fixpipe,
            depthBound(ubBuffers, model_.hbmBytesPerCycle)});
        float exposedStage = 0.0F;
        if (!minimumAivWork) {
            constexpr float PROTOCOL_FLOOR_CYCLES = 16.0F;
            const float protocol = stageCount * PROTOCOL_FLOOR_CYCLES;
            // Utilization proxy, not measured queue timing. Never remove the
            // protocol floor already retained by the N-split prefeed model.
            const float exposure = std::min(1.0F, producer / std::max(cube, 1.0F));
            exposedStage = std::max(protocol, stageTransition * exposure);
        }
        // AIC boundaries cannot overlap the same consumer's compute/feed,
        // but the independent persistent B producer can run during them.
        // Preserve the existing overlap estimate for two-accumulator paths.
        // For the serialized path retain the sum of per-fragment bottlenecks,
        // not only the maximum of per-core aggregate work on different pipes.
        const float serializedConsumer = weightNz_ && !doubleAccumulator ?
            std::max(cube, static_cast<float>(work.maxSerialCubeReadCycles)) : cube;
        const float consumer = (singleRowStream || doubleAccumulator || (weightNz_ && stages <= l1BufferNum_)) ?
            std::max(serializedConsumer, aicFeed) + aicBoundary : serializedConsumer;
        // Same-address sweeps support this small N allocation ranking term.
        // Do not extend it to wider tiles: that loses validated K64 schedules.
        // This is not an ISA latency or a cache-line-size claim.
        const float smallNStride = weightNz_ && runInfo_.baseN > BLOCK_CUBE_SIZE &&
            runInfo_.baseN < BASIC_BLOCK_SIZE_128 &&
            runInfo_.baseN % (NUM_TWO * BLOCK_CUBE_SIZE) != 0UL ? 4.0F * coreMmads : 0.0F;
        return std::max(consumer, producer) + fillDrain + exposedStage + smallNStride;
    };
    CandidateScore score;
    score.cycles = pipelineCycles(ubBufferNum_);
    if (minimumAivWork) {
        return score;
    }
    // Commands break throughput ties only. AIC has four operand loads and one
    // MMAD per L0 step; each AIV has fetch, conversion and copy-out per stage.
    score.commands = cube >= aiv ? coreIssues + work.maxTileCount * (stages + 2UL * scaleWindows + 1UL) :
        work.maxTileCount * (3UL * stages + 1UL);
    if (fourUbScore != nullptr) {
        // UB count changes credits and capacity only, not this slice's work.
        // Reuse the whole dataflow calculation for the second UB alternative.
        *fourUbScore = score;
        fourUbScore->cycles = pipelineCycles(L1_FOUR_BUFFER);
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
    // Compare feasible candidates using the same float pipeline model.
    // SearchBasicBlocks retains a separate conservative K64 path guard;
    // larger K capacity boundaries are ranked here without a command veto.
    const auto& cur = candidate.score;
    const auto& old = baseline.score;
    // Use one ordering for geometry and resource choices. A rolling percentage
    // gate makes the result depend on candidate order and can discard a more
    // balanced complete-wave tile even when its modeled cost is lower.
    const float scoreEps = std::numeric_limits<float>::epsilon() * std::max(cur.cycles, old.cycles);
    if (cur.cycles > old.cycles + scoreEps) {
        return false;
    }
    if (cur.cycles + scoreEps < old.cycles) {
        return true;
    }
    if (cur.commands != old.commands) {
        return cur.commands < old.commands;
    }
    if (candidate.work.maxTileCount != baseline.work.maxTileCount) {
        return candidate.work.maxTileCount < baseline.work.maxTileCount;
    }
    const float curTraffic = static_cast<float>(candidate.work.totalActivationM) +
                             static_cast<float>(candidate.work.totalWeightN) * 1.5F;
    const float oldTraffic = static_cast<float>(baseline.work.totalActivationM) +
                             static_cast<float>(baseline.work.totalWeightN) * 1.5F;
    if (curTraffic != oldTraffic) {
        return curTraffic < oldTraffic;
    }
    // Equal physical schedules need not reserve an oversized base tile.
    // Smaller allocation avoids needless UB/L1 strides for split tail tasks.
    const uint64_t curArea = candidate.info.baseM * candidate.info.baseN;
    const uint64_t oldArea = baseline.info.baseM * baseline.info.baseN;
    if (curArea != oldArea) {
        return curArea < oldArea;
    }
    // Equal throughput/commands: do not discard available L1 credits when
    // four UB slots can run ahead. Scale capacity and KL1 have already been
    // scored, so this only chooses extra handoff headroom at no modeled cost.
    if (candidate.ubBuffers == baseline.ubBuffers && candidate.ubBuffers == L1_FOUR_BUFFER) {
        return candidate.buffers > baseline.buffers;
    }
    return false;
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
        geometry.baseK % K_ALIGN_SIZE_MX_L1 != 0UL ||
        !IsL0Feasible(geometry.baseM, geometry.baseN, geometry.baseK)) {
        return false;
    }
    const ScoreInvariant invariant = GetScoreInvariant(work);
    for (const uint64_t buffers : {DB_SIZE, L1_FOUR_BUFFER}) {
        if (configuredL1BufferNum_ != 0UL && configuredL1BufferNum_ != buffers) {
            continue;
        }
        l1BufferNum_ = buffers;
        const uint64_t halfLimit = platform_.l1Size > L1_HALF_SIZE ?
            std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE) : 0UL;
        const uint64_t mn = geometry.baseM + geometry.baseN;
        const uint64_t resourceSteps = halfLimit / (buffers / DB_SIZE) / mn / geometry.baseK;
        const uint64_t maxStep = std::min({CeilDiv(shape_.k, geometry.baseK), resourceSteps, MAX_L1_STEPS});
        for (uint64_t step = maxStep; step > 0UL; --step) {
            runInfo_ = geometry;
            const uint64_t kl = step * geometry.baseK;
            const uint64_t factor = CalcMaxScaleFactor(step);
            if (factor == 0UL || !IsL1Feasible(kl, kl * factor)) {
                continue;
            }
            // The two AIV slices depend on KL1 and layout, not UB ring depth.
            // Solve that geometry once, then check each ring's byte capacity.
            ubBufferNum_ = DB_SIZE;
            uint64_t nUb = 0UL;
            uint64_t kUb = 0UL;
            if (!FindBubSize(std::min(shape_.n, geometry.baseN), std::min(shape_.k, kl), nUb, kUb)) {
                continue;
            }
            runInfo_.tileShapeKL1 = kl;
            runInfo_.tileShapeScaleKL1 = kl * factor;
            runInfo_.nBubSize = nUb;
            runInfo_.kBubSize = kUb;
            const bool allowTwoUb = (configuredUbBufferNum_ == 0UL || configuredUbBufferNum_ == DB_SIZE) &&
                (weightNz_ || buffers == DB_SIZE) &&
                GetBubSize(DB_SIZE, nUb, kUb) <= platform_.ubSize;
            const bool allowFourUb = (configuredUbBufferNum_ == 0UL || configuredUbBufferNum_ == L1_FOUR_BUFFER) &&
                (weightNz_ || buffers == L1_FOUR_BUFFER) &&
                GetBubSize(L1_FOUR_BUFFER, nUb, kUb) <= platform_.ubSize;
            if (!allowTwoUb && !allowFourUb) {
                continue;
            }
            // Scale capacity is only an upper bound, not necessarily the
            // best window. At a fixed number of windows the smallest factor
            // reduces first-load latency. Probe adjacent window-count changes
            // instead of enumerating every scale factor up to K/KL1.
            const uint64_t stages = CeilDiv(shape_.k, kl);
            const uint64_t minWindows = CeilDiv(stages, factor);
            std::array<uint64_t, 5> factors{factor,
                CeilDiv(stages, minWindows), CeilDiv(stages, minWindows + 1UL),
                CeilDiv(stages, minWindows + NUM_TWO), CeilDiv(stages, minWindows * NUM_TWO)};
            std::sort(factors.begin(), factors.end(), std::greater<uint64_t>());
            const auto factorEnd = std::unique(factors.begin(), factors.end());
            for (auto f = factors.begin(); f != factorEnd; ++f) {
                if (*f == 0UL || *f > factor) {
                    continue;
                }
                runInfo_.tileShapeScaleKL1 = kl * *f;
                CandidateScore fourUbScore;
                const CandidateScore twoUbScore = GetCandidateScore(work, false, allowFourUb ? &fourUbScore : nullptr, &invariant);
                for (const uint64_t ubBuffers : {DB_SIZE, L1_FOUR_BUFFER}) {
                    if (ubBuffers == DB_SIZE ? !allowTwoUb : !allowFourUb) {
                        continue;
                    }
                    const auto& score = ubBuffers == DB_SIZE ? twoUbScore : fourUbScore;
                    Candidate cur{runInfo_, work, score, buffers, true, ubBuffers};
                    if (IsBetterCandidate(cur, selected)) {
                        selected = cur;
                    }
                }
            }
        }
    }
    if (selected.valid) {
        runInfo_ = selected.info;
        l1BufferNum_ = selected.buffers;
        ubBufferNum_ = selected.ubBuffers;
    }
    return selected.valid;
}

uint64_t WeightQuantMxSwatTilingSolver::GetFeasibleBaseK(
    uint64_t baseM, uint64_t baseN, uint64_t preferredK) const
{
    const uint64_t maxK = std::min(platform_.l0aSize / DB_SIZE / baseM,
                                   platform_.l0bSize / DB_SIZE / baseN);
    uint64_t baseK = std::min(preferredK, maxK);
    baseK = FloorAlign(baseK, K_ALIGN_SIZE_MX_L1);
    return baseK != 0UL && IsL0Feasible(baseM, baseN, baseK) ? baseK : 0UL;
}

void WeightQuantMxSwatTilingSolver::CompleteGeometry(Geometry& geometry)
{
    if (geometry.work.usedCores != 0UL) {
        return;
    }
    const auto& info = geometry.info;
    RebuildBasicBlock(info.baseM, info.baseN, info.baseK);
    geometry.info = runInfo_;
    geometry.work = GetGeometryWork();
}

uint64_t WeightQuantMxSwatTilingSolver::GetPipelineCommandCount(const Candidate& candidate) const
{
    const auto& info = candidate.info;
    const uint64_t full = shape_.k / info.tileShapeKL1;
    const uint64_t tail = shape_.k % info.tileShapeKL1;
    const uint64_t fragments = full * (info.tileShapeKL1 > info.kBubSize ? NUM_TWO : 1UL) +
        (tail == 0UL ? 0UL : (tail > info.kBubSize ? NUM_TWO : 1UL));
    uint64_t aicCommands = candidate.work.maxTileCount * 5UL * CeilDiv(shape_.k, info.baseK);
    // On exact K256 decode stages v34 shares A across two N128 fragments.
    // The final SWAT split contributes at most one smaller N tile per core.
    // Count two A/scaleA loads per tile, and two B loads + one MAD per
    // N128 fragment. Charging four loads for every logical K128 step hides
    // the control-work saving of the already validated kernel specialization.
    const bool splitPath = weightNz_ && !hasBias_ && info.mBlockCnt == 1UL &&
        shape_.m <= BASIC_BLOCK_SIZE_128 &&
        shape_.n % info.baseN == 0UL && shape_.k % BASIC_BLOCK_SIZE_256 == 0UL &&
        info.baseK == BASIC_BLOCK_SIZE_128 && info.baseN % BASIC_BLOCK_SIZE_128 == 0UL &&
        info.baseN <= BASIC_BLOCK_SIZE_256 &&
        info.tileShapeKL1 == BASIC_BLOCK_SIZE_256 && info.tileShapeScaleKL1 % BASIC_BLOCK_SIZE_256 == 0UL;
    if (splitPath) {
        const uint64_t nFragments = CeilDiv(candidate.work.maxWeightN, BASIC_BLOCK_SIZE_128);
        aicCommands = (shape_.k / BASIC_BLOCK_SIZE_256) *
            (NUM_TWO * candidate.work.maxTileCount + 3UL * nFragments);
    }
    return aicCommands + candidate.work.maxTileCount * (
        CeilDiv(shape_.k, info.tileShapeKL1) + NUM_TWO * CeilDiv(shape_.k, info.tileShapeScaleKL1) +
        3UL * fragments + 1UL);
}

uint64_t WeightQuantMxSwatTilingSolver::GetMinimumPipelineCommandCount(const Geometry& geometry) const
{
    const auto& info = geometry.info;
    if (platform_.l1Size <= L1_HALF_SIZE) {
        return std::numeric_limits<uint64_t>::max();
    }
    // Called for baseK < 128: neither v34 K256 specialization applies.
    // An optimistic resource bound uses two buffers, no scale footprint and
    // a single scale window. If even it adds commands, all legal KL/UB choices
    // fail the forward-tile control-work boundary; avoid scoring them.
    const uint64_t n = Align(std::min(shape_.n, info.baseN), BLOCK_CUBE_SIZE);
    const uint64_t maxUbK = FloorAlign(platform_.ubSize / (3UL * n), K_ALIGN_SIZE_MX_L1);
    const uint64_t maxL1K = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE) /
        (info.baseM + info.baseN);
    const uint64_t kl = FloorAlign(std::min({maxL1K, NUM_TWO * maxUbK,
        MAX_L1_STEPS * info.baseK}), info.baseK);
    if (kl == 0UL) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t stages = CeilDiv(shape_.k, kl);
    const uint64_t fragments = kl > K_ALIGN_SIZE_MX_L1 ? NUM_TWO * stages - 1UL : stages;
    return geometry.work.maxTileCount * (5UL * CeilDiv(shape_.k, info.baseK) +
        stages + NUM_TWO + 3UL * fragments + 1UL);
}

std::vector<uint64_t> WeightQuantMxSwatTilingSolver::GetBaseNCandidates(uint64_t maxN) const
{
    // Every legal N16 boundary participates, including partial waves.
    // Host search time is secondary to retaining balanced device schedules.
    std::vector<uint64_t> columns;
    columns.reserve(maxN / BLOCK_CUBE_SIZE);
    for (uint64_t n = maxN; n >= BLOCK_CUBE_SIZE; n -= BLOCK_CUBE_SIZE) {
        columns.push_back(n);
    }
    return columns;
}

std::vector<WeightQuantMxSwatTilingSolver::Geometry> WeightQuantMxSwatTilingSolver::CollectBasicBlocks()
{
    // L0 copies and MMAD pad even a short logical K to a physical K64 tile.
    const uint64_t minK = K_ALIGN_SIZE_MX_L1;
    const uint64_t maxM = Align(std::min(shape_.m, platform_.l0aSize / DB_SIZE / minK), BLOCK_CUBE_SIZE);
    const uint64_t maxNByL0B = FloorAlign(std::min(Align(shape_.n, BLOCK_CUBE_SIZE),
        platform_.l0bSize / DB_SIZE / minK), BLOCK_CUBE_SIZE);
    // Cover every legal M16 and K64 boundary. This exposes reuse versus
    // per-core A traffic tradeoffs beyond the former half/quarter anchors.
    std::vector<uint64_t> rows;
    for (uint64_t m = maxM; m >= BLOCK_CUBE_SIZE; m -= BLOCK_CUBE_SIZE) {
        rows.push_back(m);
    }
    std::vector<Geometry> geometries;
    geometries.reserve(rows.size() * 32UL);
    for (auto it = rows.begin(); it != rows.end(); ++it) {
        const uint64_t m = *it;
        const uint64_t maxN = std::min(maxNByL0B,
            FloorAlign(platform_.l0cSize / DATA_SIZE_FP32 / m, BLOCK_CUBE_SIZE));
        if (maxN == 0UL) {
            continue;
        }
        const uint64_t mBlocks = CeilDiv(shape_.m, m);
        for (const uint64_t n : GetBaseNCandidates(maxN)) {
            const uint64_t nBlocks = CeilDiv(shape_.n, n);
            const uint64_t totalBlocks = mBlocks * nBlocks;
            // Bound schedule collection, not the seed's number of waves.
            if (totalBlocks > MAX_GEOMETRY_TILE_COUNT) {
                break;
            }
            const uint64_t capacityK = GetFeasibleBaseK(m, n,
                std::min(Align(shape_.k, K_ALIGN_SIZE_MX_L1), BASEK_LIMIT));
            std::vector<uint64_t> ks;
            for (uint64_t k = capacityK; k >= K_ALIGN_SIZE_MX_L1; k -= K_ALIGN_SIZE_MX_L1) {
                ks.push_back(k);
            }
            for (auto ki = ks.begin(); ki != ks.end(); ++ki) {
                if (*ki == 0UL || !IsL0Feasible(m, n, *ki)) {
                    continue;
                }
                Geometry geometry{};
                geometry.info.baseM = m;
                geometry.info.baseN = n;
                geometry.info.baseK = *ki;
                geometry.info.mBlockCnt = mBlocks;
                geometry.info.nBlockCnt = nBlocks;
                geometry.info.totalBlockCnt = totalBlocks;
                geometries.push_back(geometry);
            }
        }
    }
    return geometries;
}

void WeightQuantMxSwatTilingSolver::SearchBasicBlocks(Candidate& selected)
{
    const Candidate initial = selected;
    auto geometries = CollectBasicBlocks();
    const uint64_t forwardCommands = GetPipelineCommandCount(initial);
    // Rank complete schedules by critical-core work and total traffic.
    // Additional M passes remain eligible: they can relieve local AIC MTE2
    // pressure even if the aggregate packed-weight traffic increases.
    for (const bool adjustM : {false, true}) {
        const Geometry* previousGeometry = nullptr;
        for (auto& geometry : geometries) {
            const auto& info = geometry.info;
            if ((info.baseM != initial.info.baseM) != adjustM) {
                continue;
            }
            // Logical grid bounds do not depend on edge merging or tail splits.
            if (info.totalBlockCnt > MAX_GEOMETRY_TILE_COUNT) {
                continue;
            }
            // K candidates for one M/N are adjacent. SWAT placement, edge
            // merging and its work counts depend on M/N and logical K only;
            // changing the allocated L0 K must not repeat that traversal.
            if (previousGeometry != nullptr && previousGeometry->info.baseM == info.baseM &&
                previousGeometry->info.baseN == info.baseN) {
                const uint64_t baseK = info.baseK;
                geometry.info = previousGeometry->info;
                geometry.info.baseK = baseK;
                geometry.work = previousGeometry->work;
            } else {
                CompleteGeometry(geometry);
            }
            previousGeometry = &geometry;
            const auto& work = geometry.work;
            // K64 control-work guard retained pending device validation.
            if (info.baseK < initial.info.baseK && info.baseK < BASIC_BLOCK_SIZE_128 &&
                GetMinimumPipelineCommandCount(geometry) > forwardCommands) {
                continue;
            }
            runInfo_ = info;
            Candidate current;
            if (SelectResources(work, current) && IsBetterCandidate(current, selected)) {
                selected = current;
            }
        }
    }
    runInfo_ = selected.info;
    l1BufferNum_ = selected.buffers;
    ubBufferNum_ = selected.ubBuffers;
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
        ubBufferNum_ = configuredUbBufferNum_ == 0UL ? buffers : configuredUbBufferNum_;
        if (CalcConservativeTiling(reason)) {
            selected.info = runInfo_;
            selected.buffers = buffers;
            selected.ubBuffers = ubBufferNum_;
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
    runInfo_.baseK = K_ALIGN_SIZE_MX_L1;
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
    l1BufferNum_ = configuredL1BufferNum_ == 0UL ? DB_SIZE : configuredL1BufferNum_;
    ubBufferNum_ = configuredUbBufferNum_ == 0UL ? l1BufferNum_ : configuredUbBufferNum_;
    if (configuredUbBufferNum_ != 0UL && configuredUbBufferNum_ != DB_SIZE && configuredUbBufferNum_ != L1_FOUR_BUFFER) {
        reason = "target UB buffer count must be automatic (0), 2 or 4";
        return false;
    }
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
    // Forward solution: Cube wants a balanced L0C tile. For memory/conversion,
    // retain as many M rows as L0A allows to reuse the expanded W4 payload,
    // and use L0B capacity for contiguous N transfers. Neighbouring wave and
    // capacity boundaries are considered only after this tile is placed by SWAT.
    // baseK describes the allocated L0 tile. The kernel pads copies to K64;
    // using the logical short K here would overestimate available M/N space.
    runInfo_.baseK = Align(std::min(shape_.k, BASIC_BLOCK_SIZE_128), K_ALIGN_SIZE_MX_L1);
    const uint64_t balancedEdge = FloorAlign(static_cast<uint64_t>(std::sqrt(
        static_cast<float>(platform_.l0cSize / DATA_SIZE_FP32))), BLOCK_CUBE_SIZE);
    const uint64_t maxM = FloorAlign(platform_.l0aSize / DB_SIZE / runInfo_.baseK, BLOCK_CUBE_SIZE);
    const uint64_t preferredM = model_.bound == Bound::CUBE ? std::min(balancedEdge, maxM) : maxM;
    runInfo_.baseM = Align(std::min(shape_.m, preferredM), BLOCK_CUBE_SIZE);
    if (runInfo_.baseM == 0UL) {
        reason = "no forward tile fits L0A";
        return false;
    }
    const uint64_t maxN = FloorAlign(std::min(platform_.l0bSize / DB_SIZE / runInfo_.baseK,
        platform_.l0cSize / DATA_SIZE_FP32 / runInfo_.baseM), BLOCK_CUBE_SIZE);
    const uint64_t preferredN = model_.bound == Bound::CUBE ? std::min(balancedEdge, maxN) : maxN;
    runInfo_.baseN = Align(std::min(shape_.n, preferredN), BLOCK_CUBE_SIZE);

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
    const uint64_t biasBytes = hasBias_ ? Align(Align(runInfo_.baseN, BLOCK_CUBE_SIZE) * biasDataSize_,
                                                 L1_OPERAND_ALIGNMENT) : 0UL;
    const uint64_t dataBytes = (l1BufferNum_ / NUM_TWO) *
                               (mn * Align(kL1Size, K_ALIGN_SIZE_MX_L1) + biasBytes);
    if (dataBytes >= halfLimit || mn == 0UL) {
        return 0UL;
    }
    // Scale remains double-buffered: one scale A/B pair per fixed L1 half.
    const uint64_t scaleKCapacity = FloorAlign((halfLimit - dataBytes) * matmul_v4::MX_GROUP_SIZE / mn,
                                              K_ALIGN_SIZE_MX_L1);
    const uint64_t capacityFactor = std::min(CeilDiv(shape_.k, kL1Size), scaleKCapacity / kL1Size);
    return weightNz_ ? capacityFactor : std::min(SCALE_FACTOR_MAX, capacityFactor);
}

bool WeightQuantMxSwatTilingSolver::ValidateTilingResult() const
{
    bool hasValidTileShape = runInfo_.baseM > 0UL && runInfo_.baseN > 0UL && runInfo_.baseK > 0UL &&
                             runInfo_.baseK % K_ALIGN_SIZE_MX_L1 == 0UL && runInfo_.tileShapeKL1 > 0UL &&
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
    // Capacity includes the K64 padding performed by the device, including
    // the final short K fragment, and both ping-pong operand slots.
    const uint64_t physicalK = Align(baseK, K_ALIGN_SIZE_MX_L1);
    uint64_t a2Size = baseM * physicalK * DB_SIZE;
    uint64_t b2Size = baseN * physicalK * DB_SIZE;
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
    uint64_t biasL1Size = hasBias_ ? Align(Align(runInfo_.baseN, BLOCK_CUBE_SIZE) * biasDataSize_,
                                                 L1_OPERAND_ALIGNMENT) : 0UL;
    uint64_t buffersPerHalf = l1BufferNum_ / NUM_TWO;
    uint64_t halfL1Use = buffersPerHalf * (aL1Size + bL1Size + biasL1Size) + scaleAL1Size + scaleBL1Size;
    // Kernel buffer 1 starts at the fixed 256 KiB boundary, so the shorter physical half sets the limit.
    uint64_t halfL1Limit = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE);
    return halfL1Use <= halfL1Limit;
}

bool WeightQuantMxSwatTilingSolver::IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const
{
    return nBubSize > 0UL && kBubSize > 0UL && kBubSize % matmul_v4::K_ALIGN_SIZE_MX == 0UL &&
           GetBubSize(ubBufferNum_, nBubSize, kBubSize) <= platform_.ubSize;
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
    tilingData.ubBufferNum = static_cast<uint32_t>(ubBufferNum_);

    tilingData.weightCachePolicy = GetWeightCachePolicy(runInfo_);
}

uint32_t WeightQuantMxSwatTilingSolver::GetWeightCachePolicy(const RunInfo& info) const
{
    const bool singleMTile = info.mBlockCnt == 1UL && info.mTailTile == 1UL;
    if (weightNz_ && singleMTile && platform_.l2Size != 0UL) {
        const uint64_t packedWeightBytes =
            (Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM) * Align(shape_.n, BLOCK_CUBE_SIZE);
        const uint64_t scaleBBytes =
            (Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE) * shape_.n * DATA_SIZE_UINT8;
        const uint64_t weightWorkingSetBytes = packedWeightBytes + scaleBBytes;
        if (weightWorkingSetBytes > platform_.l2Size) {
            // Subtraction avoids overflowing 2 * l2Size.
            if (weightWorkingSetBytes - platform_.l2Size > platform_.l2Size) {
                return 1U;
            } else {
                uint64_t cacheBudget = platform_.l2Size / NUM_TWO;
                if (shape_.m == 1UL) {
                    // A single row has no M-direction weight reuse. Account
                    // for its complete A/scale/output working set before
                    // assigning the remaining L2 space to a reusable W4 prefix.
                    // The former half-L2 limit needlessly streamed more B in
                    // this path. Keep headroom for competing cache lines;
                    // fully resident and multi-row paths retain their policy.
                    // biasDataSize_ is initialized from yDtype even without bias.
                    const uint64_t otherBytes = scaleBBytes + shape_.k +
                        Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE +
                        shape_.n * biasDataSize_ * (hasBias_ ? NUM_TWO : 1UL);
                    if (otherBytes < platform_.l2Size) {
                        const uint64_t available = platform_.l2Size - otherBytes;
                        cacheBudget = available - CeilDiv(available, M1_L2_HEADROOM_DIVISOR);
                    }
                }
                // Keep complete KL1 stages cacheable. A half-stage boundary
                // can favor just one AIV, while AIC readiness waits for both.
                const uint64_t packedBytesPerK = Align(shape_.n, BLOCK_CUBE_SIZE) / INT4_PACK_NUM;
                const uint64_t cachedK = FloorAlign(cacheBudget / packedBytesPerK,
                                                    info.tileShapeKL1);
                if (info.tileShapeKL1 % K_ALIGN_SIZE_MX_BLOCK == 0UL &&
                    cachedK != 0UL && cachedK < shape_.k) {
                    return static_cast<uint32_t>(cachedK);
                }
                // Retain normal caching if a complete K32-aligned KL1 cannot fit.
            }
        }
    }
    return 0U;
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
