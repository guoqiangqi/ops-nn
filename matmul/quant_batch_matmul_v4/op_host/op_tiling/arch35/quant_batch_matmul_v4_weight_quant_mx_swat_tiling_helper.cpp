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
 * \file quant_batch_matmul_v4_weight_quant_mx_swat_tiling_helper.cpp
 * \brief Dataflow estimates and candidate search for MXA8W4 SWAT tiling.
 */

#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_helper.h"
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include "quant_batch_matmul_v4_tiling.h"

namespace {
using namespace optiling::weight_quant_mx_swat;
constexpr uint64_t MAX_L1_STEPS = 8UL;
constexpr uint64_t MAX_GEOMETRY_TILE_COUNT = 4096UL;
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

} // namespace

namespace optiling {

bool WeightQuantMxSwatTilingHelper::SelectTiling(std::string& reason)
{
    const auto& shape = solver_.shape_;
    auto& runInfo = solver_.runInfo_;
    // 1. Model -> forward tile -> SWAT placement.
    InitDataflowModel();
    Candidate selected;
    const bool foundBasicBlock = CalcBasicBlock(reason);
    if (foundBasicBlock) {
        solver_.OptimizeEdgeBasicBlock();
        solver_.CalcTailBasicBlock();
        const bool searchNdDecode = !solver_.weightNz_ && shape.m <= BASIC_BLOCK_SIZE_256;
        const bool searchGeometry = (solver_.weightNz_ || searchNdDecode) &&
                                    runInfo.totalBlockCnt <= MAX_GEOMETRY_TILE_COUNT;
        // 2. Establish a feasible resource configuration before widening the search.
        if (searchGeometry) {
            if (SelectResources(GetGeometryWork(), selected)) {
                SearchBasicBlocks(selected);
            }
        } else if (solver_.CalcPathSpecificL1(reason) && solver_.ValidateTilingResult()) {
            // Preserve the established ND and large-grid path without
            // collecting work proportional to the number of logical tiles.
            selected.info = runInfo;
            selected.buffers = solver_.l1BufferNum_;
            selected.ubBuffers = solver_.ubBufferNum_;
            selected.valid = true;
        }
    }
    // 3. Commit one result; fallback uses the same physical capacity rules.
    if (!selected.valid && !SolveFallback(selected, reason)) {
        reason = "no feasible SWAT tiling for the available L0/L1/UB resources";
        return false;
    }
    runInfo = selected.info;
    solver_.l1BufferNum_ = selected.buffers;
    solver_.ubBufferNum_ = selected.ubBuffers;
    return true;
}

void WeightQuantMxSwatTilingHelper::InitDataflowModel()
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    // Platform rates are bytes/core/cycle in the SDK, accumulated over AICs.
    // The generic fallback matches the platform reader, without inferring a SKU.
    model_.hbmBytesPerCycle = platform.hbmBytesPerCycle > 0.0F ?
        static_cast<float>(platform.hbmBytesPerCycle) : platform.aicNum * 31.0F;
    model_.l2BytesPerCycle = platform.l2BytesPerCycle > 0.0F ?
        static_cast<float>(platform.l2BytesPerCycle) : platform.aicNum * 100.0F;
    const float coreGHz = platform.coreFreqGHz > 0.0F ? static_cast<float>(platform.coreFreqGHz) : 1.65F;
    const float vectorGHz = platform.vectorFreqGHz > 0.0F ? static_cast<float>(platform.vectorFreqGHz) : coreGHz;
    model_.vectorElementsPerCycle = VF_ELEMENTS_PER_CYCLE * vectorGHz / coreGHz;
    const float k = Align(shape.k, K_ALIGN_SIZE_MX_L1);
    const float cores = platform.aicNum;
    // W4 is packed in GM (1/2 byte), expanded to FP8 in UB/L1 (1 byte).
    // MX adds one scale byte per 32 elements; two AIVs share each AIC's B.
    const float reads = k * (shape.m * 1.03125F + shape.n * 0.53125F);
    const float memory = reads / (InputsFitL2() ? model_.l2BytesPerCycle : model_.hbmBytesPerCycle);
    const float conversion = k * shape.n / (cores * NUM_TWO * model_.vectorElementsPerCycle);
    const float cube = k * shape.m * shape.n / (cores * CUBE_MACS_PER_CYCLE);
    model_.bound = cube >= std::max(memory, conversion) ? Bound::CUBE :
        (memory >= conversion ? Bound::MEMORY : Bound::CONVERSION);
}

bool WeightQuantMxSwatTilingHelper::InputsFitL2() const
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    const uint64_t bBytes = Align(shape.n, BLOCK_CUBE_SIZE) *
        (Align(shape.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
         Align(shape.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    const uint64_t aBytes = shape.m * shape.k;
    const uint64_t aScaleBytes = shape.m * (Align(shape.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    // Subtractions keep the capacity check safe for very large input shapes.
    return bBytes <= platform.l2Size && aBytes <= platform.l2Size - bBytes &&
           aScaleBytes <= platform.l2Size - bBytes - aBytes;
}

bool WeightQuantMxSwatTilingHelper::CalcBasicBlock(std::string& reason)
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    auto& runInfo = solver_.runInfo_;
    // Forward solution: Cube wants a balanced L0C tile. For memory/conversion,
    // retain as many M rows as L0A allows to reuse the expanded W4 payload,
    // and use L0B capacity for contiguous N transfers. Neighbouring wave and
    // capacity boundaries are considered only after this tile is placed by SWAT.
    // baseK describes the allocated L0 tile. The kernel pads copies to K64;
    // using the logical short K here would overestimate available M/N space.
    runInfo.baseK = Align(std::min(shape.k, BASIC_BLOCK_SIZE_128), K_ALIGN_SIZE_MX_L1);
    const uint64_t balancedEdge = FloorAlign(static_cast<uint64_t>(std::sqrt(
        static_cast<float>(platform.l0cSize / DATA_SIZE_FP32))), BLOCK_CUBE_SIZE);
    const uint64_t maxM = FloorAlign(platform.l0aSize / DB_SIZE / runInfo.baseK, BLOCK_CUBE_SIZE);
    const uint64_t preferredM = model_.bound == Bound::CUBE ? std::min(balancedEdge, maxM) : maxM;
    runInfo.baseM = Align(std::min(shape.m, preferredM), BLOCK_CUBE_SIZE);
    if (runInfo.baseM == 0UL) {
        reason = "no forward tile fits L0A";
        return false;
    }
    const uint64_t maxN = FloorAlign(std::min(platform.l0bSize / DB_SIZE / runInfo.baseK,
        platform.l0cSize / DATA_SIZE_FP32 / runInfo.baseM), BLOCK_CUBE_SIZE);
    const uint64_t preferredN = model_.bound == Bound::CUBE ? std::min(balancedEdge, maxN) : maxN;
    runInfo.baseN = Align(std::min(shape.n, preferredN), BLOCK_CUBE_SIZE);

    uint64_t blockNum = CeilDiv(shape.m, runInfo.baseM) * CeilDiv(shape.n, runInfo.baseN);
    if (blockNum < platform.aicNum) {
        solver_.AdjustBasicBlock();
    }

    if (runInfo.baseM == 0UL || runInfo.baseN == 0UL || runInfo.baseK == 0UL) {
        reason = "baseM, baseN, and baseK must be non-zero";
        return false;
    }
    if (!solver_.IsL0Feasible(runInfo.baseM, runInfo.baseN, runInfo.baseK)) {
        reason = "base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    runInfo.mBlockCnt = CeilDiv(shape.m, runInfo.baseM);
    runInfo.nBlockCnt = CeilDiv(shape.n, runInfo.baseN);
    runInfo.totalBlockCnt = runInfo.mBlockCnt * runInfo.nBlockCnt;
    runInfo.tailBlockCnt = runInfo.totalBlockCnt % platform.aicNum;
    runInfo.mTailSize = shape.m - (runInfo.mBlockCnt - 1UL) * runInfo.baseM;
    runInfo.nTailSize = shape.n - (runInfo.nBlockCnt - 1UL) * runInfo.baseN;
    return true;
}

WeightQuantMxSwatTilingHelper::GeometryWork WeightQuantMxSwatTilingHelper::GetGeometryWork() const
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    const auto& runInfo = solver_.runInfo_;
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
    const uint64_t logicalTailStart = runInfo.totalBlockCnt / platform.aicNum * platform.aicNum;
    std::array<TailTile, 64UL> tailStorage{};
    std::vector<TailTile> largeTail;
    const uint64_t tailCount = runInfo.totalBlockCnt - logicalTailStart;
    if (tailCount > tailStorage.size()) {
        largeTail.resize(tailCount);
    }
    TailTile* tail = tailCount > tailStorage.size() ? largeTail.data() : tailStorage.data();
    uint64_t compactTailTiles = 0UL;
    uint64_t mSplit = runInfo.mTailTile;
    uint64_t nSplit = runInfo.nTailTile;
    for (uint64_t i = 0UL; i < tailCount; ++i) {
        uint64_t mi = 0UL;
        uint64_t ni = 0UL;
        solver_.GetLogicalTileCoord(logicalTailStart + i, mi, ni);
        tail[i] = {solver_.GetSingleCoreM(mi), solver_.GetSingleCoreN(ni)};
        compactTailTiles += solver_.CalcValidSplitCount(tail[i].m, tail[i].n, mSplit, nSplit);
    }
    const uint64_t cores = runInfo.totalBlockCnt >= platform.aicNum ? platform.aicNum : compactTailTiles;
    const uint64_t fullTiles = runInfo.totalBlockCnt / cores * cores;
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
        const double alignedK = static_cast<double>(Align(shape.k, K_ALIGN_SIZE_MX_L1));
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
            if (!solver_.hasBias_ && n == BASIC_BLOCK_SIZE_256 && shape.k % BASIC_BLOCK_SIZE_256 == 0UL) {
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
    for (const uint64_t count : {runInfo.nBlockCnt - runInfo.nBaseTailSplitCnt,
                                runInfo.nBaseTailSplitCnt - 1UL, 1UL}) {
        if (count == 0UL) {
            continue;
        }
        const uint64_t n = solver_.GetSingleCoreN(nStart);
        if (segmentCount != 0UL && segments[segmentCount - 1UL].n == n) {
            segments[segmentCount - 1UL].count += count;
        } else {
            segments[segmentCount++] = {count, n};
        }
        nStart += count;
    }
    const uint64_t windowM = std::min(TAIL_WINDOW_LEN, runInfo.mBlockCnt);
    const uint64_t mainWindows = runInfo.mBlockCnt / windowM - 1UL;
    const uint64_t lastWindowM = runInfo.mBlockCnt - mainWindows * windowM;
    for (uint64_t window = 0UL; window <= mainWindows && scheduled < fullTiles; ++window) {
        const uint64_t rows = window < mainWindows ? windowM : lastWindowM;
        std::array<uint64_t, TAIL_WINDOW_LEN * 2UL - 1UL> ms{};
        bool uniform = true;
        for (uint64_t row = 0UL; row < rows; ++row) {
            ms[row] = solver_.GetSingleCoreM(window * windowM + row);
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
    for (uint64_t i = fullTiles; i < runInfo.totalBlockCnt; ++i) {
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
        const uint64_t genericMmads = core.tileCount * CeilDiv(shape.k, BASIC_BLOCK_SIZE_128);
        const uint64_t fullK256 = shape.k / BASIC_BLOCK_SIZE_256;
        // Merge replaces ten generic load/MMAD issues by five. N-split
        // shares A/scaleA descriptors: ten issues become eight, payload unchanged.
        result.maxK256Mmads = std::max(result.maxK256Mmads, genericMmads - core.mergeTiles * fullK256);
        result.maxK256Issues = std::max(result.maxK256Issues,
            5UL * genericMmads - (5UL * core.mergeTiles + 2UL * core.splitTiles) * fullK256);
        result.maxK256StageCycles = std::max(result.maxK256StageCycles,
            core.tileCount * CeilDiv(shape.k, BASIC_BLOCK_SIZE_256) * K_STAGE_TRANSITION_CYCLES -
            fullK256 * core.splitPrefeedOverlap);
    }
    return result;
}

WeightQuantMxSwatTilingHelper::ScoreInvariant WeightQuantMxSwatTilingHelper::GetScoreInvariant(
    const GeometryWork& work) const
{
    const auto& shape = solver_.shape_;
    const auto& runInfo = solver_.runInfo_;
    const float reads = static_cast<float>(work.totalActivationM) * shape.k +
        static_cast<float>(work.totalWeightN) * Align(shape.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
        static_cast<float>(work.totalActivationM + work.totalWeightN) *
            Align(shape.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
    const float uniqueReads = static_cast<float>(shape.m) * shape.k +
        static_cast<float>(Align(shape.n, BLOCK_CUBE_SIZE)) * Align(shape.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM +
        static_cast<float>(shape.m + Align(shape.n, BLOCK_CUBE_SIZE)) *
            Align(shape.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
    const bool cached = InputsFitL2();
    const float repeatedWeightReads = std::max(0.0F, static_cast<float>(work.totalWeightN) - Align(shape.n, BLOCK_CUBE_SIZE)) *
        (Align(shape.k, K_ALIGN_SIZE_MX_BLOCK) / static_cast<float>(INT4_PACK_NUM) +
         Align(shape.k, K_ALIGN_SIZE_MX_L1) / static_cast<float>(matmul_v4::MX_GROUP_SIZE));
    const float mte1Bytes = static_cast<float>(work.maxL0OperandMN) *
        (Align(shape.k, K_ALIGN_SIZE_MX_L1) + Align(shape.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE);
    const float firstL0Bytes = static_cast<float>(work.maxL0OperandMN) *
            (std::min(Align(shape.k, K_ALIGN_SIZE_MX_L1), runInfo.baseK) * 1.03125F);
    const float outputBytes = static_cast<float>(work.maxMNArea) * 2.0F;
    const float cubeMacCycles = static_cast<float>(work.maxMNArea) * Align(shape.k, K_ALIGN_SIZE_MX_L1) /
        CUBE_MACS_PER_CYCLE;
    const float outputWrites = static_cast<float>(shape.m) * shape.n * 2.0F;
    return {cubeMacCycles, mte1Bytes / MTE1_BYTES_PER_CYCLE,
        firstL0Bytes / MTE1_BYTES_PER_CYCLE, outputBytes / FIXPIPE_BYTES_PER_CYCLE,
        reads, uniqueReads, repeatedWeightReads, outputWrites, cached};
}

WeightQuantMxSwatTilingHelper::CandidateScore WeightQuantMxSwatTilingHelper::GetCandidateScore(
    const GeometryWork& work, bool minimumAivWork, CandidateScore* fourUbScore,
    const ScoreInvariant* invariant) const
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    const auto& runInfo = solver_.runInfo_;
    ScoreInvariant local{};
    if (invariant == nullptr) {
        local = GetScoreInvariant(work);
        invariant = &local;
    }
    // 1. Recover the two AIV slices from the actual KL1/UB tile, including
    //    K32 padding and an empty second slice on a short final stage.
    uint64_t vfK0 = Align(CeilDiv(shape.k, DB_SIZE), K_ALIGN_SIZE_MX_BLOCK);
    uint64_t vfK1 = vfK0;
    const uint64_t kL1 = runInfo.tileShapeKL1;
    const uint64_t mmads = CeilDiv(shape.k, runInfo.baseK);
    uint64_t stages = 1UL;
    uint64_t scaleWindows = 1UL;
    float aivIssue = 0.0F;
    float fillDrain = 0.0F;
    float aicBoundary = 0.0F;
    const bool singleRowStream = shape.m == 1UL && solver_.weightNz_ && !solver_.hasBias_ && !InputsFitL2();
    if (!minimumAivWork) {
        const uint64_t full = shape.k / kL1;
        const uint64_t tail = shape.k % kL1;
        const uint64_t first = std::min(kL1, runInfo.kBubSize);
        const uint64_t second = kL1 - first;
        const uint64_t firstTail = std::min(tail, runInfo.kBubSize);
        const uint64_t secondTail = tail - firstTail;
        vfK0 = full * Align(first, K_ALIGN_SIZE_MX_BLOCK) + Align(firstTail, K_ALIGN_SIZE_MX_BLOCK);
        vfK1 = full * Align(second, K_ALIGN_SIZE_MX_BLOCK) + Align(secondTail, K_ALIGN_SIZE_MX_BLOCK);
        stages = full + (tail != 0UL);
        scaleWindows = CeilDiv(shape.k, runInfo.tileShapeScaleKL1);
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
    const bool useK256 = solver_.weightNz_ && runInfo.baseK == BASIC_BLOCK_SIZE_128 &&
        (minimumAivWork || (kL1 == BASIC_BLOCK_SIZE_256 &&
         runInfo.tileShapeScaleKL1 >= BASIC_BLOCK_SIZE_256 &&
         runInfo.tileShapeScaleKL1 % BASIC_BLOCK_SIZE_256 == 0UL));
    // A merged first step transfers K256 operands before its first MMAD.
    // Use that physical startup payload when every actual N fragment fits
    // the generic merge path; baseK remains K128 only for tail scheduling.
    const uint64_t firstL0K = useK256 && shape.k >= BASIC_BLOCK_SIZE_256 &&
        work.maxSingleActivationM <= BASIC_BLOCK_SIZE_128 && work.maxSingleWeightN <= BASIC_BLOCK_SIZE_128 ?
        BASIC_BLOCK_SIZE_256 : runInfo.baseK;
    const float firstL0Cycles = invariant->firstL0Cycles * static_cast<float>(firstL0K) / runInfo.baseK;
    const uint64_t coreMmads = useK256 ? work.maxK256Mmads : work.maxTileCount * mmads;
    const uint64_t coreIssues = useK256 ? work.maxK256Issues : 5UL * work.maxTileCount * mmads;
    // 2. Steady-state pipelines overlap: Cube, operand feed, vector unpack,
    //    and GM reads compete through their maximum, not their sum.
    const float cube = invariant->cubeMacCycles + coreMmads * MMAD_LAUNCH_CYCLES;
    float aivElements = static_cast<float>(work.maxWeightN) * std::max(vfK0, vfK1);
    float ndRows = 0.0F;
    if (!solver_.weightNz_) {
        // ND double buffering assigns alternating complete K stages to the
        // AIVs; four buffers split each stage along N. Count both producer
        // paths instead of interpreting an ND slice as an NZ K split.
        const float perAivN = solver_.l1BufferNum_ == DB_SIZE ? work.maxWeightN / 2.0F :
            (work.maxWeightN + work.maxTileCount * BLOCK_CUBE_SIZE) / 2.0F;
        aivElements = perAivN * Align(shape.k, K_ALIGN_SIZE_MX_L1);
        ndRows = perAivN * stages;
        if (solver_.l1BufferNum_ == DB_SIZE) {
            aivIssue /= 2.0F;
            // A final unpaired stage can add one complete physical slice.
            aivElements += (stages % DB_SIZE) * work.maxSingleWeightN *
                           std::min(shape.k, kL1) / 2.0F;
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
    const float aicReadBytes = static_cast<float>(work.maxActivationM) * Align(shape.k, K_ALIGN_SIZE_MX_L1) +
        static_cast<float>(work.maxActivationM + work.maxWeightN) * Align(shape.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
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
    RunInfo cacheInfo = runInfo;
    if (minimumAivWork) {
        cacheInfo.tileShapeKL1 = K_ALIGN_SIZE_MX_BLOCK; // optimistic alignment for pruning
    }
    const uint32_t cachePolicy = cached ? 0U : solver_.GetWeightCachePolicy(cacheInfo);
    const float prefixBytes = cachePolicy > 1U ?
        static_cast<float>(Align(shape.n, BLOCK_CUBE_SIZE)) * cachePolicy / INT4_PACK_NUM : 0.0F;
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
        // The single-row streaming model carries producer credits across N
        // tasks. Its cached prefix is already charged to L2 in aggregate
        // traffic; use the same byte split for UB input-credit service.
        // Keep the conservative bound on other paths: averaged cache
        // service does not model their AIC backpressure and buffer stalls.
        // When both fabrics saturate the local AIV MTE2 pipe, the correction
        // is exactly zero, preserving the validated high-bandwidth schedule.
        float cachedServiceCredit = 0.0F;
        const float perAivL2Bandwidth = std::min(AIV_MTE2_BYTES_PER_CYCLE,
            model_.l2BytesPerCycle / (DB_SIZE * work.usedCores));
        if (singleRowStream && cachePolicy > 1U && perAivBandwidth < perAivL2Bandwidth) {
            const float cachedFraction = std::min(1.0F,
                static_cast<float>(cachePolicy) / Align(shape.k, K_ALIGN_SIZE_MX_BLOCK));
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
        const float l1Depth = (aivElements / AIV_MTE3_BYTES_PER_CYCLE + aicFeed) / solver_.l1BufferNum_;
        return std::max(ubDepth, l1Depth);
    };
    // The short pipeline can keep its K slices resident while the next N
    // task fills the other accumulator. Cached compute-bound schedules can
    // also sustain this overlap. Other long-K streams retain the measured
    // conservative boundary cost; capacity alone does not establish overlap.
    const bool doubleAccumulator = solver_.weightNz_ &&
        runInfo.baseM * runInfo.baseN * DATA_SIZE_FP32 <= platform.l0cSize / DB_SIZE &&
        (minimumAivWork || CeilDiv(shape.k, kL1) <= solver_.l1BufferNum_ ||
         (cached && cube >= std::max({aicFeed, aiv, memory, aicRead})));
    // Retain fill/drain for the two accumulator slots. Discounting every
    // N boundary would incorrectly favor extra waves on short decode tasks.
    const float nTransitionCycles = doubleAccumulator ?
        work.maxTileCount * DOUBLE_ACCUMULATOR_TRANSITION_CYCLES +
            std::min(work.maxTileCount, DB_SIZE) *
                (N_TILE_TRANSITION_CYCLES - DOUBLE_ACCUMULATOR_TRANSITION_CYCLES) :
        work.maxTileCount * N_TILE_TRANSITION_CYCLES;
    const float cachedLongAStartup = !minimumAivWork && doubleAccumulator && cached &&
        stages > solver_.l1BufferNum_ ?
        std::max(0.0F, static_cast<float>(work.maxActivationM) -
            static_cast<float>(std::min(work.maxTileCount, DB_SIZE) * std::min(shape.m, runInfo.baseM))) *
            std::min(shape.k, kL1) / AIC_MTE2_BYTES_PER_CYCLE *
            static_cast<float>(stages - solver_.l1BufferNum_) / stages : 0.0F;
    if (!minimumAivWork) {
        // A tile's first conversion and final UB-to-L1 copy are outside the
        // ideal steady-state throughput bound. This is a latency estimate,
        // not a claim that every Scalar instruction consumes one cycle.
        const float firstElements = static_cast<float>(work.maxWeightN) *
                                     std::min(shape.k, runInfo.kBubSize);
        const float firstVector = firstElements / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE +
            firstElements / model_.vectorElementsPerCycle + firstElements / AIV_MTE3_BYTES_PER_CYCLE;
        const float firstAScaleBytes = static_cast<float>(work.maxActivationM) * std::min(shape.k, kL1) +
            static_cast<float>(work.maxActivationM + work.maxWeightN) *
                Align(std::min(shape.k, runInfo.tileShapeScaleKL1), K_ALIGN_SIZE_MX_L1) /
                    matmul_v4::MX_GROUP_SIZE;
        // One L0C accumulator is reused at N boundaries. Include the first
        // operand transfers, output payload and fixed transition work there.
        // Actual SWAT tail dimensions are accumulated above; baseM*tileCount
        // would overcharge the compact M-tail tasks.
        fillDrain = std::max(firstVector, firstAScaleBytes / AIC_MTE2_BYTES_PER_CYCLE) +
            firstL0Cycles + invariant->fixpipeCycles +
            nTransitionCycles + work.maxTileCount * scaleWindows * NUM_TWO * DMA_START_CYCLES;

        if (singleRowStream || doubleAccumulator || (solver_.weightNz_ && stages <= solver_.l1BufferNum_)) {
            // AIV UB/L1 credits persist across N tasks; the first converted
            // slice fills this producer stream once, not once per N task.
            // Use an actual SWAT fragment upper bound, including merged tails.
            const float firstN = static_cast<float>(work.maxSingleWeightN);
            const float firstSlice = firstN * std::min(shape.k, runInfo.kBubSize);
            const float vectorStartup = firstSlice / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE +
                firstSlice / model_.vectorElementsPerCycle + firstSlice / AIV_MTE3_BYTES_PER_CYCLE;
            const float firstM = std::min(shape.m, NUM_TWO * runInfo.baseM);
            const float aScaleStartup = firstM * std::min(shape.k, kL1) + (firstM + firstN) *
                Align(std::min(shape.k, runInfo.tileShapeScaleKL1), K_ALIGN_SIZE_MX_L1) /
                    matmul_v4::MX_GROUP_SIZE;
            const float firstL0 = (Align(std::min(shape.m, NUM_TWO * runInfo.baseM), BLOCK_CUBE_SIZE) + firstN) *
                (std::min(Align(shape.k, K_ALIGN_SIZE_MX_L1), firstL0K) * 1.03125F) /
                    MTE1_BYTES_PER_CYCLE;
            fillDrain = std::max(vectorStartup, aScaleStartup / AIC_MTE2_BYTES_PER_CYCLE) + firstL0;
            // Scale windows and L0C/Fixpipe boundaries still serialize the AIC
            // consumer. They may overlap independent AIV conversion/GM reads.
            // Retain the existing empirical N-transition proxy unchanged; it
            // is not measured hardware latency. Scale bytes below constrain a
            // local AIC pipe; GM traffic already contains them and is unchanged.
            const float scaleBytes = static_cast<float>(work.maxActivationM + work.maxWeightN) *
                Align(shape.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
            aicBoundary = (doubleAccumulator ? 0.0F : invariant->fixpipeCycles) + scaleBytes / AIC_MTE2_BYTES_PER_CYCLE +
                nTransitionCycles + cachedLongAStartup +
                work.maxTileCount * scaleWindows * NUM_TWO * DMA_START_CYCLES;
        }
    }
    const float stageTransition = minimumAivWork ? 0.0F :
        (useK256 ? work.maxK256StageCycles : stageCount * K_STAGE_TRANSITION_CYCLES);
    // 5. Combine critical-path service and the applicable startup/boundary costs. These empirical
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
        const float serializedConsumer = solver_.weightNz_ && !doubleAccumulator ?
            std::max(cube, static_cast<float>(work.maxSerialCubeReadCycles)) : cube;
        const float consumer = (singleRowStream || doubleAccumulator || (solver_.weightNz_ && stages <= solver_.l1BufferNum_)) ?
            std::max(serializedConsumer, aicFeed) + aicBoundary : serializedConsumer;
        // Same-address sweeps support this small N allocation ranking term.
        // Do not extend it to wider tiles: that loses validated K64 schedules.
        // This is not an ISA latency or a cache-line-size claim.
        const float smallNStride = solver_.weightNz_ && runInfo.baseN > BLOCK_CUBE_SIZE &&
            runInfo.baseN < BASIC_BLOCK_SIZE_128 &&
            runInfo.baseN % (NUM_TWO * BLOCK_CUBE_SIZE) != 0UL ? 4.0F * coreMmads : 0.0F;
        return std::max(consumer, producer) + fillDrain + exposedStage + smallNStride;
    };
    CandidateScore score;
    score.cycles = pipelineCycles(solver_.ubBufferNum_);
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

bool WeightQuantMxSwatTilingHelper::IsBetterCandidate(const Candidate& candidate, const Candidate& baseline) const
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

bool WeightQuantMxSwatTilingHelper::SelectResources(const GeometryWork& work, Candidate& selected)
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    auto& runInfo = solver_.runInfo_;
    const RunInfo geometry = runInfo;
    selected = {};
    // Geometry is invariant through this KL/buffer loop. FindBubSize below
    // already produces the exact expected UB values; each scale factor is
    // positive and L1-validated before scoring. Avoid recomputing those same
    // checks through ValidateTilingResult for every resource candidate.
    if (geometry.baseM == 0UL || geometry.baseN == 0UL || geometry.baseK == 0UL ||
        geometry.baseK % K_ALIGN_SIZE_MX_L1 != 0UL ||
        !solver_.IsL0Feasible(geometry.baseM, geometry.baseN, geometry.baseK)) {
        return false;
    }
    const ScoreInvariant invariant = GetScoreInvariant(work);
    for (const uint64_t buffers : {DB_SIZE, L1_FOUR_BUFFER}) {
        if (solver_.configuredL1BufferNum_ != 0UL && solver_.configuredL1BufferNum_ != buffers) {
            continue;
        }
        solver_.l1BufferNum_ = buffers;
        const uint64_t halfLimit = platform.l1Size > L1_HALF_SIZE ?
            std::min(L1_HALF_SIZE, platform.l1Size - L1_HALF_SIZE) : 0UL;
        const uint64_t mn = geometry.baseM + geometry.baseN;
        const uint64_t resourceSteps = halfLimit / (buffers / DB_SIZE) / mn / geometry.baseK;
        const uint64_t maxStep = std::min({CeilDiv(shape.k, geometry.baseK), resourceSteps, MAX_L1_STEPS});
        for (uint64_t step = maxStep; step > 0UL; --step) {
            runInfo = geometry;
            const uint64_t kl = step * geometry.baseK;
            const uint64_t factor = solver_.CalcMaxScaleFactor(step);
            if (factor == 0UL || !solver_.IsL1Feasible(kl, kl * factor)) {
                continue;
            }
            // The two AIV slices depend on KL1 and layout, not UB ring depth.
            // Solve that geometry once, then check each ring's byte capacity.
            solver_.ubBufferNum_ = DB_SIZE;
            uint64_t nUb = 0UL;
            uint64_t kUb = 0UL;
            if (!solver_.FindBubSize(std::min(shape.n, geometry.baseN), std::min(shape.k, kl), nUb, kUb)) {
                continue;
            }
            runInfo.tileShapeKL1 = kl;
            runInfo.tileShapeScaleKL1 = kl * factor;
            runInfo.nBubSize = nUb;
            runInfo.kBubSize = kUb;
            const bool allowTwoUb = (solver_.configuredUbBufferNum_ == 0UL || solver_.configuredUbBufferNum_ == DB_SIZE) &&
                (solver_.weightNz_ || buffers == DB_SIZE) &&
                solver_.GetBubSize(DB_SIZE, nUb, kUb) <= platform.ubSize;
            const bool allowFourUb = (solver_.configuredUbBufferNum_ == 0UL || solver_.configuredUbBufferNum_ == L1_FOUR_BUFFER) &&
                (solver_.weightNz_ || buffers == L1_FOUR_BUFFER) &&
                solver_.GetBubSize(L1_FOUR_BUFFER, nUb, kUb) <= platform.ubSize;
            if (!allowTwoUb && !allowFourUb) {
                continue;
            }
            // Scale capacity is only an upper bound, not necessarily the
            // best window. At a fixed number of windows the smallest factor
            // reduces first-load latency. Probe adjacent window-count changes
            // instead of enumerating every scale factor up to K/KL1.
            const uint64_t stages = CeilDiv(shape.k, kl);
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
                runInfo.tileShapeScaleKL1 = kl * *f;
                CandidateScore fourUbScore;
                const CandidateScore twoUbScore =
                    GetCandidateScore(work, false, allowFourUb ? &fourUbScore : nullptr, &invariant);
                for (const uint64_t ubBuffers : {DB_SIZE, L1_FOUR_BUFFER}) {
                    if (ubBuffers == DB_SIZE ? !allowTwoUb : !allowFourUb) {
                        continue;
                    }
                    const auto& score = ubBuffers == DB_SIZE ? twoUbScore : fourUbScore;
                    Candidate cur{runInfo, work, score, buffers, true, ubBuffers};
                    if (IsBetterCandidate(cur, selected)) {
                        selected = cur;
                    }
                }
            }
        }
    }
    if (selected.valid) {
        runInfo = selected.info;
        solver_.l1BufferNum_ = selected.buffers;
        solver_.ubBufferNum_ = selected.ubBuffers;
    }
    return selected.valid;
}

uint64_t WeightQuantMxSwatTilingHelper::GetFeasibleBaseK(
    uint64_t baseM, uint64_t baseN, uint64_t preferredK) const
{
    const auto& platform = solver_.platform_;
    const uint64_t maxK = std::min(platform.l0aSize / DB_SIZE / baseM,
                                   platform.l0bSize / DB_SIZE / baseN);
    uint64_t baseK = std::min(preferredK, maxK);
    baseK = FloorAlign(baseK, K_ALIGN_SIZE_MX_L1);
    return baseK != 0UL && solver_.IsL0Feasible(baseM, baseN, baseK) ? baseK : 0UL;
}

void WeightQuantMxSwatTilingHelper::CompleteGeometry(Geometry& geometry)
{
    const auto& runInfo = solver_.runInfo_;
    if (geometry.work.usedCores != 0UL) {
        return;
    }
    const auto& info = geometry.info;
    solver_.RebuildBasicBlock(info.baseM, info.baseN, info.baseK);
    geometry.info = runInfo;
    geometry.work = GetGeometryWork();
}

uint64_t WeightQuantMxSwatTilingHelper::GetPipelineCommandCount(const Candidate& candidate) const
{
    const auto& shape = solver_.shape_;
    const auto& info = candidate.info;
    const uint64_t full = shape.k / info.tileShapeKL1;
    const uint64_t tail = shape.k % info.tileShapeKL1;
    const uint64_t fragments = full * (info.tileShapeKL1 > info.kBubSize ? NUM_TWO : 1UL) +
        (tail == 0UL ? 0UL : (tail > info.kBubSize ? NUM_TWO : 1UL));
    uint64_t aicCommands = candidate.work.maxTileCount * 5UL * CeilDiv(shape.k, info.baseK);
    // On exact K256 decode stages v34 shares A across two N128 fragments.
    // The final SWAT split contributes at most one smaller N tile per core.
    // Count two A/scaleA loads per tile, and two B loads + one MAD per
    // N128 fragment. Charging four loads for every logical K128 step hides
    // the control-work saving of the already validated kernel specialization.
    const bool splitPath = solver_.weightNz_ && !solver_.hasBias_ && info.mBlockCnt == 1UL &&
        shape.m <= BASIC_BLOCK_SIZE_128 &&
        shape.n % info.baseN == 0UL && shape.k % BASIC_BLOCK_SIZE_256 == 0UL &&
        info.baseK == BASIC_BLOCK_SIZE_128 && info.baseN % BASIC_BLOCK_SIZE_128 == 0UL &&
        info.baseN <= BASIC_BLOCK_SIZE_256 &&
        info.tileShapeKL1 == BASIC_BLOCK_SIZE_256 && info.tileShapeScaleKL1 % BASIC_BLOCK_SIZE_256 == 0UL;
    if (splitPath) {
        const uint64_t nFragments = CeilDiv(candidate.work.maxWeightN, BASIC_BLOCK_SIZE_128);
        aicCommands = (shape.k / BASIC_BLOCK_SIZE_256) *
            (NUM_TWO * candidate.work.maxTileCount + 3UL * nFragments);
    }
    return aicCommands + candidate.work.maxTileCount * (
        CeilDiv(shape.k, info.tileShapeKL1) + NUM_TWO * CeilDiv(shape.k, info.tileShapeScaleKL1) +
        3UL * fragments + 1UL);
}

uint64_t WeightQuantMxSwatTilingHelper::GetMinimumPipelineCommandCount(const Geometry& geometry) const
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    const auto& info = geometry.info;
    if (platform.l1Size <= L1_HALF_SIZE) {
        return std::numeric_limits<uint64_t>::max();
    }
    // Called for baseK < 128: neither v34 K256 specialization applies.
    // An optimistic resource bound uses two buffers, no scale footprint and
    // a single scale window. If even it adds commands, all legal KL/UB choices
    // fail the forward-tile control-work boundary; avoid scoring them.
    const uint64_t n = Align(std::min(shape.n, info.baseN), BLOCK_CUBE_SIZE);
    const uint64_t maxUbK = FloorAlign(platform.ubSize / (3UL * n), K_ALIGN_SIZE_MX_L1);
    const uint64_t maxL1K = std::min(L1_HALF_SIZE, platform.l1Size - L1_HALF_SIZE) /
        (info.baseM + info.baseN);
    const uint64_t kl = FloorAlign(std::min({maxL1K, NUM_TWO * maxUbK,
        MAX_L1_STEPS * info.baseK}), info.baseK);
    if (kl == 0UL) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t stages = CeilDiv(shape.k, kl);
    const uint64_t fragments = kl > K_ALIGN_SIZE_MX_L1 ? NUM_TWO * stages - 1UL : stages;
    return geometry.work.maxTileCount * (5UL * CeilDiv(shape.k, info.baseK) +
        stages + NUM_TWO + 3UL * fragments + 1UL);
}

std::vector<uint64_t> WeightQuantMxSwatTilingHelper::GetBaseNCandidates(uint64_t maxN) const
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

std::vector<WeightQuantMxSwatTilingHelper::Geometry> WeightQuantMxSwatTilingHelper::CollectBasicBlocks()
{
    const auto& shape = solver_.shape_;
    const auto& platform = solver_.platform_;
    // L0 copies and MMAD pad even a short logical K to a physical K64 tile.
    const uint64_t minK = K_ALIGN_SIZE_MX_L1;
    const uint64_t maxM = Align(std::min(shape.m, platform.l0aSize / DB_SIZE / minK), BLOCK_CUBE_SIZE);
    const uint64_t maxNByL0B = FloorAlign(std::min(Align(shape.n, BLOCK_CUBE_SIZE),
        platform.l0bSize / DB_SIZE / minK), BLOCK_CUBE_SIZE);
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
            FloorAlign(platform.l0cSize / DATA_SIZE_FP32 / m, BLOCK_CUBE_SIZE));
        if (maxN == 0UL) {
            continue;
        }
        const uint64_t mBlocks = CeilDiv(shape.m, m);
        for (const uint64_t n : GetBaseNCandidates(maxN)) {
            const uint64_t nBlocks = CeilDiv(shape.n, n);
            const uint64_t totalBlocks = mBlocks * nBlocks;
            // Bound schedule collection, not the seed's number of waves.
            if (totalBlocks > MAX_GEOMETRY_TILE_COUNT) {
                break;
            }
            const uint64_t capacityK = GetFeasibleBaseK(m, n,
                std::min(Align(shape.k, K_ALIGN_SIZE_MX_L1), BASEK_LIMIT));
            std::vector<uint64_t> ks;
            for (uint64_t k = capacityK; k >= K_ALIGN_SIZE_MX_L1; k -= K_ALIGN_SIZE_MX_L1) {
                ks.push_back(k);
            }
            for (auto ki = ks.begin(); ki != ks.end(); ++ki) {
                if (*ki == 0UL || !solver_.IsL0Feasible(m, n, *ki)) {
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

void WeightQuantMxSwatTilingHelper::SearchBasicBlocks(Candidate& selected)
{
    auto& runInfo = solver_.runInfo_;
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
            runInfo = info;
            Candidate current;
            if (SelectResources(work, current) && IsBetterCandidate(current, selected)) {
                selected = current;
            }
        }
    }
    runInfo = selected.info;
    solver_.l1BufferNum_ = selected.buffers;
    solver_.ubBufferNum_ = selected.ubBuffers;
}

bool WeightQuantMxSwatTilingHelper::SolveFallback(Candidate& selected, std::string& reason)
{
    const auto& runInfo = solver_.runInfo_;
    if (!solver_.allowConservativeFallback_) {
        return false;
    }
    for (const uint64_t buffers : {DB_SIZE, L1_FOUR_BUFFER}) {
        if (solver_.configuredL1BufferNum_ != 0UL && solver_.configuredL1BufferNum_ != buffers) {
            continue;
        }
        solver_.l1BufferNum_ = buffers;
        solver_.ubBufferNum_ = solver_.configuredUbBufferNum_ == 0UL ? buffers : solver_.configuredUbBufferNum_;
        if (solver_.CalcConservativeTiling(reason)) {
            selected.info = runInfo;
            selected.buffers = buffers;
            selected.ubBuffers = solver_.ubBufferNum_;
            selected.valid = true;
            return true;
        }
    }
    return false;
}
} // namespace optiling
