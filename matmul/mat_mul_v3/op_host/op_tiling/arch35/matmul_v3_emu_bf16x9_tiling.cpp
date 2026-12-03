/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_v3_emu_bf16x9_tiling.h"
#include "matmul_tiling_registry.h"
#include "matmul_v3_tiling_strategy.h"
#include "matmul_v3_tiling_key.h"
#include "error_util.h"
#include "matmul/common/op_host/math_util_nn.h"
#include <algorithm>
#include <limits>

namespace optiling {
namespace matmul_v3_advanced {
using namespace strategy;

// ====== Tiling registry ======
MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3EmuBf16x9Tiling, DAV_3510, TO_EMU_BF16X9);

// ====== Capability: fp32 inputs on DAV_3510 with opImplMode select ======

bool MatMulV3EmuBf16x9Tiling::IsCapable()
{
    // K=0: kernel直接返回不写C(期望全0), 且tiling会CeilDiv(0,0), 交给K_EQUAL_ZERO模板
    if (args_.kValue == 0UL) {
        return false;
    }
    // 未使能高精度模式
    if (!args_.isForceGrpAccForFp32) {
        return false;
    }
    // 非连续3D切片: scheduler按gmStride=k_硬算偏移会静默出错值, 与FMA/TO_MUL同款拦截
    if (MatMulV3TilingHelper::IsSelfNonContiguous(context_)) {
        return false;
    }
    // 仅支持fp32 bias
    if (args_.hasBias && args_.biasType != ge::DT_FLOAT) {
        return false;
    }
    if (compileInfo_.npuArch != NpuArch::DAV_3510) {
        return false;
    }
    if (args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND) {
        return false;
    }
    if (args_.aType != ge::DT_FLOAT || args_.bType != ge::DT_FLOAT || args_.cType != ge::DT_FLOAT) {
        return false;
    }
    return true;
}

// ====== Tile geometry (device-swept rules on the emu kernel budgets) ======

// baseM/baseN: exhaustive search over the 16-multiples under the L0C 4-bucket
// area cap (no padding criterion). The kernel is MTE2-bound and has no tail
// split, so the wall time follows the per-round tile traffic times the number
// of core rounds (device sweep, 5 shapes): score = (baseM + baseN) *
// ceil(tiles / aic) with tiles = ceil(M/baseM) * ceil(N/baseN); ties go to the
// smaller padded area.
void MatMulV3EmuBf16x9Tiling::PickTileMN()
{
    const uint64_t cores = std::max(numAic_, 1UL);
    const uint64_t areaCap = compileInfo_.l0CSize / EMU_ACC_COUNT / EMU_FP32_SIZE;
    const uint64_t mCap = std::min(ops::CeilAlign(args_.mValue, EMU_BASIC_BLOCK), EMU_TILE_CAP);
    const uint64_t nCap = std::min(ops::CeilAlign(args_.nValue, EMU_BASIC_BLOCK), EMU_TILE_CAP);
    uint64_t bestScore = std::numeric_limits<uint64_t>::max();
    uint64_t bestArea = std::numeric_limits<uint64_t>::max();
    baseM_ = EMU_BASIC_BLOCK;
    baseN_ = EMU_BASIC_BLOCK;
    for (uint64_t baseM = mCap; baseM >= EMU_BASIC_BLOCK; baseM -= EMU_BASIC_BLOCK) {
        const uint64_t mTiles = ops::CeilDiv(args_.mValue, baseM);
        const uint64_t nMax = std::min(nCap, ops::FloorAlign(areaCap / baseM, EMU_BASIC_BLOCK));
        for (uint64_t baseN = nMax; baseN >= EMU_BASIC_BLOCK; baseN -= EMU_BASIC_BLOCK) {
            const uint64_t tiles = mTiles * ops::CeilDiv(args_.nValue, baseN);
            const uint64_t score = (baseM + baseN) * ops::CeilDiv(tiles, cores);
            const uint64_t area = tiles * baseM * baseN;
            if (score < bestScore || (score == bestScore && area < bestArea)) {
                bestScore = score;
                bestArea = area;
                baseM_ = baseM;
                baseN_ = baseN;
            }
        }
    }
}

// kl0 (K per L1 -> L0 beat): the ASWT GetBaseK rule on the 3 resident L0A/L0B
// slots (no double buffer) - l0 / 3 / bf16 / max(baseM, baseN), floor-aligned
// to 256B, else the first of {128, 64, 32, 16} that fits; capped at the
// device-verified beat, and a K that fits is one whole beat (CeilAlign(K, 16)).
uint64_t MatMulV3EmuBf16x9Tiling::PickKL0() const
{
    const uint64_t l0Size = std::min(compileInfo_.l0ASize, compileInfo_.l0BSize);
    const uint64_t maxKL0 = l0Size / EMU_COMPONENT_COUNT / EMU_BF16_SIZE / std::max(baseM_, baseN_);
    const uint64_t kCeil = ops::CeilAlign(args_.kValue, EMU_BASIC_BLOCK);
    uint64_t kl0 = 0UL;
    if (maxKL0 * EMU_BF16_SIZE >= EMU_KL0_ALIGN_BYTES) {
        kl0 = ops::FloorAlign(maxKL0, EMU_KL0_ALIGN_BYTES / EMU_BF16_SIZE);
    } else {
        for (const uint64_t candidate : EMU_KL0_CANDIDATES) {
            if (maxKL0 >= candidate) {
                kl0 = candidate;
                break;
            }
        }
    }
    return std::max(std::min({kl0, kCeil, EMU_KL0_MAX}), EMU_BASIC_BLOCK);
}

// baseK = kl0 x beats: as many beats per L1 segment as the 6+6 L1 double
// buffer, the prologue UB, the ASWT stepK cap and the device-swept 128 cap
// allow, never past the K tail rounded up to whole beats (no padded K beyond
// the last beat).
uint64_t MatMulV3EmuBf16x9Tiling::PickBaseK(uint64_t kl0) const
{
    const uint64_t beatsL1 = compileInfo_.l1Size /
                             (2UL * EMU_COMPONENT_COUNT * (baseM_ + baseN_) * kl0 * EMU_BF16_SIZE);
    const uint64_t beatsUb = compileInfo_.ubSize / (EMU_PROLOGUE_BYTES_PER_ELEM * std::max(baseM_, baseN_) * kl0);
    const uint64_t beatsK = ops::CeilDiv(ops::CeilAlign(args_.kValue, EMU_BASIC_BLOCK), kl0);
    return kl0 * std::max(std::min({beatsL1, beatsUb, beatsK, EMU_BEATS_MAX, EMU_BASEK_MAX / kl0}), 1UL);
}

// singleCoreK: K elements accumulated in L0C per chunk before the fixpipe to
// GM. The chunked (two-level) summation bounds the fp32 accumulation error,
// with two sources pulling opposite ways: the within-chunk L0C rounding grows
// with the chunk, the GM atomic chain grows with the chunk count. The device
// sweep against an fp64 golden (256x512x{4096,20480,36864,102400} and
// 615x527x37261) puts the optimum near 2*sqrt(groupK), groupK = the K one
// (tile, group) unit accumulates: 512 K up to a ~64 K group (1024 K is
// +18..23% relF at 5-9 K groups, and worse relMean/relMax at 26-37 K), 1024 K
// at a 102 K group (2.76e-7 -> 2.31e-7, better relMean too, and faster:
// +1.3% vs +4.2% over the whole group), 2048 K worse again (2.41e-7). Whole
// group 1.5-14e-7, native fp32 1.2-5.7e-6, fp32 floor 2.5e-8. Power-of-two
// steps: the smallest power of two >= 2*sqrt(groupK), floor 512, cap 4096.
void MatMulV3EmuBf16x9Tiling::CalcSingleKT()
{
    const uint64_t numKT = ops::CeilDiv(args_.kValue, baseK_);
    const uint64_t groupK = ops::CeilDiv(numKT, kSplit_) * baseK_; // K per (tile, group) unit
    uint64_t singleCoreK = EMU_SINGLE_CORE_K_MIN;
    while (singleCoreK < EMU_SINGLE_CORE_K_MAX && singleCoreK * singleCoreK < 4UL * groupK) {
        singleCoreK *= 2UL; // next power of two once 2*sqrt(groupK) > singleCoreK
    }
    singleKT_ = std::max(singleCoreK / baseK_, 1UL); // segments per chunk (kernel clamps to the group)
}

// accCnt: interleaved GM accumulator chains per (bucket, group, tile). Every
// chain carries only 1/accCnt of the chunk atomic-add rounding chain and the
// merge sums the chains exactly (TwoSum). The gain grows with the chain
// length (device sweep vs an fp64 golden, 512 K chunks): 615x527x37261 with
// kSplit 1 (73 chunks/chain) relF 1.86e-7 -> 1.28e-7 (accCnt 4) -> 1.15e-7
// (accCnt 8) at +1% / +3% time; 256x512x20480 with kSplit 4 (10 chunks) only
// -11%; 8000x192x4096 (8 chunks) -10% for +8%. So accCnt steps up with the
// chunk count, and the merge traffic (accCnt x region) stays within
// EMU_ACC_REGION_MAX.
uint64_t MatMulV3EmuBf16x9Tiling::CalcAccCnt() const
{
    const uint64_t numKT = ops::CeilDiv(args_.kValue, baseK_);
    const uint64_t kLen = ops::CeilDiv(numKT, kSplit_);
    const uint64_t chunks = ops::CeilDiv(kLen, singleKT_);
    const uint64_t cTileCnt = ops::CeilDiv(args_.mValue, baseM_) * ops::CeilDiv(args_.nValue, baseN_);
    const uint64_t regionBytes = EMU_ACC_COUNT * kSplit_ * cTileCnt * baseM_ * baseN_ * EMU_FP32_SIZE;
    uint64_t accCnt = (chunks >= 64UL) ? 8UL : (chunks >= 32UL) ? 4UL : (chunks >= 16UL) ? 2UL : 1UL;
    accCnt = std::min(accCnt, EMU_ACC_CNT_MAX);
    while (accCnt > 1UL && accCnt * regionBytes > EMU_ACC_REGION_MAX) {
        accCnt /= 2UL;
    }
    return accCnt;
}

// Auto waves: 1 = serial three-phase (reference auto v1, most conservative)
void MatMulV3EmuBf16x9Tiling::CalcWaves()
{
    const uint64_t numKT = ops::CeilDiv(args_.kValue, baseK_);
    const uint64_t kLen = ops::CeilDiv(numKT, kSplit_);
    const uint64_t gCnt = ops::CeilDiv(numKT, kLen);
    waves_ = std::min(static_cast<uint64_t>(1UL), gCnt);
}

void MatMulV3EmuBf16x9Tiling::CalcKSplit()
{
    // Auto kSplit (reference auto policy): clamp(numAic / cTileCnt, 1, EMU_KSPLIT_MAX), then clamp to numKT
    const uint64_t numMT = ops::CeilDiv(args_.mValue, baseM_);
    const uint64_t numNT = ops::CeilDiv(args_.nValue, baseN_);
    const uint64_t numKT = ops::CeilDiv(args_.kValue, baseK_);
    const uint64_t cTileCnt = numMT * numNT;
    kSplit_ = (cTileCnt > 0UL) ? numAic_ / cTileCnt : 1UL;
    kSplit_ = std::max(kSplit_, 1UL);
    kSplit_ = std::min(kSplit_, EMU_KSPLIT_MAX);
    kSplit_ = std::min(kSplit_, numKT);
    if (kSplit_ == 0UL) {
        kSplit_ = 1UL;
    }
}

uint64_t MatMulV3EmuBf16x9Tiling::CalcWorkspaceBytes() const
{
    const uint64_t numMT = ops::CeilDiv(args_.mValue, baseM_);
    const uint64_t numKT = ops::CeilDiv(args_.kValue, baseK_);
    const uint64_t numNT = ops::CeilDiv(args_.nValue, baseN_);
    const uint64_t aTileCnt = numMT * numKT;
    const uint64_t bTileCnt = numKT * numNT;
    const uint64_t cTileCnt = numMT * numNT;
    const uint64_t teA = baseM_ * baseK_;
    const uint64_t teB = baseK_ * baseN_;
    const uint64_t teC = baseM_ * baseN_;
    const uint64_t kLen = ops::CeilDiv(numKT, kSplit_);
    const uint64_t gCnt = ops::CeilDiv(numKT, kLen);
    const uint64_t compBytes = (3UL * aTileCnt * teA + 3UL * bTileCnt * teB) * 2UL;
    const uint64_t accBytes = accCnt_ * gCnt * cTileCnt * EMU_ACC_COUNT * teC * EMU_FP32_SIZE;
    return ops::CeilAlign(compBytes + accBytes, EMU_WORKSPACE_ALIGN);
}

// ====== DoOpTiling ======

ge::graphStatus MatMulV3EmuBf16x9Tiling::DoOpTiling()
{
    // Reference core policy: blockDim = full AIC count (SyncAll is a full-launch barrier);
    // numAic/aivLanes carry the same full counts, kSplit is derived from numAic.
    numAic_ = compileInfo_.aicNum;
    aivLanes_ = compileInfo_.aivNum;

    PickTileMN();
    kl0_ = PickKL0();
    baseK_ = PickBaseK(kl0_);

    CalcKSplit();
    CalcSingleKT();
    accCnt_ = CalcAccCnt();
    CalcWaves();
    workspaceBytes_ = CalcWorkspaceBytes();
    runInfo_.baseM = baseM_;
    runInfo_.baseN = baseN_;
    runInfo_.baseK = baseK_;
    runInfo_.usedCoreNum = numAic_;
    return ge::GRAPH_SUCCESS;
}

// ====== Tiling key ======

uint64_t MatMulV3EmuBf16x9Tiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetApiLevel(MatMulV3ApiLevel::TENSOR_LEVEL)
        .SetBatchModel(MatMulV3BatchModel::BATCH_MODEL)
        .SetModel(MatMulV3Model::EMU_BF16X9)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .GetTilingKey();
}

// ====== Tiling data ======

ge::graphStatus MatMulV3EmuBf16x9Tiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<MatMulEmuBf16x9TilingData>(tiling);
}

ge::graphStatus MatMulV3EmuBf16x9Tiling::GetTilingDataProcess(MatMulEmuBf16x9TilingData& tilingData) const
{
    MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
    tilingData.kl0 = static_cast<uint32_t>(kl0_);
    tilingData.accCnt = static_cast<uint32_t>(accCnt_);
    tilingData.kSplit = static_cast<uint32_t>(kSplit_);
    tilingData.singleKT = static_cast<uint32_t>(singleKT_);
    tilingData.waves = static_cast<uint32_t>(waves_);
    tilingData.numAic = static_cast<uint32_t>(numAic_);
    tilingData.aivLanes = static_cast<uint32_t>(aivLanes_);
    return ge::GRAPH_SUCCESS;
}

std::vector<size_t> MatMulV3EmuBf16x9Tiling::GetWorkspaceSize() const
{
    std::vector<size_t> workspaceSize{workspaceBytes_};
    return workspaceSize;
}

} // namespace matmul_v3_advanced
} // namespace optiling
