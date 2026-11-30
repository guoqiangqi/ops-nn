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

// ====== Tile geometry ======

uint64_t MatMulV3EmuBf16x9Tiling::PickTileEdge(uint64_t v) const
{
    const uint64_t capAlign = std::min(ops::CeilAlign(v, EMU_BASIC_BLOCK), EMU_TILE_CAP);
    uint64_t best = 0;
    uint64_t bestPad = UINT64_MAX;
    for (uint64_t b = capAlign; b >= EMU_BASIC_BLOCK; b -= EMU_BASIC_BLOCK) {
        const uint64_t pad = ops::CeilDiv(v, b) * b - v;
        if (pad * EMU_PAD_TOL_DEN <= v) {
            return b; // first (largest) within padding tolerance
        }
        if (pad < bestPad) {
            best = b;
            bestPad = pad;
        }
    }
    return best != 0 ? best : EMU_BASIC_BLOCK;
}

uint64_t MatMulV3EmuBf16x9Tiling::PickBaseK() const
{
    // Candidates: {16-mult <= KL0} U {KL0 multiples} (no beat tail), L1 budget filter
    const uint64_t l1CapElems = EMU_L1_SIZE / (6UL * (baseM_ + baseN_) * 2UL);
    const uint64_t kCeil = ops::CeilAlign(args_.kValue, EMU_BASIC_BLOCK);
    uint64_t best = 0;
    uint64_t bestPad = UINT64_MAX;
    for (uint64_t b = EMU_BASIC_BLOCK; b <= l1CapElems; b += EMU_BASIC_BLOCK) {
        const bool fullBeats = (b <= EMU_KL0) || (b % EMU_KL0 == 0UL);
        if (!fullBeats || b > kCeil) {
            continue;
        }
        const uint64_t pad = ops::CeilDiv(args_.kValue, b) * b - args_.kValue;
        if (pad == 0UL) {
            best = b; // largest exact divisor
            bestPad = 0UL;
            continue;
        }
        if (bestPad > 0UL && pad < bestPad) {
            best = b;
            bestPad = pad;
        }
    }
    return best != 0 ? best : EMU_BASIC_BLOCK;
}

// Auto singleKT: target 8 segments per chunk (512 K elements, reference AUTO_SINGLEKT)
void MatMulV3EmuBf16x9Tiling::CalcSingleKT()
{
    const uint64_t numKT = ops::CeilDiv(args_.kValue, baseK_);
    singleKT_ = std::min(numKT, SINGLE_KT_AUTO_TARGET);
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
    const uint64_t accBytes = gCnt * cTileCnt * 4UL * teC * 4UL;
    return ops::CeilAlign(compBytes + accBytes, EMU_WORKSPACE_ALIGN);
}

// ====== DoOpTiling ======

ge::graphStatus MatMulV3EmuBf16x9Tiling::DoOpTiling()
{
    baseM_ = PickTileEdge(args_.mValue);
    baseN_ = PickTileEdge(args_.nValue);
    baseK_ = PickBaseK();

    // Reference core policy: blockDim = full AIC count (SyncAll is a full-launch barrier);
    // numAic/aivLanes carry the same full counts, kSplit is derived from numAic.
    numAic_ = compileInfo_.aicNum;
    aivLanes_ = compileInfo_.aivNum;
    CalcKSplit();

    CalcSingleKT();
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
