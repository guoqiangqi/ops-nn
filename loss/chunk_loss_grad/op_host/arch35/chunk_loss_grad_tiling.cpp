/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include "chunk_loss_grad_tiling.h"
#include "../chunk_loss_grad_tiling_common.h"
#include "../../op_kernel/arch35/chunk_loss_grad_direct_options.h"

namespace optiling {
namespace {
constexpr uint64_t RESERVE = 16 * 1024;
uint64_t Align(uint64_t x, uint64_t n) { return (x + n - 1) / n * n; }
} // namespace
static ge::graphStatus Tiling(gert::TilingContext* c)
{
    // Existing validation and the old Cube tilings are retained for the tiny
    // and large-stride fallback. arch22 instantiations are unchanged.
    const auto result = BuildChunkLossGradTiling<ChunkLossGradArch35TilingData, 64, 128>(c);
    if (result != ge::GRAPH_SUCCESS) {
        return result;
    }
    const auto& hs = c->GetInputShape(0)->GetStorageShape();
    const auto& ws = c->GetInputShape(1)->GetStorageShape();
    const uint64_t n = hs[0], h = hs[1], v = ws[0];
    if (n <= 4 && h <= 32 && v <= 32) {
        // Compile the tiny route independently of the larger new backend.
        c->SetTilingKey(1);
        return ge::GRAPH_SUCCESS;
    }
    if (h > 65535) {
        // Explicitly mark the validated batched coarse-layout fallback.
        ChunkLossGradArch35TilingData fallback(c->GetRawTilingData()->GetData());
        fallback.set_scheduleMode(3);
        return ge::GRAPH_SUCCESS;
    }
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const bool largeDense = n >= 128 && h >= 128 && v >= 1024;
    // BF16's exact probability VF benefits from smaller CV batches in the
    // measured long-N partition. Keep enough V tasks for several core waves.
    const bool bf16 = c->GetInputDesc(0)->GetDataType() == ge::DT_BF16;
    uint32_t vt = largeDense ? (bf16 ? 64 : 128) : (n <= 4 && h <= 4 && v >= 2048 ? 256 : 16);
    if (largeDense) {
        while (vt > 16 && (v + vt - 1) / vt < 4 * platform.GetCoreNumAic()) {
            vt /= 2;
        }
    }
    // Full G resides in two L1 slots. Split-M Fixpipe needs even logical M;
    // odd-V inputs retain the existing general path rather than reading an
    // uncomputed padded L0C row. No public input constraint is added.
    if (largeDense && n <= 512 && v % 2 == 0) {
        using namespace ChunkLossGradOptions;
        uint32_t options = bf16 ? BUILD_MASK :
                                  (BUILD_MASK & (REUSE_METADATA | P_VIA_GM | REUSE_LOGITS_WEIGHT | LOGITS_GROUP_TWO |
                                                 REUSE_LOGITS_L0A));
        // Grouping trades first-fragment latency for operand reuse. Keep the
        // original path for small N/H, where screening did not show a gain.
        if (n < 256 || h < 512) {
            options &= ~(REUSE_LOGITS_WEIGHT | LOGITS_GROUP_TWO | REUSE_LOGITS_L0A);
        }
        const bool pViaGm = (options & P_VIA_GM) != 0;
        uint32_t directVt = vt;
        if (options & BF16_VT128) {
            directVt = 128;
            while (directVt > 16 && (v + directVt - 1) / directVt < 4 * platform.GetCoreNumAic()) {
                directVt /= 2;
            }
        }
        uint64_t l1 = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1);
        const uint64_t gL1 = Align(uint64_t(directVt) * Align(n, 16) * 2, 512);
        const uint32_t cores = std::min<uint64_t>(platform.GetCoreNumAic(), (v + directVt - 1) / directVt);
        // Two shared FP32 L/P slots (split-M per AIV), one G NZ scratch,
        // immutable metadata and one low-precision H256 output tile.
        const uint32_t eb = (directVt / 2) * 256;
        const uint32_t outputSlots = (options & OUTPUT_DOUBLE_BUFFER) ? 2 : 1;
        const uint64_t separateL = (options & SEPARATE_L_P) ? uint64_t(directVt) * 128 * 4 : 0;
        const uint64_t vectorBytes = uint64_t(directVt) * 256 * 4 + separateL + uint64_t(directVt + 1) * 128 * 2 +
                                     Align(n, 64) * 20 + uint64_t(eb) * 2 * outputSlots + 64 + (pViaGm ? 64 * 4 : 0);
        if (cores > 0 && platform.GetCoreNumAiv() >= 2 * cores && 256 * 1024 + 2 * gL1 <= l1 &&
            vectorBytes + RESERVE <= ub) {
            const uint64_t system = platform.GetLibApiWorkSpaceSize();
            const uint64_t partial = pViaGm ? Align(uint64_t(directVt) * h * 4, 512) : 0;
            const uint64_t perCore = 2 * partial;
            if (perCore > (UINT64_MAX - system) / cores) {
                return ge::GRAPH_FAILED;
            }
            ChunkLossGradArch35TilingData t;
            t.set_alpha(GetChunkLossGradAlpha(c));
            t.set_reserved(0);
            t.set_ignoreIndex(GetChunkLossGradIgnoreIndex(c));
            t.set_n(n);
            t.set_h(h);
            t.set_v(v);
            t.set_coreNum(cores);
            t.set_tokenTile(128);
            t.set_vocabTile(directVt);
            t.set_vectorChunk(eb);
            t.set_logitsBytes(0);
            t.set_gBytes(0);
            t.set_partialBytes(partial);
            t.set_coreWorkspaceBytes(perCore);
            t.set_scheduleMode(5 | (options << MODE_SHIFT));
            t.set_tokenPitch(Align(n, 16));
            t.set_cacheElements(Align(n, 64));
            t.set_residentAccum(0);
            t.set_accumElements(0);
            t.set_slotCount(2);
            if (t.GetDataSize() > c->GetRawTilingData()->GetCapacity()) {
                return ge::GRAPH_FAILED;
            }
            t.SaveToBuffer(c->GetRawTilingData()->GetData(), c->GetRawTilingData()->GetCapacity());
            c->GetRawTilingData()->SetDataSize(t.GetDataSize());
            c->SetBlockDim(cores);
            c->SetTilingKey(2);
            c->GetWorkspaceSizes(1)[0] = system + perCore * cores;
            return ge::GRAPH_SUCCESS;
        }
    }
    uint32_t nt = std::min<uint64_t>(n, largeDense ? 512 : 256);
    const uint64_t ea = Align((uint64_t(vt) * h + 1) / 2, 16);
    uint32_t eb = std::min<uint64_t>(ea, 8192);
    bool resident = true;
    uint64_t vectorBytes = 0;
    bool fits = false;
    // Compare both accumulator modes at a token-window size BEFORE reducing
    // that size. An impossible full accumulator must not force NT down to16
    // before the usable segmented route is considered.
    for (;;) {
        const bool singleWindow = largeDense && n <= nt;
        for (uint32_t mode = 0; mode < (singleWindow ? 1U : 2U) && !fits; ++mode) {
            resident = !singleWindow && mode == 0;
            eb = std::min<uint64_t>(ea, singleWindow ? 16384 : 8192);
            for (;;) {
                const uint64_t cache = Align(nt, 64), pitch = Align(nt, 16), rows = (vt + 1) / 2;
                const uint64_t staging = rows * cache * 4 + rows * pitch * 2 + cache * 20 + uint64_t(eb + 64) * 4 +
                                         uint64_t(eb) * 2 + 64;
                const uint64_t accum = singleWindow ? 0 : (resident ? (ea + 64) * 4 : uint64_t(eb + 64) * 4);
                vectorBytes = staging + accum;
                if (vectorBytes + RESERVE <= ub) {
                    fits = true;
                    break;
                }
                if (eb <= 1024) {
                    break;
                }
                eb /= 2;
            }
        }
        if (fits) {
            break;
        }
        if (nt <= 16) {
            return ge::GRAPH_FAILED;
        }
        nt = (nt + 1) / 2;
    }
    const uint32_t cores = std::min<uint64_t>(platform.GetCoreNumAic(), (v + vt - 1) / vt);
    const uint64_t tasks = (v + vt - 1) / vt;
    const uint64_t nchunks = (n + nt - 1) / nt;
    // Only groups with multiple work chunks can benefit from look-ahead. Slots
    // are GM L/G/P ownership, independent of the single-stage UB scratch.
    const uint32_t slots = nchunks > 1 || tasks > cores ? 2 : 1;
    const uint64_t l = Align(uint64_t(vt) * nt * 4, 512);
    const uint64_t g = Align(uint64_t(vt) * Align(nt, 16) * 2, 512);
    const uint64_t p = Align(uint64_t(vt) * h * 4, 512);
    const uint64_t perCore = slots * (l + g + p) + (resident || nchunks == 1 ? 0 : p);
    const uint64_t system = platform.GetLibApiWorkSpaceSize();
    if (cores == 0 || platform.GetCoreNumAiv() < 2 * cores || perCore > (UINT64_MAX - system) / cores) {
        return ge::GRAPH_FAILED;
    }
    ChunkLossGradArch35TilingData t;
    t.set_alpha(GetChunkLossGradAlpha(c));
    t.set_reserved(0);
    t.set_ignoreIndex(GetChunkLossGradIgnoreIndex(c));
    t.set_n(n);
    t.set_h(h);
    t.set_v(v);
    t.set_coreNum(cores);
    t.set_tokenTile(nt);
    t.set_vocabTile(vt);
    t.set_vectorChunk(eb);
    t.set_logitsBytes(l);
    t.set_gBytes(g);
    t.set_partialBytes(p);
    t.set_coreWorkspaceBytes(perCore);
    t.set_scheduleMode(slots == 2 ? 2 : 1);
    t.set_tokenPitch(Align(nt, 16));
    t.set_cacheElements(Align(nt, 64));
    t.set_residentAccum(resident);
    t.set_accumElements(resident ? ea : eb);
    t.set_slotCount(slots);
    if (t.GetDataSize() > c->GetRawTilingData()->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    t.SaveToBuffer(c->GetRawTilingData()->GetData(), c->GetRawTilingData()->GetCapacity());
    c->GetRawTilingData()->SetDataSize(t.GetDataSize());
    c->SetBlockDim(cores);
    c->SetTilingKey(0);
    c->GetWorkspaceSizes(1)[0] = perCore * cores + system;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(ChunkLossGrad).Tiling(Tiling).TilingParse<ChunkLossGradCompileInfo>(ParseChunkLossGrad);
} // namespace optiling
