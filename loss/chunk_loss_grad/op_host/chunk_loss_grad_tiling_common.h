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

#pragma once
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include <algorithm>
#include <limits>
#include <cmath>
namespace optiling {
struct ChunkLossGradCompileInfo {};
// No compile-time JSON attributes: all resources come from the runtime platform.
static ge::graphStatus ParseChunkLossGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
inline int64_t GetChunkLossGradIgnoreIndex(gert::TilingContext* c)
{
    const auto* attrs = c->GetAttrs();
    const auto* value = attrs ? attrs->GetInt(1) : nullptr;
    return value ? *value : -100;
}
inline float GetChunkLossGradAlpha(gert::TilingContext* c)
{
    const auto* attrs = c->GetAttrs();
    const auto* value = attrs ? attrs->GetFloat(0) : nullptr;
    return value ? *value : 0.0f;
}
// Each MIX group owns complete [Vt,H] output rows and reduces N locally.
template <class T, uint32_t BT, uint32_t VT>
ge::graphStatus BuildChunkLossGradTiling(gert::TilingContext* c)
{
    if (!c || !c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetInputShape(1) || !c->GetInputDesc(0) ||
        !c->GetInputDesc(1) || !c->GetRawTilingData()) {
        return ge::GRAPH_FAILED;
    }
    const float alpha = GetChunkLossGradAlpha(c);
    if (!std::isfinite(alpha) || alpha <= 0.0f) {
        return ge::GRAPH_FAILED;
    }
    const auto& hs = c->GetInputShape(0)->GetStorageShape();
    const auto& ws = c->GetInputShape(1)->GetStorageShape();
    if (hs.GetDimNum() != 2 || ws.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    int64_t n = hs[0], h = hs[1], v = ws[0];
    if (n <= 0 || h <= 0 || v <= 0 || ws[1] != h || n > INT32_MAX || h > INT32_MAX || v > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = c->GetInputDesc(0)->GetDataType();
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) || c->GetInputDesc(1)->GetDataType() != dtype) {
        return ge::GRAPH_FAILED;
    }
    for (int i = 2; i < 6; ++i) {
        auto shape = c->GetInputShape(i);
        auto desc = c->GetInputDesc(i);
        if (!shape || !desc || shape->GetStorageShape().GetDimNum() != 1 ||
            shape->GetStorageShape()[0] != (i == 5 ? 1 : n) ||
            desc->GetDataType() != (i == 2 ? ge::DT_INT64 : ge::DT_FLOAT)) {
            return ge::GRAPH_FAILED;
        }
    }
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    uint32_t cores = std::min<uint64_t>(platform.GetCoreNumAic(), (v + VT - 1) / VT);
    if (!cores || platform.GetCoreNumAiv() < cores * 2) {
        return ge::GRAPH_FAILED;
    }
    T t;
    t.set_alpha(alpha);
    t.set_reserved(0);
    t.set_ignoreIndex(GetChunkLossGradIgnoreIndex(c));
    t.set_n(n);
    t.set_h(h);
    t.set_v(v);
    t.set_coreNum(cores);
    t.set_tokenTile(BT);
    t.set_vocabTile(VT);
    t.set_vectorChunk(4096);
    auto align512 = [](uint64_t x) { return (x + 511) / 512 * 512; };
    const uint64_t logitsBytes = align512(uint64_t(BT) * VT * 4);
    const uint64_t gBytes = align512(uint64_t(BT) * VT * 2);
    const uint64_t partialBytes = align512(uint64_t(VT) * h * 4);
    const uint64_t perCore = logitsBytes + gBytes + 2 * partialBytes;
    const uint64_t sys = platform.GetLibApiWorkSpaceSize();
    if (perCore > (std::numeric_limits<uint64_t>::max() - sys) / cores) {
        return ge::GRAPH_FAILED;
    }
    t.set_logitsBytes(logitsBytes);
    t.set_gBytes(gBytes);
    t.set_partialBytes(partialBytes);
    t.set_coreWorkspaceBytes(perCore);
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    // Two float VECIN queues and one half/bf16 VECOUT queue.
    if (ub < 4096 * (4 + 4 + 2) + 8192) {
        return ge::GRAPH_FAILED;
    }
    auto dt = dtype == ge::DT_BF16 ? matmul_tiling::DataType::DT_BFLOAT16 : matmul_tiling::DataType::DT_FLOAT16;
    auto makeMatmul = [&](TCubeTiling& cube, bool transA, bool transB, int m, int nn, int k) {
        matmul_tiling::MultiCoreMatmulTiling mm(platform);
        mm.SetDim(1);
        mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dt, transA);
        mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dt, transB);
        mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        mm.SetBias(false);
        mm.SetShape(m, nn, k);
        mm.SetOrgShape(m, nn, k);
        mm.SetSingleShape(m, nn, k);
        return mm.GetTiling(cube) >= 0;
    };
    if (!makeMatmul(t.logitsTiling, false, true, BT, VT, h) || !makeMatmul(t.weightTiling, true, false, VT, h, BT)) {
        return ge::GRAPH_FAILED;
    }
    if (c->GetRawTilingData()->GetCapacity() < t.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    t.SaveToBuffer(c->GetRawTilingData()->GetData(), c->GetRawTilingData()->GetCapacity());
    c->GetRawTilingData()->SetDataSize(t.GetDataSize());
    c->SetBlockDim(cores);
    // DTYPE_HIDDEN is selected by the fp16/bf16 binary; both use the default kernel key.
    c->SetTilingKey(0);
    c->GetWorkspaceSizes(1)[0] = perCore * cores + sys;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
