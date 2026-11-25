/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * host Tiling/InferShape：行级 grid-stride；rowTotal/d 从 x 形状推导。
 * d 上限 4096：由 UB 容量约束（910B 单核 192KiB，8 块缓冲约 36×d 字节 → d≤5461，
 * 取安全值 4096 留余量）。
 */
#include "fused_tanh_gate_residual.h"
#include "exe_graph/runtime/tiling_data.h"

namespace optiling {
ge::graphStatus Tiling4FusedTanhGateResidual(gert::TilingContext *context) {
    // 边界安全：形状指针空检查 + 维度数下限检查（rank-0 时 dimNum-1 下溢）
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &shape = xShape->GetStorageShape();
    const size_t dimNum = shape.GetDimNum();
    if (dimNum == 0) {
        return ge::GRAPH_FAILED;
    }
    // 先校验 d 的合法性再除法（P1：d=0 时先除会导致 SIGFPE）
    uint32_t d = static_cast<uint32_t>(shape.GetDim(dimNum - 1));
    if (d == 0 || d % 16 != 0 || d > 4096) {
        return ge::GRAPH_FAILED;
    }
    uint64_t numel = 1;
    for (size_t i = 0; i < dimNum; i++) {
        numel *= static_cast<uint64_t>(shape.GetDim(i));
    }
    uint32_t rowTotal = static_cast<uint32_t>(numel / d);
    if (rowTotal == 0) {
        return ge::GRAPH_FAILED;
    }

    // P2：校验 gate（第 2 输入）形状 = (1, d)
    const gert::StorageShape *gateShape = context->GetInputShape(1);
    if (gateShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &gateS = gateShape->GetStorageShape();
    if (gateS.GetDimNum() != 2 || gateS.GetDim(1) != static_cast<int64_t>(d)) {
        return ge::GRAPH_FAILED;
    }

    // P2：校验 attn（第 3 输入）形状与 x 一致
    const gert::StorageShape *attnShape = context->GetInputShape(2);
    if (attnShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &attnS = attnShape->GetStorageShape();
    if (attnS.GetDimNum() != static_cast<size_t>(dimNum)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < dimNum; i++) {
        if (attnS.GetDim(i) != shape.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    uint32_t blockDim = rowTotal < 40 ? rowTotal : 40;
    uint32_t rowsPerCore = (rowTotal + blockDim - 1) / blockDim;

    auto *rawTiling = context->GetRawTilingData();
    rawTiling->SetDataSize(sizeof(FusedTanhGateResidualTilingData));
    FusedTanhGateResidualTilingData tiling;
    tiling.set_rowTotal(rowTotal);
    tiling.set_d(d);
    tiling.set_rowsPerCore(rowsPerCore);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    context->SetTilingKey(0);
    context->SetBlockDim(static_cast<int64_t>(blockDim));
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace optiling {
ge::graphStatus InferShape4FusedTanhGateResidual(gert::InferShapeContext *context) {
    // P2：InferShape 也做空指针保护
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
