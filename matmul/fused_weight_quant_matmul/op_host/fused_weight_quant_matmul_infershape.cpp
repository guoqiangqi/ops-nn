/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstring>
#include "register/op_impl_registry.h"
#include "runtime/infer_datatype_context.h"
#include "runtime/infer_shape_range_context.h"
#include "log/log.h"
namespace {
ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr)
        return ge::GRAPH_FAILED;
    if (ctx->GetOptionalInputShape(5) != nullptr)
        return ge::GRAPH_FAILED;
    auto a = ctx->GetInputShape(0);
    auto b = ctx->GetInputShape(1);
    auto y = ctx->GetOutputShape(0);
    const auto tx = ctx->GetAttrs()->GetAttrPointer<bool>(0);
    const auto tw = ctx->GetAttrs()->GetAttrPointer<bool>(1);
    const auto group = ctx->GetAttrs()->GetAttrPointer<int64_t>(2);
    const auto fused = ctx->GetAttrs()->GetAttrPointer<char>(4);
    if (!a || !b || !y || !tx || !tw || !group || !fused || *group <= 0 ||
        (std::strcmp(fused, "") != 0 && std::strcmp(fused, "relu") != 0))
        return ge::GRAPH_FAILED;
    if ((a->GetDimNum() == 1 && a->GetDim(0) == -2) || (b->GetDimNum() == 1 && b->GetDim(0) == -2)) {
        y->SetDimNum(1);
        y->SetDim(0, -2);
        return ge::GRAPH_SUCCESS;
    }
    const size_t ar = a->GetDimNum(), br = b->GetDimNum();
    if (ar < 2 || br < 2)
        return ge::GRAPH_FAILED;
    const int64_t m = a->GetDim(ar - (*tx ? 1 : 2));
    const int64_t k = a->GetDim(ar - (*tx ? 2 : 1));
    const int64_t wk = b->GetDim(br - (*tw ? 1 : 2));
    const int64_t n = b->GetDim(br - (*tw ? 2 : 1));
    if (m == 0 || m > 128 || n == 0 || k == 0 || wk == 0 || (k > 0 && (k != wk && wk > 0)) || (k > 0 && *group >= k)) {
        OP_LOGE(ctx->GetNodeName(),
                "invalid matrix dimensions: x rank=%zu weight rank=%zu M=%ld K=%ld weightK=%ld N=%ld G=%ld "
                "transpose=(%d,%d)",
                ar, br, m, k, wk, n, *group, *tx, *tw);
        return ge::GRAPH_FAILED;
    }
    const size_t rank = std::max(ar, br);
    y->SetDimNum(rank);
    for (size_t i = 0; i + 2 < rank; ++i) {
        const int64_t ad = i < rank - ar ? 1 : a->GetDim(i - (rank - ar));
        const int64_t bd = i < rank - br ? 1 : b->GetDim(i - (rank - br));
        if (ad == 0 || bd == 0 || (ad > 0 && bd > 0 && ad != bd && ad != 1 && bd != 1)) {
            OP_LOGE(ctx->GetNodeName(), "invalid broadcast dimension %zu: x=%ld weight=%ld (ranks=%zu,%zu)", i, ad, bd,
                    ar, br);
            return ge::GRAPH_FAILED;
        }
        // A known non-unit dimension fixes the output even when the peer is dynamic.
        y->SetDim(i, ad == bd ? ad : ad == 1 ? bd : bd == 1 ? ad : std::max(ad, bd));
    }
    y->SetDim(rank - 2, m);
    y->SetDim(rank - 1, n);
    return ge::GRAPH_SUCCESS;
}
// GE supplies storage shape ranges. NZ's final four dimensions are padded
// blocks, so its exact logical N must come from the shared antiquant scale.
ge::graphStatus InferRange(gert::InferShapeRangeContext* ctx)
{
    if (!ctx || !ctx->GetAttrs() || !ctx->GetInputDesc(1))
        return ge::GRAPH_FAILED;
    auto ar = ctx->GetInputShapeRange(0);
    auto br = ctx->GetInputShapeRange(1);
    auto sr = ctx->GetInputShapeRange(2);
    auto yr = ctx->GetOutputShapeRange(0);
    auto tx = ctx->GetAttrs()->GetAttrPointer<bool>(0);
    auto tw = ctx->GetAttrs()->GetAttrPointer<bool>(1);
    if (!ar || !br || !sr || !yr || !tx || !tw || !ar->GetMin() || !ar->GetMax() || !br->GetMin() || !br->GetMax() ||
        !sr->GetMin() || !sr->GetMax() || !yr->GetMin() || !yr->GetMax())
        return ge::GRAPH_FAILED;
    const auto format = ctx->GetInputDesc(1)->GetStorageFormat();
    const size_t matrixRank = (format == ge::FORMAT_FRACTAL_NZ || format == ge::FORMAT_FRACTAL_NZ_C0_16) ? 4 : 2;
    for (int bound = 0; bound < 2; ++bound) {
        const auto& a = *(bound == 0 ? ar->GetMin() : ar->GetMax());
        const auto& b = *(bound == 0 ? br->GetMin() : br->GetMax());
        const auto& scale = *(bound == 0 ? sr->GetMin() : sr->GetMax());
        auto& y = *(bound == 0 ? yr->GetMin() : yr->GetMax());
        if ((a.GetDimNum() == 1 && a.GetDim(0) == -2) || (b.GetDimNum() == 1 && b.GetDim(0) == -2)) {
            y.SetDimNum(1);
            y.SetDim(0, -2);
            continue;
        }
        if (a.GetDimNum() < 2 || b.GetDimNum() < matrixRank || scale.GetDimNum() != 2)
            return ge::GRAPH_FAILED;
        const size_t ab = a.GetDimNum() - 2, bb = b.GetDimNum() - matrixRank;
        const size_t batchRank = std::max(ab, bb);
        y.SetDimNum(batchRank + 2);
        for (size_t i = 0; i < batchRank; ++i) {
            const int64_t ad = i < batchRank - ab ? 1 : a.GetDim(i - (batchRank - ab));
            const int64_t bd = i < batchRank - bb ? 1 : b.GetDim(i - (batchRank - bb));
            // Bounds need not form a concrete compatible input pair. Runtime
            // tiling validates the actual batch broadcast and K equality.
            y.SetDim(i, bound != 0 && (ad < 0 || bd < 0) ? -1 : std::max(ad, bd));
        }
        y.SetDim(batchRank, a.GetDim(a.GetDimNum() - (*tx ? 1 : 2)));
        y.SetDim(batchRank + 1, scale.GetDim(*tw ? 0 : 1));
    }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferDtype(gert::InferDataTypeContext* ctx)
{
    if (!ctx || !ctx->GetAttrs() || ctx->GetInputDataType(0) != ge::DT_FLOAT16 ||
        ctx->GetInputDataType(1) != ge::DT_INT4 || ctx->GetInputDataType(2) != ge::DT_FLOAT)
        return ge::GRAPH_FAILED;
    auto dtype = ctx->GetAttrs()->GetAttrPointer<int64_t>(3);
    if (!dtype || (*dtype != -1 && *dtype != 1 && *dtype != 2))
        return ge::GRAPH_FAILED;
    const auto qs = ctx->GetOptionalInputDataType(4);
    const auto qo = ctx->GetOptionalInputDataType(5);
    const bool quant = qs != ge::DT_UNDEFINED;
    if ((quant && qs != ge::DT_UINT64) || (!quant && qo != ge::DT_UNDEFINED) || (qo != ge::DT_UNDEFINED) ||
        (*dtype == 1 && quant) || (*dtype == 2 && !quant))
        return ge::GRAPH_FAILED;
    for (size_t i : {size_t(3), size_t(6)}) {
        auto type = ctx->GetOptionalInputDataType(i);
        if (type != ge::DT_UNDEFINED && type != (i == 3 ? ge::DT_FLOAT : ge::DT_FLOAT16))
            return ge::GRAPH_FAILED;
    }
    return ctx->SetOutputDataType(0, quant ? ge::DT_INT8 : ge::DT_FLOAT16);
}
} // namespace
namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(FusedWeightQuantMatmul).InferShape(InferShape).InferDataType(InferDtype).InferShapeRange(InferRange);
}
