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
 * \file dynamic_gru_v2_hidden_v2_infershape.cpp
 * \brief InferShape of DynamicGRUV2HiddenV2: all six outputs share the shape (T, B, H).
 */

#include <cstdint>
#include <string>
#include <vector>

#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "log/log.h"

using namespace ge;

namespace ops {
namespace {
// IR 端口索引（与 op_graph/*_proto.h 一致）
constexpr size_t XW_IDX = 0U;
constexpr size_t WEIGHT_IDX = 1U;
constexpr size_t BIAS_IDX = 2U;
constexpr size_t SEQ_IDX = 3U;
constexpr size_t INIT_IDX = 4U;
constexpr size_t OUTPUT_NUM = 6U;

constexpr size_t RANK_2D = 2U;
constexpr size_t RANK_3D = 3U;
constexpr int64_t GATE_NUM = 3;

bool IsKnownDim(int64_t dim)
{
    return dim >= 0;
}

bool DimsCompatible(int64_t lhs, int64_t rhs)
{
    return lhs == rhs || !IsKnownDim(lhs) || !IsKnownDim(rhs);
}

const char* GetNodeName(const gert::InferShapeContext* context)
{
    const char* name = context->GetNodeName();
    return name == nullptr ? "DynamicGruV2HiddenV2" : name;
}

// 校验可选输入；缺省（图端口未连接）时跳过。已推导出的 T/B/H 用兼容比较（-1 视为未知）。
bool CheckOptionalShape(const gert::InferShapeContext* context, size_t irIndex, int64_t timeStep, int64_t batch,
                        int64_t hidden)
{
    const gert::Shape* shape = context->GetOptionalInputShape(irIndex);
    if (shape == nullptr || Ops::Base::IsUnknownRank(*shape)) {
        return true;
    }
    const char* nodeName = GetNodeName(context);
    if (irIndex == BIAS_IDX) {
        if (shape->GetDimNum() != 1U || !DimsCompatible(shape->GetDim(0), hidden * GATE_NUM)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "bias_hidden", Ops::Base::ToString(*shape),
                                                  "bias_hidden must be 1D [3H].");
            return false;
        }
        return true;
    }
    if (irIndex == SEQ_IDX) {
        if (shape->GetDimNum() == 1U) {
            if (!DimsCompatible(shape->GetDim(0), batch)) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "seq_length", Ops::Base::ToString(*shape),
                                                      "an int32 seq_length must be 1D with at least B elements.");
                return false;
            }
            return true;
        }
        if (shape->GetDimNum() == RANK_3D && DimsCompatible(shape->GetDim(0), timeStep) &&
            DimsCompatible(shape->GetDim(1), batch) && DimsCompatible(shape->GetDim(2), hidden)) {
            return true;
        }
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "seq_length", Ops::Base::ToString(*shape),
                                              "seq_length must be an int32 length table [B] or a float16 mask "
                                              "[T, B, H].");
        return false;
    }
    if (irIndex == INIT_IDX) {
        if (shape->GetDimNum() == RANK_2D && DimsCompatible(shape->GetDim(0), batch) &&
            DimsCompatible(shape->GetDim(1), hidden)) {
            return true;
        }
        if (shape->GetDimNum() == RANK_3D && DimsCompatible(shape->GetDim(0), 1) &&
            DimsCompatible(shape->GetDim(1), batch) && DimsCompatible(shape->GetDim(2), hidden)) {
            return true;
        }
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "init_h", Ops::Base::ToString(*shape),
                                              "init_h must be [1, B, H] or [B, H].");
        return false;
    }
    return true;
}
} // namespace

static ge::graphStatus InferShapeForDynamicGruV2HiddenV2(gert::InferShapeContext* context)
{
    const char* nodeName = GetNodeName(context);
    const gert::Shape* xw = context->GetRequiredInputShape(XW_IDX);
    const gert::Shape* weight = context->GetRequiredInputShape(WEIGHT_IDX);
    if (xw == nullptr || weight == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(nodeName, xw == nullptr ? "x_weight_input" : "weight_hidden");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < OUTPUT_NUM; ++i) {
        if (context->GetOutputShape(i) == nullptr) {
            OP_LOGE_WITHOUT_REPORT(nodeName, "%s", "InferShape output shape object is unavailable.");
            return ge::GRAPH_FAILED;
        }
    }

    // 未知 rank：六个输出统一传播未知 rank。
    if (Ops::Base::IsUnknownRank(*xw)) {
        for (size_t i = 0U; i < OUTPUT_NUM; ++i) {
            Ops::Base::SetUnknownRank(*context->GetOutputShape(i));
        }
        return ge::GRAPH_SUCCESS;
    }
    if (xw->GetDimNum() != RANK_3D) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_weight_input", Ops::Base::ToString(*xw),
                                              "x_weight_input must be 3D [T, B, 3H].");
        return ge::GRAPH_FAILED;
    }

    const int64_t timeStep = xw->GetDim(0);
    const int64_t batch = xw->GetDim(1);
    const int64_t gates = xw->GetDim(2);
    if (IsKnownDim(gates) && gates % GATE_NUM != 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_weight_input", Ops::Base::ToString(*xw),
                                              "the last dimension of x_weight_input must be 3*H.");
        return ge::GRAPH_FAILED;
    }
    const int64_t hidden = IsKnownDim(gates) ? gates / GATE_NUM : -1;

    // weight_hidden 必须是 [H, 3H]；未知 rank 时跳过。
    if (!Ops::Base::IsUnknownRank(*weight)) {
        if (weight->GetDimNum() != RANK_2D ||
            !DimsCompatible(weight->GetDim(0), hidden) || !DimsCompatible(weight->GetDim(1), gates)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "weight_hidden", Ops::Base::ToString(*weight),
                                                  "weight_hidden must be [H, 3H].");
            return ge::GRAPH_FAILED;
        }
    }

    for (size_t idx : {BIAS_IDX, SEQ_IDX, INIT_IDX}) {
        if (!CheckOptionalShape(context, idx, timeStep, batch, hidden)) {
            return ge::GRAPH_FAILED;
        }
    }

    gert::Shape outShape;
    outShape.SetDimNum(RANK_3D);
    outShape.SetDim(0U, timeStep);
    outShape.SetDim(1U, batch);
    outShape.SetDim(2U, hidden);
    for (size_t i = 0U; i < OUTPUT_NUM; ++i) {
        *context->GetOutputShape(i) = outShape;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DynamicGruV2HiddenV2).InferShape(InferShapeForDynamicGruV2HiddenV2);

} // namespace ops
