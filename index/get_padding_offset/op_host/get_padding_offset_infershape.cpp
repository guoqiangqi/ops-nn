/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file get_padding_offset_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
using namespace ge;
namespace ops {
constexpr size_t DIM_0 = 0;
constexpr size_t DIM_1 = 1;
constexpr size_t DIM_2 = 2;
constexpr size_t DIM_3 = 3;
constexpr size_t IN_IDS_IDX = 0;
constexpr size_t IN_CUM_OFFSET_NOW_IDX = 1;
constexpr size_t IN_TOKEN_NUM_IDX = 2;
constexpr size_t IN_SEQ_LEN_IDX = 3;
constexpr size_t OUT_X_REMOVE_PADDING_IDX = 0;
constexpr size_t OUT_CUM_OFFSETS_OUT_IDX = 1;
constexpr size_t OUT_PADDING_OFFSET_IDX = 2;

static ge::graphStatus InferShape4GetPaddingOffset(gert::InferShapeContext* context)
{
    auto const in_ids_shape = context->GetInputShape(IN_IDS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, in_ids_shape);
    auto const in_cum_offset_now_shape = context->GetInputShape(IN_CUM_OFFSET_NOW_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, in_cum_offset_now_shape);
    auto const in_token_num_shape = context->GetInputShape(IN_TOKEN_NUM_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, in_token_num_shape);
    auto const in_seq_len_shape = context->GetInputShape(IN_SEQ_LEN_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, in_seq_len_shape);

    auto out_x_remove_padding_shape = context->GetOutputShape(OUT_X_REMOVE_PADDING_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_x_remove_padding_shape);
    auto out_cum_offsets_padding_shape = context->GetOutputShape(OUT_CUM_OFFSETS_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_cum_offsets_padding_shape);
    auto out_padding_offset_shape = context->GetOutputShape(OUT_PADDING_OFFSET_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_padding_offset_shape);

    if (in_ids_shape->GetDimNum() != DIM_2) {
        OP_LOGE(context, "dim size of inTensor0 is invalid.");
        return ge::GRAPH_FAILED;
    }
    if (in_ids_shape->GetDim(DIM_0) != in_seq_len_shape->GetDim(DIM_0) &&
        in_cum_offset_now_shape->GetDim(DIM_0) != in_seq_len_shape->GetDim(DIM_0)) {
        OP_LOGE(context, "seq len / cum_offsets_now is wrong.");
        return ge::GRAPH_FAILED;
    }

    *out_x_remove_padding_shape = *in_ids_shape;
    *out_cum_offsets_padding_shape = *in_ids_shape;
    *out_padding_offset_shape = *in_ids_shape;

    auto unpadNumel = in_ids_shape->GetShapeSize();

    out_x_remove_padding_shape->SetDim(DIM_0, 1);
    out_x_remove_padding_shape->SetDim(DIM_1, unpadNumel);
    out_padding_offset_shape->SetDim(DIM_0, 1);
    out_padding_offset_shape->SetDim(DIM_0, unpadNumel);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4GetPaddingOffset(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUT_X_REMOVE_PADDING_IDX, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GetPaddingOffset)
    .InferShape(InferShape4GetPaddingOffset)
    .InferDataType(InferDataType4GetPaddingOffset);
} // namespace ops
