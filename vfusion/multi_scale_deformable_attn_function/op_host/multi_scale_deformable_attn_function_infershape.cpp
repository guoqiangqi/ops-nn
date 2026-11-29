/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file multi_scale_deformable_attn_function_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;
namespace {
constexpr size_t INPUT_VALUE_INDEX = 0;
constexpr size_t INPUT_LOCAT_INDEX = 3;
constexpr size_t INPUT_ATTN_WEIGHT_INDEX = 4;
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t INPUT_VALUE_RANK = 4;
constexpr size_t INPUT_LOCAT_RANK = 6;
constexpr size_t INPUT_ATTN_WEIGHT_RANK = 5;
constexpr size_t INPUT_VALUE_DIM_0 = 0;
constexpr size_t INPUT_VALUE_DIM_1 = 1;
constexpr size_t INPUT_VALUE_DIM_3 = 3;
constexpr size_t INPUT_LOCAT_DIM_5 = 5;
constexpr size_t INPUT_LOCAT_DIM_4 = 4;
constexpr size_t INPUT_LOCAT_POINTS_DIM = 4;
constexpr size_t INPUT_LOCAT_POINTS_DIM_TRANSPOSE = 3;
constexpr size_t INPUT_LOCAT_DIM_2 = 2;
constexpr size_t INPUT_LOCAT_DIM_1 = 1;
constexpr size_t INPUT_ATTN_WEIGHT_QUERY_DIM = 1;
constexpr size_t INPUT_ATTN_WEIGHT_QUERY_DIM_TRANSPOSE = 4;
constexpr size_t INPUT_ATTN_WEIGHT_HEADS_DIM = 2;
constexpr size_t INPUT_ATTN_WEIGHT_HEADS_DIM_TRANSPOSE = 1;
constexpr size_t INPUT_ATTN_WEIGHT_POINTS_DIM = 4;
constexpr size_t INPUT_ATTN_WEIGHT_POINTS_DIM_TRANSPOSE = 3;
constexpr int64_t SAMPLING_COORDINATE_SIZE = 2;
constexpr size_t OUTPUT_DIM_0 = 0;
constexpr size_t OUTPUT_DIM_1 = 1;
constexpr size_t OUTPUT_DIM_2 = 2;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForMultiScaleDeformableAttnFunction(gert::InferShapeContext* context)
{
    const gert::Shape* valueShape = context->GetInputShape(INPUT_VALUE_INDEX);
    if (valueShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* samplingLocationsShape = context->GetInputShape(INPUT_LOCAT_INDEX);
    if (samplingLocationsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* attentionWeightsShape = context->GetInputShape(INPUT_ATTN_WEIGHT_INDEX);
    if (attentionWeightsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (Ops::Base::IsUnknownRank(*valueShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }
    if (Ops::Base::IsUnknownRank(*samplingLocationsShape) || Ops::Base::IsUnknownRank(*attentionWeightsShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }
    if (valueShape->GetDimNum() != INPUT_VALUE_RANK || samplingLocationsShape->GetDimNum() != INPUT_LOCAT_RANK ||
        attentionWeightsShape->GetDimNum() != INPUT_ATTN_WEIGHT_RANK) {
        return ge::GRAPH_FAILED;
    }
    const int64_t samplingDim1 = samplingLocationsShape->GetDim(INPUT_LOCAT_DIM_1);
    const int64_t samplingQueryDim = samplingLocationsShape->GetDim(INPUT_LOCAT_DIM_5);
    const int64_t samplingHeadsCandidate = samplingLocationsShape->GetDim(INPUT_LOCAT_DIM_2);
    const int64_t valueHeadsNonTranspose = valueShape->GetDim(INPUT_LOCAT_DIM_2);
    const int64_t valueHeadsTranspose = valueShape->GetDim(INPUT_VALUE_DIM_1);
    const int64_t attentionHeadsNonTranspose = attentionWeightsShape->GetDim(INPUT_ATTN_WEIGHT_HEADS_DIM);
    const int64_t attentionHeadsTranspose = attentionWeightsShape->GetDim(INPUT_ATTN_WEIGHT_HEADS_DIM_TRANSPOSE);
    const int64_t attentionDim1 = attentionWeightsShape->GetDim(INPUT_ATTN_WEIGHT_QUERY_DIM);
    const bool nonTransposeHeadsMatch = samplingHeadsCandidate >= 0 && valueHeadsNonTranspose >= 0 &&
                                        attentionHeadsNonTranspose >= 0 &&
                                        samplingHeadsCandidate == valueHeadsNonTranspose &&
                                        samplingHeadsCandidate == attentionHeadsNonTranspose;
    const bool transposeHeadsMatch = samplingDim1 >= 0 && valueHeadsTranspose >= 0 && attentionHeadsTranspose >= 0 &&
                                     samplingDim1 == valueHeadsTranspose && samplingDim1 == attentionHeadsTranspose;
    bool isTranspose = false;
    // Tiling uses attention_weights dim 1 to select the layout. Keep InferShape
    // on the same source when that dimension is known.
    if (attentionDim1 >= 32) {
        isTranspose = false;
    } else if (attentionDim1 >= 0) {
        isTranspose = true;
    } else if (samplingDim1 >= 32) {
        isTranspose = false;
    } else if (samplingQueryDim >= 32) {
        isTranspose = true;
    } else if (samplingDim1 < 0 && samplingQueryDim >= 0) {
        isTranspose = false;
    } else if (samplingDim1 >= 0 && samplingQueryDim < 0) {
        isTranspose = true;
    } else if (nonTransposeHeadsMatch != transposeHeadsMatch) {
        isTranspose = transposeHeadsMatch;
    } else {
        isTranspose = samplingDim1 < 32;
    }
    size_t samplingHeadsDim = INPUT_LOCAT_DIM_2;
    size_t samplingQueriesDim = INPUT_LOCAT_DIM_1;
    size_t attentionQueriesDim = INPUT_ATTN_WEIGHT_QUERY_DIM;
    size_t attentionHeadsDim = INPUT_ATTN_WEIGHT_HEADS_DIM;
    size_t samplingCoordinatesDim = INPUT_LOCAT_DIM_5;
    size_t samplingPointsDim = INPUT_LOCAT_POINTS_DIM;
    size_t attentionPointsDim = INPUT_ATTN_WEIGHT_POINTS_DIM;
    if (isTranspose) {
        samplingHeadsDim = INPUT_LOCAT_DIM_1;
        samplingQueriesDim = INPUT_LOCAT_DIM_5;
        attentionQueriesDim = INPUT_ATTN_WEIGHT_QUERY_DIM_TRANSPOSE;
        attentionHeadsDim = INPUT_ATTN_WEIGHT_HEADS_DIM_TRANSPOSE;
        samplingCoordinatesDim = INPUT_LOCAT_DIM_4;
        samplingPointsDim = INPUT_LOCAT_POINTS_DIM_TRANSPOSE;
        attentionPointsDim = INPUT_ATTN_WEIGHT_POINTS_DIM_TRANSPOSE;
    }
    // Keep indices for sampling_locations and attention_weights separate: transpose layouts
    // place query at sampling dim 5, while attention_weights remains rank 5 (query at dim 4).
    if (samplingHeadsDim >= samplingLocationsShape->GetDimNum() ||
        samplingQueriesDim >= samplingLocationsShape->GetDimNum() ||
        samplingCoordinatesDim >= samplingLocationsShape->GetDimNum() ||
        samplingPointsDim >= samplingLocationsShape->GetDimNum() ||
        attentionHeadsDim >= attentionWeightsShape->GetDimNum() ||
        attentionQueriesDim >= attentionWeightsShape->GetDimNum() ||
        attentionPointsDim >= attentionWeightsShape->GetDimNum() || samplingHeadsDim >= valueShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    const int64_t samplingCoordinates = samplingLocationsShape->GetDim(samplingCoordinatesDim);
    if (samplingCoordinates >= 0 && samplingCoordinates != SAMPLING_COORDINATE_SIZE) {
        return ge::GRAPH_FAILED;
    }
    const int64_t samplingHeads = samplingLocationsShape->GetDim(samplingHeadsDim);
    const int64_t attentionHeads = attentionWeightsShape->GetDim(attentionHeadsDim);
    const int64_t valueHeads = valueShape->GetDim(samplingHeadsDim);
    if ((samplingHeads >= 0 && attentionHeads >= 0 && samplingHeads != attentionHeads) ||
        (samplingHeads >= 0 && valueHeads >= 0 && samplingHeads != valueHeads) ||
        (attentionHeads >= 0 && valueHeads >= 0 && attentionHeads != valueHeads)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t samplingQueries = samplingLocationsShape->GetDim(samplingQueriesDim);
    const int64_t attentionQueries = attentionWeightsShape->GetDim(attentionQueriesDim);
    if (samplingQueries >= 0 && attentionQueries >= 0 && samplingQueries != attentionQueries) {
        return ge::GRAPH_FAILED;
    }
    const int64_t samplingPoints = samplingLocationsShape->GetDim(samplingPointsDim);
    const int64_t attentionPoints = attentionWeightsShape->GetDim(attentionPointsDim);
    if (samplingPoints >= 0 && attentionPoints >= 0 && samplingPoints != attentionPoints) {
        return ge::GRAPH_FAILED;
    }
    const size_t outputRank = 3;
    yShape->SetDimNum(outputRank);

    yShape->SetDim(OUTPUT_DIM_0, valueShape->GetDim(INPUT_VALUE_DIM_0));
    yShape->SetDim(OUTPUT_DIM_1, samplingLocationsShape->GetDim(samplingQueriesDim));
    const int64_t valueEmbedDim = valueShape->GetDim(INPUT_VALUE_DIM_3);
    if (samplingHeads < 0 || valueEmbedDim < 0) {
        yShape->SetDim(OUTPUT_DIM_2, -1);
    } else {
        yShape->SetDim(OUTPUT_DIM_2, samplingHeads * valueEmbedDim);
    }

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForMultiScaleDeformableAttnFunction(gert::InferDataTypeContext* context)
{
    const ge::DataType value_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, value_dtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MultiScaleDeformableAttnFunction)
    .InferShape(InferShapeForMultiScaleDeformableAttnFunction)
    .InferDataType(InferDataTypeForMultiScaleDeformableAttnFunction);
} // namespace ops
