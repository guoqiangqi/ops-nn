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
 * \file lru_cache_v2_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace {
constexpr size_t INDEX_LIST_IDX = 0;
constexpr size_t DATA_IDX = 1;
constexpr size_t CACHE_IDX = 2;
constexpr size_t TAG_IDX = 3;

constexpr size_t OUT_DATA_IDX = 0;
constexpr size_t OUT_CACHE_IDX = 1;
constexpr size_t OUT_TAG_IDX = 2;
constexpr size_t OUT_INDEX_OFFSET_IDX = 3;
constexpr size_t OUT_NOT_IN_CACHE_IDX = 4;
constexpr size_t OUT_NOT_IN_CACHE_NUM_IDX = 5;
} // namespace

namespace ops {
ge::graphStatus InferShapeForLRUCacheV2(gert::InferShapeContext* context)
{
    const gert::Shape* indexListShape = context->GetInputShape(INDEX_LIST_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexListShape);
    const gert::Shape* dataShape = context->GetInputShape(DATA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataShape);
    const gert::Shape* cacheShape = context->GetInputShape(CACHE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
    const gert::Shape* tagShape = context->GetInputShape(TAG_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, tagShape);

    *context->GetOutputShape(OUT_DATA_IDX) = *dataShape;
    *context->GetOutputShape(OUT_CACHE_IDX) = *cacheShape;
    *context->GetOutputShape(OUT_TAG_IDX) = *tagShape;
    *context->GetOutputShape(OUT_INDEX_OFFSET_IDX) = *indexListShape;
    *context->GetOutputShape(OUT_NOT_IN_CACHE_IDX) = *indexListShape;

    gert::Shape& numShape = *context->GetOutputShape(OUT_NOT_IN_CACHE_NUM_IDX);
    numShape.SetDimNum(1);
    numShape.SetDim(0, 1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForLRUCacheV2(gert::InferDataTypeContext* context)
{
    auto indexDtype = context->GetInputDataType(INDEX_LIST_IDX);
    auto dataDtype = context->GetInputDataType(DATA_IDX);
    auto tagDtype = context->GetInputDataType(TAG_IDX);

    context->SetOutputDataType(OUT_DATA_IDX, dataDtype);
    context->SetOutputDataType(OUT_CACHE_IDX, dataDtype);
    context->SetOutputDataType(OUT_TAG_IDX, tagDtype);
    context->SetOutputDataType(OUT_INDEX_OFFSET_IDX, indexDtype);
    context->SetOutputDataType(OUT_NOT_IN_CACHE_IDX, indexDtype);
    context->SetOutputDataType(OUT_NOT_IN_CACHE_NUM_IDX, indexDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LRUCacheV2).InferShape(InferShapeForLRUCacheV2).InferDataType(InferDataTypeForLRUCacheV2);
} // namespace ops
