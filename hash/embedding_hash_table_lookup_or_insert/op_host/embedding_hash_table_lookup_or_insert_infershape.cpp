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
 * \file embedding_hash_table_lookup_or_insert.cc
 * \brief embedding_hash_table_lookup_or_insert
 */

#include <cstdint>
#include <string>

#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "op_host/tiling_templates_registry.h"
#include "log/log.h"

using namespace ge;

namespace {
constexpr size_t EMBEDDING_HASHTABLE_INPUT_KEY_IDX = 1;
constexpr size_t EMBEDDING_HASHTABLE_ATTR_EMBEDDING_DIM_IDX = 1;
constexpr int64_t UNKNOWN_RANK_DIM = -2;
constexpr int64_t UNKNOWN_DIM_VALUE = -1;
static constexpr int64_t INPUT_NODE_NUM = 2;
static constexpr int64_t TABLE_HANDLES_IDX = 0;
static constexpr int64_t KEYS_IDX = 1;
static constexpr int64_t VALUES_IDX = 0;
} // namespace

namespace ops {
ge::graphStatus InferShapeForLookupOrInsert(gert::InferShapeContext* context)
{
    auto key_shape = context->GetInputShape(EMBEDDING_HASHTABLE_INPUT_KEY_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, key_shape);
    auto out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);

    // kernel 读取 table_handle 首元素作为句柄结构地址：形状已知时至少 1 个元素
    auto handle_shape = context->GetInputShape(TABLE_HANDLES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, handle_shape);
    if (!Ops::Base::IsUnknownRank(*handle_shape) && !Ops::Base::IsUnknownShape(*handle_shape)) {
        OP_CHECK_IF(handle_shape->GetShapeSize() < 1,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "table_handle",
                                                  std::to_string(handle_shape->GetShapeSize()).c_str(),
                                                  "greater than or equal to 1"),
                    return GRAPH_FAILED);
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto embedding_dims = attrs->GetAttrPointer<int64_t>(EMBEDDING_HASHTABLE_ATTR_EMBEDDING_DIM_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, embedding_dims);
    OP_CHECK_IF(*embedding_dims <= 0 || *embedding_dims > static_cast<int64_t>(INT32_MAX),
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "embedding_dim",
                                          std::to_string(*embedding_dims).c_str(), "in the range (0, 2^31 - 1]"),
                return GRAPH_FAILED);

    // 输出形状恒为二维 [keys 元素数, embedding_dim]；输入秩未知（整形状 [-2]）时仅元素数未知
    int64_t input_shape_len = key_shape->GetDimNum();
    if (input_shape_len == 1 && key_shape->GetDim(0) == UNKNOWN_RANK_DIM) {
        out_shape->SetDimNum(2);
        out_shape->SetDim(0, UNKNOWN_DIM_VALUE);
        out_shape->SetDim(1, *embedding_dims);
        return GRAPH_SUCCESS;
    }

    // 未知维 -1：输出首维暂缓为 -1；其它负值非法；已知维连乘带溢出保护
    int64_t key_size = 1;
    bool has_unknown_dim = false;
    for (int64_t i = 0; i < input_shape_len; ++i) {
        int64_t dim = key_shape->GetDim(i);
        if (dim == UNKNOWN_DIM_VALUE) {
            has_unknown_dim = true;
            continue;
        }
        OP_CHECK_IF(dim < 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "keys", std::to_string(dim).c_str(),
                                                 "non-negative or -1"),
                    return GRAPH_FAILED);
        OP_CHECK_IF(dim != 0 && key_size > INT64_MAX / dim,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), "keys", std::to_string(dim).c_str(),
                        "a value whose product over all keys dims fits in int64"),
                    return GRAPH_FAILED);
        key_size *= dim;
    }
    out_shape->SetDimNum(2);
    out_shape->SetDim(0, has_unknown_dim ? UNKNOWN_DIM_VALUE : key_size);
    out_shape->SetDim(1, *embedding_dims);
    return GRAPH_SUCCESS;
}

graphStatus InferDtypeForLookupOrInsert(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDtypeForLookupOrInsert rt2.0");
    int64_t totalInNum = context->GetComputeNodeInputNum();
    if (!(totalInNum == INPUT_NODE_NUM)) {
        return GRAPH_FAILED;
    }
    auto tableHandleDtype = context->GetInputDataType(TABLE_HANDLES_IDX); // table_handle
    OP_CHECK_IF(tableHandleDtype != DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "table_handle",
                                          ge::TypeUtils::DataTypeToSerialString(tableHandleDtype).c_str(), "int64"),
                return ge::GRAPH_FAILED);

    auto keysDtype = context->GetInputDataType(KEYS_IDX); // keys
    OP_CHECK_IF(keysDtype != DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "keys",
                                          ge::TypeUtils::DataTypeToSerialString(keysDtype).c_str(), "int64"),
                return ge::GRAPH_FAILED);

    auto valuesDtype = context->GetOutputDataType(VALUES_IDX); // values
    if (valuesDtype == DT_UNDEFINED) {
        // 输出 dtype 未预填时由本回调推导（values 恒为 float），而不是拒绝
        context->SetOutputDataType(VALUES_IDX, DT_FLOAT);
    } else {
        OP_CHECK_IF(valuesDtype != DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "values",
                                              ge::TypeUtils::DataTypeToSerialString(valuesDtype).c_str(), "float"),
                    return ge::GRAPH_FAILED);
    }
    OP_LOGD(context->GetNodeName(), "End to do InferDtypeForLookupOrInsert");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EmbeddingHashTableLookupOrInsert)
    .InferShape(InferShapeForLookupOrInsert)
    .InferDataType(InferDtypeForLookupOrInsert);
} // namespace ops