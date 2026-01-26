/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_hash_table_evict_infershape.cpp
 * \brief embedding_hash_table_evict
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr int64_t INPUT_TABLE_HANDLE_IDX = 0;
constexpr int64_t INPUT_KEYS_IDX = 1;
constexpr int64_t INPUT_SAMPLED_VALUES_IDX = 2;
} // namespace

ge::graphStatus InferShape4EmbeddingHashTableEvict([[maybe_unused]] gert::InferShapeContext *context)
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4EmbeddingHashTableEvict(gert::InferDataTypeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to infer data type for EmbeddingHashTableEvict.");

    auto tableHandleType = context->GetInputDataType(INPUT_TABLE_HANDLE_IDX);
    OP_CHECK_IF(tableHandleType != DT_INT64,
        OP_LOGE(context->GetNodeName(), "table_handle dtype[%d] is not int64.", tableHandleType),
        return ge::GRAPH_FAILED);

    auto keysType = context->GetInputDataType(INPUT_KEYS_IDX);
    OP_CHECK_IF(keysType != DT_INT64,
        OP_LOGE(context->GetNodeName(), "keys dtype[%d] is not int64.", keysType),
        return ge::GRAPH_FAILED);

    auto sampledValuesType = context->GetOptionalInputDataType(INPUT_SAMPLED_VALUES_IDX);
    bool hasSampledValues = ((sampledValuesType != ge::DT_UNDEFINED) && (sampledValuesType != ge::DT_MAX));
    if (hasSampledValues) {
        OP_CHECK_IF(sampledValuesType != DT_FLOAT,
            OP_LOGE(context->GetNodeName(), "sampled_values dtype[%d] is not float.", sampledValuesType),
            return ge::GRAPH_FAILED);
    }

    OP_LOGD(context->GetNodeName(), "End to infer data type for EmbeddingHashTableEvict.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EmbeddingHashTableEvict)
    .InferShape(InferShape4EmbeddingHashTableEvict)
    .InferDataType(InferDataType4EmbeddingHashTableEvict);
} // namespace ops
