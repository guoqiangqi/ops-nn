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
 enum class INPUT_INDEX: uint32_t {
     TABLE_HANDLE = 0,
     KEYS = 1,
     SAMPLED_VALUES = 2,
 };

 enum class OUTPUT_INDEX: uint32_t {
     TABLE_HANDLE = 0,
 };

 enum class ATTR_INDEX: uint32_t {
     TABLE_CAP = 0,
     EMBEDDING_DIM = 1,
     INIT_MODE = 2,
     CONST_VAL = 3,
 };
} // namespace

ge::graphStatus InferDataTypeForEmbeddingHashTableEvict(gert::InferDataTypeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to infer data type for EmbeddingHashTableEvict.");

    auto handleInDataType = context->GetInputDataType(static_cast<uint32_t>(INPUT_INDEX::TABLE_HANDLE));
    OP_CHECK_IF(handleInDataType != DT_INT64, OP_LOGE(context->GetNodeName(),
        "table_handle dtype[%d] is not int64.", handleInDataType), return ge::GRAPH_FAILED);

    auto keysDataType = context->GetInputDataType(static_cast<uint32_t>(INPUT_INDEX::KEYS));
    OP_CHECK_IF(keysDataType != DT_INT64, OP_LOGE(context->GetNodeName(),
        "keys dtype[%d] is not int64.", keysDataType), return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "End to infer data type for EmbeddingHashTableEvict.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EmbeddingHashTableEvict)
    .InferDataType(InferDataTypeForEmbeddingHashTableEvict);
} // namespace ops
