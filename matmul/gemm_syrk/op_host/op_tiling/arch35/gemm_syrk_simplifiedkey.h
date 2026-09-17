/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_simplifiedkey.h
 * \brief GemmSyrk simplified key: formats and dtypes of a and the in-place c,
 * plus the transpose_x bit (it selects a different kernel template).
 */
#pragma once

#include "exe_graph/runtime/tiling_context.h"
#include "log/log.h"
#include "error_util.h"

namespace optiling {
namespace gemm_syrk {
inline ge::graphStatus GenSimplifiedKey(gert::TilingContext* context, ge::char_t* simplifiedKey)
{
    static constexpr size_t DEST_MAX = 100;
    static constexpr size_t MAX_LEN_SIMPLIFIED_KEY = 256;
    static constexpr int32_t INPUT_A = 0;
    static constexpr int32_t INPUT_C = 1;
    static constexpr size_t ATTR_TRANSPOSE_X = 2;
    OP_LOGI(context->GetNodeName(), "Enter genSimplifiedKey.");
    OP_TILING_CHECK(simplifiedKey == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "simplifiedKey is null"),
                    return ge::GRAPH_FAILED);

    OPS_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(INPUT_A));
    OPS_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(INPUT_C));
    OPS_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputDesc(0));

    auto aFormat = context->GetInputDesc(INPUT_A)->GetStorageFormat();
    auto cFormat = context->GetInputDesc(INPUT_C)->GetStorageFormat();
    auto outFormat = context->GetOutputDesc(0)->GetStorageFormat();
    auto aDataType = context->GetInputDesc(INPUT_A)->GetDataType();
    auto cDataType = context->GetInputDesc(INPUT_C)->GetDataType();
    auto outDataType = context->GetOutputDesc(0)->GetDataType();
    const auto* attrs = context->GetAttrs();
    const auto* transposeX = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(ATTR_TRANSPOSE_X);
    const bool isTransposeX = transposeX != nullptr && *transposeX;

    std::string simpleKeyTemp = "";
    strcat_s(simplifiedKey, DEST_MAX, "diy,");
    simpleKeyTemp.append(std::to_string(aFormat))
        .append("/")
        .append(std::to_string(cFormat))
        .append("/")
        .append(std::to_string(outFormat))
        .append("/")
        .append(std::to_string(aDataType))
        .append("/")
        .append(std::to_string(cDataType))
        .append("/")
        .append(std::to_string(outDataType))
        .append("/")
        .append(isTransposeX ? "1" : "0");
    errno_t err = strcat_s(simplifiedKey, DEST_MAX, simpleKeyTemp.c_str());
    if (err != 0) {
        CUBE_INNER_ERR_REPORT(context->GetNodeName(), "strcat_s failed with error code %d.", err);
        return ge::GRAPH_FAILED;
    }

    OP_TILING_CHECK(strlen(simplifiedKey) > MAX_LEN_SIMPLIFIED_KEY,
                    CUBE_INNER_ERR_REPORT(context->GetNodeName(), "len of simplifiedKey exceeds max length."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}
} // namespace gemm_syrk
} // namespace optiling
