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
 * \file quant_matmul_activation_quant_graph_infer.cpp
 * \brief Graph-level data type inference for QuantMatmulActivationQuant.
 */

#include <string>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "graph/utils/type_utils.h"
#include "op_common/log/log.h"
#include "error_util.h"

namespace ops {
namespace {
constexpr size_t kX1Idx = 0U;
constexpr size_t kYIdx = 0U;
constexpr size_t kYScaleIdx = 1U;
constexpr size_t kActivationTypeAttrIdx = 3U;
constexpr size_t kYDtypeAttrIdx = 4U;
constexpr const char* kOpName = "QuantMatmulActivationQuant";

bool IsSupportedYDtype(const int64_t yDtype)
{
    return yDtype == static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN) || yDtype == static_cast<int64_t>(ge::DT_FLOAT8_E5M2) ||
           yDtype == static_cast<int64_t>(ge::DT_FLOAT4_E2M1);
}

ge::graphStatus InferDataTypeForQuantMatmulActivationQuant(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE(kOpName, "[InferDataType] context is null.");
        return ge::GRAPH_FAILED;
    }
    int64_t yDtype = -1;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* yDtypePtr = attrs->GetAttrPointer<int64_t>(kYDtypeAttrIdx);
        if (yDtypePtr != nullptr) {
            yDtype = *yDtypePtr;
        }
    }
    if (yDtype < 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "y_dtype", "missing", "y_dtype must be specified");
        return ge::GRAPH_FAILED;
    }
    if (!IsSupportedYDtype(yDtype)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "y_dtype", std::to_string(yDtype).c_str(),
                                              "y dtype must be one of float8_e4m3fn/float8_e5m2/float4_e2m1");
        return ge::GRAPH_FAILED;
    }
    const auto* activation = attrs == nullptr ? nullptr : attrs->GetAttrPointer<char>(kActivationTypeAttrIdx);
    if (activation != nullptr && std::string(activation) == "swiglu" &&
        yDtype != static_cast<int64_t>(context->GetInputDataType(kX1Idx))) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "y_dtype, x1 dtype",
            (std::to_string(yDtype) + ", " + ge::TypeUtils::DataTypeToSerialString(context->GetInputDataType(kX1Idx)))
                .c_str(),
            "SwiGLU requires y_dtype to match x1");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(kYIdx, static_cast<ge::DataType>(yDtype)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(kOpName, "[InferDataType] set y dtype failed.");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(kYScaleIdx, ge::DT_FLOAT8_E8M0) != ge::GRAPH_SUCCESS) {
        OP_LOGE(kOpName, "[InferDataType] set y_scale dtype failed.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "QuantMatmulActivationQuant set y dtype %lld", static_cast<long long>(yDtype));
    return ge::GRAPH_SUCCESS;
}
} // namespace

// op_host infershape.cpp already occupies IMPL_OP_INFERSHAPE for this operator, so the graph-level
// callback is registered through the IMPL_OP chain to keep a single registration unit.
IMPL_OP(QuantMatmulActivationQuant).InferDataType(InferDataTypeForQuantMatmulActivationQuant);
} // namespace ops
