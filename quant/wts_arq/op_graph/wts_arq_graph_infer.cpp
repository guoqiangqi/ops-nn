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
 * \file wts_arq_graph_infer.cpp
 * \brief WtsARQ graph infer resource.
 */
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "wts_arq_proto.h"

#include <string>

using namespace ge;
namespace ops {

static constexpr uint32_t INPUT_W_IDX = 0;
static constexpr uint32_t INPUT_W_MIN_IDX = 1;
static constexpr uint32_t INPUT_W_MAX_IDX = 2;
static constexpr uint32_t OUTPUT_Y_IDX = 0;

static ge::graphStatus InferDataTypeForWtsARQ(gert::InferDataTypeContext* context)
{
    const ge::DataType wDtype = context->GetInputDataType(INPUT_W_IDX);
    const ge::DataType wMinDtype = context->GetInputDataType(INPUT_W_MIN_IDX);
    const ge::DataType wMaxDtype = context->GetInputDataType(INPUT_W_MAX_IDX);

    if (wDtype != ge::DT_FLOAT16 && wDtype != ge::DT_FLOAT) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype);
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "w", dtypeStr.c_str(), "DT_FLOAT16, DT_FLOAT");
        return ge::GRAPH_FAILED;
    }
    if (wDtype != wMinDtype) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype) + ", " +
                                     ge::TypeUtils::DataTypeToSerialString(wMinDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "w, w_min", dtypeStr.c_str(),
                                               "The type of w_min must be same as w");
        return ge::GRAPH_FAILED;
    }
    if (wDtype != wMaxDtype) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype) + ", " +
                                     ge::TypeUtils::DataTypeToSerialString(wMaxDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "w, w_max", dtypeStr.c_str(),
                                               "The type of w_max must be same as w");
        return ge::GRAPH_FAILED;
    }

    context->SetOutputDataType(OUTPUT_Y_IDX, wDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(WtsARQ).InferDataType(InferDataTypeForWtsARQ);
} // namespace ops

namespace ge {
// GEIR session route (InferFuncV1 + verify chain) uses the old-style verify registered in
// OperatorFactory. The built-in WtsARQVerify only checks dtype consistency; add the whitelist
// check (spec error_codes: dtype_not_supported) plus the same consistency checks here so that
// illegal dtypes are rejected at the infershape pass, before FE precision-refine inserts casts.
IMPLEMT_VERIFIER(WtsARQ, WtsARQDtypeVerify)
{
    const ge::TensorDesc wDesc = op.GetInputDesc("w");
    const ge::TensorDesc wMinDesc = op.GetInputDesc("w_min");
    const ge::TensorDesc wMaxDesc = op.GetInputDesc("w_max");
    const ge::DataType wDtype = wDesc.GetDataType();
    const std::string nodeNameStr = op.GetName();
    const char *nodeName = nodeNameStr.c_str();

    if (wDtype != ge::DT_FLOAT16 && wDtype != ge::DT_FLOAT) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype);
        OP_LOGE_FOR_INVALID_DTYPE(nodeName, "w", dtypeStr.c_str(), "DT_FLOAT16, DT_FLOAT");
        return ge::GRAPH_FAILED;
    }
    if (wMinDesc.GetDataType() != wDtype) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype) + ", " +
                                     ge::TypeUtils::DataTypeToSerialString(wMinDesc.GetDataType());
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(nodeName, "w, w_min", dtypeStr.c_str(),
                                               "The type of w_min must be same as w");
        return ge::GRAPH_FAILED;
    }
    if (wMaxDesc.GetDataType() != wDtype) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype) + ", " +
                                     ge::TypeUtils::DataTypeToSerialString(wMaxDesc.GetDataType());
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(nodeName, "w, w_max", dtypeStr.c_str(),
                                               "The type of w_max must be same as w");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

VERIFY_FUNC_REG(WtsARQ, WtsARQDtypeVerify);
} // namespace ge
