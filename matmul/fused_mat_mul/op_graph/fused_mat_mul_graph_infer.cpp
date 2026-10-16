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
 * \file fused_mat_mul_graph_infer.cpp
 * \brief
 */
#include <cstring>

#include "error_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kMatMulX1Idx = 0;
constexpr size_t kMatMulX2Idx = 1;
constexpr size_t kBatchMatMulBiasIdx = 2; // input_bias index is different with op_type
constexpr size_t kFusedMatMulX3Idx = 3;
constexpr size_t kOutputIdx = 0;
} // namespace

ge::graphStatus InferDataTypeForFusedMatMul(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto op_name = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, CUBE_INNER_ERR_REPORT(op_name, "attrs is null"), return ge::GRAPH_FAILED);
    const char* fused_op_type = attrs->GetAttrPointer<char>(kFusedMatMulX3Idx);
    OP_CHECK_IF(fused_op_type == nullptr, CUBE_INNER_ERR_REPORT(op_name, "fused_op_type is null"),
                return ge::GRAPH_FAILED);
    const bool is_quant = strcmp(fused_op_type, "quant") == 0 || strcmp(fused_op_type, "relu_quant") == 0;
    const ge::DataType a_data_type = context->GetInputDataType(kMatMulX1Idx);
    const ge::DataType b_data_type = context->GetInputDataType(kMatMulX2Idx);
    const ge::DataType bias_data_type = context->GetOptionalInputDataType(kBatchMatMulBiasIdx);
    const ge::DataType c_data_type = context->GetOptionalInputDataType(kFusedMatMulX3Idx);

    OP_CHECK_IF(((a_data_type != ge::DT_FLOAT16 && a_data_type != ge::DT_BF16 && a_data_type != ge::DT_FLOAT) ||
                 (b_data_type != ge::DT_FLOAT16 && b_data_type != ge::DT_BF16 && b_data_type != ge::DT_FLOAT)),
                CUBE_INNER_ERR_REPORT(op_name, "input dtype not support"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(a_data_type != b_data_type, CUBE_INNER_ERR_REPORT(op_name, "a data type should be same as b data type"),
                return ge::GRAPH_FAILED);

    if (bias_data_type != ge::DT_UNDEFINED) {
        OP_CHECK_IF((is_quant && bias_data_type != ge::DT_FLOAT16) ||
                        (!is_quant && bias_data_type != ge::DT_FLOAT16 && bias_data_type != ge::DT_BF16 &&
                         bias_data_type != ge::DT_FLOAT),
                    CUBE_INNER_ERR_REPORT(op_name, "bias input dtype not support"), return ge::GRAPH_FAILED);
    }

    if (is_quant) {
        OP_CHECK_IF(a_data_type != ge::DT_FLOAT16 || c_data_type != ge::DT_UINT64,
                    CUBE_INNER_ERR_REPORT(op_name, "quant only supports float16 x1/x2 and uint64 x3"),
                    return ge::GRAPH_FAILED);
        return context->SetOutputDataType(kOutputIdx, ge::DT_INT8);
    }

    if (c_data_type != ge::DT_UNDEFINED) {
        OP_CHECK_IF((c_data_type != ge::DT_FLOAT16 && c_data_type != ge::DT_BF16 && c_data_type != ge::DT_FLOAT),
                    CUBE_INNER_ERR_REPORT(op_name, "v_input dtype not support"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(a_data_type != c_data_type,
                    CUBE_INNER_ERR_REPORT(op_name, "c data type should be same as b data type"),
                    return ge::GRAPH_FAILED);
    }

    ge::graphStatus ret = context->SetOutputDataType(kOutputIdx, a_data_type);
    return ret;
}

IMPL_OP(FusedMatMul).InferDataType(InferDataTypeForFusedMatMul);
} // namespace ops
