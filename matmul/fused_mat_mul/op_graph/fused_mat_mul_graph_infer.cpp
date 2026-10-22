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

bool IsFusedMatMulInputDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT16 || dtype == ge::DT_FLOAT || dtype == ge::DT_BF16;
}

// 模式判定与tiling的NpuArchFusedOpSupport/dtype组合表对齐
bool IsQuantOpType(const char* fused_op_type)
{
    return strcmp(fused_op_type, "quant") == 0 || strcmp(fused_op_type, "relu_quant") == 0;
}

bool IsAddMulOpType(const char* fused_op_type)
{
    return strcmp(fused_op_type, "add") == 0 || strcmp(fused_op_type, "mul") == 0;
}

bool IsScaleAddOpType(const char* fused_op_type) { return strcmp(fused_op_type, "scale_add") == 0; }
} // namespace

ge::graphStatus InferDataTypeForFusedMatMul(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto op_name = context->GetNodeName();
    OP_LOGD(op_name, "Begin to do InferDataTypeFusedMatMul");
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, CUBE_INNER_ERR_REPORT(op_name, "attrs is null"), return ge::GRAPH_FAILED);
    const char* fused_op_type = attrs->GetAttrPointer<char>(kFusedMatMulX3Idx);
    OP_CHECK_IF(fused_op_type == nullptr, CUBE_INNER_ERR_REPORT(op_name, "fused_op_type is null"),
                return ge::GRAPH_FAILED);
    const bool is_quant = IsQuantOpType(fused_op_type);
    const bool is_16cast32 = strcmp(fused_op_type, "16cast32") == 0;
    const bool is_scale_add = IsScaleAddOpType(fused_op_type);
    // add/mul/scale_add要求x3; ""/relu/gelu_erf/gelu_tanh不支持x3(对齐tiling dtype组合表)
    const bool is_x3_required = IsAddMulOpType(fused_op_type) || is_scale_add;
    const ge::DataType a_data_type = context->GetInputDataType(kMatMulX1Idx);
    const ge::DataType b_data_type = context->GetInputDataType(kMatMulX2Idx);
    const ge::DataType bias_data_type = context->GetOptionalInputDataType(kBatchMatMulBiasIdx);
    const ge::DataType c_data_type = context->GetOptionalInputDataType(kFusedMatMulX3Idx);

    OP_CHECK_IF(!IsFusedMatMulInputDtype(a_data_type) || !IsFusedMatMulInputDtype(b_data_type),
                CUBE_INNER_ERR_REPORT(op_name, "input dtype not support"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(a_data_type != b_data_type, CUBE_INNER_ERR_REPORT(op_name, "a data type should be same as b data type"),
                return ge::GRAPH_FAILED);

    // bias: quant仅fp16; scale_add不支持bias; 其余模式与x1同dtype或fp32
    if (bias_data_type != ge::DT_UNDEFINED) {
        const bool bias_ok = is_quant ?
                                 bias_data_type == ge::DT_FLOAT16 :
                                 (!is_scale_add && (bias_data_type == a_data_type || bias_data_type == ge::DT_FLOAT));
        OP_CHECK_IF(!bias_ok, CUBE_INNER_ERR_REPORT(op_name, "bias input dtype not support"), return ge::GRAPH_FAILED);
    }

    if (is_quant) {
        OP_CHECK_IF(a_data_type != ge::DT_FLOAT16 || c_data_type != ge::DT_UINT64,
                    CUBE_INNER_ERR_REPORT(op_name, "quant only supports float16 x1/x2 and uint64 x3"),
                    return ge::GRAPH_FAILED);
        return context->SetOutputDataType(kOutputIdx, ge::DT_INT8);
    }

    // 16进32出: x1/x2必须为fp16/bf16(不允许fp32),不支持x3, y的数据类型固定为fp32
    OP_CHECK_IF(is_16cast32 && a_data_type == ge::DT_FLOAT,
                CUBE_INNER_ERR_REPORT(op_name, "16cast32 only supports float16/bfloat16 x1/x2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(is_16cast32 && c_data_type != ge::DT_UNDEFINED,
                CUBE_INNER_ERR_REPORT(op_name, "16cast32 does not support x3"), return ge::GRAPH_FAILED);
    if (is_16cast32) {
        return context->SetOutputDataType(kOutputIdx, ge::DT_FLOAT);
    }

    OP_CHECK_IF(is_x3_required && c_data_type == ge::DT_UNDEFINED,
                CUBE_INNER_ERR_REPORT(op_name, "x3 is required for add/mul/scale_add"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!is_x3_required && c_data_type != ge::DT_UNDEFINED,
                CUBE_INNER_ERR_REPORT(op_name, "x3 is only supported for add/mul/scale_add"), return ge::GRAPH_FAILED);
    if (c_data_type != ge::DT_UNDEFINED) {
        OP_CHECK_IF(a_data_type != c_data_type,
                    CUBE_INNER_ERR_REPORT(op_name, "c data type should be same as x1 data type"),
                    return ge::GRAPH_FAILED);
    }
    context->SetOutputDataType(kOutputIdx, a_data_type);
    OP_LOGD(op_name, "End to do InferDataTypeFusedMatMul");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(FusedMatMul).InferDataType(InferDataTypeForFusedMatMul);
} // namespace ops
