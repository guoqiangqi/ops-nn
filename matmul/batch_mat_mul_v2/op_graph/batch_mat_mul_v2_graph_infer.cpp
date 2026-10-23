/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "error_util.h"
#include "log/log.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t BATCH_MATMUL_X1_IDX = 0;
constexpr size_t BATCH_MATMUL_X2_IDX = 1;
constexpr size_t BATCH_MATMUL_BIAS_IDX = 2;
constexpr size_t BATCH_MATMUL_Y_IDX = 0;

bool IsBatchMatMulV2InputDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_INT32 || dtype == ge::DT_INT8 ||
           dtype == ge::DT_INT4 || dtype == ge::DT_BF16 || dtype == ge::DT_HIFLOAT8;
}

bool IsBatchMatMulV2BiasDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_INT32 || dtype == ge::DT_BF16;
}

// x1/x2为int8/int4时输出为int32(整数累加),其余场景输出与x1一致
ge::DataType GetBatchMatMulV2BaseOutDtype(ge::DataType x1Dtype)
{
    return (x1Dtype == ge::DT_INT8 || x1Dtype == ge::DT_INT4) ? ge::DT_INT32 : x1Dtype;
}
} // namespace

ge::graphStatus InferDataTypeBatchMatMulV2(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeBatchMatMulV2");
    const ge::DataType x1Dtype = context->GetInputDataType(BATCH_MATMUL_X1_IDX);
    const ge::DataType x2Dtype = context->GetInputDataType(BATCH_MATMUL_X2_IDX);
    const ge::DataType biasDtype = context->GetOptionalInputDataType(BATCH_MATMUL_BIAS_IDX);
    OP_CHECK_IF(
        !IsBatchMatMulV2InputDtype(x1Dtype) || !IsBatchMatMulV2InputDtype(x2Dtype),
        CUBE_INNER_ERR_REPORT(context->GetNodeName(),
                              "x1/x2 dtype only support float32, float16, int32, int8, int4, bfloat16, hifloat8"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1Dtype != x2Dtype,
                CUBE_INNER_ERR_REPORT(context->GetNodeName(), "x1 dtype should be same as x2 dtype"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        biasDtype != ge::DT_UNDEFINED && !IsBatchMatMulV2BiasDtype(biasDtype),
        CUBE_INNER_ERR_REPORT(context->GetNodeName(), "bias dtype only support float32, float16, int32, bfloat16"),
        return ge::GRAPH_FAILED);
    // 910b二进制模板:y跟随x1;float16输入时允许声明float32输出(16进32出)
    // declaredYDtype < DT_MAX: 排除输出槽未初始化时的枚举上界残留值,视同未声明(对齐仓内加固惯例)
    const ge::DataType baseOutDtype = GetBatchMatMulV2BaseOutDtype(x1Dtype);
    ge::DataType yDtype = baseOutDtype;
    const ge::DataType declaredYDtype = context->GetOutputDataType(BATCH_MATMUL_Y_IDX);
    if (declaredYDtype != ge::DT_UNDEFINED && declaredYDtype < ge::DT_MAX) {
        OP_CHECK_IF(
            declaredYDtype != baseOutDtype && !(baseOutDtype == ge::DT_FLOAT16 && declaredYDtype == ge::DT_FLOAT),
            CUBE_INNER_ERR_REPORT(
                context->GetNodeName(),
                "y dtype should be same as x1 (int32 for int8/int4 input), or float32 when x1 is float16"),
            return ge::GRAPH_FAILED);
        yDtype = declaredYDtype;
    }
    context->SetOutputDataType(BATCH_MATMUL_Y_IDX, yDtype);
    OP_LOGD(context->GetNodeName(),
            "End to do InferDataTypeBatchMatMulV2, x1 dtype:%s, x2 dtype:%s, bias dtype:%s, y dtype:%s",
            ge::TypeUtils::DataTypeToSerialString(x1Dtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(x2Dtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(biasDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(yDtype).c_str());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(BatchMatMulV2).InferDataType(InferDataTypeBatchMatMulV2);
} // namespace ops
