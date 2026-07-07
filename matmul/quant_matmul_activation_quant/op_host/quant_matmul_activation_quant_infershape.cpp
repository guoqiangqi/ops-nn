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
 * \file quant_matmul_activation_quant_infershape.cpp
 * \brief InferShape and InferDataType for QuantMatmulActivationQuant
 */
#include <string>

#include "common/op_host/matmul_common_infershape.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "runtime/infer_datatype_context.h"


namespace {
constexpr uint32_t X1_INDEX = 0;
constexpr uint32_t X2_INDEX = 1;
constexpr uint32_t X1_SCALE_INDEX = 2;
constexpr uint32_t X2_SCALE_INDEX = 3;
constexpr uint32_t BIAS_INDEX = 4;

constexpr uint32_t Y_INDEX = 0;
constexpr uint32_t Y_SCALE_INDEX = 1;

constexpr int64_t ALIGN_NUM = 2;
constexpr uint32_t SHAPE_DIM_ZERO = 0;
constexpr uint32_t SHAPE_DIM_ONE = 1;
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t UNKNOWN_DIM_NUM = -2;
constexpr size_t QUANT_BATCH_MATMUL_V3_MIN_SHAPE_SIZE = 2;
constexpr size_t QUANT_BATCH_MATMUL_V3_MAX_SHAPE_SIZE = 6;
constexpr const char *OP_NAME = "QuantMatmulActivationQuant";

const char *GetValidOpName(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return OP_NAME;
    }
    const char *nodeName = context->GetNodeName();
    if (nodeName != nullptr && nodeName[0] != '\0') {
        return nodeName;
    }
    return OP_NAME;
}

static ge::graphStatus UpdateX2NewShape(
    const gert::InferShapeContext* context, Shape& new_shape, bool& reshape_flag, bool trans_x1, bool trans_x2)
{
    auto op_name = context->GetNodeName();
    if (new_shape.GetDimNum() == 1 && new_shape.GetDim(0) > UNKNOWN_DIM_NUM) {
        reshape_flag = true;
        int64_t ori_dim = new_shape.GetDim(0);
        new_shape.SetDimNum(BATCH_MATMUL_MIN_SHAPE_SIZE);
        new_shape.SetDim(0, ori_dim);
        new_shape.SetDim(1, 1);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4QuantMatmulActivationQuant(gert::InferShapeContext* context)
{
    OP_LOGI(context, "Begin to do InferShape4QuantMatmulActivationQuant");

    // 参数基础检查
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const char *opName = GetValidOpName(context);
    
    // 张量非空检查
    auto shape_x1 = context->GetInputShape(X1_INDEX);
    auto shape_x2 = context->GetInputShape(X2_INDEX);
    auto shape_x1_scale = context->GetInputShape(X1_SCALE_INDEX);
    auto shape_x2_scale = context->GetInputShape(X2_SCALE_INDEX);
    
    OP_CHECK_NULL_WITH_CONTEXT(context, shape_x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape_x2);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape_x1_scale);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape_x2_scale);
    
    auto dim_a = shape_x1->GetDimNum();
    auto dim_b = shape_x2->GetDimNum();
    bool any_unknow_rank = Ops::NN::CheckIsUnknownDimNum(*shape_x1) || Ops::NN::CheckIsUnknownDimNum(*shape_x2);
    if (!any_unknow_rank &&
        (dim_a < QUANT_MATMUL_ACTIVATION_QUANT_MIN_SHAPE_SIZE || dim_a > QUANT_MATMUL_ACTIVATION_QUANT_MAX_SHAPE_SIZE ||
         dim_b < QUANT_MATMUL_ACTIVATION_QUANT_MIN_SHAPE_SIZE || dim_b > QUANT_MATMUL_ACTIVATION_QUANT_MAX_SHAPE_SIZE)) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "x1, x2",
            Ops::NN::FormatString("%zuD, %zuD", dim_a, dim_b).c_str(),
            "the shape dims of x1 and x2 must be in the range of 2 to 6");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(opName, "x1_shape: %s, x2_shape: %s",
            Ops::Base::ToString(*shape_x1).c_str(), Ops::Base::ToString(*shape_x2).c_str());

    // 获取 transpose 属性
    auto shape_y = context->GetOutputShape(0);
    auto shape_yscale = context->GetOutputShape(1);
    if(any_unknow_rank) {
        shape_y->SetDimNum(1);
        shape_y->SetDim(0, UNKNOWN_DIM_NUM);
        shape_yscale->SetDimNum(1);
        shape_yscale->SetDim(0, UNKNOWN_DIM_NUM);
        return ge::GRAPH_SUCCESS;
    }
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
        CUBE_INNER_ERR_REPORT(op_name, "[InferShape] attrs is null"), return ge::GRAPH_FAILED);
    bool trans_x1 = false;
    bool trans_x2 = false;
    
    const bool* adj_x1 = attrs->GetAttrPointer<bool>(0);
    const bool* adj_x2 = attrs->GetAttrPointer<bool>(1);
    OP_CHECK_IF(adj_x1 == nullptr || adj_x2 == nullptr,
        CUBE_INNER_ERR_REPORT(op_name, "[InferShape] attribute is null"), return ge::GRAPH_FAILED);

    OP_LOGD(
        context->GetNodeName(), "x1_shape: %s, x2_shape: %s, adj_x1: %d, adj_x2: %d",
        Ops::Base::ToString(*shape_x1).c_str(), Ops::Base::ToString(*shape_x2).c_str(), *adj_x1, *adj_x2);
      
    auto dim_num = std::max(shape_x1->GetDimNum(), shape_x2->GetDimNum());
    Shape shape_x2_new(*shape_x2);
    bool shape_x2_reshape_flag = false;
    if (UpdateX2NewShape(context, shape_x2_new, shape_x2_reshape_flag, *adj_x1, *adj_x2, is_x2_packed, fused_op_type) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    Shape shape_x1_new(*shape_x1);
    bool shape_x1_reshape_flag = false;
    if (shape_x1_new.GetDimNum() == 1 && shape_x1_new.GetDim(0) > UNKNOWN_DIM_NUM) {
        shape_x1_reshape_flag = true;
        int64_t ori_dim = shape_x1_new.GetDim(0);
        shape_x1_new.SetDimNum(BATCH_MATMUL_MIN_SHAPE_SIZE);
        shape_x1_new.SetDim(0, 1);
        shape_x1_new.SetDim(1, ori_dim);
    }

    InferShapeBatchTensor InferShapeBatchTensor = {
        shape_x1_new, shape_x2_new, *adj_x1 && !shape_x1_reshape_flag, *adj_x2 && !shape_x2_reshape_flag};
    InferShapeBatchMatMul batchMatMulInfer(context, InferShapeBatchTensor, BIAS_INDEX);

    size_t dim_num = shape_y.GetDimNum();
    if (dim_num >= BATCH_MATMUL_MIN_SHAPE_SIZE) {
        if (shape_x1_reshape_flag && !shape_x2_reshape_flag) {
            shape_y.SetDim(dim_num - BATCH_MATMUL_MIN_SHAPE_SIZE, shape_out.GetDim(dim_num - 1));
            shape_y.SetDimNum(dim_num - 1);
        }
    // OP_LOGD(context->GetNodeName(), "output shape: %s", Ops::Base::ToString(*(context->GetOutputShape(0))).c_str());
    int64_t dimSize = 0;
    size_t dim = static_cast<size_t>(shape_y->GetDimNum() - 1);
    if (shape_y->GetDim(dim) == UNKNOWN_DIM_NUM) {
        dimSize = UNKNOWN_DIM_NUM;
    } else {
        dimSize = Ops::Base::CeilDiv(shape_y->GetDim(dim), MX_BLOCK_SIZE);
        dimSize = (dimSize + ALIGN_NUM - 1) / ALIGN_NUM;
    }
    shape_yscale = shape_y
    shape_yscale->SetDim(dim, dimSize);
    shape_yscale->AppendDim(ALIGN_NUM);
    OP_LOGD(
        context->GetNodeName(), "shape_y shape is : %s, shape_yscale shape is %s.", Shape2String(shape_y).c_str(),
        Shape2String(shape_yscale).c_str());
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForQuantMatmulActivationQuant");

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4QuantMatmulActivationQuant(gert::InferDataTypeContext *context) 
{
    OP_LOGD(context, "Begin to do InferDataType4QuantMatmulActivationQuant");
    
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    
    // y 的类型与 x1 相同（量化输出类型）
    context->SetOutputDataType(Y_INDEX, context->GetInputDataType(X1_INDEX));
    
    // y_scale 的类型固定为 FLOAT8_E8M0（MX量化 scale 类型）
    context->SetOutputDataType(Y_SCALE_INDEX, ge::DT_FLOAT8_E8M0);

    OP_LOGD(context, "End InferDataType4QuantMatmulActivationQuant");
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(QuantMatmulActivationQuant)
    .InferShape(InferShape4QuantMatmulActivationQuant)
    .InferDataType(InferDataType4QuantMatmulActivationQuant);
}