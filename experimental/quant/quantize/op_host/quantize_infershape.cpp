/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quantize_infershape.cpp
 * \brief Quantize算子形状推导和数据类型推导实现
 *
 * 输出形状与输入x形状完全相同
 * 输出数据类型由dtype属性指定
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
namespace {
static constexpr int32_t INPUT_X_INDEX = 0;
static constexpr int32_t OUTPUT_Y_INDEX = 0;
static const size_t ATTR_INDEX_OF_DST_TYPE = 0;

std::map<std::string, ge::DataType> QUANTIZE_SUPPORT_MAP = {
    {"torch.quint8", ge::DataType::DT_UINT8},
    {"torch.qint8", ge::DataType::DT_INT8},
    {"torch.qint32", ge::DataType::DT_INT32},
    {"torch.hifloat8", ge::DataType::DT_HIFLOAT8},
    {"torch.float8_e4m3fn", ge::DataType::DT_FLOAT8_E4M3FN},
    {"torch.float8_e5m2", ge::DataType::DT_FLOAT8_E5M2}
};

static ge::graphStatus InferShapeQuantize(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeQuantize");

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    int64_t dimNum = xShape->GetDimNum();
    yShape->SetDimNum(dimNum);

    for (int64_t i = 0; i < dimNum; i++) {
        int64_t dim = xShape->GetDim(i);
        yShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End InferShapeQuantize, dimNum=%ld", dimNum);
    return GRAPH_SUCCESS;
}

static ge::graphStatus QuantizeInferDataType(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "QuantizeInferDataType begin");
    
    const auto& attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto dtype = attrs->GetAttrPointer<char>(ATTR_INDEX_OF_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, dtype);
    
    std::string dstDtypeStr(dtype);
    
    auto it = QUANTIZE_SUPPORT_MAP.find(dstDtypeStr);
    if (it == QUANTIZE_SUPPORT_MAP.end()) {
        OP_LOGE(context->GetNodeName(), "Unsupported dtype: %s", dstDtypeStr.c_str());
        return GRAPH_FAILED;
    }
    
    context->SetOutputDataType(OUTPUT_Y_INDEX, it->second);
    OP_LOGD(context->GetNodeName(), "QuantizeInferDataType end, output dtype=%s", dstDtypeStr.c_str());
    return GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(Quantize).InferShape(InferShapeQuantize).InferDataType(QuantizeInferDataType);
} // namespace ops
