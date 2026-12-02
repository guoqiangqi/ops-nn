/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file instance_norm_infershape.cpp
 * \brief
 */

#include <string>
#include <utility>
#include <vector>

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {
namespace {
constexpr uint32_t INPUT_X_INDEX = 0;
constexpr uint32_t INPUT_GAMMA_INDEX = 1;
constexpr uint32_t INPUT_BETA_INDEX = 2;
constexpr uint32_t OUTPUT_Y_INDEX = 0;
constexpr uint32_t OUTPUT_MEAN_INDEX = 1;
constexpr uint32_t OUTPUT_VARIANCE_INDEX = 2;
// def.cpp 中 Attr 顺序：data_format, epsilon
constexpr uint32_t ATTR_DATA_FORMAT_IDX = 0;

constexpr size_t NCHW_DIM_NUM = 4;
constexpr size_t NCDHW_DIM_NUM = 5;
constexpr size_t ND_MIN_DIM_NUM = 2;
constexpr size_t ND_MAX_DIM_NUM = 8;
constexpr size_t DIM_0 = 0;
constexpr size_t DIM_1 = 1;

bool IsSupportedDataFormat(const std::string& dataFormat)
{
    return dataFormat == "NCHW" || dataFormat == "NHWC" || dataFormat == "NCDHW" || dataFormat == "NDHWC" ||
           dataFormat == "ND";
}
} // namespace

static ge::graphStatus InferShape4InstanceNorm(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4InstanceNorm");

    // get input shapes
    const gert::Shape* x_shape = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    auto x_desc = context->GetInputDesc(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_desc);
    auto x_format = x_desc->GetOriginFormat();
    const gert::Shape* gamma_shape = context->GetInputShape(INPUT_GAMMA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape);
    const gert::Shape* beta_shape = context->GetInputShape(INPUT_BETA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, beta_shape);

    // data_format 属性值域校验（README：仅支持 "NCHW"/"NHWC"/"NCDHW"/"NDHWC"/"ND"）
    // 属性未显式设置时按默认值处理；faker/部分调用路径下 AttrPointer 可能为 nullptr，跳过校验
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* data_format = attrs->GetAttrPointer<char>(ATTR_DATA_FORMAT_IDX);
        OP_CHECK_IF(data_format != nullptr && !IsSupportedDataFormat(std::string(data_format)),
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "data_format", data_format,
                                              "\"NCHW\", \"NHWC\", \"NCDHW\", \"NDHWC\" or \"ND\""),
                    return ge::GRAPH_FAILED);
    }

    // get output shapes
    gert::Shape* y_shape = context->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    gert::Shape* mean_shape = context->GetOutputShape(OUTPUT_MEAN_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, mean_shape);
    gert::Shape* var_shape = context->GetOutputShape(OUTPUT_VARIANCE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_shape);

    // rank 与 format 匹配校验（对齐 arch35 tiling 门：NCHW/NHWC 为 4D、NCDHW/NDHWC 为 5D、ND 为 2~8D）
    size_t x_dim_num = x_shape->GetDimNum();
    if (x_format == ge::FORMAT_NCHW || x_format == ge::FORMAT_NHWC) {
        OP_CHECK_IF(x_dim_num != NCHW_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), "x", std::to_string(x_dim_num).c_str(),
                        "The shape dim of input x must be 4 when the format of x is NCHW or NHWC"),
                    return ge::GRAPH_FAILED);
    } else if (x_format == ge::FORMAT_NCDHW || x_format == ge::FORMAT_NDHWC) {
        OP_CHECK_IF(x_dim_num != NCDHW_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), "x", std::to_string(x_dim_num).c_str(),
                        "The shape dim of input x must be 5 when the format of x is NCDHW or NDHWC"),
                    return ge::GRAPH_FAILED);
    } else if (x_format == ge::FORMAT_ND) {
        OP_CHECK_IF(x_dim_num < ND_MIN_DIM_NUM || x_dim_num > ND_MAX_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), "x", std::to_string(x_dim_num).c_str(),
                        "The shape dim of input x must be in the range of [2, 8] when the format of x is ND"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "x", ToString(x_format).c_str(),
                                   "NCHW, NCDHW, NHWC, NDHWC or ND");
        return ge::GRAPH_FAILED;
    }

    // N/C 轴非 0 校验（README：仅归约轴支持为 0；N 恒为第 0 维，C 为第 1 维（NCHW/NCDHW/ND）
    // 或最后一维（NHWC/NDHWC））。负维（-1）为 unknown dim 语义，交由 shape-range 推导与 tiling 门处理。
    const size_t c_dim_idx = (x_format == ge::FORMAT_NHWC || x_format == ge::FORMAT_NDHWC) ? x_dim_num - 1 : DIM_1;
    OP_CHECK_IF(
        x_shape->GetDim(DIM_0) == 0,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", ToString(*x_shape).c_str(),
                                              "The N-dimension of input x must not be 0, where N is the 0th dim"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(x_shape->GetDim(c_dim_idx) == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), "x", ToString(*x_shape).c_str(),
                    "The C-dimension of input x must not be 0, where C is the 1st dim when the format of x is "
                    "NCHW, NCDHW or ND, or the last dim when the format of x is NHWC or NDHWC"),
                return ge::GRAPH_FAILED);

    // gamma/beta 形状校验（README：1D 且长度与 x 的 C 轴一致；C 轴为 unknown dim 时跳过长度比较，tiling 门兜底）
    const int64_t x_c_dim = x_shape->GetDim(c_dim_idx);
    const std::vector<std::pair<uint32_t, const char*>> gammaBeta = {{INPUT_GAMMA_INDEX, "gamma"},
                                                                     {INPUT_BETA_INDEX, "beta"}};
    for (const auto& [inputIdx, inputName] : gammaBeta) {
        const gert::Shape* gammaBetaShape = context->GetInputShape(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context, gammaBetaShape);
        OP_CHECK_IF(gammaBetaShape->GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), inputName,
                                                 std::to_string(gammaBetaShape->GetDimNum()).c_str(), "1D"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            x_c_dim >= 0 && gammaBetaShape->GetDim(DIM_0) >= 0 && gammaBetaShape->GetDim(DIM_0) != x_c_dim,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), inputName, (ToString(*gammaBetaShape) + " and " + ToString(*x_shape)).c_str(),
                "The 0th axis of input gamma and input beta must be equal to the C-dimension of input x, "
                "where C is the 1st dim when the format of x is NCHW, NCDHW or ND, "
                "or the last dim when the format of x is NHWC or NDHWC"),
            return ge::GRAPH_FAILED);
    }

    *y_shape = *x_shape;
    mean_shape->SetDimNum(x_dim_num);
    var_shape->SetDimNum(x_dim_num);

    for (size_t i = 0; i < x_dim_num; i++) {
        if (i == 0) {
            mean_shape->SetDim(i, x_shape->GetDim(i));
            var_shape->SetDim(i, x_shape->GetDim(i));
        } else if (i == 1 &&
                   (x_format == ge::FORMAT_NCHW || x_format == ge::FORMAT_NCDHW || x_format == ge::FORMAT_ND)) {
            mean_shape->SetDim(i, x_shape->GetDim(i));
            var_shape->SetDim(i, x_shape->GetDim(i));
        } else if (i == (x_dim_num - 1) && (x_format == ge::FORMAT_NHWC || x_format == ge::FORMAT_NDHWC)) {
            mean_shape->SetDim(i, x_shape->GetDim(i));
            var_shape->SetDim(i, x_shape->GetDim(i));
        } else {
            mean_shape->SetDim(i, 1);
            var_shape->SetDim(i, 1);
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShape4InstanceNorm");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4InstanceNorm(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4InstanceNorm");
    const ge::DataType x_dtype = context->GetInputDataType(INPUT_X_INDEX);
    const ge::DataType gamma_dtype = context->GetInputDataType(INPUT_GAMMA_INDEX);
    const ge::DataType beta_dtype = context->GetInputDataType(INPUT_BETA_INDEX);

    // x dtype 白名单（README：FLOAT/FLOAT16/BFLOAT16）
    OP_CHECK_IF(
        x_dtype != ge::DT_FLOAT && x_dtype != ge::DT_FLOAT16 && x_dtype != ge::DT_BF16,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", ToString(x_dtype).c_str(), "FLOAT, FLOAT16 or BF16"),
        return ge::GRAPH_FAILED);

    // gamma dtype：与 x 一致，或显式声明为 FLOAT（README：数据类型默认与x一致；若不一致，则显式设为FLOAT32）
    OP_CHECK_IF(gamma_dtype != x_dtype && gamma_dtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context->GetNodeName(), "gamma", ToString(gamma_dtype).c_str(),
                    "The dtype of input gamma must be FLOAT or the same as the dtype of input x"),
                return ge::GRAPH_FAILED);

    // beta dtype 与 gamma 一致（README）
    OP_CHECK_IF(beta_dtype != gamma_dtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "beta and gamma",
                                                       (ToString(beta_dtype) + " and " + ToString(gamma_dtype)).c_str(),
                                                       "The dtypes of input beta and input gamma must be the same"),
                return ge::GRAPH_FAILED);

    context->SetOutputDataType(OUTPUT_Y_INDEX, x_dtype);
    context->SetOutputDataType(OUTPUT_MEAN_INDEX, gamma_dtype);
    context->SetOutputDataType(OUTPUT_VARIANCE_INDEX, gamma_dtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4InstanceNorm");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InstanceNorm).InferShape(InferShape4InstanceNorm).InferDataType(InferDataType4InstanceNorm);
} // namespace ops
