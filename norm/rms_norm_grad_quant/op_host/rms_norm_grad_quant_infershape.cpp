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
 * \file rms_norm_grad_quant_infershape.cpp
 * \brief
 */

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>
#include "log/log.h"
#include "util/shape_util.h"
#include "util/math_util.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_host/tiling_util.h"
#include "platform/platform_info.h"

using namespace ge;

namespace ops {
// InferShape阶段框架契约类失败(输出shape容器为空)统一上报EZ1014, 不再生成EZ9999内部码
static void ReportInferShapeStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "RmsNormGradQuant", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1014", msgKey, msgValue);
}

static constexpr int RMS_NORM_GRAD_QUANT_IDX_DY = 0;
static constexpr int RMS_NORM_GRAD_QUANT_IDX_GAMMA = 3;
static constexpr int RMS_NORM_GRAD_QUANT_IDX_SCALE_X = 4;
static constexpr int RMS_NORM_GRAD_QUANT_ATTR_IDX_DST_TYPE = 2;

static constexpr int RMS_NORM_GRAD_QUANT_OUTPUT_IDX_DX = 0;
static constexpr int RMS_NORM_GRAD_QUANT_OUTPUT_IDX_DGAMMA = 1;

static const std::vector<ge::DataType> RMS_NORM_GRAD_QUANT_OUT_TYPE_LIST = {ge::DT_HIFLOAT8, ge::DT_INT8};

static bool IsRegbaseForInfer()
{
    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    if (fe::PlatformInfoManager::GeInstance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        return false;
    }
    auto platform = platform_ascendc::PlatformAscendC(&platformInfo);
    return Ops::NN::OpTiling::IsRegbaseNpuArch(platform.GetCurNpuArch());
}

static bool HasEmptyInput(gert::InferShapeContext* context)
{
    for (size_t i = 0; i < 6; ++i) {
        const auto* shape = i == 5 ? context->GetOptionalInputShape(i) : context->GetInputShape(i);
        if (shape == nullptr) {
            continue;
        }
        for (size_t dim = 0; dim < shape->GetDimNum(); ++dim) {
            if (shape->GetDim(dim) == 0) {
                return true;
            }
        }
    }
    return false;
}

static bool CheckEmptyInputRank(gert::InferShapeContext* context, const gert::Shape& shape, const char* name,
                                size_t minRank, size_t maxRank)
{
    if (Ops::Base::IsUnknownRank(shape)) {
        return true;
    }
    OP_CHECK_IF(shape.GetDimNum() < minRank || shape.GetDimNum() > maxRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), name, std::to_string(shape.GetDimNum()).c_str(),
                                             (std::to_string(minRank) + " to " + std::to_string(maxRank)).c_str()),
                return false);
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        OP_CHECK_IF(
            shape.GetDim(dim) < -1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(shape).c_str(),
                                                  "Dimensions must be nonnegative or unknown (-1)"),
            return false);
    }
    return true;
}

static bool CheckCompatibleShape(gert::InferShapeContext* context, const gert::Shape& actual,
                                 const gert::Shape& expected, const char* name)
{
    if (Ops::Base::IsUnknownRank(actual) || Ops::Base::IsUnknownRank(expected)) {
        return true;
    }
    bool compatible = actual.GetDimNum() == expected.GetDimNum();
    for (size_t dim = 0; compatible && dim < actual.GetDimNum(); ++dim) {
        compatible = actual.GetDim(dim) < 0 || expected.GetDim(dim) < 0 || actual.GetDim(dim) == expected.GetDim(dim);
    }
    OP_CHECK_IF(!compatible,
                OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(), name, Ops::Base::ToString(actual).c_str(),
                                          Ops::Base::ToString(expected).c_str()),
                return false);
    return true;
}

static bool CheckEmptyInputRelations(gert::InferShapeContext* context, const std::array<const gert::Shape*, 6>& shapes)
{
    gert::Shape dy = *shapes[0];
    const auto& x = *shapes[1];
    const auto& rstd = *shapes[2];
    const auto& gamma = *shapes[3];
    const gert::Shape scalarShape{1};
    if (!CheckCompatibleShape(context, x, dy, "x") ||
        !CheckCompatibleShape(context, *shapes[4], scalarShape, "scales_x") ||
        (shapes[5] != nullptr && !CheckCompatibleShape(context, *shapes[5], scalarShape, "offset_x"))) {
        return false;
    }
    // dy and x describe the same shape; retain known dimensions from either input.
    if (Ops::Base::IsUnknownRank(dy)) {
        dy = x;
    } else if (!Ops::Base::IsUnknownRank(x)) {
        for (size_t dim = 0; dim < dy.GetDimNum(); ++dim) {
            if (dy.GetDim(dim) < 0) {
                dy.SetDim(dim, x.GetDim(dim));
            }
        }
    }
    if (Ops::Base::IsUnknownRank(dy)) {
        return true;
    }
    const bool rstdKnownRank = !Ops::Base::IsUnknownRank(rstd);
    const bool gammaKnownRank = !Ops::Base::IsUnknownRank(gamma);
    OP_CHECK_IF(
        rstdKnownRank && gammaKnownRank && rstd.GetDimNum() + gamma.GetDimNum() != dy.GetDimNum(),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "dy", Ops::Base::ToString(dy).c_str(),
                                              "The rank of dy must equal the sum of the ranks of rstd and gamma"),
        return false);
    for (size_t index : {size_t{2}, size_t{3}}) {
        const auto& shape = *shapes[index];
        if (Ops::Base::IsUnknownRank(shape)) {
            continue;
        }
        const char* name = index == 2 ? "rstd" : "gamma";
        OP_CHECK_IF(
            shape.GetDimNum() >= dy.GetDimNum(),
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(shape).c_str(),
                                                  "The rank must be smaller than the rank of dy"),
            return false);
        gert::Shape expected;
        const size_t start = index == 2 ? 0 : dy.GetDimNum() - shape.GetDimNum();
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            expected.AppendDim(dy.GetDim(start + dim));
        }
        if (!CheckCompatibleShape(context, shape, expected, name)) {
            return false;
        }
    }
    return true;
}

static bool CheckEmptyInputs(gert::InferShapeContext* context)
{
    constexpr std::array<const char*, 6> names = {"dy", "x", "rstd", "gamma", "scales_x", "offset_x"};
    const std::array<const gert::Shape*, 6> shapes = {context->GetInputShape(0), context->GetInputShape(1),
                                                      context->GetInputShape(2), context->GetInputShape(3),
                                                      context->GetInputShape(4), context->GetOptionalInputShape(5)};
    const auto* dyDesc = context->GetInputDesc(0);
    OP_CHECK_IF(dyDesc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "dy", "Input descriptor is missing"),
                return false);
    const auto dyType = dyDesc->GetDataType();
    for (size_t i = 0; i < shapes.size(); ++i) {
        if (i == 5 && shapes[i] == nullptr) {
            continue;
        }
        OP_CHECK_IF(
            shapes[i] == nullptr,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), names[i], "Input shape is missing"),
            return false);
        const size_t minRank = i < 2 ? 2 : 1;
        const size_t maxRank = i < 2 ? 8 : (i < 4 ? 7 : 1);
        if (!CheckEmptyInputRank(context, *shapes[i], names[i], minRank, maxRank)) {
            return false;
        }
        const auto* desc = i == 5 ? context->GetOptionalInputDesc(i) : context->GetInputDesc(i);
        OP_CHECK_IF(
            desc == nullptr,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), names[i], "Input descriptor is missing"),
            return false);
        const auto dtype = desc->GetDataType();
        bool validType = dtype == DT_FLOAT || dtype == DT_FLOAT16 || dtype == DT_BF16;
        if (i == 1) {
            validType = dtype == dyType;
        } else if (i == 2 || i == 5) {
            validType = dtype == (i == 2 ? DT_FLOAT : DT_INT32);
        } else if (i == 3 || i == 4) {
            validType = dtype == DT_FLOAT || dtype == dyType;
        }
        OP_CHECK_IF(!validType,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), names[i],
                                                          ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
                                                          "Input dtype must match the RmsNormGradQuant contract"),
                    return false);
    }
    if (!CheckEmptyInputRelations(context, shapes)) {
        return false;
    }
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* mode = attrs->GetAttrPointer<char>(0);
        OP_CHECK_IF(mode != nullptr && std::strcmp(mode, "static") != 0,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "quant_mode", mode, "static"), return false);
        const auto* dstType = attrs->GetAttrPointer<int64_t>(RMS_NORM_GRAD_QUANT_ATTR_IDX_DST_TYPE);
        OP_CHECK_IF(dstType != nullptr && *dstType != DT_INT8 && *dstType != DT_HIFLOAT8,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "dst_type", std::to_string(*dstType).c_str(),
                                              "2 (INT8) or 34 (HIFLOAT8)"),
                    return false);
    }
    return true;
}

static ge::graphStatus InferShape4RmsNormGradQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4RmsNormGradQuant.");
    const gert::Shape* dy_shape = context->GetInputShape(RMS_NORM_GRAD_QUANT_IDX_DY);
    const gert::Shape* gamma_shape = context->GetInputShape(RMS_NORM_GRAD_QUANT_IDX_GAMMA);
    OP_CHECK_IF(
        dy_shape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "dy",
                                                 "the input shape of required input dy is missing in the infer-shape "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(gamma_shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "gamma",
                    "the input shape of required input gamma is missing in the infer-shape context; check that the "
                    "graph node provides all required inputs"),
                return ge::GRAPH_FAILED);

    // GE may eliminate an all-empty node before tiling, so validate it during inference.
    if (HasEmptyInput(context) && IsRegbaseForInfer() && !CheckEmptyInputs(context)) {
        return ge::GRAPH_FAILED;
    }

    // get output shapes
    gert::Shape* dx_shape = context->GetOutputShape(RMS_NORM_GRAD_QUANT_OUTPUT_IDX_DX);
    gert::Shape* dgamma_shape = context->GetOutputShape(RMS_NORM_GRAD_QUANT_OUTPUT_IDX_DGAMMA);
    OP_CHECK_IF(dx_shape == nullptr,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "the output shape container of dx (output index 0) is missing in the "
                                           "infer-shape context; check the InferShapeContext construction"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dgamma_shape == nullptr,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "the output shape container of dgamma (output index 1) is missing in the "
                                           "infer-shape context; check the InferShapeContext construction"),
                return ge::GRAPH_FAILED);
    *dx_shape = *dy_shape;
    *dgamma_shape = *gamma_shape;

    OP_LOGD(context, "End to do InferShape4RmsNormGradQuant.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4RmsNormGradQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4RmsNormGradQuant");

    // 1. 设置第一个输出dx的数据类型 (scales_x为必选输入，始终走量化场景)
    // 量化场景，根据dst_type这个attr的值进行设置，默认是INT8
    ge::DataType dxDtype = ge::DT_INT8;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(RMS_NORM_GRAD_QUANT_ATTR_IDX_DST_TYPE);
        if (dstTypePtr != nullptr) {
            dxDtype = static_cast<ge::DataType>(*dstTypePtr);
            OP_CHECK_IF(std::find(RMS_NORM_GRAD_QUANT_OUT_TYPE_LIST.begin(), RMS_NORM_GRAD_QUANT_OUT_TYPE_LIST.end(),
                                  dxDtype) == RMS_NORM_GRAD_QUANT_OUT_TYPE_LIST.end(),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            context->GetNodeName(), "dst_type", std::to_string(*dstTypePtr).c_str(),
                            "the value of attr dst_type only supports DT_INT8 (2) and DT_HIFLOAT8 (34)"),
                        return ge::GRAPH_FAILED);
        }
    }
    context->SetOutputDataType(RMS_NORM_GRAD_QUANT_OUTPUT_IDX_DX, dxDtype);

    // 2. 设置第二个输出dx的数据类型
    context->SetOutputDataType(RMS_NORM_GRAD_QUANT_OUTPUT_IDX_DGAMMA, DT_FLOAT);
    OP_LOGD(context, "End to do InferDataType4RmsNormGradQuant");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormGradQuant)
    .InferShape(InferShape4RmsNormGradQuant)
    .InferDataType(InferDataType4RmsNormGradQuant);
} // namespace ops
