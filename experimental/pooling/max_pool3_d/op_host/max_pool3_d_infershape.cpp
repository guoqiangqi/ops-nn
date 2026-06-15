/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
using namespace ge;

namespace {
constexpr size_t X_INDEX = 0;
constexpr size_t Y_INDEX = 0;
constexpr size_t ATTR_KSIZE = 0;
constexpr size_t ATTR_STRIDES = 1;
constexpr size_t ATTR_PADDING = 2;
constexpr size_t ATTR_PADS = 3;
constexpr size_t ATTR_DILATION = 4;
constexpr size_t ATTR_CEIL_MODE = 5;
constexpr size_t ATTR_DATA_FORMAT = 6;
constexpr size_t RANK_5 = 5;
constexpr size_t LIST_SIZE_1 = 1;
constexpr size_t DHW_SIZE = 3;
constexpr size_t PAD_SIZE = 6;
constexpr size_t LIST_SIZE_5 = 5;
constexpr size_t DIM_N = 0;
constexpr size_t DIM_NDHWC_D = 1;
constexpr size_t DIM_NDHWC_C = 4;
constexpr size_t DIM_NCDHW_C = 1;
constexpr size_t DIM_NCDHW_D = 2;
constexpr int64_t FULL_DIM_ATTR_NC_VALUE = 1;
constexpr int64_t MAX_KSIZE_PRODUCT = 255;
constexpr int64_t MAX_STRIDE_VALUE = 64;
constexpr const char* OP_NAME = "MaxPool3D";

struct Pool3DParam {
    int64_t n = 0;
    int64_t c = 0;
    int64_t inD = 0;
    int64_t inH = 0;
    int64_t inW = 0;
    int64_t outD = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    int64_t kD = 1;
    int64_t kH = 1;
    int64_t kW = 1;
    int64_t sD = 1;
    int64_t sH = 1;
    int64_t sW = 1;
    int64_t padFront = 0;
    int64_t padBack = 0;
    int64_t padTop = 0;
    int64_t padBottom = 0;
    int64_t padLeft = 0;
    int64_t padRight = 0;
    int64_t dilationD = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    bool ceilMode = false;
    bool ncdhw = false;
};

struct OutDimCalcParam {
    int64_t input = 0;
    int64_t kernel = 1;
    int64_t stride = 1;
    int64_t padBefore = 0;
    int64_t padAfter = 0;
    int64_t dilation = 1;
    bool ceilMode = false;
};

struct NamedDimValue {
    const char* name = nullptr;
    int64_t value = 0;
};

struct PadKernelLimit {
    const char* padName = nullptr;
    int64_t pad = 0;
    const char* kernelName = nullptr;
    int64_t kernel = 1;
};

static bool IsUnknownDim(int64_t dim)
{
    return dim < 0;
}

static int64_t CeilDiv(int64_t value, int64_t divisor)
{
    if (divisor <= 0) {
        return 0;
    }
    return (value + divisor - 1) / divisor;
}

static int64_t EffectiveKernel(int64_t kernel, int64_t dilation)
{
    return (kernel - 1) * dilation + 1;
}

static int64_t CalcOutDimValid(int64_t input, int64_t kernel, int64_t stride, int64_t dilation)
{
    if (IsUnknownDim(input)) {
        return input;
    }
    const int64_t effective = EffectiveKernel(kernel, dilation);
    return std::max<int64_t>((input - effective) / stride + 1, 0);
}

static int64_t CalcOutDimSame(int64_t input, int64_t stride)
{
    if (IsUnknownDim(input)) {
        return input;
    }
    return CeilDiv(input, stride);
}

static int64_t CalcOutDimCalculated(const OutDimCalcParam& param)
{
    if (IsUnknownDim(param.input)) {
        return param.input;
    }
    const int64_t effective = EffectiveKernel(param.kernel, param.dilation);
    int64_t out = 0;
    if (param.ceilMode) {
        out = (param.input + param.padBefore + param.padAfter - effective + param.stride - 1) / param.stride + 1;
        if ((out - 1) * param.stride >= param.input + param.padBefore) {
            --out;
        }
    } else {
        out = (param.input + param.padBefore + param.padAfter - effective) / param.stride + 1;
    }
    return std::max<int64_t>(out, 0);
}

static ge::graphStatus GetVectorAttr(
    gert::InferShapeContext* context, const gert::RuntimeAttrs* attrs, size_t index, const gert::ContinuousVector*& vec)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    vec = attrs->GetAttrPointer<gert::ContinuousVector>(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, vec);
    return GRAPH_SUCCESS;
}

static bool IsFullDimListSize(size_t size)
{
    return size == LIST_SIZE_5;
}

static bool IsValidCeilMode(int64_t ceilMode)
{
    if (ceilMode == 0) {
        return true;
    }
    return ceilMode == 1;
}

static bool IsSupportedDataType(ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT) {
        return true;
    }
    if (dtype == ge::DT_FLOAT16) {
        return true;
    }
    return dtype == ge::DT_BF16;
}

static ge::graphStatus ReadDhwAttr(
    gert::InferShapeContext* context, const gert::RuntimeAttrs* attrs, size_t index, bool ncdhw,
    std::array<int64_t, DHW_SIZE>& out)
{
    const gert::ContinuousVector* vec = nullptr;
    OP_CHECK_IF(GetVectorAttr(context, attrs, index, vec) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Get list attr %zu failed.", index), return GRAPH_FAILED);
    const auto size = vec->GetSize();
    const int64_t* data = static_cast<const int64_t*>(vec->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    if (size == LIST_SIZE_1) {
        out = {data[0], data[0], data[0]};
    } else if (size == DHW_SIZE) {
        out = {data[0], data[1], data[2]};
    } else if (IsFullDimListSize(size)) {
        const size_t cIndex = ncdhw ? DIM_NCDHW_C : DIM_NDHWC_C;
        OP_CHECK_IF(data[DIM_N] != FULL_DIM_ATTR_NC_VALUE,
            OP_LOGE(context->GetNodeName(), "N value of list attr %zu must be 1 when attr length is 5.", index),
            return GRAPH_FAILED);
        OP_CHECK_IF(data[cIndex] != FULL_DIM_ATTR_NC_VALUE,
            OP_LOGE(context->GetNodeName(), "C value of list attr %zu must be 1 when attr length is 5.", index),
            return GRAPH_FAILED);
        const size_t base = ncdhw ? DIM_NCDHW_D : DIM_NDHWC_D;
        out = {data[base], data[base + 1], data[base + 2]};
    } else {
        OP_LOGE(context->GetNodeName(), "List attr %zu size %zu is invalid.", index, size);
        return GRAPH_FAILED;
    }
    OP_CHECK_IF(out[0] <= 0,
        OP_LOGE(context->GetNodeName(), "D value of list attr %zu must be greater than 0.", index),
        return GRAPH_FAILED);
    OP_CHECK_IF(out[1] <= 0,
        OP_LOGE(context->GetNodeName(), "H value of list attr %zu must be greater than 0.", index),
        return GRAPH_FAILED);
    OP_CHECK_IF(out[2] <= 0,
        OP_LOGE(context->GetNodeName(), "W value of list attr %zu must be greater than 0.", index),
        return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckStrideLimit(gert::InferShapeContext* context, int64_t stride, const char* name)
{
    OP_CHECK_IF(stride >= MAX_STRIDE_VALUE,
        OP_LOGE(context->GetNodeName(), "%s must be less than 64.", name),
        return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckPadNonNegative(gert::InferShapeContext* context, int64_t pad, const char* name)
{
    OP_CHECK_IF(pad < 0,
        OP_LOGE(context->GetNodeName(), "%s must be greater than or equal to 0.", name),
        return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckPadLessThanKernel(
    gert::InferShapeContext* context, int64_t pad, int64_t kernel, const char* padName, const char* kernelName)
{
    OP_CHECK_IF(pad >= kernel,
        OP_LOGE(context->GetNodeName(), "%s must be less than %s.", padName, kernelName),
        return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckParamLimits(gert::InferShapeContext* context, const Pool3DParam& param)
{
    OP_CHECK_IF(param.kD <= 0,
        OP_LOGE(context->GetNodeName(), "ksize D must be greater than 0."),
        return GRAPH_FAILED);
    OP_CHECK_IF(param.kH <= 0,
        OP_LOGE(context->GetNodeName(), "ksize H must be greater than 0."),
        return GRAPH_FAILED);
    OP_CHECK_IF(param.kW <= 0,
        OP_LOGE(context->GetNodeName(), "ksize W must be greater than 0."),
        return GRAPH_FAILED);
    OP_CHECK_IF(param.kD > MAX_KSIZE_PRODUCT,
        OP_LOGE(context->GetNodeName(), "ksize D/H/W product must be less than or equal to 255."),
        return GRAPH_FAILED);
    const int64_t khwLimit = MAX_KSIZE_PRODUCT / param.kD;
    OP_CHECK_IF(param.kH > khwLimit,
        OP_LOGE(context->GetNodeName(), "ksize D/H/W product must be less than or equal to 255."),
        return GRAPH_FAILED);
    OP_CHECK_IF(param.kW > khwLimit / param.kH,
        OP_LOGE(context->GetNodeName(), "ksize D/H/W product must be less than or equal to 255."),
        return GRAPH_FAILED);

    const std::array<NamedDimValue, DHW_SIZE> strides = {
        NamedDimValue{"strides D", param.sD},
        NamedDimValue{"strides H", param.sH},
        NamedDimValue{"strides W", param.sW},
    };
    for (const auto& stride : strides) {
        if (CheckStrideLimit(context, stride.value, stride.name) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }

    const std::array<PadKernelLimit, PAD_SIZE> pads = {
        PadKernelLimit{"pad front", param.padFront, "ksize D", param.kD},
        PadKernelLimit{"pad back", param.padBack, "ksize D", param.kD},
        PadKernelLimit{"pad top", param.padTop, "ksize H", param.kH},
        PadKernelLimit{"pad bottom", param.padBottom, "ksize H", param.kH},
        PadKernelLimit{"pad left", param.padLeft, "ksize W", param.kW},
        PadKernelLimit{"pad right", param.padRight, "ksize W", param.kW},
    };
    for (const auto& pad : pads) {
        if (CheckPadNonNegative(context, pad.pad, pad.padName) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        if (CheckPadLessThanKernel(context, pad.pad, pad.kernel, pad.padName, pad.kernelName) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus ReadDataFormat(gert::InferShapeContext* context, const gert::RuntimeAttrs* attrs, bool& ncdhw)
{
    const char* dataFormat = attrs->GetAttrPointer<char>(ATTR_DATA_FORMAT);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataFormat);
    const std::string dataFormatStr(dataFormat);
    if (dataFormatStr == "NCDHW") {
        ncdhw = true;
        return GRAPH_SUCCESS;
    }
    if (dataFormatStr == "NDHWC") {
        ncdhw = false;
        return GRAPH_SUCCESS;
    }
    OP_LOGE(context->GetNodeName(), "data_format must be NDHWC or NCDHW.");
    return GRAPH_FAILED;
}

static ge::graphStatus ReadPads(
    gert::InferShapeContext* context, const gert::RuntimeAttrs* attrs, Pool3DParam& param)
{
    const gert::ContinuousVector* pads = nullptr;
    OP_CHECK_IF(GetVectorAttr(context, attrs, ATTR_PADS, pads) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Get pads failed."), return GRAPH_FAILED);
    OP_CHECK_IF(pads->GetSize() != PAD_SIZE,
        OP_LOGE(context->GetNodeName(), "pads size must be 6, actual %zu.", pads->GetSize()),
        return GRAPH_FAILED);
    const int64_t* data = static_cast<const int64_t*>(pads->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    param.padFront = data[0];
    param.padBack = data[1];
    param.padTop = data[2];
    param.padBottom = data[3];
    param.padLeft = data[4];
    param.padRight = data[5];
    return GRAPH_SUCCESS;
}

static ge::graphStatus ReadAttrs(gert::InferShapeContext* context, Pool3DParam& param, std::string& padding)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    OP_CHECK_IF(ReadDataFormat(context, attrs, param.ncdhw) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Read data_format failed."), return GRAPH_FAILED);

    const char* paddingPtr = attrs->GetAttrPointer<char>(ATTR_PADDING);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingPtr);
    padding = std::string(paddingPtr);

    std::array<int64_t, DHW_SIZE> ksize = {1, 1, 1};
    std::array<int64_t, DHW_SIZE> strides = {1, 1, 1};
    std::array<int64_t, DHW_SIZE> dilation = {1, 1, 1};
    OP_CHECK_IF(ReadDhwAttr(context, attrs, ATTR_KSIZE, param.ncdhw, ksize) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Read ksize failed."), return GRAPH_FAILED);
    OP_CHECK_IF(ReadDhwAttr(context, attrs, ATTR_STRIDES, param.ncdhw, strides) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Read strides failed."), return GRAPH_FAILED);
    OP_CHECK_IF(ReadDhwAttr(context, attrs, ATTR_DILATION, param.ncdhw, dilation) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Read dilation failed."), return GRAPH_FAILED);
    param.kD = ksize[0];
    param.kH = ksize[1];
    param.kW = ksize[2];
    param.sD = strides[0];
    param.sH = strides[1];
    param.sW = strides[2];
    param.dilationD = dilation[0];
    param.dilationH = dilation[1];
    param.dilationW = dilation[2];

    const int64_t* ceilMode = attrs->GetAttrPointer<int64_t>(ATTR_CEIL_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ceilMode);
    OP_CHECK_IF(!IsValidCeilMode(*ceilMode),
        OP_LOGE(context->GetNodeName(), "ceil_mode must be 0 or 1."),
        return GRAPH_FAILED);
    param.ceilMode = (*ceilMode != 0);
    OP_CHECK_IF(ReadPads(context, attrs, param) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Read pads failed."), return GRAPH_FAILED);
    return CheckParamLimits(context, param);
}

static ge::graphStatus ReadInputShape(gert::InferShapeContext* context, Pool3DParam& param)
{
    const gert::Shape* xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_IF(xShape->GetDimNum() != RANK_5,
        OP_LOGE(context->GetNodeName(), "x rank must be 5, actual %zu.", xShape->GetDimNum()),
        return GRAPH_FAILED);
    param.n = xShape->GetDim(0);
    if (param.ncdhw) {
        param.c = xShape->GetDim(1);
        param.inD = xShape->GetDim(2);
        param.inH = xShape->GetDim(3);
        param.inW = xShape->GetDim(4);
    } else {
        param.inD = xShape->GetDim(1);
        param.inH = xShape->GetDim(2);
        param.inW = xShape->GetDim(3);
        param.c = xShape->GetDim(4);
    }
    return GRAPH_SUCCESS;
}

static void UpdateSamePads(Pool3DParam& param)
{
    if (!IsUnknownDim(param.inD)) {
        const int64_t need = std::max<int64_t>(
            (param.outD - 1) * param.sD + EffectiveKernel(param.kD, param.dilationD) - param.inD, 0);
        param.padFront = need / 2;
        param.padBack = need - param.padFront;
    }
    if (!IsUnknownDim(param.inH)) {
        const int64_t need = std::max<int64_t>(
            (param.outH - 1) * param.sH + EffectiveKernel(param.kH, param.dilationH) - param.inH, 0);
        param.padTop = need / 2;
        param.padBottom = need - param.padTop;
    }
    if (!IsUnknownDim(param.inW)) {
        const int64_t need = std::max<int64_t>(
            (param.outW - 1) * param.sW + EffectiveKernel(param.kW, param.dilationW) - param.inW, 0);
        param.padLeft = need / 2;
        param.padRight = need - param.padLeft;
    }
}

static ge::graphStatus InferOutputDims(gert::InferShapeContext* context, const std::string& padding, Pool3DParam& param)
{
    if (padding == "VALID") {
        param.padFront = 0;
        param.padBack = 0;
        param.padTop = 0;
        param.padBottom = 0;
        param.padLeft = 0;
        param.padRight = 0;
        param.outD = CalcOutDimValid(param.inD, param.kD, param.sD, param.dilationD);
        param.outH = CalcOutDimValid(param.inH, param.kH, param.sH, param.dilationH);
        param.outW = CalcOutDimValid(param.inW, param.kW, param.sW, param.dilationW);
    } else if (padding == "SAME") {
        param.outD = CalcOutDimSame(param.inD, param.sD);
        param.outH = CalcOutDimSame(param.inH, param.sH);
        param.outW = CalcOutDimSame(param.inW, param.sW);
        UpdateSamePads(param);
    } else if (padding == "CALCULATED") {
        param.outD = CalcOutDimCalculated(
            {param.inD, param.kD, param.sD, param.padFront, param.padBack, param.dilationD, param.ceilMode});
        param.outH = CalcOutDimCalculated(
            {param.inH, param.kH, param.sH, param.padTop, param.padBottom, param.dilationH, param.ceilMode});
        param.outW = CalcOutDimCalculated(
            {param.inW, param.kW, param.sW, param.padLeft, param.padRight, param.dilationW, param.ceilMode});
    } else {
        OP_LOGE(context->GetNodeName(), "padding must be VALID, SAME or CALCULATED.");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static void SetOutputShape(gert::Shape* yShape, const Pool3DParam& param)
{
    yShape->SetDimNum(RANK_5);
    yShape->SetDim(0, param.n);
    if (param.ncdhw) {
        yShape->SetDim(1, param.c);
        yShape->SetDim(2, param.outD);
        yShape->SetDim(3, param.outH);
        yShape->SetDim(4, param.outW);
    } else {
        yShape->SetDim(1, param.outD);
        yShape->SetDim(2, param.outH);
        yShape->SetDim(3, param.outW);
        yShape->SetDim(4, param.c);
    }
}

static ge::graphStatus CheckDataType(gert::InferShapeContext* context)
{
    const auto inputDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_IF(!IsSupportedDataType(inputDesc->GetDataType()),
        OP_LOGE(context->GetNodeName(), "Input dtype must be float32, float16 or bfloat16."),
        return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus InferShapeMaxPool3D(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "InferShape context is nullptr.");
        return GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckDataType(context) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Check dtype failed."), return GRAPH_FAILED);
    gert::Shape* yShape = context->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    Pool3DParam param;
    std::string padding;
    OP_CHECK_IF(ReadAttrs(context, param, padding) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Read attrs failed."), return GRAPH_FAILED);
    OP_CHECK_IF(ReadInputShape(context, param) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Read input shape failed."), return GRAPH_FAILED);
    OP_CHECK_IF(InferOutputDims(context, padding, param) != GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Infer output dims failed."), return GRAPH_FAILED);

    SetOutputShape(yShape, param);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPool3D).InferShape(InferShapeMaxPool3D);

} // namespace ops
