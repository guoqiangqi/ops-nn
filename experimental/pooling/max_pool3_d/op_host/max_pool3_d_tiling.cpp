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
#include <cstdint>
#include <string>

#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"
#include "util/platform_util.h"
#include "../op_kernel/max_pool3_d_tiling_data.h"
#include "../op_kernel/max_pool3_d_tiling_key.h"

namespace optiling {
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
constexpr size_t RANK_6 = 6;
constexpr size_t LIST_SIZE_1 = 1;
constexpr size_t DHW_SIZE = 3;
constexpr size_t PAD_SIZE = 6;
constexpr size_t LIST_SIZE_5 = 5;
constexpr size_t DIM_N = 0;
constexpr size_t DIM_NDHWC_D = 1;
constexpr size_t DIM_NDHWC_H = 2;
constexpr size_t DIM_NDHWC_W = 3;
constexpr size_t DIM_NDHWC_C = 4;
constexpr size_t DIM_NCDHW_C = 1;
constexpr size_t DIM_NCDHW_D = 2;
constexpr size_t DIM_NCDHW_H = 3;
constexpr size_t DIM_NCDHW_W = 4;
constexpr size_t DIM_NDC1HWC0_D = 1;
constexpr size_t DIM_NDC1HWC0_C1 = 2;
constexpr size_t DIM_NDC1HWC0_H = 3;
constexpr size_t DIM_NDC1HWC0_W = 4;
constexpr size_t DIM_NDC1HWC0_C0 = 5;
constexpr int64_t FULL_DIM_ATTR_NC_VALUE = 1;
constexpr int64_t MAX_KSIZE_PRODUCT = 255;
constexpr int64_t MAX_STRIDE_VALUE = 64;
constexpr uint32_t FORMAT_NDHWC_VALUE = 0;
constexpr uint32_t FORMAT_NCDHW_VALUE = 1;
constexpr uint32_t OUTPUT_LAYOUT_ND_VALUE = 0;
constexpr uint32_t OUTPUT_LAYOUT_NDC1HWC0_VALUE = 1;
constexpr uint32_t WS_SYS_SIZE = 512U;
constexpr int64_t FLOAT32_NDC1HWC0_BLOCK = 16;
constexpr int64_t DEFAULT_NDC1HWC0_BLOCK = 16;
constexpr const char* OP_NAME = "MaxPool3D";

struct MaxPool3DCompileInfo {};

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
    bool outputNdc1hwc0 = false;
    int64_t outputC1 = 1;
    int64_t outputC0 = 0;
    int64_t outputC0Block = 0;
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
    const int64_t effective = EffectiveKernel(kernel, dilation);
    return std::max<int64_t>((input - effective) / stride + 1, 0);
}

static int64_t CalcOutDimSame(int64_t input, int64_t stride)
{
    return CeilDiv(input, stride);
}

static int64_t CalcOutDimCalculated(const OutDimCalcParam& param)
{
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

static void UpdateSamePads(Pool3DParam& param)
{
    const int64_t needD = std::max<int64_t>(
        (param.outD - 1) * param.sD + EffectiveKernel(param.kD, param.dilationD) - param.inD, 0);
    param.padFront = needD / 2;
    param.padBack = needD - param.padFront;
    const int64_t needH = std::max<int64_t>(
        (param.outH - 1) * param.sH + EffectiveKernel(param.kH, param.dilationH) - param.inH, 0);
    param.padTop = needH / 2;
    param.padBottom = needH - param.padTop;
    const int64_t needW = std::max<int64_t>(
        (param.outW - 1) * param.sW + EffectiveKernel(param.kW, param.dilationW) - param.inW, 0);
    param.padLeft = needW / 2;
    param.padRight = needW - param.padLeft;
}

static ge::graphStatus GetVectorAttr(
    gert::TilingContext* context, const gert::RuntimeAttrs* attrs, size_t index, const gert::ContinuousVector*& vec)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    vec = attrs->GetAttrPointer<gert::ContinuousVector>(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, vec);
    return ge::GRAPH_SUCCESS;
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

static bool IsSupportedOutputRank(size_t rank)
{
    if (rank == RANK_5) {
        return true;
    }
    return rank == RANK_6;
}

static ge::graphStatus ReadDhwAttr(
    gert::TilingContext* context, const gert::RuntimeAttrs* attrs, size_t index, bool ncdhw,
    std::array<int64_t, DHW_SIZE>& out)
{
    const gert::ContinuousVector* vec = nullptr;
    OP_CHECK_IF(GetVectorAttr(context, attrs, index, vec) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Get list attr %zu failed.", index), return ge::GRAPH_FAILED);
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
            OP_LOGE(context, "N value of list attr %zu must be 1 when attr length is 5.", index),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(data[cIndex] != FULL_DIM_ATTR_NC_VALUE,
            OP_LOGE(context, "C value of list attr %zu must be 1 when attr length is 5.", index),
            return ge::GRAPH_FAILED);
        const size_t base = ncdhw ? DIM_NCDHW_D : DIM_NDHWC_D;
        out = {data[base], data[base + 1], data[base + 2]};
    } else {
        OP_LOGE(context, "List attr %zu size %zu is invalid.", index, size);
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(out[0] <= 0,
        OP_LOGE(context, "D value of list attr %zu must be greater than 0.", index),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(out[1] <= 0,
        OP_LOGE(context, "H value of list attr %zu must be greater than 0.", index),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(out[2] <= 0,
        OP_LOGE(context, "W value of list attr %zu must be greater than 0.", index),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadDataFormat(gert::TilingContext* context, const gert::RuntimeAttrs* attrs, bool& ncdhw)
{
    const char* dataFormat = attrs->GetAttrPointer<char>(ATTR_DATA_FORMAT);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataFormat);
    const std::string dataFormatStr(dataFormat);
    if (dataFormatStr == "NCDHW") {
        ncdhw = true;
        return ge::GRAPH_SUCCESS;
    }
    if (dataFormatStr == "NDHWC") {
        ncdhw = false;
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGE(context, "data_format must be NDHWC or NCDHW.");
    return ge::GRAPH_FAILED;
}

static ge::graphStatus ReadPads(gert::TilingContext* context, const gert::RuntimeAttrs* attrs, Pool3DParam& param)
{
    const gert::ContinuousVector* pads = nullptr;
    OP_CHECK_IF(GetVectorAttr(context, attrs, ATTR_PADS, pads) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Get pads failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(pads->GetSize() != PAD_SIZE,
        OP_LOGE(context, "pads size must be 6, actual %zu.", pads->GetSize()), return ge::GRAPH_FAILED);
    const int64_t* data = static_cast<const int64_t*>(pads->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    param.padFront = data[0];
    param.padBack = data[1];
    param.padTop = data[2];
    param.padBottom = data[3];
    param.padLeft = data[4];
    param.padRight = data[5];
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckStrideLimit(gert::TilingContext* context, int64_t stride, const char* name)
{
    OP_CHECK_IF(stride >= MAX_STRIDE_VALUE,
        OP_LOGE(context, "%s must be less than 64.", name),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckPadNonNegative(gert::TilingContext* context, int64_t pad, const char* name)
{
    OP_CHECK_IF(pad < 0,
        OP_LOGE(context, "%s must be greater than or equal to 0.", name),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckPadLessThanKernel(
    gert::TilingContext* context, int64_t pad, int64_t kernel, const char* padName, const char* kernelName)
{
    OP_CHECK_IF(pad >= kernel,
        OP_LOGE(context, "%s must be less than %s.", padName, kernelName),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckParamLimits(gert::TilingContext* context, const Pool3DParam& param)
{
    OP_CHECK_IF(param.kD <= 0,
        OP_LOGE(context, "ksize D must be greater than 0."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(param.kH <= 0,
        OP_LOGE(context, "ksize H must be greater than 0."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(param.kW <= 0,
        OP_LOGE(context, "ksize W must be greater than 0."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(param.kD > MAX_KSIZE_PRODUCT,
        OP_LOGE(context, "ksize D/H/W product must be less than or equal to 255."),
        return ge::GRAPH_FAILED);
    const int64_t khwLimit = MAX_KSIZE_PRODUCT / param.kD;
    OP_CHECK_IF(param.kH > khwLimit,
        OP_LOGE(context, "ksize D/H/W product must be less than or equal to 255."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(param.kW > khwLimit / param.kH,
        OP_LOGE(context, "ksize D/H/W product must be less than or equal to 255."),
        return ge::GRAPH_FAILED);
    const std::array<NamedDimValue, DHW_SIZE> strides = {
        NamedDimValue{"strides D", param.sD},
        NamedDimValue{"strides H", param.sH},
        NamedDimValue{"strides W", param.sW},
    };
    for (const auto& stride : strides) {
        if (CheckStrideLimit(context, stride.value, stride.name) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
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
        if (CheckPadNonNegative(context, pad.pad, pad.padName) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (CheckPadLessThanKernel(context, pad.pad, pad.kernel, pad.padName, pad.kernelName) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadAttrs(gert::TilingContext* context, Pool3DParam& param, std::string& padding)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    OP_CHECK_IF(ReadDataFormat(context, attrs, param.ncdhw) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read data_format failed."), return ge::GRAPH_FAILED);

    const char* paddingPtr = attrs->GetAttrPointer<char>(ATTR_PADDING);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingPtr);
    padding = std::string(paddingPtr);

    std::array<int64_t, DHW_SIZE> ksize = {1, 1, 1};
    std::array<int64_t, DHW_SIZE> strides = {1, 1, 1};
    std::array<int64_t, DHW_SIZE> dilation = {1, 1, 1};
    OP_CHECK_IF(ReadDhwAttr(context, attrs, ATTR_KSIZE, param.ncdhw, ksize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read ksize failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadDhwAttr(context, attrs, ATTR_STRIDES, param.ncdhw, strides) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read strides failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadDhwAttr(context, attrs, ATTR_DILATION, param.ncdhw, dilation) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read dilation failed."), return ge::GRAPH_FAILED);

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
        OP_LOGE(context, "ceil_mode must be 0 or 1."),
        return ge::GRAPH_FAILED);
    param.ceilMode = (*ceilMode != 0);
    OP_CHECK_IF(ReadPads(context, attrs, param) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read pads failed."), return ge::GRAPH_FAILED);
    return CheckParamLimits(context, param);
}

static ge::graphStatus ReadInputShape(gert::TilingContext* context, Pool3DParam& param)
{
    const gert::StorageShape* xStorageShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    const gert::Shape xShape = xStorageShape->GetStorageShape();
    OP_CHECK_IF(xShape.GetDimNum() != RANK_5,
        OP_LOGE(context, "x rank must be 5, actual %zu.", xShape.GetDimNum()), return ge::GRAPH_FAILED);
    param.n = xShape.GetDim(0);
    if (param.ncdhw) {
        param.c = xShape.GetDim(1);
        param.inD = xShape.GetDim(2);
        param.inH = xShape.GetDim(3);
        param.inW = xShape.GetDim(4);
    } else {
        param.inD = xShape.GetDim(1);
        param.inH = xShape.GetDim(2);
        param.inW = xShape.GetDim(3);
        param.c = xShape.GetDim(4);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadOutputDataType(gert::TilingContext* context, ge::DataType& dtype);
static int64_t GetNdc1hwc0Block(ge::DataType dtype, int64_t outputC0);

static ge::graphStatus ReadOutputShape(gert::TilingContext* context, Pool3DParam& param, bool& hasOutputShape)
{
    const gert::StorageShape* yStorageShape = context->GetOutputShape(Y_INDEX);
    hasOutputShape = (yStorageShape != nullptr);
    if (!hasOutputShape) {
        return ge::GRAPH_SUCCESS;
    }
    const gert::Shape yShape = yStorageShape->GetStorageShape();
    const size_t yRank = yShape.GetDimNum();
    OP_CHECK_IF(!IsSupportedOutputRank(yRank),
        OP_LOGE(context, "y rank must be 5 or 6, actual %zu.", yRank), return ge::GRAPH_FAILED);
    param.outputNdc1hwc0 = (yRank == RANK_6);
    if (param.outputNdc1hwc0) {
        OP_CHECK_IF(yShape.GetDim(DIM_N) != param.n,
            OP_LOGE(context, "NDC1HWC0 output N does not match input N."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(yShape.GetDim(DIM_NDC1HWC0_C1) <= 0,
            OP_LOGE(context, "NDC1HWC0 output C1 must be greater than 0."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(yShape.GetDim(DIM_NDC1HWC0_C0) <= 0,
            OP_LOGE(context, "NDC1HWC0 output C0 must be greater than 0."), return ge::GRAPH_FAILED);
        param.outD = yShape.GetDim(DIM_NDC1HWC0_D);
        param.outH = yShape.GetDim(DIM_NDC1HWC0_H);
        param.outW = yShape.GetDim(DIM_NDC1HWC0_W);
        param.outputC1 = yShape.GetDim(DIM_NDC1HWC0_C1);
        param.outputC0 = yShape.GetDim(DIM_NDC1HWC0_C0);
        OP_CHECK_IF(param.outputC1 * param.outputC0 < param.c,
            OP_LOGE(context, "NDC1HWC0 output C1*C0 must cover input C."), return ge::GRAPH_FAILED);
        ge::DataType outputDtype = ge::DT_FLOAT;
        OP_CHECK_IF(ReadOutputDataType(context, outputDtype) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "Read output dtype failed."), return ge::GRAPH_FAILED);
        param.outputC0Block = GetNdc1hwc0Block(outputDtype, param.outputC0);
        OP_CHECK_IF(param.outputC0Block <= 0,
            OP_LOGE(context, "NDC1HWC0 output C0 block is invalid."), return ge::GRAPH_FAILED);
    } else if (param.ncdhw) {
        param.n = yShape.GetDim(DIM_N);
        param.c = yShape.GetDim(DIM_NCDHW_C);
        param.outD = yShape.GetDim(DIM_NCDHW_D);
        param.outH = yShape.GetDim(DIM_NCDHW_H);
        param.outW = yShape.GetDim(DIM_NCDHW_W);
    } else {
        param.n = yShape.GetDim(DIM_N);
        param.outD = yShape.GetDim(DIM_NDHWC_D);
        param.outH = yShape.GetDim(DIM_NDHWC_H);
        param.outW = yShape.GetDim(DIM_NDHWC_W);
        param.c = yShape.GetDim(DIM_NDHWC_C);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferOutputDims(gert::TilingContext* context, const std::string& padding, Pool3DParam& param)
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
        OP_LOGE(context, "padding must be VALID, SAME or CALCULATED.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckDataType(gert::TilingContext* context)
{
    const auto inputDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_IF(!IsSupportedDataType(inputDesc->GetDataType()),
        OP_LOGE(context, "Input dtype must be float32, float16 or bfloat16."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadOutputDataType(gert::TilingContext* context, ge::DataType& dtype)
{
    const auto outputDesc = context->GetOutputDesc(Y_INDEX);
    if (outputDesc != nullptr) {
        dtype = outputDesc->GetDataType();
        return ge::GRAPH_SUCCESS;
    }
    const auto inputDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dtype = inputDesc->GetDataType();
    return ge::GRAPH_SUCCESS;
}

static int64_t GetNdc1hwc0Block(ge::DataType dtype, int64_t outputC0)
{
    if (dtype == ge::DT_FLOAT) {
        return std::min<int64_t>(outputC0, FLOAT32_NDC1HWC0_BLOCK);
    }
    return std::min<int64_t>(outputC0, DEFAULT_NDC1HWC0_BLOCK);
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t& aivCoreNum)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    aivCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivCoreNum <= 0, OP_LOGE(context, "AIV core num is not greater than 0."), return ge::GRAPH_FAILED);
    const int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(ubBlockSize <= 0, OP_LOGE(context, "UB block size is not greater than 0."),
        return ge::GRAPH_FAILED);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

static uint32_t FillTiling(const Pool3DParam& param, uint32_t blockDim, MaxPool3DTilingData* tiling)
{
    uint64_t totalOut = static_cast<uint64_t>(param.n) * static_cast<uint64_t>(param.outD) *
        static_cast<uint64_t>(param.outH) * static_cast<uint64_t>(param.outW) * static_cast<uint64_t>(param.c);
    if (param.outputNdc1hwc0) {
        totalOut = static_cast<uint64_t>(param.n) * static_cast<uint64_t>(param.outD) *
            static_cast<uint64_t>(param.outputC1) * static_cast<uint64_t>(param.outH) *
            static_cast<uint64_t>(param.outW) * static_cast<uint64_t>(param.outputC0);
    }
    uint64_t normalCoreOut = (totalOut + blockDim - 1U) / blockDim;
    if (!param.outputNdc1hwc0 && !param.ncdhw && param.c > 1) {
        const uint64_t rowElements = static_cast<uint64_t>(param.outW) * static_cast<uint64_t>(param.c);
        const bool canKeepFullRow = param.sW == 1 && param.outW > 0 && rowElements <= 256U;
        const uint64_t splitElements = canKeepFullRow ? rowElements : static_cast<uint64_t>(param.c);
        const uint64_t totalRows = totalOut / splitElements;
        uint64_t normalCoreRows = (totalRows + blockDim - 1U) / blockDim;
        if (param.c < 16) {
            const uint64_t minRowsPerCore = canKeepFullRow ? 4U : 8U;
            normalCoreRows = std::max(normalCoreRows, minRowsPerCore);
        }
        normalCoreOut = normalCoreRows * splitElements;
    }
    if (normalCoreOut != 0U) {
        blockDim = static_cast<uint32_t>((totalOut + normalCoreOut - 1U) / normalCoreOut);
    }
    tiling->totalOut = totalOut;
    tiling->normalCoreOut = normalCoreOut;
    tiling->n = param.n;
    tiling->inD = param.inD;
    tiling->inH = param.inH;
    tiling->inW = param.inW;
    tiling->c = param.c;
    tiling->outD = param.outD;
    tiling->outH = param.outH;
    tiling->outW = param.outW;
    tiling->kD = param.kD;
    tiling->kH = param.kH;
    tiling->kW = param.kW;
    tiling->sD = param.sD;
    tiling->sH = param.sH;
    tiling->sW = param.sW;
    tiling->padFront = param.padFront;
    tiling->padTop = param.padTop;
    tiling->padLeft = param.padLeft;
    tiling->dilationD = param.dilationD;
    tiling->dilationH = param.dilationH;
    tiling->dilationW = param.dilationW;
    tiling->dataFormat = param.ncdhw ? FORMAT_NCDHW_VALUE : FORMAT_NDHWC_VALUE;
    tiling->outputLayout = param.outputNdc1hwc0 ? OUTPUT_LAYOUT_NDC1HWC0_VALUE : OUTPUT_LAYOUT_ND_VALUE;
    tiling->outputC1 = param.outputC1;
    tiling->outputC0 = param.outputC0;
    tiling->outputC0Block = param.outputC0Block;
    return blockDim;
}

static ge::graphStatus CheckOutputShape(
    gert::TilingContext* context, const Pool3DParam& outputShapeParam, const Pool3DParam& inferredParam)
{
    OP_CHECK_IF(outputShapeParam.n != inferredParam.n,
        OP_LOGE(context, "Output N does not match inferred MaxPool3D shape."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(outputShapeParam.outD != inferredParam.outD,
        OP_LOGE(context, "Output D does not match inferred MaxPool3D shape."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(outputShapeParam.outH != inferredParam.outH,
        OP_LOGE(context, "Output H does not match inferred MaxPool3D shape."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(outputShapeParam.outW != inferredParam.outW,
        OP_LOGE(context, "Output W does not match inferred MaxPool3D shape."), return ge::GRAPH_FAILED);
    if (!outputShapeParam.outputNdc1hwc0) {
        OP_CHECK_IF(outputShapeParam.c != inferredParam.c,
            OP_LOGE(context, "Output C does not match inferred MaxPool3D shape."), return ge::GRAPH_FAILED);
    }
    if (outputShapeParam.outputNdc1hwc0) {
        OP_CHECK_IF(outputShapeParam.outputC1 * outputShapeParam.outputC0 < inferredParam.c,
            OP_LOGE(context, "NDC1HWC0 output C1*C0 does not cover inferred C."), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MaxPool3DTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "Tiling context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckDataType(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Check dtype failed."), return ge::GRAPH_FAILED);

    int64_t aivCoreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, aivCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Get platform info failed."), return ge::GRAPH_FAILED);

    Pool3DParam param;
    std::string padding;
    OP_CHECK_IF(ReadAttrs(context, param, padding) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read attrs failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadInputShape(context, param) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read input shape failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(InferOutputDims(context, padding, param) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Infer output dims failed."), return ge::GRAPH_FAILED);

    Pool3DParam outputShapeParam = param;
    bool hasOutputShape = false;
    OP_CHECK_IF(ReadOutputShape(context, outputShapeParam, hasOutputShape) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Read output shape failed."), return ge::GRAPH_FAILED);
    if (hasOutputShape) {
        OP_CHECK_IF(CheckOutputShape(context, outputShapeParam, param) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "Output shape does not match inferred MaxPool3D shape."), return ge::GRAPH_FAILED);
        param.outputNdc1hwc0 = outputShapeParam.outputNdc1hwc0;
        param.outputC1 = outputShapeParam.outputC1;
        param.outputC0 = outputShapeParam.outputC0;
        param.outputC0Block = outputShapeParam.outputC0Block;
    }

    uint64_t totalOut = static_cast<uint64_t>(param.n) * static_cast<uint64_t>(param.outD) *
        static_cast<uint64_t>(param.outH) * static_cast<uint64_t>(param.outW) * static_cast<uint64_t>(param.c);
    if (param.outputNdc1hwc0) {
        totalOut = static_cast<uint64_t>(param.n) * static_cast<uint64_t>(param.outD) *
            static_cast<uint64_t>(param.outputC1) * static_cast<uint64_t>(param.outH) *
            static_cast<uint64_t>(param.outW) * static_cast<uint64_t>(param.outputC0);
    }
    uint32_t blockDim = 1U;
    if (totalOut != 0U) {
        uint64_t parallelUnits = totalOut;
        if (!param.outputNdc1hwc0 && !param.ncdhw && param.c > 1) {
            parallelUnits = totalOut / static_cast<uint64_t>(param.c);
        }
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(aivCoreNum), parallelUnits));
    }
    OP_CHECK_IF(blockDim == 0U, OP_LOGE(context, "blockDim is 0."), return ge::GRAPH_FAILED);

    MaxPool3DTilingData* tiling = context->GetTilingData<MaxPool3DTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    blockDim = FillTiling(param, blockDim, tiling);
    context->SetBlockDim(blockDim);
    context->SetTilingKey(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMaxPool3D([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(MaxPool3D).Tiling(MaxPool3DTilingFunc).TilingParse<MaxPool3DCompileInfo>(TilingParseForMaxPool3D);

} // namespace optiling
