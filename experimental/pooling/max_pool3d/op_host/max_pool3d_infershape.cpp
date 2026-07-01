/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*! \file max_pool3d_infershape.cpp
 *  \brief Dynamic shape and dtype inference for MaxPool3D.
 */

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

namespace ops {
namespace {
constexpr int64_t UNKNOWN_DIM = -1;
constexpr size_t INPUT_X = 0;
constexpr size_t OUTPUT_Y = 0;
constexpr size_t ATTR_KSIZE = 0;
constexpr size_t ATTR_STRIDES = 1;
constexpr size_t ATTR_PADDING = 2;
constexpr size_t ATTR_PADS = 3;
constexpr size_t ATTR_DILATION = 4;
constexpr size_t ATTR_CEIL_MODE = 5;
constexpr size_t ATTR_DATA_FORMAT = 6;
constexpr size_t RANK_5D = 5;

struct Spatial3D {
    int64_t d;
    int64_t h;
    int64_t w;
};

struct Padding3D {
    int64_t front;
    int64_t back;
    int64_t top;
    int64_t bottom;
    int64_t left;
    int64_t right;
};

bool ParseSpatial(const gert::ContinuousVector *value, bool ncdhw, Spatial3D &result)
{
    if (value == nullptr) {
        return false;
    }
    const auto size = value->GetSize();
    const auto data = reinterpret_cast<const int64_t *>(value->GetData());
    if (size == 1) {
        result = {data[0], data[0], data[0]};
    } else if (size == 3) {
        result = {data[0], data[1], data[2]};
    } else if (size == 5) {
        if ((ncdhw && (data[0] != 1 || data[1] != 1)) ||
            (!ncdhw && (data[0] != 1 || data[4] != 1))) {
            return false;
        }
        result = ncdhw ? Spatial3D{data[2], data[3], data[4]}
                       : Spatial3D{data[1], data[2], data[3]};
    } else {
        return false;
    }
    return result.d > 0 && result.h > 0 && result.w > 0;
}

bool ParsePads(const gert::ContinuousVector *value, Padding3D &pads)
{
    if (value == nullptr || value->GetSize() != 6) {
        return false;
    }
    const auto data = reinterpret_cast<const int64_t *>(value->GetData());
    pads = {data[0], data[1], data[2], data[3], data[4], data[5]};
    return std::min({pads.front, pads.back, pads.top, pads.bottom, pads.left, pads.right}) >= 0;
}

int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int64_t EffectiveKernel(int64_t kernel, int64_t dilation)
{
    return (kernel - 1) * dilation + 1;
}

int64_t InferOutputDim(int64_t input, int64_t effectiveKernel, int64_t stride,
                       int64_t padBefore, int64_t padAfter, bool ceilMode)
{
    if (input == UNKNOWN_DIM) {
        return UNKNOWN_DIM;
    }
    const int64_t numerator = input + padBefore + padAfter - effectiveKernel;
    if (numerator < 0) {
        return 0;
    }
    int64_t output = (ceilMode ? CeilDiv(numerator, stride) : numerator / stride) + 1;
    if (ceilMode && output > 0 && (output - 1) * stride >= input + padBefore) {
        --output;
    }
    return output;
}

ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto input = context->GetInputShape(INPUT_X);
    const auto output = context->GetOutputShape(OUTPUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);

    if (Ops::Base::IsUnknownRank(*input)) {
        Ops::Base::SetUnknownShape(RANK_5D, *output);
        return ge::GRAPH_SUCCESS;
    }
    if (input->GetDimNum() != RANK_5D) {
        OP_LOGE(context->GetNodeName(), "MaxPool3D input rank must be 5");
        return ge::GRAPH_FAILED;
    }

    const auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const std::string dataFormat = attrs->GetStr(ATTR_DATA_FORMAT);
    const bool ncdhw = dataFormat == "NCDHW";
    if (!ncdhw && dataFormat != "NDHWC") {
        OP_LOGE(context->GetNodeName(), "data_format must be NDHWC or NCDHW");
        return ge::GRAPH_FAILED;
    }

    Spatial3D kernel{};
    Spatial3D stride{};
    Spatial3D dilation{};
    if (!ParseSpatial(attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_KSIZE), ncdhw, kernel) ||
        !ParseSpatial(attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_STRIDES), ncdhw, stride) ||
        !ParseSpatial(attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_DILATION), ncdhw, dilation)) {
        OP_LOGE(context->GetNodeName(), "ksize/strides/dilation length must be 1, 3 or 5");
        return ge::GRAPH_FAILED;
    }

    const std::string padding = attrs->GetStr(ATTR_PADDING);
    Padding3D pads{0, 0, 0, 0, 0, 0};
    const int64_t *ceilModeValue = attrs->GetAttrPointer<int64_t>(ATTR_CEIL_MODE);
    const bool ceilMode = ceilModeValue != nullptr && *ceilModeValue != 0;
    if (ceilModeValue != nullptr && (*ceilModeValue < 0 || *ceilModeValue > 1)) {
        OP_LOGE(context->GetNodeName(), "ceil_mode must be 0 or 1");
        return ge::GRAPH_FAILED;
    }
    if (ceilMode && padding != "CALCULATED") {
        OP_LOGE(context->GetNodeName(), "ceil_mode=1 requires CALCULATED padding");
        return ge::GRAPH_FAILED;
    }
    if (kernel.d * kernel.h * kernel.w > 255 ||
        stride.d >= 64 || stride.h >= 64 || stride.w >= 64) {
        OP_LOGE(context->GetNodeName(), "kernel volume/stride exceeds Ascend 910B limits");
        return ge::GRAPH_FAILED;
    }

    const size_t dIndex = ncdhw ? 2 : 1;
    const size_t hIndex = ncdhw ? 3 : 2;
    const size_t wIndex = ncdhw ? 4 : 3;
    const int64_t inputD = input->GetDim(dIndex);
    const int64_t inputH = input->GetDim(hIndex);
    const int64_t inputW = input->GetDim(wIndex);
    const Spatial3D effective{
        EffectiveKernel(kernel.d, dilation.d),
        EffectiveKernel(kernel.h, dilation.h),
        EffectiveKernel(kernel.w, dilation.w)};

    Spatial3D out{};
    if (padding == "SAME") {
        out = {
            inputD == UNKNOWN_DIM ? UNKNOWN_DIM : CeilDiv(inputD, stride.d),
            inputH == UNKNOWN_DIM ? UNKNOWN_DIM : CeilDiv(inputH, stride.h),
            inputW == UNKNOWN_DIM ? UNKNOWN_DIM : CeilDiv(inputW, stride.w)};
    } else {
        if (padding == "CALCULATED") {
            if (!ParsePads(attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_PADS), pads)) {
                OP_LOGE(context->GetNodeName(), "pads length must be 6 for CALCULATED");
                return ge::GRAPH_FAILED;
            }
            if (pads.front >= kernel.d || pads.back >= kernel.d ||
                pads.top >= kernel.h || pads.bottom >= kernel.h ||
                pads.left >= kernel.w || pads.right >= kernel.w) {
                OP_LOGE(context->GetNodeName(), "pads must be smaller than kernel dimensions");
                return ge::GRAPH_FAILED;
            }
        } else if (padding != "VALID") {
            OP_LOGE(context->GetNodeName(), "padding must be VALID, SAME or CALCULATED");
            return ge::GRAPH_FAILED;
        }
        out = {
            InferOutputDim(inputD, effective.d, stride.d, pads.front, pads.back, ceilMode),
            InferOutputDim(inputH, effective.h, stride.h, pads.top, pads.bottom, ceilMode),
            InferOutputDim(inputW, effective.w, stride.w, pads.left, pads.right, ceilMode)};
    }

    *output = *input;
    output->SetDim(dIndex, out.d);
    output->SetDim(hIndex, out.h);
    output->SetDim(wIndex, out.w);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(MaxPool3d)
    .InferShape(InferShape);
}  // namespace ops
