/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "max_pool3_d.h"

#include <algorithm>
#include <array>
#include <string>

#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MaxPool3D);

namespace {
constexpr size_t LIST_SIZE_1 = 1;
constexpr size_t DHW_SIZE = 3;
constexpr size_t PAD_SIZE = 6;
constexpr size_t LIST_SIZE_5 = 5;
constexpr size_t RANK_5 = 5;
constexpr size_t RANK_6 = 6;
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

const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_BF16};

struct OutDimCalcParam {
    int64_t input = 0;
    int64_t kernel = 1;
    int64_t stride = 1;
    int64_t padBefore = 0;
    int64_t padAfter = 0;
    int64_t dilation = 1;
    bool ceilMode = false;
};

static bool IsValidDhwListSize(uint64_t size)
{
    if (size == LIST_SIZE_1) {
        return true;
    }
    if (size == DHW_SIZE) {
        return true;
    }
    return size == LIST_SIZE_5;
}

static bool CheckFullDimAttr(const aclIntArray* attr, const char* name, bool ncdhw)
{
    if (attr->Size() != LIST_SIZE_5) {
        return true;
    }
    const size_t cIndex = ncdhw ? DIM_NCDHW_C : DIM_NDHWC_C;
    if ((*attr)[DIM_N] != FULL_DIM_ATTR_NC_VALUE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s N value should be 1 when length is 5.", name);
        return false;
    }
    if ((*attr)[cIndex] != FULL_DIM_ATTR_NC_VALUE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s C value should be 1 when length is 5.", name);
        return false;
    }
    return true;
}

static bool IsAiCoreSupport(const aclTensor* x)
{
    if (!CheckType(x->GetDataType(), DTYPE_SUPPORT_LIST)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x dtype not supported. support list is %s",
            op::ToString(DTYPE_SUPPORT_LIST).GetString());
        return false;
    }
    return true;
}

static bool CheckNotNull(const aclTensor* x, const MaxPool3DAttrs& attrs, aclOpExecutor* executor)
{
    if (x == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "x should not be null.");
        return false;
    }
    if (attrs.ksize == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "ksize should not be null.");
        return false;
    }
    if (attrs.strides == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "strides should not be null.");
        return false;
    }
    if (attrs.pads == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "pads should not be null.");
        return false;
    }
    if (attrs.dilation == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "dilation should not be null.");
        return false;
    }
    if (executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "executor should not be null.");
        return false;
    }
    return true;
}

static bool CheckPaddingValue(const std::string& padding)
{
    if (padding == "VALID") {
        return true;
    }
    if (padding == "SAME") {
        return true;
    }
    if (padding == "CALCULATED") {
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "padding should be VALID, SAME or CALCULATED.");
    return false;
}

static bool CheckDataFormatValue(const std::string& dataFormat)
{
    if (dataFormat == "NDHWC") {
        return true;
    }
    if (dataFormat == "NCDHW") {
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dataFormat should be NDHWC or NCDHW.");
    return false;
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

static std::array<int64_t, DHW_SIZE> ReadDhwAttr(const aclIntArray* attr, bool ncdhw)
{
    const uint64_t size = attr->Size();
    if (size == LIST_SIZE_1) {
        return {(*attr)[0], (*attr)[0], (*attr)[0]};
    }
    if (size == DHW_SIZE) {
        return {(*attr)[0], (*attr)[1], (*attr)[2]};
    }
    if (!IsValidDhwListSize(size)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "DHW attr length should be 1, 3 or 5, but got %lu.", size);
        return {1, 1, 1};
    }
    const size_t base = ncdhw ? DIM_NCDHW_D : DIM_NDHWC_D;
    return {(*attr)[base], (*attr)[base + 1], (*attr)[base + 2]};
}

static bool CheckDhwAttr(const aclIntArray* attr, const char* name, bool ncdhw)
{
    if (!IsValidDhwListSize(attr->Size())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s length should be 1, 3 or 5, but got %lu.", name, attr->Size());
        return false;
    }
    if (!CheckFullDimAttr(attr, name, ncdhw)) {
        return false;
    }
    const auto values = ReadDhwAttr(attr, ncdhw);
    if (values[0] <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s D value should be greater than 0.", name);
        return false;
    }
    if (values[1] <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s H value should be greater than 0.", name);
        return false;
    }
    if (values[2] <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s W value should be greater than 0.", name);
        return false;
    }
    return true;
}

static bool CheckCeilMode(int64_t ceilMode)
{
    if (ceilMode == 0) {
        return true;
    }
    if (ceilMode == 1) {
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ceilMode should be 0 or 1.");
    return false;
}

static bool CheckKsizeLimit(const std::array<int64_t, DHW_SIZE>& kernel)
{
    if (kernel[0] > MAX_KSIZE_PRODUCT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ksize D/H/W product should be less than or equal to 255.");
        return false;
    }
    const int64_t khwLimit = MAX_KSIZE_PRODUCT / kernel[0];
    if (kernel[1] > khwLimit) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ksize D/H/W product should be less than or equal to 255.");
        return false;
    }
    if (kernel[2] > khwLimit / kernel[1]) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ksize D/H/W product should be less than or equal to 255.");
        return false;
    }
    return true;
}

static bool CheckStridesLimit(const std::array<int64_t, DHW_SIZE>& strides)
{
    for (size_t i = 0; i < strides.size(); ++i) {
        if (strides[i] >= MAX_STRIDE_VALUE) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "strides[%lu] should be less than 64.", i);
            return false;
        }
    }
    return true;
}

static bool CheckPadLessThanKernel(int64_t pad, int64_t kernel, const char* padName, const char* kernelName)
{
    if (pad >= kernel) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s should be less than %s.", padName, kernelName);
        return false;
    }
    return true;
}

static bool CheckPadsNonNegative(const aclIntArray* pads)
{
    for (size_t i = 0; i < PAD_SIZE; ++i) {
        if ((*pads)[i] < 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pads[%lu] should be greater than or equal to 0.", i);
            return false;
        }
    }
    return true;
}

static bool CheckPadsLessThanKernel(const aclIntArray* pads, const std::array<int64_t, DHW_SIZE>& kernel)
{
    const std::array<int64_t, PAD_SIZE> padValues = {
        (*pads)[0], (*pads)[1], (*pads)[2], (*pads)[3], (*pads)[4], (*pads)[5]};
    const std::array<int64_t, PAD_SIZE> kernelValues = {
        kernel[0], kernel[0], kernel[1], kernel[1], kernel[2], kernel[2]};
    constexpr std::array<const char*, PAD_SIZE> PAD_NAMES = {
        "pads front", "pads back", "pads top", "pads bottom", "pads left", "pads right"};
    constexpr std::array<const char*, PAD_SIZE> KERNEL_NAMES = {
        "ksize D", "ksize D", "ksize H", "ksize H", "ksize W", "ksize W"};
    for (size_t i = 0; i < PAD_SIZE; ++i) {
        if (!CheckPadLessThanKernel(padValues[i], kernelValues[i], PAD_NAMES[i], KERNEL_NAMES[i])) {
            return false;
        }
    }
    return true;
}

static bool CheckPads(const aclIntArray* pads, const std::array<int64_t, DHW_SIZE>& kernel)
{
    if (pads->Size() != PAD_SIZE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pads length should be 6, but got %lu.", pads->Size());
        return false;
    }
    if (!CheckPadsNonNegative(pads)) {
        return false;
    }
    return CheckPadsLessThanKernel(pads, kernel);
}

static bool CheckInputShape(const aclTensor* x)
{
    if (x->GetViewShape().GetDimNum() != RANK_5) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x should be a 5D tensor.");
        return false;
    }
    return true;
}

static bool CheckNdc1hwc0Shape(const aclTensor* x, const op::Shape& yShape, const op::Shape& expectedShape,
    const MaxPool3DAttrs& attrs)
{
    if (yShape.GetDimNum() != RANK_6) {
        return false;
    }
    const bool ncdhw = (attrs.dataFormat == "NCDHW");
    const int64_t c = ncdhw ? x->GetViewShape().GetDim(DIM_NCDHW_C) : x->GetViewShape().GetDim(DIM_NDHWC_C);
    if (yShape.GetDim(DIM_N) != expectedShape.GetDim(DIM_N)) {
        return false;
    }
    if (yShape.GetDim(DIM_NDC1HWC0_D) != (ncdhw ? expectedShape.GetDim(DIM_NCDHW_D) : expectedShape.GetDim(DIM_NDHWC_D))) {
        return false;
    }
    if (yShape.GetDim(DIM_NDC1HWC0_H) != (ncdhw ? expectedShape.GetDim(DIM_NCDHW_H) : expectedShape.GetDim(DIM_NDHWC_H))) {
        return false;
    }
    if (yShape.GetDim(DIM_NDC1HWC0_W) != (ncdhw ? expectedShape.GetDim(DIM_NCDHW_W) : expectedShape.GetDim(DIM_NDHWC_W))) {
        return false;
    }
    return yShape.GetDim(DIM_NDC1HWC0_C1) > 0 && yShape.GetDim(DIM_NDC1HWC0_C0) > 0 &&
        yShape.GetDim(DIM_NDC1HWC0_C1) * yShape.GetDim(DIM_NDC1HWC0_C0) >= c;
}

static bool CheckAttrs(const aclTensor* x, const MaxPool3DAttrs& attrs)
{
    if (!CheckPaddingValue(attrs.padding)) {
        return false;
    }
    if (!CheckDataFormatValue(attrs.dataFormat)) {
        return false;
    }
    if (!CheckInputShape(x)) {
        return false;
    }
    const bool ncdhw = (attrs.dataFormat == "NCDHW");
    if (!CheckDhwAttr(attrs.ksize, "ksize", ncdhw)) {
        return false;
    }
    if (!CheckDhwAttr(attrs.strides, "strides", ncdhw)) {
        return false;
    }
    if (!CheckDhwAttr(attrs.dilation, "dilation", ncdhw)) {
        return false;
    }
    if (!CheckCeilMode(attrs.ceilMode)) {
        return false;
    }
    const auto kernel = ReadDhwAttr(attrs.ksize, ncdhw);
    const auto strides = ReadDhwAttr(attrs.strides, ncdhw);
    if (!CheckKsizeLimit(kernel)) {
        return false;
    }
    if (!CheckStridesLimit(strides)) {
        return false;
    }
    return CheckPads(attrs.pads, kernel);
}

static op::Shape CalcOutputShape(const aclTensor* x, const MaxPool3DAttrs& attrs)
{
    const bool ncdhw = (attrs.dataFormat == "NCDHW");
    const auto xShape = x->GetViewShape();
    const auto kernel = ReadDhwAttr(attrs.ksize, ncdhw);
    const auto stride = ReadDhwAttr(attrs.strides, ncdhw);
    const auto dil = ReadDhwAttr(attrs.dilation, ncdhw);

    const int64_t inD = ncdhw ? xShape.GetDim(DIM_NCDHW_D) : xShape.GetDim(DIM_NDHWC_D);
    const int64_t inH = ncdhw ? xShape.GetDim(DIM_NCDHW_H) : xShape.GetDim(DIM_NDHWC_H);
    const int64_t inW = ncdhw ? xShape.GetDim(DIM_NCDHW_W) : xShape.GetDim(DIM_NDHWC_W);

    int64_t outD = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    if (attrs.padding == "VALID") {
        outD = CalcOutDimValid(inD, kernel[0], stride[0], dil[0]);
        outH = CalcOutDimValid(inH, kernel[1], stride[1], dil[1]);
        outW = CalcOutDimValid(inW, kernel[2], stride[2], dil[2]);
    } else if (attrs.padding == "SAME") {
        outD = CalcOutDimSame(inD, stride[0]);
        outH = CalcOutDimSame(inH, stride[1]);
        outW = CalcOutDimSame(inW, stride[2]);
    } else {
        outD = CalcOutDimCalculated(
            {inD, kernel[0], stride[0], (*attrs.pads)[0], (*attrs.pads)[1], dil[0], attrs.ceilMode != 0});
        outH = CalcOutDimCalculated(
            {inH, kernel[1], stride[1], (*attrs.pads)[2], (*attrs.pads)[3], dil[1], attrs.ceilMode != 0});
        outW = CalcOutDimCalculated(
            {inW, kernel[2], stride[2], (*attrs.pads)[4], (*attrs.pads)[5], dil[2], attrs.ceilMode != 0});
    }

    op::Shape yShape = xShape;
    if (ncdhw) {
        yShape.SetDim(DIM_N, xShape.GetDim(DIM_N));
        yShape.SetDim(DIM_NCDHW_C, xShape.GetDim(DIM_NCDHW_C));
        yShape.SetDim(DIM_NCDHW_D, outD);
        yShape.SetDim(DIM_NCDHW_H, outH);
        yShape.SetDim(DIM_NCDHW_W, outW);
    } else {
        yShape.SetDim(DIM_N, xShape.GetDim(DIM_N));
        yShape.SetDim(DIM_NDHWC_D, outD);
        yShape.SetDim(DIM_NDHWC_H, outH);
        yShape.SetDim(DIM_NDHWC_W, outW);
        yShape.SetDim(DIM_NDHWC_C, xShape.GetDim(DIM_NDHWC_C));
    }
    return yShape;
}

static const aclTensor* MaxPool3DAiCore(
    const aclTensor* x, const MaxPool3DAttrs& attrs, aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(MaxPool3DAiCore, x, attrs.ksize, attrs.strides, attrs.padding, attrs.pads, attrs.dilation, attrs.ceilMode,
        attrs.dataFormat, y);
    const int32_t ceilModeAttr = (attrs.ceilMode != 0) ? 1 : 0;
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(MaxPool3D, OP_INPUT(x), OP_OUTPUT(y),
        OP_ATTR(attrs.ksize, attrs.strides, attrs.padding, attrs.pads, attrs.dilation, ceilModeAttr, attrs.dataFormat));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D ADD_TO_LAUNCHER_LIST_AICORE failed, ret=%d.", ret);
        return nullptr;
    }
    return y;
}
} // namespace

const aclTensor* MaxPool3D(const aclTensor* x, const MaxPool3DAttrs& attrs, aclOpExecutor* executor)
{
    L0_DFX(MaxPool3D, x, attrs.ksize, attrs.strides, attrs.padding, attrs.pads, attrs.dilation, attrs.ceilMode,
        attrs.dataFormat);
    if (!CheckNotNull(x, attrs, executor)) {
        return nullptr;
    }
    if (!CheckAttrs(x, attrs)) {
        return nullptr;
    }
    if (!IsAiCoreSupport(x)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "MaxPool3D is not supported on current input.");
        return nullptr;
    }
    op::Shape yShape = CalcOutputShape(x, attrs);
    if (attrs.y != nullptr && CheckNdc1hwc0Shape(x, attrs.y->GetViewShape(), yShape, attrs)) {
        yShape = attrs.y->GetViewShape();
    }
    auto y = executor->AllocTensor(yShape, x->GetDataType(), x->GetStorageFormat());
    if (y == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D AllocTensor failed.");
        return nullptr;
    }
    return MaxPool3DAiCore(x, attrs, y, executor);
}
} // namespace l0op
