/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_max_pool3_d.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "max_pool3_d.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t RANK_5 = 5;
constexpr size_t LIST_SIZE_1 = 1;
constexpr size_t DHW_SIZE = 3;
constexpr size_t PAD_SIZE = 6;
constexpr size_t LIST_SIZE_5 = 5;
constexpr size_t DIM_N = 0;
constexpr size_t RANK_6 = 6;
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

struct MaxPool3DParamPack {
    const aclTensor* x = nullptr;
    const aclIntArray* ksize = nullptr;
    const aclIntArray* strides = nullptr;
    const char* padding = nullptr;
    const aclIntArray* pads = nullptr;
    const aclIntArray* dilation = nullptr;
    int64_t ceilMode = 0;
    const char* dataFormat = nullptr;
    const aclTensor* y = nullptr;
    const uint64_t* workspaceSize = nullptr;
    aclOpExecutor** executor = nullptr;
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

static bool CheckNotNull(const MaxPool3DParamPack& param)
{
    OP_CHECK_NULL(param.x, return false);
    OP_CHECK_NULL(param.ksize, return false);
    OP_CHECK_NULL(param.strides, return false);
    if (param.padding == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "padding should not be null.");
        return false;
    }
    OP_CHECK_NULL(param.pads, return false);
    OP_CHECK_NULL(param.dilation, return false);
    if (param.dataFormat == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "dataFormat should not be null.");
        return false;
    }
    OP_CHECK_NULL(param.y, return false);
    if (param.workspaceSize == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize should not be null.");
        return false;
    }
    if (param.executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "executor should not be null.");
        return false;
    }
    return true;
}

static bool CheckDtype(const aclTensor* x, const aclTensor* y)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(x, y, return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* y)
{
    if (op::IsPrivateFormat(x->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "MaxPool3D does not support private x format.");
        return false;
    }
    if (op::IsPrivateFormat(y->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "MaxPool3D does not support private y format.");
        return false;
    }
    if (x->GetStorageFormat() != y->GetStorageFormat()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x and y format should be same. Actual: x is [%s], y is [%s].",
            op::ToString(x->GetStorageFormat()).GetString(), op::ToString(y->GetStorageFormat()).GetString());
        return false;
    }
    if (x->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "MaxPool3D only supports ND storage format, but got x format [%s].",
            op::ToString(x->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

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

static std::array<int64_t, DHW_SIZE> ReadDhwAttr(const aclIntArray* attr, bool ncdhw)
{
    const uint64_t size = attr->Size();
    if (size == LIST_SIZE_1) {
        return {(*attr)[0], (*attr)[0], (*attr)[0]};
    }
    if (size == DHW_SIZE) {
        return {(*attr)[0], (*attr)[1], (*attr)[2]};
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
    CHECK_RET(CheckFullDimAttr(attr, name, ncdhw), false);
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
    for (size_t i = 0; i < DHW_SIZE; ++i) {
        if (strides[i] >= MAX_STRIDE_VALUE) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "strides[%lu] should be less than 64.", i);
            return false;
        }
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

static bool CheckPadLessThanKernel(int64_t pad, int64_t kernel, const char* padName, const char* kernelName)
{
    if (pad >= kernel) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s should be less than %s.", padName, kernelName);
        return false;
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

static bool ReadDataFormat(const std::string& dataFormat, bool& ncdhw)
{
    if (dataFormat == "NCDHW") {
        ncdhw = true;
        return true;
    }
    if (dataFormat == "NDHWC") {
        ncdhw = false;
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dataFormat should be NDHWC or NCDHW.");
    return false;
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

static bool CheckPaddingAndFormat(const char* padding, const char* dataFormat, std::string& paddingStr,
    std::string& dataFormatStr, bool& ncdhw)
{
    paddingStr = std::string(padding);
    if (!CheckPaddingValue(paddingStr)) {
        return false;
    }

    dataFormatStr = std::string(dataFormat);
    return ReadDataFormat(dataFormatStr, ncdhw);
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

static op::Shape CalcOutputShape(const MaxPool3DParamPack& param, const std::string& padding, bool ncdhw)
{
    const auto xShape = param.x->GetViewShape();
    const auto kernel = ReadDhwAttr(param.ksize, ncdhw);
    const auto stride = ReadDhwAttr(param.strides, ncdhw);
    const auto dil = ReadDhwAttr(param.dilation, ncdhw);

    const int64_t inD = ncdhw ? xShape.GetDim(DIM_NCDHW_D) : xShape.GetDim(DIM_NDHWC_D);
    const int64_t inH = ncdhw ? xShape.GetDim(DIM_NCDHW_H) : xShape.GetDim(DIM_NDHWC_H);
    const int64_t inW = ncdhw ? xShape.GetDim(DIM_NCDHW_W) : xShape.GetDim(DIM_NDHWC_W);

    int64_t outD = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    if (padding == "VALID") {
        outD = CalcOutDimValid(inD, kernel[0], stride[0], dil[0]);
        outH = CalcOutDimValid(inH, kernel[1], stride[1], dil[1]);
        outW = CalcOutDimValid(inW, kernel[2], stride[2], dil[2]);
    } else if (padding == "SAME") {
        outD = CalcOutDimSame(inD, stride[0]);
        outH = CalcOutDimSame(inH, stride[1]);
        outW = CalcOutDimSame(inW, stride[2]);
    } else {
        outD = CalcOutDimCalculated(
            {inD, kernel[0], stride[0], (*param.pads)[0], (*param.pads)[1], dil[0], param.ceilMode != 0});
        outH = CalcOutDimCalculated(
            {inH, kernel[1], stride[1], (*param.pads)[2], (*param.pads)[3], dil[1], param.ceilMode != 0});
        outW = CalcOutDimCalculated(
            {inW, kernel[2], stride[2], (*param.pads)[4], (*param.pads)[5], dil[2], param.ceilMode != 0});
    }

    op::Shape outShape = xShape;
    if (ncdhw) {
        outShape.SetDim(DIM_N, xShape.GetDim(DIM_N));
        outShape.SetDim(DIM_NCDHW_C, xShape.GetDim(DIM_NCDHW_C));
        outShape.SetDim(DIM_NCDHW_D, outD);
        outShape.SetDim(DIM_NCDHW_H, outH);
        outShape.SetDim(DIM_NCDHW_W, outW);
    } else {
        outShape.SetDim(DIM_N, xShape.GetDim(DIM_N));
        outShape.SetDim(DIM_NDHWC_D, outD);
        outShape.SetDim(DIM_NDHWC_H, outH);
        outShape.SetDim(DIM_NDHWC_W, outW);
        outShape.SetDim(DIM_NDHWC_C, xShape.GetDim(DIM_NDHWC_C));
    }
    return outShape;
}

static bool ShapeEquals(const op::Shape& lhs, const op::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static bool IsNdc1hwc0ShapeMatch(const MaxPool3DParamPack& param, const op::Shape& expectedShape, bool ncdhw)
{
    const op::Shape yShape = param.y->GetViewShape();
    if (yShape.GetDimNum() != RANK_6) {
        return false;
    }
    const op::Shape xShape = param.x->GetViewShape();
    const int64_t c = ncdhw ? xShape.GetDim(DIM_NCDHW_C) : xShape.GetDim(DIM_NDHWC_C);
    if (yShape.GetDim(DIM_N) != expectedShape.GetDim(DIM_N)) {
        return false;
    }
    if (yShape.GetDim(DIM_NDC1HWC0_D) !=
        (ncdhw ? expectedShape.GetDim(DIM_NCDHW_D) : expectedShape.GetDim(DIM_NDHWC_D))) {
        return false;
    }
    if (yShape.GetDim(DIM_NDC1HWC0_H) !=
        (ncdhw ? expectedShape.GetDim(DIM_NCDHW_H) : expectedShape.GetDim(DIM_NDHWC_H))) {
        return false;
    }
    if (yShape.GetDim(DIM_NDC1HWC0_W) !=
        (ncdhw ? expectedShape.GetDim(DIM_NCDHW_W) : expectedShape.GetDim(DIM_NDHWC_W))) {
        return false;
    }
    return yShape.GetDim(DIM_NDC1HWC0_C1) > 0 && yShape.GetDim(DIM_NDC1HWC0_C0) > 0 &&
        yShape.GetDim(DIM_NDC1HWC0_C1) * yShape.GetDim(DIM_NDC1HWC0_C0) >= c;
}

static bool CheckShape(const MaxPool3DParamPack& param, const std::string& padding, bool ncdhw)
{
    if (param.x->GetViewShape().GetDimNum() != RANK_5) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x should be a 5D tensor.");
        return false;
    }
    if (param.y->GetViewShape().GetDimNum() != RANK_5 && param.y->GetViewShape().GetDimNum() != RANK_6) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y should be a 5D tensor or a 6D NDC1HWC0 tensor.");
        return false;
    }
    CHECK_RET(CheckDhwAttr(param.ksize, "ksize", ncdhw), false);
    CHECK_RET(CheckDhwAttr(param.strides, "strides", ncdhw), false);
    CHECK_RET(CheckDhwAttr(param.dilation, "dilation", ncdhw), false);
    const auto kernel = ReadDhwAttr(param.ksize, ncdhw);
    const auto strides = ReadDhwAttr(param.strides, ncdhw);
    CHECK_RET(CheckKsizeLimit(kernel), false);
    CHECK_RET(CheckStridesLimit(strides), false);
    CHECK_RET(CheckPads(param.pads, kernel), false);

    const op::Shape expectedShape = CalcOutputShape(param, padding, ncdhw);
    if (!ShapeEquals(param.y->GetViewShape(), expectedShape) &&
        !IsNdc1hwc0ShapeMatch(param, expectedShape, ncdhw)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y shape does not match inferred MaxPool3D output shape.");
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(
    const MaxPool3DParamPack& param, std::string& paddingStr, std::string& dataFormatStr)
{
    CHECK_RET(CheckNotNull(param), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtype(param.x, param.y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(param.x, param.y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckCeilMode(param.ceilMode), ACLNN_ERR_PARAM_INVALID);
    bool ncdhw = false;
    CHECK_RET(
        CheckPaddingAndFormat(param.padding, param.dataFormat, paddingStr, dataFormatStr, ncdhw),
        ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(param, paddingStr, ncdhw), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnMaxPool3DGetWorkspaceSize(const aclTensor* x, const aclIntArray* ksize,
    const aclIntArray* strides, const char* padding, const aclIntArray* pads, const aclIntArray* dilation,
    int64_t ceilMode, const char* dataFormat, aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMaxPool3D, DFX_IN(x, ksize, strides, padding, pads, dilation, ceilMode, dataFormat),
        DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    std::string paddingStr;
    std::string dataFormatStr;
    const MaxPool3DParamPack param = {
        x, ksize, strides, padding, pads, dilation, ceilMode, dataFormat, y, workspaceSize, executor};
    auto ret = CheckParams(param, paddingStr, dataFormatStr);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    if (y->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    if (xContiguous == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D Contiguous failed.");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const l0op::MaxPool3DAttrs attrs = {ksize, strides, paddingStr, pads, dilation, ceilMode, dataFormatStr, y};
    auto maxPoolOut = l0op::MaxPool3D(xContiguous, attrs, uniqueExecutor.get());
    if (maxPoolOut == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D AiCore op build failed.");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto viewCopyResult = l0op::ViewCopy(maxPoolOut, y, uniqueExecutor.get());
    if (viewCopyResult == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D ViewCopy failed.");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMaxPool3D(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMaxPool3D);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
