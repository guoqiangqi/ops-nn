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
 * \file max_pool_grad_tiling_base.cpp
 * \brief
 */

#include "error_util.h"
#include "max_pool_grad_tiling.h"
#include "op_host/tiling_util.h"

namespace optiling {

constexpr size_t CHW_DIM_NUM = 3U;
constexpr size_t C_DIM_OFFSET = 3;
constexpr size_t H_DIM_OFFSET = 2;
constexpr size_t W_DIM_OFFSET = 1;
constexpr size_t H_ATTR_INDEX_NHWC = 1;
constexpr size_t W_ATTR_INDEX_NHWC = 2;
constexpr size_t H_ATTR_INDEX_NCHW = 2;
constexpr size_t W_ATTR_INDEX_NCHW = 3;

constexpr uint32_t X1_INDEX = 0;
constexpr uint32_t X2_INDEX = 1;
constexpr uint32_t GRAD_INDEX = 2;
constexpr size_t KSIZE_ATTR_INDEX = 0U;
constexpr size_t STRIDES_ATTR_INDEX = 1U;
constexpr size_t PADDING_ATTR_INDEX = 2U;
constexpr size_t PADS_ATTR_INDEX = 3U;
constexpr size_t DATA_FORMAT_ATTR_INDEX = 4U;
constexpr size_t CEIL_MODE_ATTR_INDEX = 5U;

constexpr int64_t TOP_PAD_INDEX = 0;
constexpr int64_t BOTTOM_PAD_INDEX = 1;
constexpr int64_t LEFT_PAD_INDEX = 2;
constexpr int64_t RIGHT_PAD_INDEX = 3;

constexpr uint32_t Y_INDEX = 0;
constexpr uint64_t NUM_TWO = 2;
constexpr size_t HW_DIM_NUM = 3;
constexpr uint32_t MAX_BLOCK_COUNT = 4095;

// 参数常量
constexpr size_t NC_DIM_NUM = 2;
constexpr size_t NCHW_DIM_NUM = 4;

bool MaxPoolGradTilingBase::CheckX2GradShape(
    const gert::StorageShape* x2Shape, const gert::StorageShape* gradShape, size_t dimNum)
{
    for (size_t i = 0; i < dimNum; i++) {
        uint64_t x2DimValue = x2Shape->GetStorageShape().GetDim(i);
        uint64_t gradDimValue = gradShape->GetStorageShape().GetDim(i);
        OP_CHECK_IF(
            x2DimValue != gradDimValue,
            OP_LOGE(
                context_->GetNodeName(), "Input dim check invalid, x2[%lu] is %lu, grad[%lu] is %lu, not equal.", i,
                x2DimValue, i, gradDimValue),
            return false);
    }
    return true;
}

bool MaxPoolGradTilingBase::CheckNCDim(
    const gert::StorageShape* x1Shape, const gert::StorageShape* x2Shape, const std::string& format, size_t dimNum)
{
    uint32_t cPosIdx = (format == "NHWC") ? dimNum - 1 : dimNum - 4;
    uint64_t xNDim = (dimNum == CHW_DIM_NUM) ? 1 : x1Shape->GetStorageShape().GetDim(0);
    uint64_t gradNDim = (dimNum == CHW_DIM_NUM) ? 1 : x2Shape->GetStorageShape().GetDim(0);
    uint64_t xCDim = x1Shape->GetStorageShape().GetDim(cPosIdx);
    uint64_t gradCDim = x2Shape->GetStorageShape().GetDim(cPosIdx);
    OP_CHECK_IF(
        (xNDim != gradNDim) || (xCDim != gradCDim),
        OP_LOGE(
            context_->GetNodeName(), "Input N,C dim check invalid, grad(%lu,%lu), x1(%lu,%lu), not equal.", gradNDim,
            gradCDim, xNDim, xCDim),
        return false);
    return true;
}

bool MaxPoolGradTilingBase::CheckInputShape()
{
    const gert::StorageShape* x1Shape = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context_->GetInputShape(X2_INDEX);
    const gert::StorageShape* gradShape = context_->GetInputShape(GRAD_INDEX);
    size_t x1DimNum = Ops::Base::EnsureNotScalar(x1Shape->GetStorageShape()).GetDimNum();
    size_t x2DimNum = Ops::Base::EnsureNotScalar(x2Shape->GetStorageShape()).GetDimNum();
    size_t gradDimNum = Ops::Base::EnsureNotScalar(gradShape->GetStorageShape()).GetDimNum();

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* data_format = attrs->GetAttrPointer<char>(DATA_FORMAT_ATTR_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, data_format);
    std::string data_formatStr = data_format;

    OP_CHECK_IF(
        !(data_formatStr == "NCHW" || data_formatStr == "NHWC"),
        OP_LOGE(context_->GetNodeName(), "ATTR data_format is %s ,expect [NHWC] or [NCHW].", data_format),
        return false);

    OP_CHECK_IF(
        (x1DimNum != NCHW_DIM_NUM) || (x2DimNum != NCHW_DIM_NUM) || (gradDimNum != NCHW_DIM_NUM),
        OP_LOGE(
            context_->GetNodeName(), "Input dim num should equal %lu, actual is x1:%lu, x2:%lu, grad:%lu.",
            NCHW_DIM_NUM, x1DimNum, x2DimNum, gradDimNum),
        return false);

    for (uint32_t i = 0; i < x1DimNum; i++) {
        OP_CHECK_IF(
            x1Shape->GetStorageShape().GetDim(i) == 0, OP_LOGE(context_->GetNodeName(), "Input x shape can not be 0."),
            return false);
    }

    if (!CheckX2GradShape(x2Shape, gradShape, x1DimNum)) {
        return false;
    }
    if (!CheckNCDim(x1Shape, x2Shape, data_formatStr, x1DimNum)) {
        return false;
    }

    return true;
}

ge::graphStatus MaxPoolGradTilingBase::CheckInputDtype()
{
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(X1_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(X2_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(GRAD_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputDesc(Y_INDEX));
    auto x1DataType = context_->GetInputDesc(X1_INDEX)->GetDataType();
    auto x2DataType = context_->GetInputDesc(X2_INDEX)->GetDataType();
    auto gradDataType = context_->GetInputDesc(GRAD_INDEX)->GetDataType();

    OP_CHECK_IF(
        !(x1DataType == x2DataType && x2DataType == gradDataType),
        OP_LOGE(context_->GetNodeName(), "Data type invalid, x1, x2, grads data type not same."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (x1DataType != ge::DT_FLOAT) && (x1DataType != ge::DT_FLOAT16) && (x1DataType != ge::DT_BF16),
        OP_LOGE(context_->GetNodeName(), "Data type invalid, x1 data type not fp32/fp16/bf16."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradTilingBase::CheckKSizeStridesPositive(
    int32_t kSizeDimNum, int32_t stridesDimNum, const int64_t* kSizeVector, const int64_t* stridesVector)
{
    for (int32_t i = 0; i < kSizeDimNum; i++) {
        OP_CHECK_IF(
            kSizeVector[i] <= 0,
            OP_LOGE(
                context_->GetNodeName(), "Attr value invalid, kSize[%d] is %ld, should bigger than 0.", i,
                kSizeVector[i]),
            return ge::GRAPH_FAILED);
    }
    for (int32_t i = 0; i < stridesDimNum; i++) {
        OP_CHECK_IF(
            stridesVector[i] <= 0,
            OP_LOGE(
                context_->GetNodeName(), "Attr value invalid, strides[%d] is %ld, should bigger than 0.", i,
                stridesVector[i]),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradTilingBase::CheckAttrVal()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    int32_t kSizeDimNum = attrs->GetListInt(KSIZE_ATTR_INDEX)->GetSize();
    int32_t stridesDimNum = attrs->GetListInt(STRIDES_ATTR_INDEX)->GetSize();
    auto kSizeVector = attrs->GetListInt(KSIZE_ATTR_INDEX)->GetData();
    auto stridesVector = attrs->GetListInt(STRIDES_ATTR_INDEX)->GetData();

    const char* data_format = attrs->GetAttrPointer<char>(DATA_FORMAT_ATTR_INDEX);
    std::string data_formatStr = data_format;

    if (data_formatStr == "NHWC") {
        OP_CHECK_IF(
            kSizeVector[0] != 1 || kSizeVector[C_DIM_OFFSET] != 1,
            OP_LOGE(
                context_->GetNodeName(), "Attr value invalid, kSize[0]-kSize[%zu] is %ld-%ld, should equle to 1.",
                C_DIM_OFFSET, kSizeVector[0], kSizeVector[C_DIM_OFFSET]),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            stridesVector[0] != 1 || stridesVector[C_DIM_OFFSET] != 1,
            OP_LOGE(
                context_->GetNodeName(), "Attr value invalid, strides[0]-strides[%zu] is %ld-%ld, should equle to 1.",
                C_DIM_OFFSET, stridesVector[0], stridesVector[C_DIM_OFFSET]),
            return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(
            kSizeVector[0] != 1 || kSizeVector[1] != 1,
            OP_LOGE(
                context_->GetNodeName(), "Attr value invalid, kSize[0]-kSize[1] is %ld-%ld, should equle to 1.",
                kSizeVector[0], kSizeVector[1]),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            stridesVector[0] != 1 || stridesVector[1] != 1,
            OP_LOGE(
                context_->GetNodeName(), "Attr value invalid, strides[0]-strides[1] is %ld-%ld, should equle to 1.",
                stridesVector[0], stridesVector[1]),
            return ge::GRAPH_FAILED);
    }

    return CheckKSizeStridesPositive(kSizeDimNum, stridesDimNum, kSizeVector, stridesVector);
}

ge::graphStatus MaxPoolGradTilingBase::CheckAttrShape()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    int32_t kSizeDimNum = attrs->GetListInt(KSIZE_ATTR_INDEX)->GetSize();
    int32_t stridesDimNum = attrs->GetListInt(STRIDES_ATTR_INDEX)->GetSize();
    const char* padding = attrs->GetAttrPointer<char>(PADDING_ATTR_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, padding);
    std::string padModeStr = padding;
    OP_TILING_CHECK(
        IsInvalidPaddingModeWithCalculated(padModeStr),
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "MaxPoolGradTilingBase: not support padmode %s", padModeStr.c_str()),
        return ge::GRAPH_FAILED);

    // Check attr dim num
    OP_CHECK_IF(
        (kSizeDimNum != NCHW_DIM_NUM),
        OP_LOGE(context_->GetNodeName(), "Attr kSize dim num invalid, dim num should equal 4."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (stridesDimNum != NCHW_DIM_NUM),
        OP_LOGE(context_->GetNodeName(), "Attr strides dim num invalid, dim num should equal 4."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradTilingBase::SetInputParams()
{
    const gert::Shape xShape = context_->GetInputShape(X1_INDEX)->GetStorageShape();
    const gert::Shape gradShape = context_->GetInputShape(GRAD_INDEX)->GetStorageShape();
    size_t xDimNum = xShape.GetDimNum();
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* data_format = attrs->GetAttrPointer<char>(DATA_FORMAT_ATTR_INDEX);
    std::string data_formatStr = data_format;

    uint32_t cPosIdx = xDimNum - C_DIM_OFFSET;
    uint32_t hPosIdx = xDimNum - H_DIM_OFFSET;
    uint32_t wPosIdx = xDimNum - W_DIM_OFFSET;

    inputData.inputFormat = ge::Format::FORMAT_NCHW;

    if (data_formatStr == "NHWC") {
        inputData.inputFormat = ge::Format::FORMAT_NHWC;
        hPosIdx = hPosIdx - 1;
        wPosIdx = wPosIdx - 1;
        cPosIdx = xDimNum - 1;
    }

    inputData.nX = (xDimNum == CHW_DIM_NUM) ? 1 : xShape.GetDim(0);
    inputData.cX = xShape.GetDim(cPosIdx);
    inputData.hX = xShape.GetDim(hPosIdx);
    inputData.wX = xShape.GetDim(wPosIdx);
    inputData.nGrad = (xDimNum == CHW_DIM_NUM) ? 1 : gradShape.GetDim(0);
    inputData.cGrad = gradShape.GetDim(cPosIdx);
    inputData.hGrad = gradShape.GetDim(hPosIdx);
    inputData.wGrad = gradShape.GetDim(wPosIdx);
    inputData.gradShapeSize = gradShape.GetShapeSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradTilingBase::SetKernelStrideParams(
    int32_t kSizeDimNum, int32_t stridesDimNum, const int64_t* kSizeVector, const int64_t* stridesVector,
    const std::string& data_formatStr)
{
    if (data_formatStr == "NHWC") {
        inputData.hKernel = kSizeVector[H_ATTR_INDEX_NHWC];
        inputData.wKernel = (kSizeDimNum == 1) ? inputData.hKernel : kSizeVector[W_ATTR_INDEX_NHWC];
    } else {
        inputData.hKernel = kSizeVector[H_ATTR_INDEX_NCHW];
        inputData.wKernel = (kSizeDimNum == 1) ? inputData.hKernel : kSizeVector[W_ATTR_INDEX_NCHW];
    }

    if (stridesDimNum == 0) {
        inputData.hStride = inputData.hKernel;
        inputData.wStride = inputData.wKernel;
    } else {
        if (data_formatStr == "NHWC") {
            inputData.hStride = stridesVector[H_ATTR_INDEX_NHWC];
            inputData.wStride = (stridesDimNum == 1) ? inputData.hStride : stridesVector[W_ATTR_INDEX_NHWC];
        } else {
            inputData.hStride = stridesVector[H_ATTR_INDEX_NCHW];
            inputData.wStride = (stridesDimNum == 1) ? inputData.hStride : stridesVector[W_ATTR_INDEX_NCHW];
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradTilingBase::SetAttrParams()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    int32_t kSizeDimNum = attrs->GetListInt(KSIZE_ATTR_INDEX)->GetSize();
    int32_t stridesDimNum = attrs->GetListInt(STRIDES_ATTR_INDEX)->GetSize();
    auto kSizeVector = attrs->GetListInt(KSIZE_ATTR_INDEX)->GetData();
    auto stridesVector = attrs->GetListInt(STRIDES_ATTR_INDEX)->GetData();

    const char* data_format = attrs->GetAttrPointer<char>(DATA_FORMAT_ATTR_INDEX);
    std::string data_formatStr = data_format;

    SetKernelStrideParams(kSizeDimNum, stridesDimNum, kSizeVector, stridesVector, data_formatStr);

    const char* padding = attrs->GetAttrPointer<char>(PADDING_ATTR_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, padding);
    std::string padModeStr = padding;
    if (padModeStr == "CALCULATED") {
        auto pads = attrs->GetListInt(PADS_ATTR_INDEX);
        if (pads != nullptr && pads->GetSize() >= 4) {
            inputData.hPad = pads->GetData()[TOP_PAD_INDEX];
            inputData.wPad = pads->GetData()[LEFT_PAD_INDEX];
        } else {
            inputData.hPad = 0;
            inputData.wPad = 0;
        }
    } else if (padModeStr == "VALID") {
        inputData.hPad = 0;
        inputData.wPad = 0;
    } else if (padModeStr == "SAME") {
        int64_t hPadNeed =
            std::max(int64_t{0}, (inputData.hGrad - 1) * inputData.hStride + inputData.hKernel - inputData.hX);
        inputData.hPad = hPadNeed / NUM_TWO;
        int64_t wPadNeed =
            std::max(int64_t{0}, (inputData.wGrad - 1) * inputData.wStride + inputData.wKernel - inputData.wX);
        inputData.wPad = wPadNeed / NUM_TWO;
    }

    const bool* ceilModePtr = attrs->GetAttrPointer<bool>(CEIL_MODE_ATTR_INDEX);
    inputData.ceilMode = (ceilModePtr != nullptr) ? *ceilModePtr : false;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradTilingBase::CheckInputValid()
{
    const uint64_t kh = inputData.hKernel;
    const uint64_t kw = inputData.wKernel;
    const uint64_t pHTop = inputData.hPad;
    const uint64_t pWTop = inputData.wPad;
    const uint64_t dilationH = inputData.hDilation;
    const uint64_t dilationW = inputData.wDilation;

    // check 1
    OP_CHECK_IF(
        (pHTop > (kh / 2)) || (pWTop > (kw / 2)),
        OP_LOGE(context_->GetNodeName(), "Attr size invalid, padSize should smaller than kernelSize div 2"),
        return ge::GRAPH_FAILED);
    // check 2
    OP_CHECK_IF(
        (pHTop > ((kh - 1) * dilationH + 1) / 2) || (pWTop > ((kw - 1) * dilationW + 1) / 2),
        OP_LOGE(
            context_->GetNodeName(),
            "Attr size invalid, padSize should smaller than ((kernelSize - 1) * dilation + 1) / 2."),
        return ge::GRAPH_FAILED);
    // check 3
    // Check outerDim invaild
    auto attrs = context_->GetAttrs();
    const char* padding = attrs->GetAttrPointer<char>(PADDING_ATTR_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, padding);
    std::string padModeStr = padding;

    OP_TILING_CHECK(
        !CheckGradShape(inputData, padModeStr),
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "MaxPoolGrad: grad shape is invalid"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void MaxPoolGradTilingBase::SetOtherInputParams()
{
    inputData.inputDtype = context_->GetInputDesc(X1_INDEX)->GetDataType();
    inputData.isInt32Meet = IsGreaterThanInt32MaxNCHW(inputData) ? 1 : 0;
}

ge::graphStatus MaxPoolGradTilingBase::GetShapeAttrsInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    (void)ascendcPlatform.GetSocVersion();
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        // Skip the current template
        return ge::GRAPH_PARAM_INVALID;
    }

    OP_LOGD(context_->GetNodeName(), "Enter MaxPoolGradTilingBase GetShapeAttrsInfo.");
    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != CheckInputDtype(), OP_LOGE(context_->GetNodeName(), "The input dtype is invalid."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !CheckInputShape(), OP_LOGE(context_->GetNodeName(), "The input relationship is invalid."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != CheckAttrShape(), OP_LOGE(context_->GetNodeName(), "The attr shape is invalid."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != CheckAttrVal(), OP_LOGE(context_->GetNodeName(), "The attr value is invalid."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != SetInputParams(), OP_LOGE(context_->GetNodeName(), "Set input shape failed."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != SetAttrParams(), OP_LOGE(context_->GetNodeName(), "Set attr shape failed."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != CheckInputValid(), OP_LOGE(context_->GetNodeName(), "The input shape is invalid."),
        return ge::GRAPH_FAILED);
    SetOtherInputParams();
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
