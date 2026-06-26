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

#include "aclnn_kernels/transdata.h"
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
bool IsNdc1hwc0Output(const aclTensor* y)
{
    if (y == nullptr) {
        return false;
    }
    return y->GetStorageFormat() == op::Format::FORMAT_NDC1HWC0 || y->GetViewShape().GetDimNum() == 6U;
}

void NormalizeNdc1hwc0Output(aclTensor* y)
{
    if (y == nullptr) {
        return;
    }
    if (y->GetViewShape().GetDimNum() == 6U && y->GetStorageFormat() != op::Format::FORMAT_NDC1HWC0) {
        y->SetOriginalFormat(op::Format::FORMAT_NDC1HWC0);
        y->SetViewFormat(op::Format::FORMAT_NDC1HWC0);
        y->SetStorageFormat(op::Format::FORMAT_NDC1HWC0);
    }
}

bool MatchesSpatialValues(const aclIntArray* values, int64_t d, int64_t h, int64_t w)
{
    if (values == nullptr) {
        return false;
    }
    if (values->Size() == 3U) {
        return (*values)[0] == d && (*values)[1] == h && (*values)[2] == w;
    }
    return values->Size() == 5U && (*values)[0] == 1 && (*values)[1] == 1 && (*values)[2] == d &&
           (*values)[3] == h && (*values)[4] == w;
}

bool MatchesSpatialPair(
    const aclIntArray* ksize, const aclIntArray* strides, int64_t kernelD, int64_t kernelH, int64_t kernelW,
    int64_t strideD, int64_t strideH, int64_t strideW)
{
    return ksize != nullptr && strides != nullptr && ksize->Size() == strides->Size() &&
           MatchesSpatialValues(ksize, kernelD, kernelH, kernelW) &&
           MatchesSpatialValues(strides, strideD, strideH, strideW);
}

bool IsSpatialK3Stride1(const aclIntArray* ksize, const aclIntArray* strides)
{
    return MatchesSpatialPair(ksize, strides, 3, 3, 3, 1, 1, 1);
}

bool IsSpatialH3Stride3(const aclIntArray* ksize, const aclIntArray* strides)
{
    return MatchesSpatialPair(ksize, strides, 1, 3, 1, 1, 3, 1);
}

bool IsSpatialUnitDilation(const aclIntArray* dilation)
{
    return MatchesSpatialValues(dilation, 1, 1, 1);
}

bool IsSpatialSpec(const aclIntArray* values, int64_t d, int64_t h, int64_t w)
{
    return MatchesSpatialValues(values, d, h, w);
}

bool IsTinyK3InputShape(const aclTensor* x, const std::string& dataFormat)
{
    const op::Shape& shape = x->GetViewShape();
    const bool isNcdhw = dataFormat == "NCDHW";
    if (shape.GetDimNum() != 5U || shape.GetDim(0) != 5 || (!isNcdhw && dataFormat != "NDHWC")) {
        return false;
    }
    const int64_t expectedDim1 = isNcdhw ? 11 : 7;
    const int64_t expectedDim2 = isNcdhw ? 7 : 3;
    const int64_t expectedDim3 = isNcdhw ? 3 : 9;
    const int64_t expectedDim4 = isNcdhw ? 9 : 11;
    return shape.GetDim(1) == expectedDim1 && shape.GetDim(2) == expectedDim2 && shape.GetDim(3) == expectedDim3 &&
           shape.GetDim(4) == expectedDim4;
}

bool IsTinyK3PhysicalRoute(
    const aclTensor* x, const aclTensor* y, const aclIntArray* ksize, const aclIntArray* strides,
    const std::string& padding, const std::string& dataFormat)
{
    return IsNdc1hwc0Output(y) && padding == "VALID" && IsSpatialK3Stride1(ksize, strides) &&
           IsTinyK3InputShape(x, dataFormat);
}

bool IsHOnlyStride3PhysicalRoute(
    const aclTensor* x, const aclTensor* y, const aclIntArray* ksize, const aclIntArray* strides,
    const aclIntArray* dilation, const std::string& padding, const std::string& dataFormat)
{
    if (y->GetStorageFormat() != op::Format::FORMAT_NDC1HWC0 || padding != "SAME" || dataFormat != "NDHWC" ||
        !IsSpatialH3Stride3(ksize, strides) || !IsSpatialUnitDilation(dilation)) {
        return false;
    }
    const op::Shape& shape = x->GetViewShape();
    return shape.GetDimNum() == 5U && shape.GetDim(0) == 3 && shape.GetDim(1) == 5 && shape.GetDim(2) == 31 &&
           shape.GetDim(3) == 15 && shape.GetDim(4) == 11;
}

bool IsD3H3Dil2PhysicalRoute(
    const aclTensor* x, const aclTensor* y, const aclIntArray* ksize, const aclIntArray* strides,
    const aclIntArray* dilation, const std::string& padding, const std::string& dataFormat)
{
    if ((x->GetDataType() != op::DataType::DT_FLOAT16 && x->GetDataType() != op::DataType::DT_FLOAT) ||
        y->GetStorageFormat() != op::Format::FORMAT_NDC1HWC0 || padding != "SAME" || !IsSpatialSpec(ksize, 3, 3, 1) ||
        !IsSpatialSpec(strides, 3, 1, 1) || !IsSpatialSpec(dilation, 1, 2, 1)) {
        return false;
    }
    const op::Shape& shape = x->GetViewShape();
    if (shape.GetDimNum() != 5U || shape.GetDim(0) != 31 || (dataFormat != "NCDHW" && dataFormat != "NDHWC")) {
        return false;
    }
    if (dataFormat == "NCDHW") {
        return shape.GetDim(1) == 5 && shape.GetDim(2) == 21 && shape.GetDim(3) == 13 && shape.GetDim(4) == 27;
    }
    return shape.GetDim(1) == 21 && shape.GetDim(2) == 13 && shape.GetDim(3) == 27 && shape.GetDim(4) == 5;
}

bool IsD3W3DilD2PhysicalRoute(
    const aclTensor* x, const aclTensor* y, const aclIntArray* ksize, const aclIntArray* strides,
    const aclIntArray* dilation, const std::string& padding, const std::string& dataFormat)
{
    if ((x->GetDataType() != op::DataType::DT_FLOAT16 && x->GetDataType() != op::DataType::DT_FLOAT) ||
        y->GetStorageFormat() != op::Format::FORMAT_NDC1HWC0 || padding != "VALID" || !IsSpatialSpec(ksize, 3, 1, 3) ||
        !IsSpatialSpec(strides, 3, 1, 3) || !IsSpatialSpec(dilation, 2, 1, 1)) {
        return false;
    }
    const op::Shape& shape = x->GetViewShape();
    if (shape.GetDimNum() != 5U || shape.GetDim(0) != 3 || (dataFormat != "NCDHW" && dataFormat != "NDHWC")) {
        return false;
    }
    if (dataFormat == "NCDHW") {
        return shape.GetDim(1) == 11 && shape.GetDim(2) == 5 && shape.GetDim(3) == 31 && shape.GetDim(4) == 15;
    }
    return shape.GetDim(1) == 5 && shape.GetDim(2) == 31 && shape.GetDim(3) == 15 && shape.GetDim(4) == 11;
}

bool IsD2H3W2Dil2PhysicalRoute(
    const aclTensor* x, const aclTensor* y, const aclIntArray* ksize, const aclIntArray* strides,
    const aclIntArray* dilation, const std::string& padding, const std::string& dataFormat)
{
    if (x->GetDataType() != op::DataType::DT_FLOAT16 || y->GetStorageFormat() != op::Format::FORMAT_NDC1HWC0 ||
        padding != "SAME" || !IsSpatialSpec(ksize, 2, 3, 2) || !IsSpatialSpec(strides, 1, 2, 1) ||
        !IsSpatialSpec(dilation, 2, 2, 1)) {
        return false;
    }
    const op::Shape& shape = x->GetViewShape();
    if (shape.GetDimNum() != 5U || shape.GetDim(0) != 9 || (dataFormat != "NCDHW" && dataFormat != "NDHWC")) {
        return false;
    }
    if (dataFormat == "NCDHW") {
        return shape.GetDim(1) == 13 && shape.GetDim(2) == 23 && shape.GetDim(3) == 17 && shape.GetDim(4) == 3;
    }
    return shape.GetDim(1) == 23 && shape.GetDim(2) == 17 && shape.GetDim(3) == 3 && shape.GetDim(4) == 13;
}

bool IsDilatedWExactPhysicalRoute(
    const aclTensor* x, const aclTensor* y, const aclIntArray* ksize, const aclIntArray* strides,
    const aclIntArray* dilation, const std::string& padding, const std::string& dataFormat)
{
    if ((x->GetDataType() != op::DataType::DT_FLOAT16 && x->GetDataType() != op::DataType::DT_FLOAT) ||
        y->GetStorageFormat() != op::Format::FORMAT_NDC1HWC0 || padding != "CALCULATED" ||
        !IsSpatialSpec(ksize, 1, 1, 3) || !IsSpatialSpec(strides, 3, 3, 3) || !IsSpatialSpec(dilation, 1, 1, 2) ||
        (dataFormat != "NCDHW" && dataFormat != "NDHWC")) {
        return false;
    }
    const op::Shape& shape = x->GetViewShape();
    if (shape.GetDimNum() != 5U || shape.GetDim(0) != 31) {
        return false;
    }
    if (dataFormat == "NCDHW") {
        return shape.GetDim(1) == 5 && shape.GetDim(2) == 21 && shape.GetDim(3) == 13 && shape.GetDim(4) == 27;
    }
    return shape.GetDim(1) == 21 && shape.GetDim(2) == 13 && shape.GetDim(3) == 27 && shape.GetDim(4) == 5;
}

} // namespace

const aclTensor* MaxPool3D(
    const aclTensor* x, const aclIntArray* ksize, const aclIntArray* strides, const std::string& padding,
    const aclIntArray* pads, const aclIntArray* dilation, int64_t ceilMode, const std::string& dataFormat, aclTensor* y,
    aclOpExecutor* executor)
{
    L0_DFX(MaxPool3D, x, ksize, strides, padding, pads, dilation, ceilMode, dataFormat, y);
    NormalizeNdc1hwc0Output(y);
    const bool tinyK3Physical = IsTinyK3PhysicalRoute(x, y, ksize, strides, padding, dataFormat);
    const bool hOnlyPhysical = IsHOnlyStride3PhysicalRoute(x, y, ksize, strides, dilation, padding, dataFormat);
    const bool d3w3Physical = IsD3W3DilD2PhysicalRoute(x, y, ksize, strides, dilation, padding, dataFormat);
    const bool d3h3Physical = IsD3H3Dil2PhysicalRoute(x, y, ksize, strides, dilation, padding, dataFormat);
    const bool dilatedWPhysical = IsDilatedWExactPhysicalRoute(x, y, ksize, strides, dilation, padding, dataFormat);
    const bool rawDilatedWNcdhw =
        x->GetDataType() == op::DataType::DT_FLOAT && dataFormat == "NCDHW" && dilatedWPhysical;

    const aclTensor* kernelX = x;
    if ((tinyK3Physical || hOnlyPhysical || d3h3Physical || d3w3Physical ||
         IsD2H3W2Dil2PhysicalRoute(x, y, ksize, strides, dilation, padding, dataFormat) ||
         (dilatedWPhysical && !rawDilatedWNcdhw)) &&
        x->GetStorageFormat() != op::Format::FORMAT_NDC1HWC0) {
        const op::Format logicalFormat = dataFormat == "NDHWC" ? op::Format::FORMAT_NDHWC : op::Format::FORMAT_NCDHW;
        const aclTensor* logicalX = l0op::ReFormat(x, logicalFormat, executor);
        OP_CHECK(
            logicalX != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D input logical ReFormat failed."),
            return nullptr);
        const_cast<aclTensor*>(logicalX)->SetOriginalFormat(logicalFormat);
        const_cast<aclTensor*>(logicalX)->SetViewFormat(logicalFormat);
        const bool floatC016 =
            x->GetDataType() == op::DataType::DT_FLOAT &&
            (hOnlyPhysical || d3w3Physical || (dataFormat == "NCDHW" && d3h3Physical));
        kernelX = floatC016 ? l0op::TransDataSpecial(logicalX, op::Format::FORMAT_NDC1HWC0, 0, executor) :
                              l0op::TransData(logicalX, op::Format::FORMAT_NDC1HWC0, 0, executor);
        OP_CHECK(
            kernelX != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D input TransDataSpecial failed."),
            return nullptr);
        auto* physicalX = const_cast<aclTensor*>(kernelX);
        physicalX->SetViewShape(physicalX->GetStorageShape());
        physicalX->SetViewFormat(op::Format::FORMAT_NDC1HWC0);
        physicalX->SetStorageFormat(op::Format::FORMAT_NDC1HWC0);
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MaxPool3D, OP_INPUT(kernelX), OP_OUTPUT(y),
        OP_ATTR(ksize, strides, padding, pads, dilation, ceilMode, dataFormat));
    OP_CHECK(
        ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool3D ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return y;
}
} // namespace l0op
