/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "deformable_conv2d_backward_checker.h"

using namespace op;

namespace Ops {
namespace NN {
namespace Conv {

inline bool DeformableConv2dBackwardChecker::CheckNotNull() {
    OP_CHECK_NULL(inputTensor_.gradOutput, return false);
    OP_CHECK_NULL(inputTensor_.input, return false);
    OP_CHECK_NULL(inputTensor_.weight, return false);
    OP_CHECK_NULL(inputTensor_.offset, return false);
    OP_CHECK_NULL(inputTensor_.offsetOut, return false);
    OP_CHECK_NULL(outputTensor_.gradInput, return false);
    OP_CHECK_NULL(outputTensor_.gradWeight, return false);
    OP_CHECK_NULL(outputTensor_.gradOffset, return false);
  
    OP_CHECK_NULL(params_.stride, return false);
    OP_CHECK_NULL(params_.padding, return false);
    OP_CHECK_NULL(params_.dilation, return false);
    OP_CHECK_NULL(params_.kernelSize, return false);
    return true;
}

bool DeformableConv2dBackwardChecker::CheckDtypeValid(const aclTensor *inputTensor) const {
    if (npuArch_ == NpuArch::DAV_3510) {
        auto dtypeSupportList = {DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};
        auto dtypeSupportInput = {inputTensor_.input->GetDataType()};
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor, dtypeSupportList, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor, dtypeSupportInput, return false);
        return true;
    }
    return false;
}

bool DeformableConv2dBackwardChecker::CheckFormat(const aclTensor *inputTensor, const string &tensorName) const {
    OP_CHECK(inputTensor->GetStorageFormat() == op::Format::FORMAT_NCHW,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s format only support NCHW or ND, but got %s.", tensorName.c_str(),
                     op::ToString(inputTensor->GetStorageFormat()).GetString()),
             return false);
    return true;
}

bool DeformableConv2dBackwardChecker::CheckShape() {
    auto validDim = [](const aclTensor *tensor, int64_t dims, const char* paramName) -> bool {
        int64_t curDims = tensor->GetViewShape().GetDimNum();
        OP_CHECK(curDims == dims,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the dimension of %s should be %ld, but get %ld.",
                    paramName, dims, curDims),
            return false);
        return true;
    };
    
    constexpr int64_t inputDims = 4;
    bool res = validDim(inputTensor_.gradOutput, inputDims, "gradOutput") &&
               validDim(inputTensor_.input, inputDims, "input") &&
               validDim(inputTensor_.weight, inputDims, "weight") &&
               validDim(inputTensor_.offset, inputDims, "offset");
    
    if (!res) {
        return false;
    }
    
    if (outputTensor_.gradInput != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor_.input, outputTensor_.gradInput, return false);
    }
    if (outputTensor_.gradWeight != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor_.weight, outputTensor_.gradWeight, return false);
    }
    if (outputTensor_.gradOffset != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor_.offset, outputTensor_.gradOffset, return false);
    }
    
    auto inputShape = inputTensor_.input->GetViewShape();
    auto weightShape = inputTensor_.weight->GetViewShape();
    auto offsetShape = inputTensor_.offset->GetViewShape();
    auto gradOutputShape = inputTensor_.gradOutput->GetViewShape();
    
    OP_CHECK(inputShape.GetDim(0) == gradOutputShape.GetDim(0),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batch size of input(%ld) should match gradOutput(%ld)",
                     inputShape.GetDim(0), gradOutputShape.GetDim(0)),
             return false);
    
    OP_CHECK(weightShape.GetDim(0) % params_.groups == 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight out_channels(%ld) should be divisible by groups(%ld)",
                     weightShape.GetDim(0), params_.groups),
             return false);
    
    OP_CHECK(weightShape.GetDim(1) * params_.groups == inputShape.GetDim(1),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight in_channels(%ld) * groups(%ld) should match input channels(%ld)",
                     weightShape.GetDim(1), params_.groups, inputShape.GetDim(1)),
             return false);
    
    int64_t kernelH = (*params_.kernelSize)[0];
    int64_t kernelW = (*params_.kernelSize)[1];
    OP_CHECK(weightShape.GetDim(2) == kernelH && weightShape.GetDim(3) == kernelW,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight spatial dims should be [%ld, %ld], but got [%ld, %ld]",
                     kernelH, kernelW, weightShape.GetDim(2), weightShape.GetDim(3)),
             return false);
    
    OP_CHECK(offsetShape.GetDim(0) == inputShape.GetDim(0),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "offset batch size(%ld) should match input batch(%ld)",
                     offsetShape.GetDim(0), inputShape.GetDim(0)),
             return false);
    
    OP_CHECK(offsetShape.GetDim(1) == 2 * kernelH * kernelW * params_.deformable_groups,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "offset channels should be %ld, but got %ld",
                     2 * kernelH * kernelW * params_.deformable_groups, offsetShape.GetDim(1)),
             return false);
    
    OP_CHECK(offsetShape.GetDim(2) == gradOutputShape.GetDim(2) &&
             offsetShape.GetDim(3) == gradOutputShape.GetDim(3),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "offset spatial dims should match gradOutput spatial dims"),
             return false);
    
    return true;
}

static bool CheckAttrs(DeformableConv2dParams& params)
{
    OP_CHECK(params.kernelSize->Size() == KERNEL_ARRAY_DIM_SIZE,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "kernelSize length should be 2."), return false);
    OP_CHECK(params.stride->Size() == STRIDE_ARRAY_DIM_SIZE,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "stride length should be 4."), return false);
    OP_CHECK(params.padding->Size() == PADDING_ARRAY_DIM_SIZE,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "padding length should be 4."), return false);
    OP_CHECK(params.dilation->Size() == DILATION_ARRAY_DIM_SIZE,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dilation length should be 4."), return false);

    int64_t kH = (*params.kernelSize)[INDEX_ZERO];
    int64_t kW = (*params.kernelSize)[INDEX_ONE];
    OP_CHECK(kH > 0 && kW > 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "kernelSize should greater than 0."), return false);
    OP_CHECK(kH * kW <= MAX_KERNEL_SIZE, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "kH * kW should not exceed 2048."),
             return false);

    OP_CHECK((*params.stride)[INDEX_ZERO] == 1 && (*params.stride)[INDEX_ONE] == 1,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "stride[0]、stride[1] should be 1."), return false);
    OP_CHECK((*params.stride)[INDEX_TWO] > 0 && (*params.stride)[INDEX_THREE] > 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "stride[2]、stride[3] should greater than 0."), return false);

    OP_CHECK((*params.dilation)[INDEX_ZERO] == 1 && (*params.dilation)[INDEX_ONE] == 1,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dilation[0]、dilation[1] should be 1."), return false);
    OP_CHECK((*params.dilation)[INDEX_TWO] > 0 && (*params.dilation)[INDEX_THREE] > 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dilation[2]、dilation[3] should greater than 0."), return false);

    OP_CHECK(params.groups > 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "groups should greater than 0."), return false);
    OP_CHECK(params.deformableGroups > 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "deformableGroups should greater than 0."),
             return false);
    OP_CHECK(params.modulated == true, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "modulated should be true."), return false);
    return true;
}

static bool CheckDimension(DeformableConv2dInputTensor& inputTensor, ConvolutionOutput& outputTensor)
{
    OP_CHECK_WRONG_DIMENSION(inputTensor.input, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(inputTensor.weight, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(inputTensor.offset, DIM_FOUR, return false);
    if (inputTensor.biasOptional != nullptr) {
        OP_CHECK_WRONG_DIMENSION(inputTensor.biasOptional, DIM_ONE, return false);
    }
    OP_CHECK_WRONG_DIMENSION(outputTensor.out, DIM_FOUR, return false);
    if (outputTensor.deformOutOptional != nullptr) {
        OP_CHECK_WRONG_DIMENSION(outputTensor.deformOutOptional, DIM_FOUR, return false);
    }
    return true;
}

aclnnStatus DeformableConv2dBackwardChecker::CheckParams() {
    CHECK_RET(CheckNotNull(), ACLNN_ERR_PARAM_NULLPTR);
    
    CHECK_RET(CheckDtypeValid(inputTensor_.gradOutput), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(inputTensor_.input), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(inputTensor_.weight), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(inputTensor_.offset), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(inputTensor_.gradOutput), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(inputTensor_.input), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(inputTensor_.weight), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(inputTensor_.offset), ACLNN_ERR_PARAM_INVALID);
    
    
    CHECK_RET(CheckFormat(inputTensor_.gradOutput, "gradOutput"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(inputTensor_.input, "input"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(inputTensor_.weight, "weight"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(inputTensor_.offset, "offset"), ACLNN_ERR_PARAM_INVALID);
    
    CHECK_RET(CheckShape(), ACLNN_ERR_PARAM_INVALID);
   
    
    return ACLNN_SUCCESS;
}

} // namespace Conv
} // namespace NN
} // namespace Ops
