/**
 *  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 *  * CANN Open Software License Agreement Version 2.0 (the "License").
 *  * Please refer to the License for details. You may not use this file except in compliance with the License.
 *  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 *  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 *  * See LICENSE in the root of the software repository for the full text of the License.
 *  */
#ifndef OP_API_INC_DEFORMABLE_CONV2D_BACKWARD_CHECKER_H_
#define OP_API_INC_DEFORMABLE_CONV2D_BACKWARD_CHECKER_H_

#include "aclnn_convolution_backward.h"

#include "matmul/common/op_host/op_api/matmul_util.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/transdata.h"
#include "../../common/op_host/op_api/conv_cube_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "runtime/context.h"

namespace Ops {
namespace NN {
namespace Conv {
struct DeformableConv2dBackwardInputTensor {
    const aclTensor* gradOutput;
    const aclTensor* input;
    const aclTensor* weight;
    const aclTensor* offset_out_ori;
};

struct ConvolutionBackwardOutput {
    aclTensor* gradInput;
    aclTensor* gradWeight;
    aclTensor* gradBias;
    aclTensor* gradOffset;
};

struct ConvolutionBackwardResult {
    const aclTensor* gradInput;
    const aclTensor* gradWeight;
    const aclTensor* gradBias;
    const aclTensor* gradOffset;
};

struct DeformableConv2dBackwardParams {
    const aclIntArray* stride;
    const aclIntArray* padding;
    const aclIntArray* dilation;
    const bool transposed;
    const bool modulated;
    const int64_t groups;
    const int64_t deformable_groups;
    const aclIntArray* kernelSize;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

namespace
{
static const int64_t MAX_KERNEL_SIZE = 2048;
static const int64_t MAX_MATMUL_K = 65535;
static const int64_t THREE_NUM = 3;
static const int64_t INDEX_ZERO = 0;
static const int64_t INDEX_ONE = 1;
static const int64_t INDEX_TWO = 2;
static const int64_t INDEX_THREE = 3;
static const int32_t INT_MAX_VALUE = 2147483647;
static size_t KERNEL_ARRAY_DIM_SIZE = 2;
static size_t STRIDE_ARRAY_DIM_SIZE = 4;
static size_t PADDING_ARRAY_DIM_SIZE = 4;
static size_t DILATION_ARRAY_DIM_SIZE = 4;
static size_t DIM_FOUR = 4;
static size_t DIM_ONE = 1;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                        op::DataType::DT_BF16};

static bool CheckNotNull(Ops::NN::Conv::DeformableConv2dBackwardInputTensor& inputTensor,
                         Ops::NN::Conv::ConvolutionBackwardOutput& outputTensor,
                         Ops::NN::Conv::DeformableConv2dBackwardParams& params)
{
    OP_CHECK_NULL(inputTensor.gradOutput, return false);
    OP_CHECK_NULL(inputTensor.input, return false);
    OP_CHECK_NULL(inputTensor.weight, return false);
    OP_CHECK_NULL(inputTensor.offset_out_ori, return false);
    OP_CHECK_NULL(outputTensor.gradInput, return false);
    OP_CHECK_NULL(outputTensor.gradWeight, return false);
    OP_CHECK_NULL(outputTensor.gradOffset, return false);
    OP_CHECK_NULL(params.kernelSize, return false);
    OP_CHECK_NULL(params.stride, return false);
    OP_CHECK_NULL(params.padding, return false);
    OP_CHECK_NULL(params.dilation, return false);
    return true;
}

static bool CheckDtypeValid(Ops::NN::Conv::DeformableConv2dBackwardInputTensor& inputTensor,
                            Ops::NN::Conv::ConvolutionBackwardOutput& outputTensor)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.gradOutput, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(inputTensor.input, inputTensor.gradOutput->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(inputTensor.weight, inputTensor.gradOutput->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(inputTensor.offset_out_ori, inputTensor.gradOutput->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(outputTensor.gradInput, inputTensor.gradOutput->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(outputTensor.gradWeight, inputTensor.gradOutput->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(outputTensor.gradOffset, inputTensor.gradOutput->GetDataType(), return false);
    if (outputTensor.gradBias != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(outputTensor.gradBias, inputTensor.gradOutput->GetDataType(), return false);
    }
    return true;
}

static bool CheckFormat(Ops::NN::Conv::DeformableConv2dBackwardInputTensor& inputTensor,
                        Ops::NN::Conv::ConvolutionBackwardOutput& outputTensor)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (curArch == NpuArch::DAV_3510) {
        OP_CHECK(inputTensor.gradOutput->GetStorageFormat() == Format::FORMAT_NCHW,
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradOutput Format only support NCHW or ND."), return false);
    } else {
        OP_CHECK(inputTensor.gradOutput->GetStorageFormat() == Format::FORMAT_NCHW ||
                    inputTensor.gradOutput->GetStorageFormat() == Format::FORMAT_ND,
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradOutput Format only support NCHW or ND."), return false);
    }

    OP_CHECK(inputTensor.input->GetStorageFormat() == inputTensor.gradOutput->GetStorageFormat(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of input and gradOutput should be equal."), return false);

    OP_CHECK(inputTensor.weight->GetStorageFormat() == inputTensor.gradOutput->GetStorageFormat(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of weight and gradOutput should be equal."), return false);

    OP_CHECK(inputTensor.offset_out_ori->GetStorageFormat() == inputTensor.gradOutput->GetStorageFormat(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of offset_out_ori and gradOutput should be equal."), return false);

    OP_CHECK(outputTensor.gradInput->GetStorageFormat() == inputTensor.gradOutput->GetStorageFormat(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of gradInput and gradOutput should be equal."), return false);

    OP_CHECK(outputTensor.gradWeight->GetStorageFormat() == inputTensor.gradOutput->GetStorageFormat(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of gradWeight and gradOutput should be equal."), return false);

    OP_CHECK(outputTensor.gradOffset->GetStorageFormat() == inputTensor.gradOutput->GetStorageFormat(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of gradOffset and gradOutput should be equal."), return false);

    if (outputTensor.gradBias != nullptr) {
        OP_CHECK(outputTensor.gradBias->GetStorageFormat() == Format::FORMAT_ND,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradBias Format only support ND."), return false);
    }
    return true;
}

static bool CheckAttrs(Ops::NN::Conv::DeformableConv2dBackwardParams& params)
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
    OP_CHECK(params.deformable_groups > 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "deformable_groups should greater than 0."),
             return false);
    OP_CHECK(params.modulated == true, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "modulated should be true."), return false);
    return true;
}

static bool CheckDimension(Ops::NN::Conv::DeformableConv2dBackwardInputTensor& inputTensor,
                           Ops::NN::Conv::ConvolutionBackwardOutput& outputTensor)
{
    OP_CHECK_WRONG_DIMENSION(inputTensor.gradOutput, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(inputTensor.input, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(inputTensor.weight, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(inputTensor.offset_out_ori, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(outputTensor.gradInput, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(outputTensor.gradWeight, DIM_FOUR, return false);
    OP_CHECK_WRONG_DIMENSION(outputTensor.gradOffset, DIM_FOUR, return false);
    if (outputTensor.gradBias != nullptr) {
        OP_CHECK_WRONG_DIMENSION(outputTensor.gradBias, DIM_ONE, return false);
    }
    return true;
}

static bool CheckShape(Ops::NN::Conv::DeformableConv2dBackwardInputTensor& inputTensor,
                       Ops::NN::Conv::ConvolutionBackwardOutput& outputTensor,
                       Ops::NN::Conv::DeformableConv2dBackwardParams& params)
{
    int64_t n = inputTensor.input->GetViewShape()[INDEX_ZERO];
    int64_t inC = inputTensor.input->GetViewShape()[INDEX_ONE];
    int64_t inH = inputTensor.input->GetViewShape()[INDEX_TWO];
    int64_t inW = inputTensor.input->GetViewShape()[INDEX_THREE];
    int64_t inSize = inH * inW;
    int64_t outC = inputTensor.weight->GetViewShape()[INDEX_ZERO];
    OP_CHECK(inC % params.deformable_groups == 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "inC needs to be divisible by deformable_groups."), return false);
    OP_CHECK(inC % params.groups == 0 && outC % params.groups == 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Both inC and outC needs to be divisible by groups."), return false);
    OP_CHECK(inSize <= INT_MAX_VALUE,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "inH multiplied by inW should not exceed 2147483647."), return false);

    int64_t kH = (*params.kernelSize)[INDEX_ZERO];
    int64_t kW = (*params.kernelSize)[INDEX_ONE];
    int64_t padTop = (*params.padding)[INDEX_ZERO];
    int64_t padBottom = (*params.padding)[INDEX_ONE];
    int64_t padLeft = (*params.padding)[INDEX_TWO];
    int64_t padRight = (*params.padding)[INDEX_THREE];
    int64_t dilationH = (*params.dilation)[INDEX_TWO];
    int64_t dilationW = (*params.dilation)[INDEX_THREE];
    int64_t strideH = (*params.stride)[INDEX_TWO];
    int64_t strideW = (*params.stride)[INDEX_THREE];

    int64_t outH = (inH + padTop + padBottom - (kH - 1) * dilationH - 1) / strideH + 1;
    int64_t outW = (inW + padLeft + padRight - (kW - 1) * dilationW - 1) / strideW + 1;

    op::Shape weightExpectShape = {outC, inC / params.groups, kH, kW};
    op::Shape offsetExpectShape = {n, THREE_NUM * params.deformable_groups * kH * kW, outH, outW};
    op::Shape gradOutputExpectShape = {n, outC, outH, outW};
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(inputTensor.weight, weightExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(inputTensor.offset_out_ori, offsetExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(inputTensor.gradOutput, gradOutputExpectShape, return false);

    op::Shape gradInputExpectShape = {n, inC, inH, inW};
    op::Shape gradWeightExpectShape = {outC, inC / params.groups, kH, kW};
    op::Shape gradOffsetExpectShape = {n, THREE_NUM * params.deformable_groups * kH * kW, outH, outW};
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(outputTensor.gradInput, gradInputExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(outputTensor.gradWeight, gradWeightExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(outputTensor.gradOffset, gradOffsetExpectShape, return false);

    if (outputTensor.gradBias != nullptr) {
        op::Shape gradBiasExpectShape = {outC};
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(outputTensor.gradBias, gradBiasExpectShape, return false);
    }

    int64_t matmulK = kH * kW * inC / params.groups;
    OP_CHECK(matmulK <= MAX_MATMUL_K, 
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "kH multiplied by kW multiplied by inC divided by groups should not exceed 65535."), return false);
    return true;
}

static aclnnStatus CheckParams(Ops::NN::Conv::DeformableConv2dBackwardInputTensor& inputTensor,
                               Ops::NN::Conv::ConvolutionBackwardOutput& outputTensor,
                               Ops::NN::Conv::DeformableConv2dBackwardParams& params)
{
    CHECK_COND(CheckNotNull(inputTensor, outputTensor, params), ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed!");
    CHECK_COND(CheckDtypeValid(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed!");
    CHECK_COND(CheckFormat(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID, "CheckFormat failed!");
    CHECK_COND(CheckAttrs(params), ACLNN_ERR_PARAM_INVALID, "CheckAttrs failed!");
    CHECK_COND(CheckDimension(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID, "CheckDimension failed!");
    CHECK_COND(CheckShape(inputTensor, outputTensor, params), ACLNN_ERR_PARAM_INVALID, "CheckShape failed!");
    return ACLNN_SUCCESS;
}
}
#endif // OP_API_INC_DEFORMABLE_CONV2D_BACKWARD_CHECKER_H_
