/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_bn_training_reduce.h"
#include "norm/norm_common/op_host/op_api/norm_tensor_util.h"
#include "../../../../norm/batch_norm_v3/op_host/op_api/batch_norm.h"

#include <vector>

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
static constexpr size_t TENSOR_NUM = 2;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_IN = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_OUT = {op::DataType::DT_FLOAT};

static bool CheckNotNull(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(sum, return false);
    OP_CHECK_NULL(squareSum, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST_IN, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(sum, DTYPE_SUPPORT_LIST_OUT, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(squareSum, DTYPE_SUPPORT_LIST_OUT, return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    auto xFormat = x->GetStorageFormat();
    auto sumFormat = sum->GetStorageFormat();
    auto squareSumFormat = squareSum->GetStorageFormat();

    const bool xFormatSupported = (xFormat == op::Format::FORMAT_NCHW || xFormat == op::Format::FORMAT_NHWC ||
                                   xFormat == op::Format::FORMAT_NCDHW || xFormat == op::Format::FORMAT_NC1HWC0 ||
                                   xFormat == op::Format::FORMAT_NDC1HWC0);
    if (!xFormatSupported) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Format of x only supports [NCHW, NHWC, NCDHW, NC1HWC0, NDC1HWC0], but format is [%s].",
            op::ToString(xFormat).GetString());
        return false;
    }

    if (sumFormat != op::Format::FORMAT_ND) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Format of sum only supports [ND], but format is [%s].",
            op::ToString(sumFormat).GetString());
        return false;
    }
    if (squareSumFormat != op::Format::FORMAT_ND) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Format of squareSum only supports [ND], but format is [%s].",
            op::ToString(squareSumFormat).GetString());
        return false;
    }
    return true;
}

static int64_t GetChannelCount(const op::Format xFormat, const gert::Shape& xShape)
{
    if (xFormat == op::Format::FORMAT_NCHW || xFormat == op::Format::FORMAT_NCDHW) {
        return xShape.GetDim(1);
    }
    if (xFormat == op::Format::FORMAT_NHWC) {
        return xShape.GetDim(3);
    }
    if (xFormat == op::Format::FORMAT_NC1HWC0) {
        return xShape.GetDim(1) * xShape.GetDim(4);
    }
    if (xFormat == op::Format::FORMAT_NDC1HWC0) {
        return xShape.GetDim(2) * xShape.GetDim(5);
    }
    return 1;
}

static bool CheckReduceShape(
    const op::Format xFormat, const gert::Shape& xShape, const gert::Shape& yShape, const char* yName)
{
    const int64_t channelCount = GetChannelCount(xFormat, xShape);
    if (channelCount <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid channel count of x: %ld.", channelCount);
        return false;
    }

    // 主流BatchNormReduce输出：1D [C]
    if (yShape.GetDimNum() == 1) {
        if (yShape.GetDim(0) != channelCount) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID,
                "It is expected shape of %s is [C]=[%ld], but actual is [%ld].",
                yName,
                channelCount,
                yShape.GetDim(0));
            return false;
        }
        return true;
    }

    // 兼容旧keepdims样式：如NCHW下 [1, C, 1, 1]
    const size_t xDimNum = xShape.GetDimNum();
    if (yShape.GetDimNum() != xDimNum) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "It is expected dimNum of %s equals to 1(or input dimNum %zu), but size is %zu.",
            yName,
            xDimNum,
            yShape.GetDimNum());
        return false;
    }

    std::vector<int64_t> expected(xDimNum, 1);
    if (xFormat == op::Format::FORMAT_NCHW) {
        expected[1] = xShape.GetDim(1);
    } else if (xFormat == op::Format::FORMAT_NHWC) {
        expected[3] = xShape.GetDim(3);
    } else if (xFormat == op::Format::FORMAT_NCDHW) {
        expected[1] = xShape.GetDim(1);
    } else if (xFormat == op::Format::FORMAT_NC1HWC0) {
        expected[1] = xShape.GetDim(1);
        expected[4] = xShape.GetDim(4);
    } else if (xFormat == op::Format::FORMAT_NDC1HWC0) {
        expected[2] = xShape.GetDim(2);
        expected[5] = xShape.GetDim(5);
    }

    for (size_t i = 0; i < xDimNum; ++i) {
        if (yShape.GetDim(i) != expected[i]) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID,
                "It is expected dim %zu of %s equals to %ld, but actual is %ld.",
                i,
                yName,
                expected[i],
                yShape.GetDim(i));
            return false;
        }
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum)
{
    auto xShape = x->GetViewShape();
    auto sumShape = sum->GetViewShape();
    auto squareSumShape = squareSum->GetViewShape();
    auto xFormat = x->GetStorageFormat();

    size_t expectedInputDim = 0;
    if (xFormat == op::Format::FORMAT_NCHW || xFormat == op::Format::FORMAT_NHWC) {
        expectedInputDim = 4;
    } else if (xFormat == op::Format::FORMAT_NCDHW || xFormat == op::Format::FORMAT_NC1HWC0) {
        expectedInputDim = 5;
    } else if (xFormat == op::Format::FORMAT_NDC1HWC0) {
        expectedInputDim = 6;
    }

    OP_CHECK(
        xShape.GetDimNum() == expectedInputDim,
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "It is expected dimNum of x equals to %zu for format [%s], but size is %zu",
            expectedInputDim,
            op::ToString(xFormat).GetString(),
            xShape.GetDimNum()),
        return false);

    CHECK_RET(CheckReduceShape(xFormat, xShape, sumShape, "sum"), false);
    CHECK_RET(CheckReduceShape(xFormat, xShape, squareSumShape, "squareSum"), false);

    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, aclTensor* sum, aclTensor* squareSum)
{
    // 1. 检查输入/输出的数据类型是否合法
    CHECK_RET(CheckDtypeValid(x, sum, squareSum), ACLNN_ERR_PARAM_INVALID);

    // 2. 检查输入/输出的shape大小
    CHECK_RET(CheckFormat(x, sum, squareSum), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入/输出的shape大小
    CHECK_RET(CheckShape(x, sum, squareSum), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnBnTrainingReduceGetWorkspaceSize(
    const aclTensor* x, aclTensor* sum, aclTensor* squareSum, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnBnTrainingReduce, DFX_IN(x), DFX_OUT(sum, squareSum));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 检查必选输入/输出是否为空指针
    CHECK_RET(CheckNotNull(x, sum, squareSum), ACLNN_ERR_PARAM_NULLPTR);

    if (x->IsEmpty() || sum->IsEmpty() || squareSum->IsEmpty()) {
        auto ret = op::ProcessEmptyTensorWithValue(sum, 0, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        ret = op::ProcessEmptyTensorWithValue(squareSum, 0, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto ret = CheckParams(x, sum, squareSum);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    std::array<aclTensor*, TENSOR_NUM> sumTensor =
        l0op::BNTrainingReduce(xContiguous, sum->GetViewShape(), uniqueExecutor.get());

    if (sumTensor[0] != nullptr) {
        sumTensor[0]->SetViewFormat(op::Format::FORMAT_ND);
        sumTensor[0]->SetOriginalFormat(op::Format::FORMAT_ND);
        sumTensor[0]->SetStorageFormat(op::Format::FORMAT_ND);
    }
    if (sumTensor[1] != nullptr) {
        sumTensor[1]->SetViewFormat(op::Format::FORMAT_ND);
        sumTensor[1]->SetOriginalFormat(op::Format::FORMAT_ND);
        sumTensor[1]->SetStorageFormat(op::Format::FORMAT_ND);
    }

    auto viewCopySum = l0op::ViewCopy(sumTensor[0], sum, uniqueExecutor.get());
    CHECK_RET(viewCopySum != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopySquareSum = l0op::ViewCopy(sumTensor[1], squareSum, uniqueExecutor.get());
    CHECK_RET(viewCopySquareSum != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBnTrainingReduce(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBnTrainingReduce);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif