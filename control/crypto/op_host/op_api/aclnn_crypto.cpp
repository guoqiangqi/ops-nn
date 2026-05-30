/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_crypto.h"

#include "crypto.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/op_executor.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> DATA_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_UINT8,   op::DataType::DT_INT8,  op::DataType::DT_INT16,
    op::DataType::DT_INT32,   op::DataType::DT_INT64, op::DataType::DT_FLOAT,
    op::DataType::DT_FLOAT16, op::DataType::DT_BF16,  op::DataType::DT_DOUBLE};

static const std::initializer_list<op::DataType> PARAM_UINT8_DTYPE_SUPPORT_LIST = {op::DataType::DT_UINT8};

static const std::initializer_list<op::DataType> PARAM_UINT32_DTYPE_SUPPORT_LIST = {op::DataType::DT_UINT32};

static bool CheckNotNull(const aclTensor* key, const aclTensor* input, aclTensor* output, const aclTensor* opConfig,
    aclTensor* y)
{
    OP_CHECK_NULL(key, return false);
    OP_CHECK_NULL(input, return false);
    OP_CHECK_NULL(output, return false);
    OP_CHECK_NULL(opConfig, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckDtypeValidAllowNull(const aclTensor* tensor, const std::initializer_list<op::DataType> supportList)
{
    if (tensor == nullptr) {
        return true;
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(tensor, supportList, return false);
    return true;
}

static bool CheckDtypeValid(
    const aclTensor* key, const aclTensor* input, aclTensor* output, const aclTensor* iv, const aclTensor* opConfig,
    aclTensor* tag, aclTensor* aad, aclTensor* y)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(key, PARAM_UINT8_DTYPE_SUPPORT_LIST, return false);
    if (!CheckDtypeValidAllowNull(input, DATA_DTYPE_SUPPORT_LIST)) {
        return false;
    }

    if (!CheckDtypeValidAllowNull(output, DATA_DTYPE_SUPPORT_LIST)) {
        return false;
    }

    if (!CheckDtypeValidAllowNull(iv, PARAM_UINT8_DTYPE_SUPPORT_LIST)) {
        return false;
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(opConfig, PARAM_UINT32_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(y, PARAM_UINT32_DTYPE_SUPPORT_LIST, return false);
    if (!CheckDtypeValidAllowNull(tag, PARAM_UINT8_DTYPE_SUPPORT_LIST)) {
        return false;
    }

    if (!CheckDtypeValidAllowNull(aad, PARAM_UINT8_DTYPE_SUPPORT_LIST)) {
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* input, const aclTensor* output)
{
    if (input == nullptr && output == nullptr) {
        return true;
    }
    if (input == nullptr || output == nullptr) {
        return false;
    }
    size_t inputDimNum = input->GetViewShape().GetDimNum();
    size_t outputDimNum = output->GetViewShape().GetDimNum();
    OP_CHECK(
        inputDimNum == outputDimNum,
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Shape of input tensor should be same with output tensor, but (got input: %s, output: %s)",
            op::ToString(input->GetViewShape()).GetString(), op::ToString(output->GetViewShape()).GetString()),
        return false);
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* key, const aclTensor* input, aclTensor* output, const aclTensor* iv, const aclTensor* opConfig,
    aclTensor* tag, aclTensor* aad, aclTensor* y)
{
    CHECK_RET(CheckNotNull(key, input, output, opConfig, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(
        CheckDtypeValid(key, input, output, iv, opConfig, tag, aad, y),
        ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(input, output), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnCryptoGetWorkspaceSize(
    const aclTensor* key, const aclTensor* input, aclTensor* output, const aclTensor* iv, const aclTensor* opConfig,
    aclTensor* tag, aclTensor* aad, aclTensor* y, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(
        aclnnCrypto, DFX_IN(key, input, output, iv, opConfig, tag, aad), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(key, input, output, iv, opConfig, tag, aad, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (input == nullptr || input->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yOut = l0op::Crypto(key, input, output, iv, opConfig, tag, aad, uniqueExecutor.get());
    auto castY = l0op::Cast(yOut, y->GetDataType(), uniqueExecutor.get());
    CHECK_RET(castY != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyY = l0op::ViewCopy(castY, y, uniqueExecutor.get());
    CHECK_RET(viewCopyY != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnCrypto(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnCrypto);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
