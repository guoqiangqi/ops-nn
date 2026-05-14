/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file masked_scatter.cpp
 * \brief Low-level implementation for experimental MaskedScatter
 */
#include "masked_scatter.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MaskedScatter);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_UINT8, op::DataType::DT_INT8,
    op::DataType::DT_INT32, op::DataType::DT_INT16,   op::DataType::DT_INT64, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST_REGBASE = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_UINT8, op::DataType::DT_INT8,
    op::DataType::DT_INT16, op::DataType::DT_INT32,   op::DataType::DT_INT64, op::DataType::DT_BF16,
    op::DataType::DT_BOOL,  op::DataType::DT_DOUBLE};

static bool IsAiCoreSupport(const aclTensor* x, const aclTensor* mask)
{
    auto supportList = Ops::NN::AclnnUtil::IsRegbase() ?
        AICORE_DTYPE_SUPPORT_LIST_REGBASE :
        AICORE_DTYPE_SUPPORT_LIST;
    bool result = CheckType(x->GetDataType(), supportList);
    result = result && (mask->GetDataType() == op::DataType::DT_BOOL);
    return result;
}

static const aclTensor* MaskedScatterAiCore(
    const aclTensor* x, const aclTensor* mask, const aclTensor* updates,
    aclTensor* output, aclOpExecutor* executor)
{
    L0_DFX(MaskedScatterAiCore, x, mask, updates, output);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MaskedScatter, OP_INPUT(x, mask, updates), OP_OUTPUT(output));
    OP_CHECK(ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaskedScatterAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return output;
}

static const aclTensor* MaskedScatterAiCpu(
    const aclTensor* x, const aclTensor* mask, const aclTensor* updates,
    aclTensor* output, aclOpExecutor* executor)
{
    L0_DFX(MaskedScatterAiCpu, x, mask, updates, output);
    static internal::AicpuTaskSpace space("MaskedScatter");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        MaskedScatter, OP_ATTR_NAMES(), OP_INPUT(x, mask, updates), OP_OUTPUT(output));
    OP_CHECK(ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaskedScatterAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."),
        return nullptr);
    return output;
}

const aclTensor* MaskedScatter(
    const aclTensor* x, const aclTensor* mask, const aclTensor* updates, aclOpExecutor* executor)
{
    L0_DFX(MaskedScatter, x, mask, updates);
    auto output = executor->AllocTensor(x->GetViewShape(), x->GetDataType());
    if (IsAiCoreSupport(x, mask)) {
        return MaskedScatterAiCore(x, mask, updates, output, executor);
    } else {
        return MaskedScatterAiCpu(x, mask, updates, output, executor);
    }
}

const aclTensor* InplaceMaskedScatter(
    const aclTensor* self, const aclTensor* mask, const aclTensor* updates, aclOpExecutor* executor)
{
    L0_DFX(InplaceMaskedScatter, self, mask, updates);
    // Use self's buffer as output for true inplace semantics.
    // const_cast is safe: the kernel writes to self's device-side buffer.
    aclTensor* output = const_cast<aclTensor*>(self);
    if (IsAiCoreSupport(self, mask)) {
        return MaskedScatterAiCore(self, mask, updates, output, executor);
    } else {
        return MaskedScatterAiCpu(self, mask, updates, output, executor);
    }
}

} // namespace l0op
