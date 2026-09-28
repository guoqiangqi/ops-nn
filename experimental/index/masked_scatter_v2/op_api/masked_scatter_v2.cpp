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
 * \file masked_scatter_v2.cpp
 * \brief L0 implementation of masked_scatter_v2 (Ascend 950PR AIV kernel)
 */
#include "masked_scatter_v2.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/op_dfx.h"
#include <algorithm>
#include "op_api/aclnn_util.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MaskedScatterV2);

// 950PR AIV kernel 首批支持 dtype（与 op_host def 一致）；扩展项见 README
constexpr std::initializer_list<op::DataType> k950ValueDtypes = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                 op::DataType::DT_BF16, op::DataType::DT_INT32};

static bool IsDtypeSupported(op::DataType dtype)
{
    return std::any_of(k950ValueDtypes.begin(), k950ValueDtypes.end(), [dtype](op::DataType d) { return d == dtype; });
}

static bool IsAiCoreSupport(const aclTensor* self, const aclTensor* mask)
{
    return IsDtypeSupported(self->GetDataType()) && mask->GetDataType() == op::DataType::DT_BOOL;
}

static const aclTensor* MaskedScatterV2AiCore(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                              aclTensor* output, aclOpExecutor* executor)
{
    L0_DFX(MaskedScatterV2AiCore, self, mask, updates, output);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(MaskedScatterV2, OP_INPUT(self, mask, updates), OP_OUTPUT(output));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaskedScatterV2AiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    return output;
}

const aclTensor* MaskedScatterV2(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                 aclOpExecutor* executor)
{
    L0_DFX(MaskedScatterV2, self, mask, updates);
    auto maskedScatterOut = executor->AllocTensor(self->GetViewShape(), self->GetDataType());
    if (IsAiCoreSupport(self, mask)) {
        return MaskedScatterV2AiCore(self, mask, updates, maskedScatterOut, executor);
    }
    OP_LOGE(ACL_ERROR_INVALID_PARAM, "MaskedScatterV2: unsupported dtype on ascend950pr, "
                                     "supported: fp32/fp16/bf16/int32");
    return nullptr;
}
} // namespace l0op
