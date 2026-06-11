/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scatter_add.h"

#include "op_api/aclnn_util.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ScatterAddCustom);

const aclTensor *ScatterAddCustom(const aclTensor *selfRef, int64_t dim, const aclTensor *index,
                                  const aclTensor *src, aclOpExecutor *executor)
{
    L0_DFX(ScatterAddCustom, selfRef, dim, index, src);
    OP_LOGI("ScatterAddCustom", "Hit custom ScatterAddCustom op_api, dim=%ld.", dim);
    auto selfOut = const_cast<aclTensor*>(selfRef);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ScatterAddCustom, OP_INPUT(selfRef, index, src), OP_OUTPUT(selfOut), OP_ATTR(dim));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAddCustom ADD_TO_LAUNCHER_LIST_AICORE failed, ret=%d.", ret),
             return nullptr);
    return selfOut;
}

}  // namespace l0op
