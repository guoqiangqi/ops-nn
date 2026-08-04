/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "heaviside.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Heaviside);

const aclTensor* Heaviside(const aclTensor* x, const aclTensor* values, aclOpExecutor* executor)
{
    L0_DFX(Heaviside, x, values);
    auto* output = executor->AllocTensor(x->GetStorageShape(), x->GetDataType(), x->GetStorageFormat());
    CHECK_RET(output != nullptr, nullptr);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Heaviside, OP_INPUT(x, values), OP_OUTPUT(output));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Heaviside ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    return output;
}

} // namespace l0op
