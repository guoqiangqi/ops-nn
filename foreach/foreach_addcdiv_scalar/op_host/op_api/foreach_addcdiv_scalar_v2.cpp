/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file foreach_addcdiv_scalar_v2.cpp
 * \brief
 */

#include "foreach_addcdiv_scalar_v2.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ForeachAddcdivScalar);

const aclTensorList *ForeachAddcdivScalarV2(const aclTensorList *x1, const aclTensorList *x2, const aclTensorList *x3,
                                            const aclTensor *scalar, const aclTensorList *out, aclOpExecutor *executor) {
    L0_DFX(ForeachAddcdivScalarV2, x1, x2, x3, scalar);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ForeachAddcdivScalar,
                                      OP_INPUT(x1, x2, x3, scalar),
                                      OP_OUTPUT(out));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return out;
}
}  // namespace l0op

