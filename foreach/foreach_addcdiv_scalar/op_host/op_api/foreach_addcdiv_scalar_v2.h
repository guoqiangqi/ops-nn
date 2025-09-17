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
 * \file foreach_addcdiv_scalar_v2.h
 * \brief
 */

#ifndef OP_API_INC_LEVEL0_OP_FOREACH_ADDCDIV_SCALAR_V2_OP_H
#define OP_API_INC_LEVEL0_OP_FOREACH_ADDCDIV_SCALAR_V2_OP_H

#include "opdev/op_executor.h"

namespace l0op {
const aclTensorList *ForeachAddcdivScalarV2(const aclTensorList *x1, const aclTensorList *x2, const aclTensorList *x3, const aclTensor *scalar, const aclTensorList *out, aclOpExecutor *executor);
}

#endif // OP_API_INC_LEVEL0_OP_FOREACH_ADDCDIV_SCALAR_V2_OP_H

