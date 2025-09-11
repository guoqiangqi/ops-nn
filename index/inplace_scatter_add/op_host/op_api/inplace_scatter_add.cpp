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
 * \file inplace_scatter_add.cpp
 * \brief
 */
#include "inplace_scatter_add.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(InplaceScatterAdd);
// AICORE算子kernel
const aclTensor *InplaceScatterAddAiCore(const aclTensor *self, const aclTensor *index,
                                       const aclTensor *source, aclOpExecutor *executor) {
  L0_DFX(InplaceScatterAddAiCore, self, index, source);
  auto scatterAddOut = const_cast<aclTensor*>(self);
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(InplaceScatterAdd,
                                         OP_INPUT(self, index, source),
                                         OP_OUTPUT(scatterAddOut));
  OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "InplaceScatterAddAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
  return scatterAddOut;
}
}  // namespace l0op
