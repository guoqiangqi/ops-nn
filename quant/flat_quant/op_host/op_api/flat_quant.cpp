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
 * \file flat_quant.cpp
 * \brief
 */

#include "flat_quant.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FlatQuant);

static std::tuple<aclTensor*, aclTensor*> FlatQuantAICore(const aclTensor* x, const aclTensor* kroneckerP1,
                                                          const aclTensor* kroneckerP2, float clipRatio, aclTensor* out,
                                                          aclTensor* quantScale, aclOpExecutor* executor) {
  L0_DFX(FlatQuantAICore, x, kroneckerP1, kroneckerP2, clipRatio, out, quantScale);
  auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(FlatQuant, OP_INPUT(x, kroneckerP1, kroneckerP2),
                                               OP_OUTPUT(out, quantScale), OP_ATTR(clipRatio));
  OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(retAicore != ACLNN_SUCCESS, return std::tuple(nullptr, nullptr),
                                       "FlatQuant add to aicore launch list failed.");
  return std::tie(out, quantScale);
}

const std::tuple<aclTensor*, aclTensor*> FlatQuant(const aclTensor* x, const aclTensor* kroneckerP1,
                                                   const aclTensor* kroneckerP2, float clipRatio,
                                                   aclOpExecutor* executor) {
  auto out = executor->AllocTensor(x->GetViewShape(), DataType::DT_INT4, x->GetViewFormat());
  int64_t K = x->GetViewShape().GetDim(0);
  auto quantScale = executor->AllocTensor(op::Shape({K}), DataType::DT_FLOAT, op::Format::FORMAT_ND);
  return FlatQuantAICore(x, kroneckerP1, kroneckerP2, clipRatio, out, quantScale, executor);
}

}  // namespace l0op
