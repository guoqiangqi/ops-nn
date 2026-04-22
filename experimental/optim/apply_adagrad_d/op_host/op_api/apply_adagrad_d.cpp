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
 * \file apply_adagrad_d.cpp
 * \brief
 */
#include "apply_adagrad_d.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ApplyAdagradD);

// AICORE算子kernel
std::tuple<const aclTensor*, const aclTensor*> ApplyAdagradD(const aclTensor* var,
                                                             const aclTensor* accum,
                                                             const aclTensor* lr,
                                                             const aclTensor* grad,
                                                             bool update_slots,
                                                             aclTensor* varOut,
                                                             aclTensor* accumOut,
                                                             aclOpExecutor *executor) {
  L0_DFX(ApplyAdagradD, var, accum, lr, grad,update_slots, varOut, accumOut);
  auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(ApplyAdagradD,
                                               OP_INPUT(var, accum, lr, grad),
                                               OP_OUTPUT(varOut, accumOut),
                                               OP_ATTR(update_slots));
  if (retAicore != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdagradD ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return std::tuple<const aclTensor*, const aclTensor*>(nullptr, nullptr);
  }
  return std::tuple<const aclTensor*, const aclTensor*>(varOut, accumOut);
}

}  // namespace l0op
