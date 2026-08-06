/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include "mul_example_op.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MulExample);

const aclTensor *MulExample(const aclTensor *x1, const aclTensor *x2,
                            aclOpExecutor *executor) {
  L0_DFX(MulExample, x1, x2);
  auto out = executor->AllocTensor(x1->GetStorageShape(), x1->GetDataType(),
                                   x1->GetStorageFormat());
  CHECK_RET(out != nullptr, nullptr);
  auto retAicore =
      ADD_TO_LAUNCHER_LIST_AICORE(MulExample, OP_INPUT(x1, x2), OP_OUTPUT(out));
  OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
      retAicore != ACLNN_SUCCESS, return nullptr,
      "MulExample ADD_TO_LAUNCHER_LIST_AICORE failed.");
  return out;
}

} // namespace l0op
