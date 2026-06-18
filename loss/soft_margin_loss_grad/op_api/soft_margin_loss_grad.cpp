/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "soft_margin_loss_grad.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(SoftMarginLossGrad);

const aclTensor *SoftMarginLossGrad(const aclTensor* gradOutput, const aclTensor *self, const aclTensor *target,
                             const std::string& reduction, aclOpExecutor *executor) {
  L0_DFX(SoftMarginLossGrad, gradOutput, self, target, reduction)
  // def 声明 Attr("reduction").Int()，tiling 用 GetInt(0) 取值；此处把 L2 传入的字符串映射回 int
  // (none=0/mean=1/sum=2)，再以 int attr 传递，保证 attr 类型自洽，避免 tiling 从字符串读到垃圾值。
  int64_t reductionInt = 1;  // 默认 mean
  if (reduction == "none") {
    reductionInt = 0;
  } else if (reduction == "sum") {
    reductionInt = 2;
  } else {
    reductionInt = 1;  // mean
  }
  op::Shape broadcastShape1;
  op::Shape broadcastShape;
  if (!BroadcastInferShape(gradOutput->GetViewShape(), self->GetViewShape(), broadcastShape1)) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "GradOutput tensor shape:%s and self tensor shape:%s can't broadcast.",
            ToString(gradOutput->GetViewShape()).GetString(), ToString(self->GetViewShape()).GetString());
    return nullptr;
  }
  if (!BroadcastInferShape(target->GetViewShape(), broadcastShape1, broadcastShape)) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "GradOutput tensor shape:%s self tensor shape:%s target tensor shape:%s can't broadcast.",
            op::ToString(gradOutput->GetViewShape()).GetString(), op::ToString(self->GetViewShape()).GetString(),
            op::ToString(target->GetViewShape()).GetString());
    return nullptr;
  }
  auto out = executor->AllocTensor(broadcastShape, self->GetDataType());
  // OpDef Input 顺序: gradOutput(0), self(1), target(2)；kernel ins[3]={grad_out,x,y}, x=self,y=target
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SoftMarginLossGrad, OP_INPUT(gradOutput, self, target), OP_OUTPUT(out),
                                         OP_ATTR(reductionInt));
  OP_CHECK(ret ==  ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SoftMarginLossGradAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
    return nullptr);
  return out;
}
}  // namespace l0op