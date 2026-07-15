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
 * \file softmax_cross_entropy_with_logits_tf_plugin.cpp
 * \brief
 */
#include "register/register.h"
#include "graph/utils/op_desc_utils.h"

namespace domi {
// SoftmaxCrossEntropyWithLogits maps from the TensorFlow op of the same name; sets NHWC format on all tensors.
static Status ParseParamsSoftmaxCrossEntropyWithLogitsMappingFn(const Message* op_src, ge::Operator& op) {
  if (AutoMappingFn(op_src, op) != SUCCESS) {
    return FAILED;
  }
  auto op_dsc = ge::OpDescUtils::GetOpDescFromOperator(op);
  ge::GeTensorDesc orgTensorW = op_dsc->GetInputDesc(0);
  ge::GeTensorDesc orgTensorW1 = op_dsc->GetInputDesc(1);
  ge::GeTensorDesc orgTensorW2 = op_dsc->GetOutputDesc(0);
  ge::GeTensorDesc orgTensorW3 = op_dsc->GetOutputDesc(1);
  orgTensorW.SetOriginFormat(ge::FORMAT_NHWC);
  orgTensorW1.SetOriginFormat(ge::FORMAT_NHWC);
  orgTensorW2.SetOriginFormat(ge::FORMAT_NHWC);
  orgTensorW3.SetOriginFormat(ge::FORMAT_NHWC);
  orgTensorW.SetFormat(ge::FORMAT_NHWC);
  orgTensorW1.SetFormat(ge::FORMAT_NHWC);
  orgTensorW2.SetFormat(ge::FORMAT_NHWC);
  orgTensorW3.SetFormat(ge::FORMAT_NHWC);
  auto ret = op_dsc->UpdateInputDesc(0, orgTensorW);
  auto ret1 = op_dsc->UpdateInputDesc(1, orgTensorW1);
  auto ret2 = op_dsc->UpdateOutputDesc(0, orgTensorW2);
  auto ret3 = op_dsc->UpdateOutputDesc(1, orgTensorW3);
  if (ret != ge::GRAPH_SUCCESS || ret1 != ge::GRAPH_SUCCESS || ret2 != ge::GRAPH_SUCCESS || ret3 != ge::GRAPH_SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}
REGISTER_CUSTOM_OP("SoftmaxCrossEntropyWithLogits")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("SoftmaxCrossEntropyWithLogits")
    .ParseParamsFn(ParseParamsSoftmaxCrossEntropyWithLogitsMappingFn)
    .ImplyType(ImplyType::CUSTOM);
} // namespace domi
