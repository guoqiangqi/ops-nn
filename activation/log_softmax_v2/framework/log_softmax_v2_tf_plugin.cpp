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
 * \file log_softmax_v2_tf_plugin.cpp
 * \brief
 */
#include "register/register.h"
#include "graph/utils/op_desc_utils.h"

#include "op_log.h"

namespace domi {
// LogSoftmaxV2 maps from the TensorFlow "LogSoftmax" op; sets NHWC format and renames "axis" to "axes".
static Status ParseParamsLogSoftmaxMappingFn(const Message* op_src, ge::Operator& op) {
  (void)AutoMappingFn(op_src, op);
  auto op_dsc = ge::OpDescUtils::GetOpDescFromOperator(op);
  ge::GeTensorDesc orgTensorW = op_dsc->GetInputDesc(0);
  ge::GeTensorDesc orgTensorW1 = op_dsc->GetOutputDesc(0);
  orgTensorW.SetOriginFormat(ge::FORMAT_NHWC);
  orgTensorW1.SetOriginFormat(ge::FORMAT_NHWC);
  orgTensorW.SetFormat(ge::FORMAT_NHWC);
  orgTensorW1.SetFormat(ge::FORMAT_NHWC);
  auto ret = op_dsc->UpdateInputDesc(0, orgTensorW);
  auto ret1 = op_dsc->UpdateInputDesc(0, orgTensorW1);
  if (ret != ge::GRAPH_SUCCESS || ret1 != ge::GRAPH_SUCCESS) {
    return FAILED;
  }

  std::vector<int64_t> reduce_dims = {-1};
  if (op.GetAttr("axis", reduce_dims) != ge::GRAPH_SUCCESS) {
    OP_LOGW("LogSoftmaxV2", "GetAttr axis failed");
  }
  (void)op.SetAttr("axes", reduce_dims);
  return SUCCESS;
}
REGISTER_CUSTOM_OP("LogSoftmaxV2")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("LogSoftmax")
    .ParseParamsFn(ParseParamsLogSoftmaxMappingFn)
    .ImplyType(ImplyType::CUSTOM);
} // namespace domi
