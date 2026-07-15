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
 * \file softmax_v2_tf_plugin.cpp
 * \brief
 */
#include "register/register.h"
#include "graph/utils/op_desc_utils.h"

#include "op_log.h"

namespace domi {
// SoftmaxV2 maps from the TensorFlow "Softmax" op; renames the "axis" attribute to "axes".
static Status ParseParamsSoftmaxMappingFn(const Message* op_src, ge::Operator& op) {
  if (AutoMappingFn(op_src, op) != SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "tensorflow plugin parser failed. auto mapping failed.");
    return FAILED;
  }
  std::vector<int64_t> reduce_dims = {-1};
  if (op.GetAttr("axis", reduce_dims) != ge::GRAPH_SUCCESS) {
    OP_LOGW("SoftmaxV2", "GetAttr axis failed");
  }
  (void)op.SetAttr("axes", reduce_dims);
  return SUCCESS;
}
REGISTER_CUSTOM_OP("SoftmaxV2")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("Softmax")
    .ParseParamsFn(ParseParamsSoftmaxMappingFn)
    .ImplyType(ImplyType::CUSTOM);
} // namespace domi
