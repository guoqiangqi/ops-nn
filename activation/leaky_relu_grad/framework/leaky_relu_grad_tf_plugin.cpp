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
 * \file leaky_relu_grad_tf_plugin.cpp
 * \brief
 */
#include "register/register.h"
#include "graph/utils/op_desc_utils.h"

#include "op_log.h"

namespace domi {
// LeakyReluGrad maps from the TensorFlow op of the same name; renames the "alpha" attribute to "negative_slope".
static Status AutoMappingFnLeakyReluGrad(const google::protobuf::Message* op_src, ge::Operator& op) {
  Status ret = AutoMappingFn(op_src, op);
  if (ret != SUCCESS) {
    OP_LOGE("LeakyReluGrad", "tensorflow plugin parser failed. auto mapping failed.");
    return FAILED;
  }
  float alpha;
  if (op.GetAttr("alpha", alpha) != ge::GRAPH_SUCCESS) {
    OP_LOGE("LeakyReluGrad", "GetAttr alpha failed");
    return FAILED;
  }
  (void)op.SetAttr("negative_slope", alpha);
  OP_LOGI("LeakyReluGrad", "op[LeakyReluGrad] tensorflow plugin parser success.");
  return SUCCESS;
}

REGISTER_CUSTOM_OP("LeakyReluGrad")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("LeakyReluGrad")
    .ParseParamsFn(AutoMappingFnLeakyReluGrad)
    .ImplyType(ImplyType::CUSTOM);
} // namespace domi
