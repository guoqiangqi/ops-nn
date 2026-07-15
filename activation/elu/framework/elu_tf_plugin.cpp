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
 * \file elu_tf_plugin.cpp
 * \brief
 */
#include "register/register.h"

namespace domi {
// Elu maps from the TensorFlow op of the same name; sets a default alpha attribute (1.0) after auto mapping.
static Status ParserParamElu(const Message* op_src, ge::Operator& op) {
  Status res = AutoMappingFn(op_src, op);
  if (res != SUCCESS) {
    return FAILED;
  }
  const std::string elu_attr_alpha = "alpha";
  const float default_alpha_value = 1.0;
  (void)op.SetAttr(elu_attr_alpha, static_cast<float>(default_alpha_value));
  return SUCCESS;
}
REGISTER_CUSTOM_OP("Elu")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("Elu")
    .ParseParamsFn(ParserParamElu)
    .ImplyType(ImplyType::CUSTOM);
} // namespace domi
