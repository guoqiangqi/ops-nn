/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_common.h
 */

#define TENSOR_INPUT(paras, tensor, key)  \
  auto data##key = op::Data(#key);        \
  data##key.update_input_desc_x(tensor);  \
  data##key.update_output_desc_y(tensor); \
  paras.set_input_##key(data##key);       \
  tensor.SetName(#key);                   \
  paras.UpdateInputDesc(#key, tensor)

#define TENSOR_INPUT_CONST(paras, tensor, key, data, size)                 \
  Tensor tensor_const_##key(tensor);                                       \
  tensor_const_##key.SetData((uint8_t*)data, size);                        \
  auto const##key = op::Constant(#key).set_attr_value(tensor_const_##key); \
  paras.set_input_##key(const##key);                                       \
  TENSOR_INPUT(paras, tensor, key)

#define TENSOR_OUTPUT(paras, tensor, key)    \
  auto dataout##key = op::Data(#key);        \
  dataout##key.update_input_desc_x(tensor);  \
  dataout##key.update_output_desc_y(tensor); \
  paras.UpdateOutputDesc(#key, tensor)