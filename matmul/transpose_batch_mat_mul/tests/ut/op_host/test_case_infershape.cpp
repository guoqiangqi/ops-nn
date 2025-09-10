/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include "test_case_infershape.h"

#include "infershape_test_util.h"

using namespace std;
using namespace ge;
using namespace op;

TransposeBatchMatMul CreateTransposeBatchMatmulOp(OP_TUPLE x1, OP_TUPLE x2, OP_TUPLE bias, OP_TUPLE scale,
                                                  const vector<int64_t> &perm_x1, const vector<int64_t> &perm_x2,
                                                  const vector<int64_t> &perm_y, int32_t batch_split_factor) {
  auto tensor_x1 = create_desc_shape_range(get<0>(x1), get<1>(x1), FORMAT_ND, get<0>(x1), FORMAT_ND, get<2>(x1));
  auto tensor_x2 = create_desc_shape_range(get<0>(x2), get<1>(x2), FORMAT_ND, get<0>(x2), FORMAT_ND, get<2>(x2));
  TensorDesc tensor_bias;
  TensorDesc tensor_scale;
  auto shape_bias = get<0>(bias);
  auto shape_scale = get<0>(scale);
  if (!shape_bias.empty()) {
    tensor_bias = create_desc_shape_range(get<0>(bias), get<1>(bias), FORMAT_ND, get<0>(bias), FORMAT_ND, get<2>(bias));
  }
  if (!shape_scale.empty()) {
    tensor_scale = create_desc_shape_range(get<0>(scale), get<1>(scale), FORMAT_ND, get<0>(scale), FORMAT_ND, get<2>(scale));
  }

  TransposeBatchMatMul op;
  op.UpdateInputDesc("x1", tensor_x1);
  op.UpdateInputDesc("x2", tensor_x2);
  if (!shape_bias.empty()) {
    op.UpdateInputDesc("bias", tensor_bias);
  }
  if (!shape_scale.empty()) {
    op.UpdateInputDesc("scale", tensor_scale);
  }
  if (!perm_x1.empty()) {
    op.SetAttr("perm_x1", perm_x1);
  }
  if (!perm_x2.empty()) {
    op.SetAttr("perm_x2", perm_x2);
  }
  if (!perm_y.empty()) {
    op.SetAttr("perm_y", perm_y);
  }
  op.SetAttr("batch_split_factor", batch_split_factor);
  return op;
}
