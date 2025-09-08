/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "op_proto_test_util.h"
#include "experiment_ops.h"
#include "common/utils/ut_op_common.h"
#include "array_ops.h"
#include "util/util.h"
#include "matrix_calculation_ops.h"


class masked_softmax_with_rel_pos_bias : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "MaskedSoftmaxWithRelPosBias Proto Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "MaskedSoftmaxWithRelPosBias Proto Test TearDown" << std::endl;
  }
};

TEST_F(masked_softmax_with_rel_pos_bias, masked_softmax_with_rel_pos_bias_infershape_test_2_BSH_FLOAT) {
  ge::op::MaskedSoftmaxWithRelPosBias op;
  op.UpdateInputDesc("x", create_desc({1, 2, 2, 2048, 64}, ge::DT_FLOAT));
  op.UpdateInputDesc("relative_pos_bias", create_desc({2, 2048, 64}, ge::DT_FLOAT));
  op.UpdateInputDesc("atten_mask", create_desc({2, 2048, 64}, ge::DT_FLOAT));
  op.SetAttr("scale_value", float(1.0));
  op.SetAttr("inner_precision_mode", int(0));
  std::vector<int64_t> y_shape = {1, 2, 2, 2048, 64};
  Runtime2TestParam param{
      {"scale_value", "inner_precision_mode"}}; // attr
  EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
  auto y_desc = op.GetOutputDescByName("y");
  EXPECT_EQ(y_desc.GetShape().GetDims(), y_shape);
}