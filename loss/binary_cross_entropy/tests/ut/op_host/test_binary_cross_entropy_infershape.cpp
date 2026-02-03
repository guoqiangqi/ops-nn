/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.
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
#include "nn_norm_ops.h"
#include "common/utils/ut_op_common.h"

class binary_cross_entropy:public testing::Test{
  protected:
      static void SetUpTestCase(){
          std::cout<<"binary_cross_entropy Proto Test SetUp"<<std::endl;
      }

      static void TearDownTestCase(){
          std::cout<<"binary_cross_entropy Proto Test TearDown"<<std::endl;
      }
};

TEST_F(binary_cross_entropy,binary_cross_entropy_infershape_diff_test){
  ge::op::BinaryCrossEntropy op;
  std::vector<std::pair<int64_t, int64_t>> shape_range = {{15, 16},{8,8},{375,375}};
  auto tensor_desc = create_desc_shape_range({-1,8,375},
                                              ge::DT_FLOAT16, ge::FORMAT_ND,
                                              {16,8,375},
                                              ge::FORMAT_ND, shape_range);
  op.UpdateInputDesc("x", tensor_desc);
  op.UpdateInputDesc("y", tensor_desc);
  op.UpdateInputDesc("weight", tensor_desc);
  op.SetAttr("reduction", "mean");
  std::vector<int64_t> expected_output_shape = {};
  Runtime2TestParam param{{"reduction"}};
  EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
  auto output0_desc = op.GetOutputDesc(0);
  EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(binary_cross_entropy,binary_cross_entropy_infershape_diff_test_none){
  ge::op::BinaryCrossEntropy op;
  std::vector<std::pair<int64_t, int64_t>> shape_range = {{15, 16},{8,8},{375,375}};
  auto tensor_desc = create_desc_shape_range({-1,8,375},
                                              ge::DT_FLOAT16, ge::FORMAT_ND,
                                              {16,8,375},
                                              ge::FORMAT_ND, shape_range);
  op.UpdateInputDesc("x", tensor_desc);
  op.UpdateInputDesc("y", tensor_desc);
  op.UpdateInputDesc("weight", tensor_desc);
  op.SetAttr("reduction", "none");
  std::vector<int64_t> expected_output_shape = {-1,8,375};
  Runtime2TestParam param{{"reduction"}};
  EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
  auto output0_desc = op.GetOutputDesc(0);
  EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}
