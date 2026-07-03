/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_sigmoid_cross_entropy_with_logits_grad.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api/op_api_def.h"
#include "opdev/platform.h"

using namespace std;

class l2_sigmoid_cross_entropy_with_logits_grad_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    cout << "sigmoid_cross_entropy_with_logits_grad_test SetUp" << endl;
  }
  static void TearDownTestCase() {
    cout << "sigmoid_cross_entropy_with_logits_grad_test TearDown" << endl;
  }
};

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_f16_reduce_valid) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> target_value;
  target_value.resize(120, 1.0);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Value(target_value);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> weight_value;
  weight_value.resize(120, 2.0);
  auto weight = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Value(weight_value);
  auto posWeight = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Value(weight_value);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

  const char* reductions[] = {"none", "mean", "sum"};
  for (auto reduction : reductions) {
    auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                        INPUT(predict, target, dout, weight, posWeight, reduction), OUTPUT(output));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
  }
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_f32_reduce_valid) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> target_value;
  target_value.resize(120, 1.0);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Value(target_value);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> weight_value;
  weight_value.resize(120, 2.0);
  auto weight = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Value(weight_value);
  auto posWeight = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Value(weight_value);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  const char* reductions[] = {"none", "mean", "sum"};
  for (auto reduction : reductions) {
    auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                        INPUT(predict, target, dout, weight, posWeight, reduction), OUTPUT(output));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
  }
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_f16_no_weight) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> target_value;
  target_value.resize(120, 1.0);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Value(target_value);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> weight_value;
  weight_value.resize(120, 2.0);
  auto posWeight = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Value(weight_value);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

  const char* reductions[] = {"none", "mean", "sum"};
  for (auto reduction : reductions) {
    auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                        INPUT(predict, target, dout, (aclTensor*)nullptr, posWeight, reduction), OUTPUT(output));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
  }
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_f32_no_posWeight) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> target_value;
  target_value.resize(120, 1.0);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Value(target_value);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> weight_value;
  weight_value.resize(120, 2.0);
  auto weight = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Value(weight_value);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  const char* reductions[] = {"none", "mean", "sum"};
  for (auto reduction : reductions) {
    auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                        INPUT(predict, target, dout, weight, (aclTensor*)nullptr, reduction), OUTPUT(output));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
  }
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_empty) {
  auto predict = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto target = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dout = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
  auto weight = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
  auto posWeight = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
  auto gradient = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  const char* reduction = "none";

  auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                      INPUT(predict, target, dout, weight, posWeight, reduction), OUTPUT(gradient));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
  ut.TestPrecision();
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_bf16_reduce_valid) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> target_value;
  target_value.resize(120, 1.0);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_BF16, ACL_FORMAT_ND).Value(target_value);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
  vector<float> weight_value;
  weight_value.resize(120, 2.0);
  auto weight = TensorDesc({1, 2, 3, 4, 5}, ACL_BF16, ACL_FORMAT_ND).Value(weight_value);
  auto posWeight = TensorDesc({1, 2, 3, 4, 5}, ACL_BF16, ACL_FORMAT_ND).Value(weight_value);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_BF16, ACL_FORMAT_ND).Precision(0.001, 0.001);

  const char* reductions[] = {"none", "mean", "sum"};
  for (auto reduction : reductions) {
    auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                        INPUT(predict, target, dout, weight, posWeight, reduction), OUTPUT(output));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    auto curSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    if (curSoc == op::SocVersion::ASCEND910B || curSoc == op::SocVersion::ASCEND910_93) {
      EXPECT_EQ(aclRet, ACL_SUCCESS);
      ut.TestPrecision();
    } else {
      EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    }
  }
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_unsupport_dtype) {
  vector<float> target_value;
  target_value.resize(120, 1.0);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_INT64, ACL_FORMAT_ND).Value(target_value);
  const char* reduction = "none";
  uint64_t workspace_size = 0;

  auto predict1 = TensorDesc({1, 2, 3, 4, 5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
  auto dout1 = TensorDesc({1, 2, 3, 4, 5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
  auto output1 = TensorDesc({1, 2, 3, 4, 5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut_1 = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                        INPUT(predict1, target, dout1, (aclTensor*)nullptr, (aclTensor*)nullptr, reduction),
                        OUTPUT(output1));
  aclnnStatus aclRet_1 = ut_1.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet_1, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_dimension_exceeds_8) {
  auto predict = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto target = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto dout = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto output = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  const char* reduction = "sum";

  auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                      INPUT(predict, target, dout, (aclTensor*)nullptr, (aclTensor*)nullptr, reduction),
                      OUTPUT(output));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_null_predict) {
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  const char* reduction = "mean";

  auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                      INPUT((aclTensor*)nullptr, target, dout, (aclTensor*)nullptr, (aclTensor*)nullptr, reduction),
                      OUTPUT(output));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_null_target) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  const char* reduction = "mean";

  auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                      INPUT(predict, (aclTensor*)nullptr, dout, (aclTensor*)nullptr, (aclTensor*)nullptr, reduction),
                      OUTPUT(output));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_null_dout) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  const char* reduction = "mean";

  auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                      INPUT(predict, target, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, reduction),
                      OUTPUT(output));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_null_output) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto target = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  const char* reduction = "mean";

  auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                      INPUT(predict, target, dout, (aclTensor*)nullptr, (aclTensor*)nullptr, reduction),
                      OUTPUT(nullptr));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_sigmoid_cross_entropy_with_logits_grad_test, case_shape_mismatch_target) {
  auto predict = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto target = TensorDesc({5, 4, 3, 2, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto dout = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto output = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  const char* reduction = "sum";

  auto ut = OP_API_UT(aclnnSigmoidCrossEntropyWithLogitsGrad,
                      INPUT(predict, target, dout, (aclTensor*)nullptr, (aclTensor*)nullptr, reduction),
                      OUTPUT(output));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
