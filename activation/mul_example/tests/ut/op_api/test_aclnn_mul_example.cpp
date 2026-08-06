/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_mul_example.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;

class l2_mul_example_test : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "mul_example_test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "mul_example_test TearDown" << std::endl;
  }
};

// float32 逐元素乘法
TEST_F(l2_mul_example_test, case_001_float) {
  auto x1Desc =
      TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
  auto x2Desc =
      TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
  auto outDesc =
      TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnMulExample, INPUT(x1Desc, x2Desc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// int32 逐元素乘法
TEST_F(l2_mul_example_test, case_002_int32) {
  auto x1Desc =
      TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-20, 20);
  auto x2Desc =
      TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-20, 20);
  auto outDesc = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnMulExample, INPUT(x1Desc, x2Desc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// float32 高维输入（8维，MAX_DIM_LEN）
TEST_F(l2_mul_example_test, case_003_float_high_dim) {
  auto x1Desc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND)
                    .ValueRange(-5, 5);
  auto x2Desc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND)
                    .ValueRange(-5, 5);
  auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnMulExample, INPUT(x1Desc, x2Desc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// float32 1D 输入
TEST_F(l2_mul_example_test, case_004_float_1d) {
  auto x1Desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
  auto x2Desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
  auto outDesc =
      TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnMulExample, INPUT(x1Desc, x2Desc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// int32 大 size 输入
TEST_F(l2_mul_example_test, case_005_int32_large_size) {
  auto x1Desc =
      TensorDesc({1024, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-50, 50);
  auto x2Desc =
      TensorDesc({1024, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-50, 50);
  auto outDesc = TensorDesc({1024, 1024}, ACL_INT32, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnMulExample, INPUT(x1Desc, x2Desc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}
