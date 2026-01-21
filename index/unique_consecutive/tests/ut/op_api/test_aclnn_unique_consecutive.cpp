/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <array>
#include <vector>

#include "../../../op_host/op_api/aclnn_unique_consecutive.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

constexpr int64_t NoneN = 1000;

class l2_unique_consecutive_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    cout << "unique_consecutive_test SetUp" << endl;
  }

  static void TearDownTestCase() {
    cout << "unique_consecutive_test TearDown" << endl;
  }
};

// Test basic functionality with float type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_01_float_nd_basic) {
  vector<float> raw_value = {0, 1, 2, 2, 3, 1, 1, 1, 4, 4};
  auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).Value(raw_value);
  auto output = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with float16 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_02_float16_nd) {
  auto self = TensorDesc({20}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({20}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto indices = TensorDesc({20}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({20}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with int32 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_03_int32_nd) {
  vector<int32_t> raw_value = {1, 1, 2, 2, 3, 3, 3, 4, 5, 5};
  auto self = TensorDesc({10}, ACL_INT32, ACL_FORMAT_ND).Value(raw_value);
  auto output = TensorDesc({10}, ACL_INT32, ACL_FORMAT_ND);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with return_inverse = false
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_04_no_inverse) {
  auto self = TensorDesc({15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({15}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with return_counts = false
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_05_no_counts) {
  auto self = TensorDesc({15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({15}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = false;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with both return_inverse and return_counts = false
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_06_no_inverse_no_counts) {
  auto self = TensorDesc({15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({15}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = false;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with empty tensor
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_07_empty_tensor) {
  auto self = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
  auto output = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Test with int64 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_08_int64_nd) {
  auto self = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 8);
  auto output = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);
  auto indices = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with double type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_09_double_nd) {
  auto self = TensorDesc({16}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-5, 5);
  auto output = TensorDesc({16}, ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({16}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({16}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with int8 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_10_int8_nd) {
  auto self = TensorDesc({20}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
  auto output = TensorDesc({20}, ACL_INT8, ACL_FORMAT_ND);
  auto indices = TensorDesc({20}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({20}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test nullptr - self is null
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_11_nullptr_self) {
  auto output = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(nullptr, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// Test nullptr - output is null
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_12_nullptr_output) {
  auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(nullptr, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// Test nullptr - inverseOut is null
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_13_nullptr_inverse) {
  auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, nullptr, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// Test nullptr - countsOut is null
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_14_nullptr_counts) {
  auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, nullptr));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// Test invalid dtype for inverseOut (should be INT64)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_15_invalid_inverse_dtype) {
  auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({10}, ACL_INT32, ACL_FORMAT_ND);  // Invalid dtype
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Test invalid dtype for countsOut (should be INT64)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_16_invalid_counts_dtype) {
  auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);  // Invalid dtype

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Test dtype mismatch between self and output
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_17_dtype_mismatch) {
  auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 5);
  auto output = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Test with shape dimension > 8 (should fail)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_18_shape_dim_oversize) {
  auto self = TensorDesc({1, 2, 2, 1, 2, 2, 3, 2, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({1, 2, 2, 1, 2, 2, 3, 2, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({1, 2, 2, 1, 2, 2, 3, 2, 1, 1}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({1, 2, 2, 1, 2, 2, 3, 2, 1, 1}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Test with multi-dimensional tensor
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_19_multidim_tensor) {
  auto self = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({2, 3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({2, 3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with BF16 type (for 910B2)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_20_bf16_nd) {
  auto self = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 8);
  auto output = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto indices = TensorDesc({16}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({16}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with dim = 0 (specified dimension)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_21_dim_0) {
  auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;
  int64_t dim = 0;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with dim = 1 (specified dimension)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_22_dim_1) {
  auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;
  int64_t dim = 1;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with dim = -1 (negative dimension)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_23_dim_negative) {
  auto self = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({2, 3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({2, 3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;
  int64_t dim = -1;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with dim specified and return_inverse = false
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_24_dim_no_inverse) {
  auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;
  int64_t dim = 0;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with dim specified and return_counts = false
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_25_dim_no_counts) {
  auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = false;
  int64_t dim = 1;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with invalid dim (out of range)
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_26_invalid_dim) {
  auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;
  int64_t dim = 5;  // Invalid dimension for shape {3, 4}

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Test with uint8 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_27_uint8_nd) {
  auto self = TensorDesc({20}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 100);
  auto output = TensorDesc({20}, ACL_UINT8, ACL_FORMAT_ND);
  auto indices = TensorDesc({20}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({20}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with uint16 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_28_uint16_nd) {
  auto self = TensorDesc({16}, ACL_UINT16, ACL_FORMAT_ND).ValueRange(0, 1000);
  auto output = TensorDesc({16}, ACL_UINT16, ACL_FORMAT_ND);
  auto indices = TensorDesc({16}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({16}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with uint32 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_29_uint32_nd) {
  auto self = TensorDesc({12}, ACL_UINT32, ACL_FORMAT_ND).ValueRange(0, 10000);
  auto output = TensorDesc({12}, ACL_UINT32, ACL_FORMAT_ND);
  auto indices = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with uint64 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_30_uint64_nd) {
  auto self = TensorDesc({10}, ACL_UINT64, ACL_FORMAT_ND).ValueRange(0, 100000);
  auto output = TensorDesc({10}, ACL_UINT64, ACL_FORMAT_ND);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with int16 type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_31_int16_nd) {
  auto self = TensorDesc({15}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-100, 100);
  auto output = TensorDesc({15}, ACL_INT16, ACL_FORMAT_ND);
  auto indices = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with bool type
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_32_bool_nd) {
  auto self = TensorDesc({10}, ACL_BOOL, ACL_FORMAT_ND);
  auto output = TensorDesc({10}, ACL_BOOL, ACL_FORMAT_ND);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with 3D tensor and dim=0
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_33_3d_dim0) {
  auto self = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({2, 3, 4}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({2, 3, 4}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;
  int64_t dim = 0;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with 4D tensor and dim=2
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_34_4d_dim2) {
  auto self = TensorDesc({2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 20);
  auto output = TensorDesc({2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto indices = TensorDesc({2, 3, 4, 5}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({2, 3, 4, 5}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;
  int64_t dim = 2;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, dim),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test with large 1D tensor
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_35_large_1d) {
  auto self = TensorDesc({1000}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 100);
  auto output = TensorDesc({1000}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({1000}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({1000}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = true;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: float with returnInverse=false, returnCounts=true
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_52_aicore_float_no_inverse) {
  vector<float> raw_value = {1.0f, 1.0f, 2.0f, 3.0f, 3.0f, 3.0f, 4.0f};
  auto self = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND).Value(raw_value);
  auto output = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({7}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({7}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: int32 with returnInverse=false, returnCounts=true, INT64 indices
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_53_aicore_int32_no_inverse) {
  vector<int32_t> raw_value = {5, 5, 5, 7, 8, 8, 9};
  auto self = TensorDesc({7}, ACL_INT32, ACL_FORMAT_ND).Value(raw_value);
  auto output = TensorDesc({7}, ACL_INT32, ACL_FORMAT_ND);
  auto indices = TensorDesc({7}, ACL_INT64, ACL_FORMAT_ND);  // Changed to INT64
  auto counts = TensorDesc({7}, ACL_INT64, ACL_FORMAT_ND);   // Changed to INT64

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: int64 with returnInverse=false, returnCounts=true
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_54_aicore_int64_no_inverse) {
  vector<int64_t> raw_value = {10, 10, 20, 20, 30};
  auto self = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Value(raw_value);
  auto output = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND);
  auto indices = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: float16 with returnInverse=false, returnCounts=true
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_55_aicore_float16_no_inverse) {
  auto self = TensorDesc({12}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 8);
  auto output = TensorDesc({12}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto indices = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: bf16 with returnInverse=false, returnCounts=true, INT64 indices
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_56_aicore_bf16_no_inverse) {
  auto self = TensorDesc({10}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 6);
  auto output = TensorDesc({10}, ACL_BF16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);  // Changed to INT64
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);   // Changed to INT64

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: uint8 with returnInverse=false, returnCounts=true
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_57_aicore_uint8_no_inverse) {
  auto self = TensorDesc({15}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
  auto output = TensorDesc({15}, ACL_UINT8, ACL_FORMAT_ND);
  auto indices = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({15}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: int8 with returnInverse=false, returnCounts=true, INT64 indices
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_58_aicore_int8_no_inverse) {
  auto self = TensorDesc({12}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-5, 5);
  auto output = TensorDesc({12}, ACL_INT8, ACL_FORMAT_ND);
  auto indices = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);  // Changed to INT64
  auto counts = TensorDesc({12}, ACL_INT64, ACL_FORMAT_ND);   // Changed to INT64

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: uint16 with returnInverse=false, returnCounts=true
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_59_aicore_uint16_no_inverse) {
  auto self = TensorDesc({10}, ACL_UINT16, ACL_FORMAT_ND).ValueRange(0, 100);
  auto output = TensorDesc({10}, ACL_UINT16, ACL_FORMAT_ND);
  auto indices = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: int16 with returnInverse=false, returnCounts=true, INT64 indices
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_60_aicore_int16_no_inverse) {
  auto self = TensorDesc({14}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-50, 50);
  auto output = TensorDesc({14}, ACL_INT16, ACL_FORMAT_ND);
  auto indices = TensorDesc({14}, ACL_INT64, ACL_FORMAT_ND);  // Changed to INT64
  auto counts = TensorDesc({14}, ACL_INT64, ACL_FORMAT_ND);   // Changed to INT64

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: uint32 with returnInverse=false, returnCounts=true
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_61_aicore_uint32_no_inverse) {
  auto self = TensorDesc({8}, ACL_UINT32, ACL_FORMAT_ND).ValueRange(0, 1000);
  auto output = TensorDesc({8}, ACL_UINT32, ACL_FORMAT_ND);
  auto indices = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: uint64 with returnInverse=false, returnCounts=true, INT64 indices
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_62_aicore_uint64_no_inverse) {
  auto self = TensorDesc({9}, ACL_UINT64, ACL_FORMAT_ND).ValueRange(0, 10000);
  auto output = TensorDesc({9}, ACL_UINT64, ACL_FORMAT_ND);
  auto indices = TensorDesc({9}, ACL_INT64, ACL_FORMAT_ND);  // Changed to INT64
  auto counts = TensorDesc({9}, ACL_INT64, ACL_FORMAT_ND);   // Changed to INT64

  bool return_inverse = false;
  bool return_counts = true;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// Test AICore path: returnInverse=false, returnCounts=false
TEST_F(l2_unique_consecutive_test, aclnnUniqueConsecutive_63_aicore_no_inverse_no_counts) {
  vector<float> raw_value = {2.0f, 2.0f, 3.0f, 5.0f, 5.0f};
  auto self = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Value(raw_value);
  auto output = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto indices = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND);
  auto counts = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND);

  bool return_inverse = false;
  bool return_counts = false;

  auto ut = OP_API_UT(aclnnUniqueConsecutive, INPUT(self, return_inverse, return_counts, NoneN),
                      OUTPUT(output, indices, counts));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}