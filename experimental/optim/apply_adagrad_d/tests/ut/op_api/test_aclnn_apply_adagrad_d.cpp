/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ...
 */
#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_apply_adagrad_d.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

// update_slots=true 的 GetWorkspaceSize wrapper
static aclnnStatus aclnnApplyAdagradDTrueGetWorkspaceSize(
    const aclTensor* var, const aclTensor* accum,
    const aclTensor* lr,  const aclTensor* grad,
    aclTensor* varOut, aclTensor* accumOut,
    uint64_t* workspaceSize, aclOpExecutor** executor) {
  return aclnnApplyAdagradDGetWorkspaceSize(
      var, accum, lr, grad, true, varOut, accumOut, workspaceSize, executor);
}

// update_slots=true 的执行函数 wrapper（签名与框架 api_func 一致）
static aclnnStatus aclnnApplyAdagradDTrue(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, void* stream) {
  return aclnnApplyAdagradD(workspace, workspaceSize, executor, stream);
}

// update_slots=false 的 GetWorkspaceSize wrapper
static aclnnStatus aclnnApplyAdagradDFalseGetWorkspaceSize(
    const aclTensor* var, const aclTensor* accum,
    const aclTensor* lr,  const aclTensor* grad,
    aclTensor* varOut, aclTensor* accumOut,
    uint64_t* workspaceSize, aclOpExecutor** executor) {
  return aclnnApplyAdagradDGetWorkspaceSize(
      var, accum, lr, grad, false, varOut, accumOut, workspaceSize, executor);
}

// update_slots=false 的执行函数 wrapper
static aclnnStatus aclnnApplyAdagradDFalse(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, void* stream) {
  return aclnnApplyAdagradD(workspace, workspaceSize, executor, stream);
}

class apply_adagrad_d_test : public testing::Test {
 protected:
  static void SetUpTestCase() { cout << "apply_adagrad_d_test SetUp" << endl; }
  static void TearDownTestCase() { cout << "apply_adagrad_d_test TearDown" << endl; }
};

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_nullptr) {
  auto var      = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  auto accum    = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  auto lr       = TensorDesc({1},     ACL_FLOAT, ACL_FORMAT_ND);
  auto grad     = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  auto varOut   = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  auto accumOut = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  uint64_t workspaceSize = 0;

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT((aclTensor *)nullptr, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

  auto ut1 = OP_API_UT(aclnnApplyAdagradDTrue,
                       INPUT(var, (aclTensor *)nullptr, lr, grad),
                       OUTPUT(varOut, accumOut));
  EXPECT_EQ(ut1.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

  auto ut2 = OP_API_UT(aclnnApplyAdagradDTrue,
                       INPUT(var, accum, (aclTensor *)nullptr, grad),
                       OUTPUT(varOut, accumOut));
  EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

  auto ut3 = OP_API_UT(aclnnApplyAdagradDTrue,
                       INPUT(var, accum, lr, (aclTensor *)nullptr),
                       OUTPUT(varOut, accumOut));
  EXPECT_EQ(ut3.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_dataType_error) {
  vector<aclDataType> invalidList = {ACL_INT8, ACL_INT16, ACL_INT32, ACL_INT64,
                                     ACL_UINT8, ACL_UINT16, ACL_UINT32, ACL_UINT64,
                                     ACL_DOUBLE, ACL_BOOL};
  for (auto dtype : invalidList) {
    auto var      = TensorDesc({2, 16}, dtype, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto accum    = TensorDesc({2, 16}, dtype, ACL_FORMAT_ND).ValueRange(0, 2);
    auto lr       = TensorDesc({1},     dtype, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad     = TensorDesc({2, 16}, dtype, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto varOut   = TensorDesc({2, 16}, dtype, ACL_FORMAT_ND);
    auto accumOut = TensorDesc({2, 16}, dtype, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                        INPUT(var, accum, lr, grad),
                        OUTPUT(varOut, accumOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
  }
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_inconsistent_shape) {
  auto var      = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  auto accum    = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  auto lr       = TensorDesc({1},     ACL_FLOAT, ACL_FORMAT_ND);
  auto grad     = TensorDesc({2, 18}, ACL_FLOAT, ACL_FORMAT_ND);
  auto varOut   = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);
  auto accumOut = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_inconsistent_dtype) {
  auto var      = TensorDesc({2, 16}, ACL_FLOAT,   ACL_FORMAT_ND);
  auto accum    = TensorDesc({2, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
  auto lr       = TensorDesc({1},     ACL_FLOAT,   ACL_FORMAT_ND);
  auto grad     = TensorDesc({2, 16}, ACL_FLOAT,   ACL_FORMAT_ND);
  auto varOut   = TensorDesc({2, 16}, ACL_FLOAT,   ACL_FORMAT_ND);
  auto accumOut = TensorDesc({2, 16}, ACL_FLOAT,   ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_empty_input) {
  auto var      = TensorDesc({0, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
  auto accum    = TensorDesc({0, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto lr       = TensorDesc({1},     ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto grad     = TensorDesc({0, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
  auto varOut   = TensorDesc({0, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto accumOut = TensorDesc({0, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_FP32) {
  auto var      = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto accum    = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
  auto lr       = TensorDesc({1},     ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto grad     = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto varOut   = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto accumOut = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
  // ut.TestPrecision();
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_FP16) {
  auto var      = TensorDesc({2, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto accum    = TensorDesc({2, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
  auto lr       = TensorDesc({1},     ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
  auto grad     = TensorDesc({2, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto varOut   = TensorDesc({2, 16}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto accumOut = TensorDesc({2, 16}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
  // ut.TestPrecision();
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_BF16) {
  auto var      = TensorDesc({2, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto accum    = TensorDesc({2, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);
  auto lr       = TensorDesc({1},     ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
  auto grad     = TensorDesc({2, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto varOut   = TensorDesc({2, 16}, ACL_BF16, ACL_FORMAT_ND).Precision(0.001, 0.001);
  auto accumOut = TensorDesc({2, 16}, ACL_BF16, ACL_FORMAT_ND).Precision(0.001, 0.001);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
  // ut.TestPrecision();
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_update_slots_false) {
  auto var      = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto accum    = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
  auto lr       = TensorDesc({1},     ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto grad     = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto varOut   = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto accumOut = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnApplyAdagradDFalse,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
  // ut.TestPrecision();
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_not_contiguous) {
  auto var      = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {16, 2}).ValueRange(-1, 1);
  auto accum    = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {16, 2}).ValueRange(0, 1);
  auto lr       = TensorDesc({1},     ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto grad     = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {16, 2}).ValueRange(-1, 1);
  auto varOut   = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto accumOut = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
  // ut.TestPrecision();
}

TEST_F(apply_adagrad_d_test, test_apply_adagrad_d_large_shape) {
  auto var      = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto accum    = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
  auto lr       = TensorDesc({1},          ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
  auto grad     = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  auto varOut   = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto accumOut = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnApplyAdagradDTrue,
                      INPUT(var, accum, lr, grad),
                      OUTPUT(varOut, accumOut));
  uint64_t workspaceSize = 0;
  EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
  // ut.TestPrecision();
}
