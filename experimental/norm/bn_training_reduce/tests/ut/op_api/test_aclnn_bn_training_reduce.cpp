#include "gtest/gtest.h"
#include "aclnn_bn_training_reduce.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

class BnTrainingReduceTest : public testing::Test {};

// === bf16 ===

TEST_F(BnTrainingReduceTest, bn_training_reduce_bfloat16_nchw) {
    auto x = TensorDesc({2, 16, 4, 4}, ACL_BF16, ACL_FORMAT_NCHW);
    auto sum = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_bfloat16_nhwc) {
    auto x = TensorDesc({2, 4, 4, 16}, ACL_BF16, ACL_FORMAT_NHWC);
    auto sum = TensorDesc({1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_bfloat16_ncdhw) {
    auto x = TensorDesc({2, 16, 2, 4, 4}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto sum = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_bfloat16_nc1hwc0) {
    auto x = TensorDesc({2, 1, 4, 4, 16}, ACL_BF16, ACL_FORMAT_NC1HWC0);
    auto sum = TensorDesc({1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_bfloat16_ndc1hwc0) {
    auto x = TensorDesc({2, 2, 1, 4, 4, 16}, ACL_BF16, ACL_FORMAT_NDC1HWC0);
    auto sum = TensorDesc({1, 1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// === fp32 ===

TEST_F(BnTrainingReduceTest, bn_training_reduce_float32_nchw) {
    auto x = TensorDesc({2, 16, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto sum = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float32_nhwc) {
    auto x = TensorDesc({2, 4, 4, 16}, ACL_FLOAT, ACL_FORMAT_NHWC);
    auto sum = TensorDesc({1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float32_ncdhw) {
    auto x = TensorDesc({2, 16, 2, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto sum = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float32_nc1hwc0) {
    auto x = TensorDesc({2, 1, 4, 4, 16}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto sum = TensorDesc({1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float32_ndc1hwc0) {
    auto x = TensorDesc({2, 2, 1, 4, 4, 16}, ACL_FLOAT, ACL_FORMAT_NDC1HWC0);
    auto sum = TensorDesc({1, 1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// === fp16 ===

TEST_F(BnTrainingReduceTest, bn_training_reduce_float16_nchw) {
    auto x = TensorDesc({2, 16, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto sum = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float16_nhwc) {
    auto x = TensorDesc({2, 4, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NHWC);
    auto sum = TensorDesc({1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float16_ncdhw) {
    auto x = TensorDesc({2, 16, 2, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto sum = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float16_nc1hwc0) {
    auto x = TensorDesc({2, 1, 4, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NC1HWC0);
    auto sum = TensorDesc({1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(BnTrainingReduceTest, bn_training_reduce_float16_ndc1hwc0) {
    auto x = TensorDesc({2, 2, 1, 4, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NDC1HWC0);
    auto sum = TensorDesc({1, 1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto squareSum = TensorDesc({1, 1, 1, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBnTrainingReduce, INPUT(x), OUTPUT(sum, squareSum));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}
