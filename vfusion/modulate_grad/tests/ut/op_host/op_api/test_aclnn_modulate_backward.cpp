/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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

#include "../../../../op_host/op_api/aclnn_modulate_backward.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_modulate_backward_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "aclnnModulateBackward_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "aclnnModulateBackward_test TearDown" << std::endl; }
};

TEST_F(l2_modulate_backward_test, ascend910B_case_0)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    //     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    //     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
// // checkNotNull
// TEST_F(l2_modulate_backward_test, ascend910B_case_1) {
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT((aclTensor*)nullptr, (aclTensor*)nullptr, scale_desc,
//     shift_desc), OUTPUT(grad_scale_desc, grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
// }

// CheckDtypeValid
// TEST_F(l2_modulate_backward_test, ascend910B_case_2) {
//     vector<aclDataType> ValidList = {
//         ACL_FLOAT,
//         ACL_FLOAT16,
//         ACL_BF16,
//         ACL_DT_UNDEFINED};
//     int length = ValidList.size();
//     for (int i = 0; i < length; i++) {
//         auto grad_output_desc = TensorDesc({32, 8, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
//         auto input_desc = TensorDesc({32, 8, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
//         auto scale_desc = TensorDesc({32, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
//         auto shift_desc = TensorDesc({32, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
//         auto grad_input_desc = TensorDesc({32, 8, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
//         auto grad_scale_desc = TensorDesc({32, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
//         auto grad_shift_desc = TensorDesc({32, 1024}, ValidList[i], ACL_FORMAT_ND).ValueRange(-10, 10);
//         auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//         OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));

//         // SAMPLE: only test GetWorkspaceSize
//         uint64_t workspaceSize = 0;
//         aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
// if (ValidList[i] != ACL_DT_UNDEFINED) {
//     EXPECT_EQ(aclRet, ACL_SUCCESS);
//     ut.TestPrecision();
// } else {
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }
//     }
// }

// // checkDtype different dtype of input
// TEST_F(l2_modulate_backward_test, ascend910B_case_3) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkDtype different dtype of input
// TEST_F(l2_modulate_backward_test, ascend910B_case_4) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkShape for self
// TEST_F(l2_modulate_backward_test, ascend910B_case_5) {
//     auto grad_output_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkShape for scale
// TEST_F(l2_modulate_backward_test, ascend910B_case_6) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkShape for scale
// TEST_F(l2_modulate_backward_test, ascend910B_case_7) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkShape for scale 3D检查
// TEST_F(l2_modulate_backward_test, ascend910B_case_8) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 2, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 2, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkShape for shift
// TEST_F(l2_modulate_backward_test, ascend910B_case_9) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkShape for shift
// TEST_F(l2_modulate_backward_test, ascend910B_case_10) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // checkShape for shift
// TEST_F(l2_modulate_backward_test, ascend910B_case_11) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 2, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 2, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// checkShape for out
// TEST_F(l2_modulate_backward_test, ascend910B_case_12) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
//     OUTPUT(grad_input_desc, grad_scale_desc,grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // test optional without scale has shift
// TEST_F(l2_modulate_backward_test, ascend910B_case_13) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, (aclTensor*)nullptr, shift_desc),
//     OUTPUT(grad_input_desc, (aclTensor*)nullptr, grad_shift_desc));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     // EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// // test optional without shift has scale
// TEST_F(l2_modulate_backward_test, ascend910B_case_14) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, (aclTensor*)nullptr),
//     OUTPUT(grad_input_desc, grad_scale_desc,(aclTensor*)nullptr));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// //only input
// TEST_F(l2_modulate_backward_test, ascend910B_case_15) {
//     auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
//     auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

//     auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, (aclTensor*)nullptr,
//     (aclTensor*)nullptr), OUTPUT(grad_input_desc, (aclTensor*)nullptr, (aclTensor*)nullptr));
//     // SAMPLE: only test GetWorkspaceSize
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// scale 为可选参数，传 nullptr 时 CheckDimension 的 Format 检查不允许解引用空指针
TEST_F(l2_modulate_backward_test, ascend910B_case_16)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, (aclTensor*)nullptr, shift_desc),
                        OUTPUT(grad_input_desc, (aclTensor*)nullptr, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// shift 为可选参数，传 nullptr 时 CheckDimension 的 Format 检查不允许解引用空指针
TEST_F(l2_modulate_backward_test, ascend910B_case_17)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, (aclTensor*)nullptr),
                        OUTPUT(grad_input_desc, grad_scale_desc, (aclTensor*)nullptr));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// scale/shift 均传 nullptr 时 CheckDimension 不允许解引用空指针
TEST_F(l2_modulate_backward_test, ascend910B_case_18)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward,
                        INPUT(grad_output_desc, input_desc, (aclTensor*)nullptr, (aclTensor*)nullptr),
                        OUTPUT(grad_input_desc, (aclTensor*)nullptr, (aclTensor*)nullptr));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// grad_output 为空 tensor 且 scale/shift 传 nullptr 时，CheckMaxDimension 不允许解引用空指针
TEST_F(l2_modulate_backward_test, ascend910B_case_19)
{
    auto grad_output_desc = TensorDesc({0, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({0, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward,
                        INPUT(grad_output_desc, input_desc, (aclTensor*)nullptr, (aclTensor*)nullptr),
                        OUTPUT(grad_input_desc, (aclTensor*)nullptr, (aclTensor*)nullptr));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// grad_output 为空 tensor 但 scale/shift 非空时，CheckMaxDimension 的拦截逻辑需保持有效
TEST_F(l2_modulate_backward_test, ascend910B_case_20)
{
    auto grad_output_desc = TensorDesc({0, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({0, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ============================================================================
// 错误码整改后的负向补充用例。
// 说明：本 UT 目标的测试框架未暴露 ErrorManager 取码接口，无法断言被上报的
//       正式错误码字符串（EZ00xx），因此以下用例统一只断言公开返回值
//       （ACLNN_ERR_PARAM_NULLPTR=161001 / ACLNN_ERR_PARAM_INVALID=161002）。
//       括号内给出该用例所覆盖的「错误码语义类别」及其上报路由，供人工对账。
//       注：scale/shift 为可选参数，「合法传空」的回归正例已由 case_16 / case_17 /
//       case_18 / case_19 覆盖（断言 ACL_SUCCESS），此处不再重复造例。
// ============================================================================

// 负向：grad_output 为空指针。命中 CheckNotNull 中 ReportNullPointerError("aclnnModulateBackward", "grad_output")
// （EZ1011 空指针），公开返回码 ACLNN_ERR_PARAM_NULLPTR(161001)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_grad_output_nullptr)
{
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward,
                        INPUT((aclTensor*)nullptr, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 负向：input 为空指针。命中 CheckNotNull 中 ReportNullPointerError("aclnnModulateBackward", "input")
// （EZ1011 空指针），公开返回码 ACLNN_ERR_PARAM_NULLPTR(161001)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_input_nullptr)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward,
                        INPUT(grad_output_desc, (aclTensor*)nullptr, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 负向：grad_output 采用不支持的数据类型 int32。命中 CheckDtypeValid 中
// OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnModulateBackward", "grad_output")（EZ0020 dtype 不支持），
// 公开返回码 ACLNN_ERR_PARAM_INVALID(161002)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_dtype_unsupported)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向：input 与 grad_output 数据类型不一致（grad_output=fp16, input=fp32，均为支持类型）。
// 命中 CheckDtypeConsistency 中
// OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("aclnnModulateBackward", "input,grad_output")（EZ0021 多 dtype 一致性），
// 公开返回码 ACLNN_ERR_PARAM_INVALID(161002)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_dtype_inconsistent)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向：grad_output 秩不为 3（此处 grad_output 为 2 维）。命中 CheckMaxDimension 中
// OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnModulateBackward", "grad_output,input")（EZ0012 秩约束，带 reason），
// 公开返回码 ACLNN_ERR_PARAM_INVALID(161002)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_grad_output_rank_not_3)
{
    auto grad_output_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向：scale 可选参数秩不为 2（此处 scale 为 3 维）。命中 CheckDimension 中
// OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnModulateBackward", "scale")（EZ0012 秩约束，带 reason），
// 公开返回码 ACLNN_ERR_PARAM_INVALID(161002)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_scale_rank_not_2)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 2, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 2, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向：grad_output 存储格式非 ND（此处为 NCHW）。命中 CheckDimension 中
// OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON("aclnnModulateBackward", "grad_output")（EZ0035 存储格式），
// 公开返回码 ACLNN_ERR_PARAM_INVALID(161002)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_format_not_nd)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向：scale 与 grad_output 的首维不匹配（scale={16,1024} 与 grad_output={32,8,1024}）。
// 命中 CheckDimension 中
// OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnModulateBackward", "grad_output,scale")（EZ0010 多 shape 关系），
// 公开返回码 ACLNN_ERR_PARAM_INVALID(161002)。
TEST_F(l2_modulate_backward_test, ascend910B_negative_case_scale_shape_mismatch)
{
    auto grad_output_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scale_desc = TensorDesc({16, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_input_desc = TensorDesc({32, 8, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_scale_desc = TensorDesc({16, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto grad_shift_desc = TensorDesc({32, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnModulateBackward, INPUT(grad_output_desc, input_desc, scale_desc, shift_desc),
                        OUTPUT(grad_input_desc, grad_scale_desc, grad_shift_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
