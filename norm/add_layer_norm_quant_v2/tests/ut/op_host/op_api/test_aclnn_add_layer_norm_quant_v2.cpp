/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>

#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_add_layer_norm_quant_v2.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_add_layer_norm_quant_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "add_layer_norm_quant_v2_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "add_layer_norm_quant_v2_test TearDown" << endl;
    }
};

TEST_F(l2_add_layer_norm_quant_v2_test, ascend910B1_case_001)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_bias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scales1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales2 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_zero_points1 = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_zero_points2 = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_layernorm_res = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_out_scales1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_out_scales2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    int64_t axis = -1;
    double epsilon = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddLayerNormQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma,
                              tensor_desc_scales1, tensor_desc_scales2,
                              tensor_desc_zero_points1, tensor_desc_zero_points2,
                              tensor_desc_beta, tensor_desc_bias,
                              axis, epsilon, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x,
                               tensor_desc_layernorm_res, tensor_desc_out_scales1, tensor_desc_out_scales2));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAddLayerNormQuantV2GetWorkspaceSize(
        tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma,
        tensor_desc_scales1, tensor_desc_scales2,
        tensor_desc_zero_points1, tensor_desc_zero_points2,
        tensor_desc_beta, tensor_desc_bias,
        axis, epsilon, divMode,
        tensor_desc_y1, tensor_desc_y2, tensor_desc_x,
        tensor_desc_layernorm_res, tensor_desc_out_scales1, tensor_desc_out_scales2,
        &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
    
    if (workspaceSize > 0) {
        auto workspace = std::unique_ptr<uint8_t[]>(new uint8_t[workspaceSize]);
        ret = aclnnAddLayerNormQuantV2(workspace.get(), workspaceSize, executor, nullptr);
        EXPECT_EQ(ret, ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_layer_norm_quant_v2_test, ascend910B1_case_002_bf16)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_bias = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scales1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scales2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_zero_points1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_zero_points2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_layernorm_res = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_out_scales1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_out_scales2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    int64_t axis = -1;
    double epsilon = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddLayerNormQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma,
                              tensor_desc_scales1, tensor_desc_scales2,
                              tensor_desc_zero_points1, tensor_desc_zero_points2,
                              tensor_desc_beta, tensor_desc_bias,
                              axis, epsilon, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x,
                               tensor_desc_layernorm_res, tensor_desc_out_scales1, tensor_desc_out_scales2));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAddLayerNormQuantV2GetWorkspaceSize(
        tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma,
        tensor_desc_scales1, tensor_desc_scales2,
        tensor_desc_zero_points1, tensor_desc_zero_points2,
        tensor_desc_beta, tensor_desc_bias,
        axis, epsilon, divMode,
        tensor_desc_y1, tensor_desc_y2, tensor_desc_x,
        tensor_desc_layernorm_res, tensor_desc_out_scales1, tensor_desc_out_scales2,
        &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

TEST_F(l2_add_layer_norm_quant_v2_test, ascend910B1_case_003_optional_null)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scales1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_layernorm_res = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_out_scales1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_out_scales2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    int64_t axis = -1;
    double epsilon = 1e-5;
    bool divMode = true;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAddLayerNormQuantV2GetWorkspaceSize(
        tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma,
        tensor_desc_scales1, nullptr,
        nullptr, nullptr,
        nullptr, nullptr,
        axis, epsilon, divMode,
        tensor_desc_y1, tensor_desc_y2, tensor_desc_x,
        tensor_desc_layernorm_res, tensor_desc_out_scales1, tensor_desc_out_scales2,
        &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}