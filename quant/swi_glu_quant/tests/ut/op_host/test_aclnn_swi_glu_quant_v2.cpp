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

#include "../../../op_host/op_api/aclnn_swi_glu_quant_v2.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_swi_glu_quant_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "swi_glu_quant_v2_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "swi_glu_quant_v2_test TearDown" << endl; }
};

// 测试aicore:FLOAT32类型支持
TEST_F(l2_swi_glu_quant_v2_test, ascend910B_case_dtype_aicore_support)
{
    auto x_tensor_desc = TensorDesc({3, 32}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto smooth_scale_tensor_desc = TensorDesc({2, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto group_index_tensor_desc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({3, 16}, ACL_INT8, ACL_FORMAT_ND);
    auto scale_tensor_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    char* quantMode = "dynamic";
    int64_t groupListType = 1;
    int64_t dstType = 2;

    auto ut = OP_API_UT(aclnnSwiGluQuantV2, INPUT(x_tensor_desc, smooth_scale_tensor_desc, (aclTensor*)nullptr,
                                                group_index_tensor_desc, false, quantMode, groupListType, dstType),
                                          OUTPUT(out_tensor_desc, scale_tensor_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}