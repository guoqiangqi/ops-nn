/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_situ_glu_group_quant.cpp
 * \brief beta / linearBeta 截断到 float32 后的参数校验
 */

#include <limits>

#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_situ_glu_group_quant.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_situ_glu_group_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_situ_glu_group_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_situ_glu_group_quant_test TearDown" << endl; }
};

namespace {
// 除 beta/linearBeta 以外全部合法：x=[1,256] → EPR=128, y=[1,128], y_scale=[1,4,2]
struct Descs {
    TensorDesc x = TensorDesc({1, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y = TensorDesc({1, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc yScale = TensorDesc({1, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
};

aclnnStatus CallWithScalars(double beta, double linearBeta)
{
    Descs descs;
    const char* roundMode = "rint";
    auto ut = OP_API_UT(
        aclnnSituGluGroupQuant,
        INPUT(descs.x, (aclTensor*)nullptr, (aclTensor*)nullptr, beta, linearBeta, false, -1, 0, 36, 0.0, roundMode, 1),
        OUTPUT(descs.y, descs.yScale));

    uint64_t workspace_size = 0;
    return ut.TestGetWorkspaceSize(&workspace_size);
}
} // namespace

// 拒绝: beta 为正但截断到 float32 后为 0（double 1e-46 < 最小次正规数的一半）
TEST_F(l2_situ_glu_group_quant_test, situ_glu_group_quant_reject_beta_truncated_to_zero)
{
    EXPECT_EQ(CallWithScalars(1e-46, 0.0), ACLNN_ERR_PARAM_INVALID);
}

// 拒绝: beta 截断到 float32 后为 inf（1e39 > float32 上限 3.4e38）
TEST_F(l2_situ_glu_group_quant_test, situ_glu_group_quant_reject_beta_truncated_to_inf)
{
    EXPECT_EQ(CallWithScalars(1e39, 0.0), ACLNN_ERR_PARAM_INVALID);
}

// 拒绝: beta 为 NaN
TEST_F(l2_situ_glu_group_quant_test, situ_glu_group_quant_reject_beta_nan)
{
    EXPECT_EQ(CallWithScalars(std::numeric_limits<double>::quiet_NaN(), 0.0), ACLNN_ERR_PARAM_INVALID);
}

// 拒绝: linearBeta 为正但截断到 float32 后为 0，不能静默退化成「禁用软限幅」
TEST_F(l2_situ_glu_group_quant_test, situ_glu_group_quant_reject_linear_beta_truncated_to_zero)
{
    EXPECT_EQ(CallWithScalars(1.0, 1e-46), ACLNN_ERR_PARAM_INVALID);
}

// 拒绝: linearBeta 截断到 float32 后为 inf（启用分支要求有限正值）
TEST_F(l2_situ_glu_group_quant_test, situ_glu_group_quant_reject_linear_beta_truncated_to_inf)
{
    EXPECT_EQ(CallWithScalars(1.0, 1e39), ACLNN_ERR_PARAM_INVALID);
}

// 拒绝: linearBeta 为 NaN（既不属于禁用也不属于启用）
TEST_F(l2_situ_glu_group_quant_test, situ_glu_group_quant_reject_linear_beta_nan)
{
    EXPECT_EQ(CallWithScalars(1.0, std::numeric_limits<double>::quiet_NaN()), ACLNN_ERR_PARAM_INVALID);
}
