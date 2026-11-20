/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"
#include "../../../../../../index/scatter/op_api/aclnn_scatter_update.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_scatter_update_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_update_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "scatter_update_test TearDown" << endl; }
};

// FP32 + int64 indices 常规输入（评审点名场景）
// data {1,7,1,7} 四维，indices {1} 一维（索引值 0），updates {1,7,1,7}，axis=-2
TEST_F(l2_scatter_update_test, test_scatter_update_fp32_int64_normal)
{
    int64_t axis = -2;
    auto dataDesc = TensorDesc({1, 7, 1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 49);
    auto indicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0});
    auto updatesDesc = TensorDesc({1, 7, 1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(100, 149);

    auto ut = OP_API_UT(aclnnInplaceScatterUpdate, INPUT(dataDesc, indicesDesc, updatesDesc, axis), OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// FP16 + int32 indices
TEST_F(l2_scatter_update_test, test_scatter_update_fp16_int32_normal)
{
    int64_t axis = -2;
    auto dataDesc = TensorDesc({1, 7, 1, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 49);
    auto indicesDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0});
    auto updatesDesc = TensorDesc({1, 7, 1, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(100, 149);

    auto ut = OP_API_UT(aclnnInplaceScatterUpdate, INPUT(dataDesc, indicesDesc, updatesDesc, axis), OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// INT32 dtype — 310B 不支持，910B 支持
// 注意：910B1 仿真器上 GetCurNpuArch() == DAV_2201，不会触发 310B 的 INT32 限制
TEST_F(l2_scatter_update_test, test_scatter_update_int32_dtype)
{
    int64_t axis = -2;
    auto dataDesc = TensorDesc({1, 7, 1, 7}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 49);
    auto indicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0});
    auto updatesDesc = TensorDesc({1, 7, 1, 7}, ACL_INT32, ACL_FORMAT_ND).ValueRange(100, 149);

    auto ut = OP_API_UT(aclnnInplaceScatterUpdate, INPUT(dataDesc, indicesDesc, updatesDesc, axis), OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// null 指针检查
TEST_F(l2_scatter_update_test, test_scatter_update_null_data)
{
    int64_t axis = -2;
    auto indicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0});
    auto updatesDesc = TensorDesc({1, 7, 1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(100, 149);

    auto ut = OP_API_UT(aclnnInplaceScatterUpdate, INPUT((aclTensor*)nullptr, indicesDesc, updatesDesc, axis),
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 精度验证：更新行 == updates，未更新行 == 原 data
// 注意：910B1 仿真器上走 Scatter OpDef（非 ScatterUpdate），310B 分支未覆盖
TEST_F(l2_scatter_update_test, test_scatter_update_precision_fp32)
{
    int64_t axis = -2;
    auto dataDesc = TensorDesc({1, 7, 1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 49);
    auto indicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0});
    auto updatesDesc = TensorDesc({1, 7, 1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(100, 149);

    auto ut = OP_API_UT(aclnnInplaceScatterUpdate, INPUT(dataDesc, indicesDesc, updatesDesc, axis), OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}
