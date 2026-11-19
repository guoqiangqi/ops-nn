/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <float.h>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_sinh.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_foreach_sinh_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "foreach_sinh_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "foreach_sinh_test TearDown" << endl; }
};

// support non-contiguous input and output
TEST_F(l2_foreach_sinh_test, ascend910B2_foreach_sinh_test_non_contiguous)
{
    vector<int64_t> selfDims = {2, 4};
    vector<int64_t> outDims = {2, 4};
    auto x = TensorDesc(selfDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(-1, 1);
    auto out = TensorDesc(outDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSinh, INPUT(xList), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// op-plugin 会按维度把 3 维 tensor 标记为 NCL，接口不能只接受 ND 格式
TEST_F(l2_foreach_sinh_test, ascend910B2_foreach_sinh_test_non_contiguous_ncl)
{
    vector<int64_t> selfDims = {2, 3, 4};
    vector<int64_t> outDims = {2, 3, 4};
    // broadcast view：stride 含 0，storage shape 小于 view shape
    auto x = TensorDesc(selfDims, ACL_FLOAT, ACL_FORMAT_NCL, {0, 4, 1}, 0, {3, 4}).ValueRange(-1, 1);
    auto out = TensorDesc(outDims, ACL_FLOAT, ACL_FORMAT_NCL, {0, 4, 1}, 0, {3, 4}).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSinh, INPUT(xList), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 4 维 NCHW、5 维 NCDHW 均属于基础格式，不能被格式校验拒绝
TEST_F(l2_foreach_sinh_test, ascend910B2_foreach_sinh_test_base_format_nchw_ncdhw)
{
    vector<int64_t> nchwDims = {2, 3, 4, 5};
    vector<int64_t> ncdhwDims = {2, 2, 3, 4, 5};
    auto x1 = TensorDesc(nchwDims, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    auto out1 = TensorDesc(nchwDims, ACL_FLOAT, ACL_FORMAT_NCHW).Precision(0.001, 0.001);
    auto x2 = TensorDesc(ncdhwDims, ACL_FLOAT, ACL_FORMAT_NCDHW).ValueRange(-1, 1);
    auto out2 = TensorDesc(ncdhwDims, ACL_FLOAT, ACL_FORMAT_NCDHW).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x1, x2});
    auto outList = TensorListDesc({out1, out2});

    auto ut = OP_API_UT(aclnnForeachSinh, INPUT(xList), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}
