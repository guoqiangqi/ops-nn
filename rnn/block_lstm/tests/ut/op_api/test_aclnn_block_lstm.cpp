/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

#include "opdev/op_log.h"
#include "../../../op_api/aclnn_block_lstm.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_block_lstm_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_block_lstm_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_block_lstm_test TearDown" << std::endl; }
};

TEST_F(l2_block_lstm_test, ascend950_normal_float)
{
    int64_t T = 4;
    int64_t B = 2;
    int64_t I = 8;
    int64_t H = 4;

    vector<int64_t> seq_len_max = {4};
    vector<int64_t> x_shape = {T, B, I};
    vector<int64_t> cs_prev_shape = {B, H};
    vector<int64_t> h_prev_shape = {B, H};
    vector<int64_t> w_shape = {I + H, 4 * H};
    vector<int64_t> peephole_shape = {H};
    vector<int64_t> b_shape = {4 * H};
    vector<int64_t> out_shape = {T, B, H};

    auto seqLenMax = IntArrayDesc(seq_len_max);
    auto x = TensorDesc(x_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto csPrev = TensorDesc(cs_prev_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hPrev = TensorDesc(h_prev_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto w = TensorDesc(w_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto wci = TensorDesc(peephole_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto wcf = TensorDesc(peephole_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto wco = TensorDesc(peephole_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto b = TensorDesc(b_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto iOut = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto csOut = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto fOut = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto oOut = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto ciOut = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto coOut = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hOut = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    double forgetBias = 0.0;
    double cellClip = 0.0;
    bool usePeephole = false;
    char gateOrder[] = "ifco";

    auto ut = OP_API_UT(aclnnBlockLstm, INPUT(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b,
                                              forgetBias, cellClip, usePeephole, gateOrder),
                        OUTPUT(iOut, csOut, fOut, oOut, ciOut, coOut, hOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}
