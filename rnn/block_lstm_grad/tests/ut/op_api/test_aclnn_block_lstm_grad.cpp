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
#include "../../../op_api/aclnn_block_lstm_grad.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_block_lstm_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_block_lstm_grad_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_block_lstm_grad_test TearDown" << std::endl; }
};

TEST_F(l2_block_lstm_grad_test, ascend950_normal_float)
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
    auto iTensor = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cs = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto f = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto o = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto ci = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto co = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto h = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto csGrad = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hGrad = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);

    bool usePeephole = false;
    char gateOrder[] = "ifco";

    auto xGradOut = TensorDesc(x_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto csPrevGradOut = TensorDesc(cs_prev_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hPrevGradOut = TensorDesc(h_prev_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto wGradOut = TensorDesc(w_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto wciGradOut = TensorDesc(peephole_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto wcfGradOut = TensorDesc(peephole_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto wcoGradOut = TensorDesc(peephole_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto bGradOut = TensorDesc(b_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnBlockLstmGrad, INPUT(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b,
                                                  iTensor, cs, f, o, ci, co, h, csGrad, hGrad,
                                                  usePeephole, gateOrder),
                        OUTPUT(xGradOut, csPrevGradOut, hPrevGradOut, wGradOut, wciGradOut, wcfGradOut,
                               wcoGradOut, bGradOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}
