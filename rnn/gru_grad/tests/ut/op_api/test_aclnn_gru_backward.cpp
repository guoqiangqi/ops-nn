/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_gru_backward.cpp
 * \brief aclnnGRUBackward L2 接口单元测试
 *
 * aclnnGRUBackwardGetWorkspaceSize 形参顺序为 (inputs..., scalar attrs..., outputs..., ws, exec),
 * 标量属性 (hasBias/numLayers/bidirectional/batchFirst) 位于输出之前, 因此按 lstm_backward 约定
 * 将标量放入 INPUT(...), OUTPUT(...) 仅含 3 个输出张量/张量列表。
 */

#include <vector>
#include "gtest/gtest.h"

#include "opdev/op_log.h"
#include "../../../op_api/aclnn_gru_backward.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class GruBackwardApiTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GruBackwardApiTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "GruBackwardApiTest TearDown" << std::endl; }
};

// 正例: 单层单向 FP32 无偏置, GetWorkspaceSize 返回 ACLNN_SUCCESS
TEST_F(GruBackwardApiTest, case_single_layer_unidirectional_fp32_no_bias)
{
    int64_t T = 2;
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx0 = TensorDesc({B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});

    auto wi = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gate = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto rList = TensorListDesc({gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    auto dxOut = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    // INPUT: input, hx, params, dy, dh, r, z, n, h_n, h, batchSizes(nullptr),
    //        hasBias(false), numLayers(1), bidirectional(false), batchFirst(false)
    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(input, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// ==================== 负例 ====================
//
// 说明: 本仓 UT 框架未暴露 ErrorManager 取码接口, 负向用例只能断言 aclnnGRUBackward
//       的公开返回值, 无法断言 EZ 错误码字符串。以下用例按"不同根因 + 不同上报路由"
//       选取代表性分支, 期望值均以其源码实际返回语句为准。

// 负例1: 必选入参 input 为空，期望 ACLNN_ERR_PARAM_NULLPTR
// 依据: aclnn_gru_backward.cpp CheckNotNull(input) 返回 false -> CheckParams 返回 ACLNN_ERR_PARAM_NULLPTR
TEST_F(GruBackwardApiTest, case_null_input)
{
    int64_t T = 2;
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto hx0 = TensorDesc({B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});
    auto wi = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gate = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto rList = TensorListDesc({gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    auto dxOut = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(nullptr, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// 负例2: T/B/I <= 0（此处 T=0），期望 ACLNN_ERR_PARAM_INVALID
// 依据: aclnn_gru_backward.cpp CheckInputHxShape T>0 && B>0 && I>0 校验失败 -> CheckShapeValid 失败 ->
// ACLNN_ERR_PARAM_INVALID
TEST_F(GruBackwardApiTest, case_non_positive_t_b_i)
{
    int64_t T = 0; // 非法：T 应为正数
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);

    auto hx0 = TensorDesc({B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});
    auto wi = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gate = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto rList = TensorListDesc({gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    auto dxOut = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(input, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// 负例3: input 存储格式非 ND/NCL（此处 NCHW），期望 ACLNN_ERR_PARAM_INVALID
// 依据: aclnn_gru_backward.cpp IsFormatSupported 失败 -> CheckDtypeConsistent 返回 false -> ACLNN_ERR_PARAM_INVALID
TEST_F(GruBackwardApiTest, case_unsupported_format)
{
    int64_t T = 2;
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto hx0 = TensorDesc({B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});
    auto wi = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gate = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto rList = TensorListDesc({gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    auto dxOut = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(input, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// 负例4: input 维数不符（定长模式要求 3D，此处传 2D），期望 ACLNN_ERR_PARAM_INVALID
// 依据: aclnn_gru_backward.cpp CheckInputHxShape 非 packed 分支要求 input 维度 == 3 -> ACLNN_ERR_PARAM_INVALID
TEST_F(GruBackwardApiTest, case_invalid_input_dim)
{
    int64_t T = 2;
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto input = TensorDesc({T * B, I}, ACL_FLOAT, ACL_FORMAT_ND);

    auto hx0 = TensorDesc({B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});
    auto wi = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gate = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto rList = TensorListDesc({gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    auto dxOut = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(input, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// 负例5: TensorList 长度不符（r 门列表长度应为 D*numLayers=1，此处给 2），期望 ACLNN_ERR_PARAM_INVALID
// 依据: aclnn_gru_backward.cpp CheckGateLists 中 gateLists[g]->Size() != D*numLayers -> ACLNN_ERR_PARAM_INVALID
TEST_F(GruBackwardApiTest, case_gate_list_length_mismatch)
{
    int64_t T = 2;
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);

    auto hx0 = TensorDesc({B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});
    auto wi = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gate = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    // r 列表给 2 个元素，与期望长度 1 不符（仅有该根因，其余列表长度正确）
    auto rList = TensorListDesc({gate, gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    auto dxOut = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(input, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// 负例6: dtype 不在支持列表（此处 input 为 INT32），期望 ACLNN_ERR_PARAM_INVALID
// 依据: aclnn_gru_backward.cpp CheckDtypeConsistent/CheckType(input, {FLOAT, FLOAT16}) 失败 -> ACLNN_ERR_PARAM_INVALID
TEST_F(GruBackwardApiTest, case_unsupported_dtype)
{
    int64_t T = 2;
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto input = TensorDesc({T, B, I}, ACL_INT32, ACL_FORMAT_ND);

    auto hx0 = TensorDesc({B, H}, ACL_INT32, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});
    auto wi = TensorDesc({gateNum * H, I}, ACL_INT32, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_INT32, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({T, B, H}, ACL_INT32, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_INT32, ACL_FORMAT_ND);

    auto gate = TensorDesc({T, B, H}, ACL_INT32, ACL_FORMAT_ND);
    auto rList = TensorListDesc({gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    auto dxOut = TensorDesc({T, B, I}, ACL_INT32, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_INT32, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_INT32, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_INT32, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(input, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// 负例7: 输出 shape 不匹配（dxOut 最后一维与 input 的 I 不等），期望 ACLNN_ERR_PARAM_INVALID
// 依据: aclnn_gru_backward.cpp CheckOutputsShape 中 ValidateShape(dxOut, inputShape) 失败 -> ACLNN_ERR_PARAM_INVALID
TEST_F(GruBackwardApiTest, case_output_shape_mismatch)
{
    int64_t T = 2;
    int64_t B = 3;
    int64_t I = 4;
    int64_t H = 5;
    int64_t gateNum = 3;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);

    auto hx0 = TensorDesc({B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hx = TensorListDesc({hx0});
    auto wi = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto params = TensorListDesc({wi, wh});

    auto dy = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dh = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gate = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto rList = TensorListDesc({gate});
    auto zList = TensorListDesc({gate});
    auto nList = TensorListDesc({gate});
    auto hnList = TensorListDesc({gate});
    auto hList = TensorListDesc({gate});

    // dxOut 应为 [T, B, I]，此处最后一维给 I+1，与 input shape 不符
    auto dxOut = TensorDesc({T, B, I + 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dhPrevOut = TensorDesc({1, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwiOut = TensorDesc({gateNum * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dwhOut = TensorDesc({gateNum * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dparamsOut = TensorListDesc({dwiOut, dwhOut});

    auto ut = OP_API_UT(
        aclnnGRUBackward,
        INPUT(input, hx, params, dy, dh, rList, zList, nList, hnList, hList, nullptr, false, 1, false, false),
        OUTPUT(dxOut, dhPrevOut, dparamsOut));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}
