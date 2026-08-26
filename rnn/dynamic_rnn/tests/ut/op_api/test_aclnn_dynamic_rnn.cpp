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
 * \file test_aclnn_dynamic_rnn.cpp
 * \brief
 */
#include "../../../op_api/aclnn_lstm.h"

#include <vector>
#include <array>
#include "gtest/gtest.h"
#include <limits>

#include "opdev/op_log.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api/op_api_def_nn.h"

#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_dynamic_rnn_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "dynamic_rnn_test Setup" << std::endl; }
    static void TearDownTestCase() { std::cout << "dynamic_rnn_test TearDown" << std::endl; }
};

// 输入params的list长度不合法拦截
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_params_dim_invalid)
{
    int time_step = 1;
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t numLayers = 1;
    bool isbias = true;
    bool batchFirst = false;
    bool bidirectionl = true;
    bool isTraining = false;
    bool has_biases = true;
    int64_t d_scale = bidirectionl == true ? 2 : 1;
    vector<int64_t> inputDim = {time_step, batch_size, input_size};
    vector<int64_t> wiDim = {4 * hidden_size, input_size};
    vector<int64_t> whDim = {4 * hidden_size, hidden_size};
    vector<int64_t> bDim = {4 * hidden_size};
    vector<int64_t> outDim = {time_step, batch_size, d_scale * hidden_size};
    vector<int64_t> hycyDim = {d_scale * numLayers, batch_size, hidden_size};
    vector<int64_t> outHDim = {time_step, batch_size, hidden_size};

    auto input = TensorDesc(inputDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wi = TensorDesc(wiDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wh = TensorDesc(whDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bi = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bh = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto params = TensorListDesc({wi, wh, bi, bh});

    auto output = TensorDesc(outDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto hy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto cy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto outIForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outIBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputI = TensorListDesc({outIForward, outIBackward});

    auto outJForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outJBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputJ = TensorListDesc({outJForward, outJBackward});

    auto outFForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outFBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputF = TensorListDesc({outFForward, outFBackward});

    auto outOForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outOBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputO = TensorListDesc({outOForward, outOBackward});

    auto outHForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outHBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputH = TensorListDesc({outHForward, outHBackward});

    auto outCForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outCBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputC = TensorListDesc({outCForward, outCBackward});

    auto outTanhCForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outTanhCBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputTanhC = TensorListDesc({outTanhCForward, outTanhCBackward});

    auto hx_desc = nullptr;
    auto batchSizes = nullptr;

    auto ut = OP_API_UT(aclnnLSTM, // host api第二段接口名称
                        INPUT(input, params, hx_desc, batchSizes, has_biases, numLayers, 0.0, isTraining, bidirectionl,
                              batchFirst), // host api输入
                        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 输入params的shape不合法拦截
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_params_shape_invalid)
{
    int time_step = 1;
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t numLayers = 1;
    bool isbias = true;
    bool batchFirst = false;
    bool bidirectionl = false;
    bool isTraining = true;
    bool has_biases = true;
    int64_t d_scale = bidirectionl == true ? 2 : 1;
    vector<int64_t> inputDim = {time_step, batch_size, input_size};
    vector<int64_t> wiDim = {4 * hidden_size, input_size};
    vector<int64_t> whDim = {4 * hidden_size, hidden_size};
    vector<int64_t> bDim = {3 * hidden_size};
    vector<int64_t> outDim = {time_step, batch_size, d_scale * hidden_size};
    vector<int64_t> hycyDim = {d_scale * numLayers, batch_size, hidden_size};
    vector<int64_t> outHDim = {time_step, batch_size, hidden_size};

    auto input = TensorDesc(inputDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wi = TensorDesc(wiDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wh = TensorDesc(whDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bi = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bh = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto params = TensorListDesc({wi, wh, bi, bh});

    auto output = TensorDesc(outDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto hy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto cy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto outIForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputI = TensorListDesc({outIForward});

    auto outJForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputJ = TensorListDesc({outJForward});

    auto outFForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputF = TensorListDesc({outFForward});

    auto outOForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputO = TensorListDesc({outOForward});

    auto outHForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputH = TensorListDesc({outHForward});

    auto outCForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputC = TensorListDesc({outCForward});

    auto outTanhCForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputTanhC = TensorListDesc({outTanhCForward});

    auto hx_desc = nullptr;
    auto batchSizes = nullptr;

    auto ut = OP_API_UT(aclnnLSTM, // host api第二段接口名称
                        INPUT(input, params, hx_desc, batchSizes, has_biases, numLayers, 0.0, isTraining, bidirectionl,
                              batchFirst), // host api输入
                        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// =============================================================================
// numLayers 非法值（负数 / 0 / 极大值 / 溢出回绕值）防御用例
//
// 问题背景: aclnnLSTMGetWorkspaceSize -> CheckParams -> CheckDims/CheckShape 中，
// numLayers(int64_t) 被直接强转为 uint64_t 用作循环上界。恶意构造 numLayers = -1 时
// (uint64_t)(-1) = 0xFFFFFFFFFFFFFFFF（约 1.8e19），CheckDims/CheckShape 的校验循环
// 上界变为天文数字，进程卡死/超时（入口 aclnnLSTMGetWorkspaceSize）。
//
// 修复方案(PR #9269): CheckParams 入口新增 numLayers > 0 校验，非法值直接返回
// ACLNN_ERR_PARAM_INVALID；CheckDims/CheckShape/GetWorkspaceSize 中遍历 numLayers
// 的循环改为有符号 int64_t，避免负值强转。
//
// 以下用例只调用 GetWorkspaceSize，期望在参数校验阶段快速返回 ACLNN_ERR_PARAM_INVALID，
// 不得进入与 numLayers 等量级的校验循环。
// =============================================================================

namespace {
// 构造 aclnnLSTM GetWorkspaceSize 负例的输入输出描述，仅用于 numLayers 非法值测试。
// numLayers <= 0 时按 1 层占位构造 tensor 形状与输出列表长度，保证描述可正常创建、
// 校验流程可到达 numLayers 相关分支并快速返回 ACLNN_ERR_PARAM_INVALID。
auto CreateLstmUtForNumLayers(int64_t numLayers, bool train, bool bidirectional, bool hasBias)
{
    int time_step = 1;
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t d_scale = bidirectional ? 2 : 1;
    int64_t layerCnt = numLayers > 0 ? numLayers : 1; // 仅用于构造 tensor 形状/输出列表个数
    // 仅用于描述符构造：超大 numLayers（如 INT64_MAX）不允许直接展开成形状/列表，
    // 校验会在 numLayers 相关分支提前返回，无需真实构造 numLayers 个输出
    int64_t shapeLayerCnt = std::min<int64_t>(layerCnt, 2);
    int64_t outListCnt = std::min<int64_t>(d_scale * layerCnt, 8);
    vector<int64_t> inputDim = {time_step, batch_size, input_size};
    vector<int64_t> wiDim = {4 * hidden_size, input_size};
    vector<int64_t> whDim = {4 * hidden_size, hidden_size};
    vector<int64_t> bDim = {4 * hidden_size};
    vector<int64_t> outDim = {time_step, batch_size, d_scale * hidden_size};
    vector<int64_t> hycyDim = {d_scale * shapeLayerCnt, batch_size, hidden_size};
    vector<int64_t> outHDim = {time_step, batch_size, hidden_size};

    auto input = TensorDesc(inputDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wi = TensorDesc(wiDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wh = TensorDesc(whDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bi = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bh = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    vector<TensorDesc> paramsVec = {wi, wh};
    if (hasBias) {
        paramsVec.push_back(bi);
        paramsVec.push_back(bh);
    }
    auto params = TensorListDesc(paramsVec);

    auto output = TensorDesc(outDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto hy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto outH = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputI = TensorListDesc(static_cast<int>(outListCnt), outH);
    auto outputJ = TensorListDesc(static_cast<int>(outListCnt), outH);
    auto outputF = TensorListDesc(static_cast<int>(outListCnt), outH);
    auto outputO = TensorListDesc(static_cast<int>(outListCnt), outH);
    auto outputH = TensorListDesc(static_cast<int>(outListCnt), outH);
    auto outputC = TensorListDesc(static_cast<int>(outListCnt), outH);
    auto outputTanhC = TensorListDesc(static_cast<int>(outListCnt), outH);

    auto ut = OP_API_UT(aclnnLSTM, // host api第二段接口名称
                        INPUT(input, params, (const aclTensorList*)nullptr, (const aclTensor*)nullptr, hasBias,
                              numLayers, 0.0, train, bidirectional, false), // host api输入
                        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    return ut;
}
} // namespace

// numLayers = -1（报告的攻击值）：uint64 强转后循环上界约 1.8e19，入口必须直接拦截
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_negative)
{
    auto ut = CreateLstmUtForNumLayers(-1, false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// numLayers = 0：非正整数，同样应在入口拦截
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_zero)
{
    auto ut = CreateLstmUtForNumLayers(0, false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// numLayers = INT64_MIN：有符号最小值，入口应拦截
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_int64_min)
{
    auto ut = CreateLstmUtForNumLayers(std::numeric_limits<int64_t>::min(), false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// numLayers = INT64_MAX：极大正数，param_nums = 2*bScale*dScale*numLayers 在 uint64 下溢出回绕，
// 列表长度校验不匹配，应快速返回 ACLNN_ERR_PARAM_INVALID
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_int64_max)
{
    auto ut = CreateLstmUtForNumLayers(std::numeric_limits<int64_t>::max(), false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// 关键回归用例：numLayers = INT64_MIN + 1 时，4 * (uint64_t)numLayers 模 2^64 恰好等于
// 4 元素 params 列表长度，可绕过 CheckDimsSize 的列表长度比对，进入 CheckDims 的
// 天文数字级循环（未修复代码上表现为越界访问崩溃或进程卡死）。
// 修复后应被 CheckParams 入口的 numLayers > 0 校验直接拦截。
// 注意：本用例只能在修复代码（PR #9269）上运行，未修复代码会崩溃/卡死。
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_wrap_bypass)
{
    auto ut = CreateLstmUtForNumLayers(std::numeric_limits<int64_t>::min() + 1, false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// 训练模式 + numLayers = -1：GetWorkspaceSize 训练分支同样按 numLayers 遍历，入口应拦截
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_train_negative)
{
    auto ut = CreateLstmUtForNumLayers(-1, true, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// 双向 + numLayers = -1：dScale=2 路径，入口应拦截
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_bidirectional_negative)
{
    auto ut = CreateLstmUtForNumLayers(-1, false, true, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// 数据模式（batchSizes 非空）：CheckParamsValid 已校验 numLayers >= 1，同样应快速返回
// ACLNN_ERR_PARAM_INVALID，避免进入后续按 numLayers 展开的逻辑
TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_negative_data_mode)
{
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t numLayers = -1;
    vector<int64_t> inputDim = {batch_size, input_size}; // 数据模式输入为 2 维
    vector<int64_t> wiDim = {4 * hidden_size, input_size};
    vector<int64_t> whDim = {4 * hidden_size, hidden_size};
    vector<int64_t> outDim = {1, batch_size, hidden_size};
    vector<int64_t> hycyDim = {1, batch_size, hidden_size};

    auto input = TensorDesc(inputDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wi = TensorDesc(wiDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wh = TensorDesc(whDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto params = TensorListDesc({wi, wh});
    auto batchSizes = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(std::vector<int64_t>{1});

    auto output = TensorDesc(outDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto hy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto outH = TensorDesc(outDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputI = TensorListDesc(1, outH);
    auto outputJ = TensorListDesc(1, outH);
    auto outputF = TensorListDesc(1, outH);
    auto outputO = TensorListDesc(1, outH);
    auto outputH = TensorListDesc(1, outH);
    auto outputC = TensorListDesc(1, outH);
    auto outputTanhC = TensorListDesc(1, outH);

    auto ut = OP_API_UT(aclnnLSTM, // host api第二段接口名称
                        INPUT(input, params, (const aclTensorList*)nullptr, batchSizes, false, numLayers, 0.0, false,
                              false, false), // host api输入
                        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}
