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

namespace {
auto CreateLstmUtForNumLayers(int64_t numLayers, bool train, bool bidirectional, bool hasBias)
{
    int time_step = 1;
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t d_scale = bidirectional ? 2 : 1;
    int64_t layerCnt = numLayers > 0 ? numLayers : 1;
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

    auto ut = OP_API_UT(aclnnLSTM,
                        INPUT(input, params, (const aclTensorList*)nullptr, (const aclTensor*)nullptr, hasBias,
                              numLayers, 0.0, train, bidirectional, false),
                        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    return ut;
}
} // namespace

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_negative)
{
    auto ut = CreateLstmUtForNumLayers(-1, false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_zero)
{
    auto ut = CreateLstmUtForNumLayers(0, false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_int64_min)
{
    auto ut = CreateLstmUtForNumLayers(std::numeric_limits<int64_t>::min(), false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_int64_max)
{
    auto ut = CreateLstmUtForNumLayers(std::numeric_limits<int64_t>::max(), false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_wrap_bypass)
{
    auto ut = CreateLstmUtForNumLayers(std::numeric_limits<int64_t>::min() + 1, false, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_train_negative)
{
    auto ut = CreateLstmUtForNumLayers(-1, true, false, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_bidirectional_negative)
{
    auto ut = CreateLstmUtForNumLayers(-1, false, true, true);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_dynamic_rnn_test, ascend910B_test_dynamic_rnn_num_layers_negative_data_mode)
{
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t numLayers = -1;
    vector<int64_t> inputDim = {batch_size, input_size};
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

    auto ut = OP_API_UT(
        aclnnLSTM,
        INPUT(input, params, (const aclTensorList*)nullptr, batchSizes, false, numLayers, 0.0, false, false, false),
        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------------------------------------------------------------
// 错误码整改负向用例（op_api 层）：numLayers 非法值
//
// 整改点：op_api/aclnn_lstm.cpp 中 CheckParamsValid 的 numLayers 校验
//         （OP_CHECK(inputs.numLayers >= INDEX_1, ...)）由泛化内部码 EZ9999
//         改为正式码 EZ0026（OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(...)）；
//         公开返回值仍为 ACLNN_ERR_PARAM_INVALID(161002)，不回归。
//
// 触发路由：入参 batchSizes 非空 => 走 LstmDataGetWorkspaceSize ->
//           CheckParamsValid；在 CheckParamsNullptr 通过后，numLayers<=0
//           是本路由下的首个失败点，故首错唯一且为 EZ0026。
//
// 断言语义：本 UT 目标的框架未暴露 ErrorManager 取码接口（仓内算子 UT 均无
//           GetErrMgrErrorMessage 用法），因此对外层仅能断言公开返回值；
//           EZ0026 由用例名与注释承载，其实际 ErrorManager 输出需由集成/日志
//           捕获测试承接。本用例不构造任何 EZ9999/EZ9903 断言。
// ---------------------------------------------------------------------------
TEST_F(l2_dynamic_rnn_test, case_invalid_num_layers_value)
{
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t numLayers = 0; // 非法：numLayers 必须为正整数
    vector<int64_t> inputDim = {batch_size, input_size};
    vector<int64_t> wiDim = {4 * hidden_size, input_size};
    vector<int64_t> whDim = {4 * hidden_size, hidden_size};
    vector<int64_t> outDim = {1, batch_size, hidden_size};
    vector<int64_t> hycyDim = {1, batch_size, hidden_size};

    auto input = TensorDesc(inputDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wi = TensorDesc(wiDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wh = TensorDesc(whDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto params = TensorListDesc({wi, wh});
    // batchSizes 非空 -> 走 data 模式（EZ0026 上报路由）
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

    auto ut = OP_API_UT(
        aclnnLSTM,
        INPUT(input, params, (const aclTensorList*)nullptr, batchSizes, false, numLayers, 0.0, false, false, false),
        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    uint64_t workspace_size = 0;
    // 公开返回值：ACLNN_ERR_PARAM_INVALID(161002)；ErrorManager 首个正式码：EZ0026
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------------------------------------------------------------
// 错误码整改负向用例（op_api 层）：hx list 长度非法
//
// 整改点：op_api/aclnn_lstm.cpp 的 CheckDimsSize 中 hx 长度校验
//         （hx != nullptr && hx->Size() != 2 && hx->Size() != 0）由泛化内部码
//         改为正式码 EZ0025（OP_LOGE_FOR_INVALID_LISTSIZE）；
//         公开返回值仍为 ACLNN_ERR_PARAM_INVALID(161002)，不回归。
//
// 触发路由：batchSizes == nullptr => 走 CheckParams（非 data 模式）-> CheckDimsSize；
//           在 CheckNotNull / numLayers / CheckDtypeValid 均通过后，params 个数
//           （4 == 4）亦通过，hx->Size()==1 是 CheckDimsSize 内的首个失败点。
//
// 断言语义：op_api 层 UT 未暴露 ErrorManager 取码接口，故仅断言公开返回值；
//           EZ0025 由用例名与注释承载。
// ---------------------------------------------------------------------------
TEST_F(l2_dynamic_rnn_test, case_invalid_hx_length)
{
    int time_step = 1;
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t numLayers = 1;
    bool hasBias = true;
    bool train = false;
    bool bidirectional = false;
    int64_t dScale = bidirectional ? 2 : 1;
    vector<int64_t> inputDim = {time_step, batch_size, input_size};
    vector<int64_t> wiDim = {4 * hidden_size, input_size};
    vector<int64_t> whDim = {4 * hidden_size, hidden_size};
    vector<int64_t> bDim = {4 * hidden_size};
    vector<int64_t> outDim = {time_step, batch_size, dScale * hidden_size};
    vector<int64_t> hycyDim = {dScale * numLayers, batch_size, hidden_size};
    vector<int64_t> outHDim = {time_step, batch_size, hidden_size};

    auto input = TensorDesc(inputDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wi = TensorDesc(wiDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wh = TensorDesc(whDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bi = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bh = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto params = TensorListDesc({wi, wh, bi, bh}); // 4 个，与期望 2*bScale*dScale*numLayers 一致

    // hx 非空但长度为 1（非法：hx 必须为空或长度恰为 2）
    auto hxTensor = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto hx = TensorListDesc({hxTensor});

    auto output = TensorDesc(outDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto hy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto outH = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputI = TensorListDesc(1, outH);
    auto outputJ = TensorListDesc(1, outH);
    auto outputF = TensorListDesc(1, outH);
    auto outputO = TensorListDesc(1, outH);
    auto outputH = TensorListDesc(1, outH);
    auto outputC = TensorListDesc(1, outH);
    auto outputTanhC = TensorListDesc(1, outH);

    // batchSizes 传 nullptr -> 走 CheckParams 路径，命中 CheckDimsSize 的 hx 长度校验
    auto ut = OP_API_UT(
        aclnnLSTM,
        INPUT(input, params, hx, (const aclTensor*)nullptr, hasBias, numLayers, 0.0, train, bidirectional, false),
        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    uint64_t workspace_size = 0;
    // 公开返回值：ACLNN_ERR_PARAM_INVALID(161002)；ErrorManager 首个正式码：EZ0025
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------------------------------------------------------------
// 错误码整改负向用例（op_api 层）：输出 tensor list 个数非法
//
// 整改点：op_api/aclnn_lstm.cpp 的 CheckOutputListSize（被 CheckDimsSize 在
//         train==true 分支调用）由泛化内部码改为正式码 EZ0025
//         （OP_LOGE_FOR_INVALID_LISTSIZE）；
//         公开返回值仍为 ACLNN_ERR_PARAM_INVALID(161002)，不回归。
//
// 触发路由：batchSizes == nullptr => 走 CheckParams（非 data 模式）-> CheckDimsSize；
//           train==true 时 output_nums = dScale*numLayers = 1，此处 iOut 故意给 2 个，
//           在 params / hx 校验通过后，iOut 个数校验是 CheckDimsSize 内的首个失败点。
//
// 断言语义：op_api 层 UT 未暴露 ErrorManager 取码接口，故仅断言公开返回值；
//           EZ0025 由用例名与注释承载。
// ---------------------------------------------------------------------------
TEST_F(l2_dynamic_rnn_test, case_invalid_output_list_size)
{
    int time_step = 1;
    int batch_size = 1;
    int hidden_size = 4;
    int input_size = hidden_size;
    int64_t numLayers = 1;
    bool hasBias = true;
    bool train = true; // 仅 train==true 时 CheckDimsSize 才校验输出 list 个数
    bool bidirectional = false;
    int64_t dScale = bidirectional ? 2 : 1;
    vector<int64_t> inputDim = {time_step, batch_size, input_size};
    vector<int64_t> wiDim = {4 * hidden_size, input_size};
    vector<int64_t> whDim = {4 * hidden_size, hidden_size};
    vector<int64_t> bDim = {4 * hidden_size};
    vector<int64_t> outDim = {time_step, batch_size, dScale * hidden_size};
    vector<int64_t> hycyDim = {dScale * numLayers, batch_size, hidden_size};
    vector<int64_t> outHDim = {time_step, batch_size, hidden_size};

    auto input = TensorDesc(inputDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wi = TensorDesc(wiDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto wh = TensorDesc(whDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bi = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto bh = TensorDesc(bDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto params = TensorListDesc({wi, wh, bi, bh}); // 4 个，与期望一致

    auto hx_desc = nullptr;

    auto output = TensorDesc(outDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto hy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cy = TensorDesc(hycyDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto outH = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    // iOut 期望个数为 output_nums = dScale*numLayers = 1，这里故意给 2 个
    auto outIForward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outIBackward = TensorDesc(outHDim, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outputI = TensorListDesc({outIForward, outIBackward});
    auto outputJ = TensorListDesc(1, outH);
    auto outputF = TensorListDesc(1, outH);
    auto outputO = TensorListDesc(1, outH);
    auto outputH = TensorListDesc(1, outH);
    auto outputC = TensorListDesc(1, outH);
    auto outputTanhC = TensorListDesc(1, outH);

    auto ut = OP_API_UT(
        aclnnLSTM,
        INPUT(input, params, hx_desc, (const aclTensor*)nullptr, hasBias, numLayers, 0.0, train, bidirectional, false),
        OUTPUT(output, hy, cy, outputI, outputJ, outputF, outputO, outputH, outputC, outputTanhC));
    uint64_t workspace_size = 0;
    // 公开返回值：ACLNN_ERR_PARAM_INVALID(161002)；ErrorManager 首个正式码：EZ0025
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}
