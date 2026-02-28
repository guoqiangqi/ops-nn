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
 * \file test_apply_adam_tiling.cpp
 * \brief
 */

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <vector>

#include "../../../../op_host/arch35/apply_adam_tiling.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class TestApplyAdamTiling : public testing::Test {
   protected:
    static void SetUpTestCase() { std::cout << "TestApplyAdamTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TestApplyAdamTiling TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tiling_data) {
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         map<string, string>& socVersion) {
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    GetPlatFormInfos(compile_info_string.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    // platform info
    platFormInfo.Init();
}

struct ApplyAdamUtCompileInfo {
};

static void DoApplyAdamTilingCase(std::initializer_list<int64_t>& inputShape, ge::DataType inputDtype,
                                  ge::Format inputFormat, bool use_nesterov,
                                  int64_t expectKey, std::string& expectStr) {
    // init platform
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    // input tensor desc
    gert::TensorDesc inputTensorDescs[10];
    for (int i = 0; i < 10; i++) {
        inputTensorDescs[i].SetDataType(inputDtype);
        inputTensorDescs[i].SetFormat(inputFormat);
    }

    // Set shapes
    vector<int64_t> varShapeVec = inputShape;
    vector<int64_t> mShapeVec = inputShape;
    vector<int64_t> vShapeVec = inputShape;
    vector<int64_t> gradShapeVec = inputShape;
    vector<int64_t> scalarShape = {1};

    gert::Shape varShape(varShapeVec);
    gert::Shape mShape(mShapeVec);
    gert::Shape vShape(vShapeVec);
    gert::Shape beta1_powerShape(scalarShape);
    gert::Shape beta2_powerShape(scalarShape);
    gert::Shape lrShape(scalarShape);
    gert::Shape beta1Shape(scalarShape);
    gert::Shape beta2Shape(scalarShape);
    gert::Shape epsilonShape(scalarShape);
    gert::Shape gradShape(gradShapeVec);

    inputTensorDescs[0].SetShape(varShape);
    inputTensorDescs[1].SetShape(mShape);
    inputTensorDescs[2].SetShape(vShape);
    inputTensorDescs[3].SetShape(beta1_powerShape);
    inputTensorDescs[4].SetShape(beta2_powerShape);
    inputTensorDescs[5].SetShape(lrShape);
    inputTensorDescs[6].SetShape(beta1Shape);
    inputTensorDescs[7].SetShape(beta2Shape);
    inputTensorDescs[8].SetShape(epsilonShape);
    inputTensorDescs[9].SetShape(gradShape);

    // output tensor desc
    gert::TensorDesc outputTensorDesc;
    outputTensorDesc.SetDataType(inputDtype);
    outputTensorDesc.SetFormat(inputFormat);
    outputTensorDesc.SetShape(varShape);

    // context faker
    KernelRunContextFaker contextFaker;
    contextFaker.InputNum(10).OutputNum(1);
    for (int i = 0; i < 10; i++) {
        contextFaker.Inputs(i).Init(inputTensorDescs[i]);
    }
    contextFaker.Outputs(0).Init(outputTensorDesc);

    // set attrs
    std::shared_ptr<gert::Attribute> attrs = std::make_shared<gert::Attribute>();
    attrs->SetBool("use_nesterov", use_nesterov);
    contextFaker.NodeIoNum(10, 1);
    contextFaker.Attributes(attrs);

    auto tilingContext = contextFaker.GetContext<gert::TilingContext>();
    tilingContext->SetPlatformInfo(&platFormInfo);

    // run tiling
    optiling::ApplyAdamRegbaseTiling tiling(tilingContext);
    auto ret = tiling.RunTiling();
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);

    // check tiling key
    auto tilingKey = tilingContext->GetTilingKey();
    ASSERT_EQ(tilingKey, expectKey);

    // check tiling data
    auto tilingData = tilingContext->GetRawTilingData();
    auto tilingDataStr = TilingData2Str(tilingData);
    ASSERT_EQ(tilingDataStr, expectStr);
}

TEST_F(TestApplyAdamTiling, test_apply_adam_tiling_case_0)
{
    std::string expectStr = "0 32 8192 1 0 0 0 0 ";
    DoApplyAdamTilingCase({96, 256}, ge::DT_FLOAT16, ge::FORMAT_ND, false, 0, expectStr);
}

TEST_F(TestApplyAdamTiling, test_apply_adam_tiling_case_1)
{
    std::string expectStr = "1 32 8192 1 0 0 0 0 ";
    DoApplyAdamTilingCase({96, 256}, ge::DT_FLOAT16, ge::FORMAT_ND, true, 1, expectStr);
}

TEST_F(TestApplyAdamTiling, test_apply_adam_tiling_case_2)
{
    std::string expectStr = "0 32 8192 1 0 0 0 0 ";
    DoApplyAdamTilingCase({96, 256}, ge::DT_FLOAT, ge::FORMAT_ND, false, 0, expectStr);
}

TEST_F(TestApplyAdamTiling, test_apply_adam_tiling_case_3)
{
    std::string expectStr = "0 32 8192 1 0 0 0 0 ";
    DoApplyAdamTilingCase({96, 256}, ge::DT_BF16, ge::FORMAT_ND, false, 0, expectStr);
}
