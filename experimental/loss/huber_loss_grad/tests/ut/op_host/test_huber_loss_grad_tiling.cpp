/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "tiling_case_executor.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../op_kernel/huber_loss_grad_tiling_data.h"

using namespace std;
using namespace ge;

class HuberLossGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HuberLossGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "HuberLossGradTiling TearDown" << std::endl; }
};

TEST_F(HuberLossGradTiling, huber_loss_grad_float32_success)
{
    struct HuberLossGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("HuberLossGrad",
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // predictions
                                                  {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // targets
                                              },
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // grad_output
                                              },
                                              {
                                                  /* attrs */
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "35218731835392 8589934594 14018773259072 3272 35184372088832 4575657221408483072 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(HuberLossGradTiling, huber_loss_grad_float16_success)
{
    struct HuberLossGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "HuberLossGrad",
        {
            {{{256, 32}, {256, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // predictions
            {{{256, 32}, {256, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // targets
        },
        {
            {{{256, 32}, {256, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // grad_output
        },
        {
            /* attrs */
        },
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "35253091573760 4294967297 35184372098528 8208 35184372088833 4575657221408482112 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(HuberLossGradTiling, huber_loss_grad_bfloat16_success)
{
    struct HuberLossGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("HuberLossGrad",
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_BF16, ge::FORMAT_ND}, // predictions
                                                  {{{256, 32}, {256, 32}}, ge::DT_BF16, ge::FORMAT_ND}, // targets
                                              },
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_BF16, ge::FORMAT_ND}, // grad_output
                                              },
                                              {
                                                  /* attrs */
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "35253091573760 8589934594 14018773259072 3280 35184372088859 4575657221408483072 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(HuberLossGradTiling, huber_loss_grad_large_float32_input_uses_nonzero_tiling)
{
    constexpr int64_t inputNum = 1LL << 30;
    gert::StorageShape inputShape = {{inputNum}, {inputNum}};
    string compileInfoString = R"({
        "hardware_info": {
            "BT_SIZE": 0,
            "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false,
            "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true,
            "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 196608,
            "L2_SIZE": 33554432,
            "L1_SIZE": 524288,
            "L0A_SIZE": 65536,
            "L0B_SIZE": 65536,
            "L0C_SIZE": 131072,
            "CORE_NUM": 48
        }
    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    struct HuberLossGradCompileInfo {
    } compileInfo;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspaceSizes = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceSizes, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("HuberLossGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape, &inputShape})
                      .OutputShapes({&inputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"delta", Ops::NN::AnyValue::CreateFrom<float>(1.0F)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspaceSizes)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("HuberLossGrad");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_EQ(opImpl->tiling(context), ge::GRAPH_SUCCESS);

    auto* rawTilingData = context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    auto* data = reinterpret_cast<const HuberLossGradTilingData*>(rawTilingData->GetData());
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->inputNum, static_cast<uint32_t>(inputNum));
    EXPECT_GT(data->smallCoreDataNum, 0U);
    EXPECT_GT(data->finalSmallTileNum, 0U);
}
