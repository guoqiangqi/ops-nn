/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

using namespace ge;
using namespace std;
using namespace ut_util;

class ScatterAddTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterAddTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ScatterAddTiling TearDown" << std::endl; }
};

struct ScatterAddParam {
    ge::DataType varDtype;
    ge::DataType indicesDtype;
    int64_t dim;
    gert::StorageShape varShape;
    gert::StorageShape indicesShape;
    gert::StorageShape updatesShape;
};

struct ScatterAddCompileInfoUt {};

static void RunTilingCase(const ScatterAddParam& param, ge::graphStatus expectedStatus)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    ScatterAddCompileInfoUt compileInfo;

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(tilingData, nullptr);

    gert::StorageShape varShape = param.varShape;
    gert::StorageShape indicesShape = param.indicesShape;
    gert::StorageShape updatesShape = param.updatesShape;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterAddCustom")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&varShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, param.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, param.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("dim", param.dim)
                      .DeterministicInfo(0)
                      .TilingData(tilingData.get())
                      .Workspace(wsSize)
                      .Build();

    auto tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterAddCustom")->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(tilingContext), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(tilingContext->GetTilingKey(), static_cast<uint64_t>(0));
        EXPECT_GE(tilingContext->GetBlockDim(), static_cast<uint32_t>(1));
    }
}

TEST_F(ScatterAddTiling, fp32_int32_indices_success)
{
    ScatterAddParam param{ge::DT_FLOAT, ge::DT_INT32, 0, {{4, 2}, {4, 2}}, {{4}, {4}}, {{4, 2}, {4, 2}}};
    RunTilingCase(param, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterAddTiling, fp16_int64_indices_success)
{
    ScatterAddParam param{ge::DT_FLOAT16, ge::DT_INT64, 0, {{8, 3, 2}, {8, 3, 2}}, {{2, 2}, {2, 2}},
                          {{2, 2, 3, 2}, {2, 2, 3, 2}}};
    RunTilingCase(param, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterAddTiling, int32_int64_indices_success)
{
    ScatterAddParam param{ge::DT_INT32, ge::DT_INT64, 0, {{3, 5}, {3, 5}}, {{2}, {2}}, {{2, 5}, {2, 5}}};
    RunTilingCase(param, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterAddTiling, dim1_success)
{
    ScatterAddParam param{ge::DT_FLOAT, ge::DT_INT32, 1, {{2, 4}, {2, 4}}, {{2, 3}, {2, 3}},
                          {{2, 3}, {2, 3}}};
    RunTilingCase(param, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterAddTiling, negative_dim_success)
{
    ScatterAddParam param{ge::DT_FLOAT, ge::DT_INT64, -1, {{2, 4}, {2, 4}}, {{2, 3}, {2, 3}},
                          {{2, 3}, {2, 3}}};
    RunTilingCase(param, ge::GRAPH_SUCCESS);
}

TEST_F(ScatterAddTiling, updates_rank_mismatch_failed)
{
    ScatterAddParam param{ge::DT_FLOAT, ge::DT_INT32, 0, {{4, 2}, {4, 2}}, {{4}, {4}}, {{4}, {4}}};
    RunTilingCase(param, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, updates_suffix_mismatch_failed)
{
    ScatterAddParam param{ge::DT_FLOAT, ge::DT_INT32, 0, {{4, 2}, {4, 2}}, {{4}, {4}}, {{4, 3}, {4, 3}}};
    RunTilingCase(param, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, dim_out_of_range_failed)
{
    ScatterAddParam tooLargeDim{ge::DT_FLOAT, ge::DT_INT64, 2, {{2, 4}, {2, 4}}, {{2, 3}, {2, 3}},
                                {{2, 3}, {2, 3}}};
    RunTilingCase(tooLargeDim, ge::GRAPH_FAILED);

    ScatterAddParam tooSmallDim{ge::DT_FLOAT, ge::DT_INT64, -3, {{2, 4}, {2, 4}}, {{2, 3}, {2, 3}},
                                {{2, 3}, {2, 3}}};
    RunTilingCase(tooSmallDim, ge::GRAPH_FAILED);
}
