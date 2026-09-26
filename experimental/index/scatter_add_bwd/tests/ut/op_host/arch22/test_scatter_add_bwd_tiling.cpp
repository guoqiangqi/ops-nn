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
 * \file test_scatter_add_bwd_tiling.cpp
 * \brief
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "graph/graph.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch22/scatter_add_bwd_tiling.h"

using namespace std;
using namespace ge;

namespace {
constexpr size_t TILING_DATA_CAP = 4096;
constexpr size_t WORKSPACE_CAP = 4096;

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    uint32_t rowsPerCore = 0;
    uint32_t totalRows = 0;
    uint32_t hiddenState = 0;
    uint32_t alignHiddenState = 0;
    uint32_t usedCoreNum = 0;
};

void PreparePlatform(fe::PlatFormInfos& platformInfo, std::map<string, string>& socInfos,
                     std::map<string, string>& aicoreSpec, std::map<string, string>& intrinsics)
{
    string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                      "Intrinsic_fix_pipe_l0c2out": false,
                                                      "Intrinsic_data_move_l12ub": true,
                                                      "Intrinsic_data_move_l0c2ub": true,
                                                      "Intrinsic_data_move_out2l1_nd2nz": false,
                                                      "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                      "CORE_NUM": 48}
                                 })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    platformInfo.Init();
}

TilingResult ExecuteTiling(ge::DataType yGradDtype, ge::DataType indicesDtype, gert::StorageShape& yGradShape,
                           gert::StorageShape& xShape, gert::StorageShape& sShape, gert::StorageShape& indicesShape)
{
    string opType("ScatterAddBwd");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    std::map<string, string> socInfos;
    std::map<string, string> aicoreSpec;
    std::map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    PreparePlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                     "Intrinsic_fix_pipe_l0c2out": false,
                                                     "Intrinsic_data_move_l12ub": true,
                                                     "Intrinsic_data_move_l0c2ub": true,
                                                     "Intrinsic_data_move_out2l1_nd2nz": false,
                                                     "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                     "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                     "CORE_NUM": 48}
                                })";
    optiling::ScatterAddBwdCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    EXPECT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto xGradShape = xShape;
    auto sGradShape = sShape;
    auto param = gert::TilingData::CreateCap(TILING_DATA_CAP);
    EXPECT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_CAP);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&yGradShape, &xShape, &sShape, &indicesShape})
                      .OutputShapes({&xGradShape, &sGradShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, yGradDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, yGradDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, yGradDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yGradDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, yGradDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    TilingResult result;
    result.status = tilingFunc(tilingContext);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.tilingKey = tilingContext->GetTilingKey();
        result.blockDim = tilingContext->GetBlockDim();
        const auto* fields = static_cast<const uint32_t*>(tilingContext->GetRawTilingData()->GetData());
        result.rowsPerCore = fields[0];
        result.totalRows = fields[1];
        result.hiddenState = fields[2];
        result.alignHiddenState = fields[3];
        result.usedCoreNum = fields[4];
    }
    return result;
}
} // namespace

class ScatterAddBwdTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterAddBwdTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ScatterAddBwdTiling TearDown" << std::endl; }
};

TEST_F(ScatterAddBwdTiling, bf16_normal_case)
{
    gert::StorageShape yGradShape = {{8192, 1024}, {8192, 1024}};
    gert::StorageShape xShape = {{4096, 1024}, {4096, 1024}};
    gert::StorageShape sShape = {{4096}, {4096}};
    gert::StorageShape indicesShape = {{4096}, {4096}};
    auto result = ExecuteTiling(ge::DT_BF16, ge::DT_INT32, yGradShape, xShape, sShape, indicesShape);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 0U);
    EXPECT_GT(result.blockDim, 0U);
    EXPECT_EQ(result.totalRows, 4096U);
    EXPECT_EQ(result.hiddenState, 1024U);
    EXPECT_EQ(result.alignHiddenState, 1024U);
    EXPECT_EQ(result.usedCoreNum, result.blockDim);
    EXPECT_GT(result.rowsPerCore, 0U);
}

TEST_F(ScatterAddBwdTiling, fp16_normal_case)
{
    gert::StorageShape yGradShape = {{16384, 6144}, {16384, 6144}};
    gert::StorageShape xShape = {{2048, 6144}, {2048, 6144}};
    gert::StorageShape sShape = {{2048}, {2048}};
    gert::StorageShape indicesShape = {{2048}, {2048}};
    auto result = ExecuteTiling(ge::DT_FLOAT16, ge::DT_INT32, yGradShape, xShape, sShape, indicesShape);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1U);
    EXPECT_GT(result.blockDim, 0U);
    EXPECT_EQ(result.totalRows, 2048U);
    EXPECT_EQ(result.hiddenState, 6144U);
    EXPECT_EQ(result.usedCoreNum, result.blockDim);
}

TEST_F(ScatterAddBwdTiling, hidden_dim_too_large_failed)
{
    // bf16: 9216 * (2*4 + 4*4) = 221184 字节 > UB 预算(180*1024 - 32)。
    gert::StorageShape yGradShape = {{8192, 9216}, {8192, 9216}};
    gert::StorageShape xShape = {{4096, 9216}, {4096, 9216}};
    gert::StorageShape sShape = {{4096}, {4096}};
    gert::StorageShape indicesShape = {{4096}, {4096}};
    auto result = ExecuteTiling(ge::DT_BF16, ge::DT_INT32, yGradShape, xShape, sShape, indicesShape);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddBwdTiling, shape_mismatch_failed)
{
    gert::StorageShape yGradShape = {{8192, 1024}, {8192, 1024}};
    gert::StorageShape xShape = {{4096, 2048}, {4096, 2048}};
    gert::StorageShape sShape = {{4096}, {4096}};
    gert::StorageShape indicesShape = {{4096}, {4096}};
    auto result = ExecuteTiling(ge::DT_BF16, ge::DT_INT32, yGradShape, xShape, sShape, indicesShape);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}
