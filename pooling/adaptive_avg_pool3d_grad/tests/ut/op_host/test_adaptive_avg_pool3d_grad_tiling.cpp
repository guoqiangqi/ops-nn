/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_adaptive_avg_pool3d_grad_tiling.cpp
 * \brief
 */

#include <iostream>
#include <sstream>
#include <vector>
#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

namespace optiling {
struct AdaptiveAvgPool3dGradCompileInfo {
    uint32_t coreNum = 0;
    uint64_t sysWorkspaceSize = 0;
    uint64_t ubSizePlatForm = 0;
};
} // namespace optiling

class AdaptiveAvgPool3dGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AdaptiveAvgPool3dGradTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AdaptiveAvgPool3dGradTilingTest TearDown" << std::endl;
    }
};

static string TilingData2Str(const gert::TilingData* tilingData)
{
    stringstream ss;
    for (size_t i = 0; i < tilingData->GetDataSize(); i += sizeof(int64_t)) {
        ss << std::to_string((reinterpret_cast<const int64_t*>(tilingData->GetData())[i / sizeof(int64_t)])) << " ";
    }
    return ss.str();
}

void TestAdaptiveAvgPool3dGradTiling(
    gert::StorageShape& yGradShape,
    gert::StorageShape& xShape,
    gert::StorageShape& xGradShape,
    ge::DataType dataType,
    uint32_t expectBlockDim,
    uint64_t expectTilingKey,
    const std::string& expectTilingData)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING_910B = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING_910B.c_str(), socInfos, aicoreSpec, intrinsics);

    // Platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    // Compile info
    optiling::AdaptiveAvgPool3dGradCompileInfo compileInfo;

    std::string opType("AdaptiveAvgPool3dGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    // TilingParseFunc simulate
    auto kernelHolder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING_910B.c_str()), reinterpret_cast<void*>(&platformInfo)})
            .Outputs({&compileInfo})
            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());  
    ASSERT_NE(tilingData, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("AdaptiveAvgPool3dGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&yGradShape, &xShape})
                      .OutputShapes({&xGradShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    auto realTilingKey = tilingContext->GetTilingKey();
    ASSERT_EQ(realTilingKey, expectTilingKey);

    auto realBlockDim = tilingContext->GetBlockDim();
    ASSERT_EQ(realBlockDim, expectBlockDim);

    auto realTilingData = TilingData2Str(tilingContext->GetRawTilingData());
    ASSERT_EQ(realTilingData, expectTilingData);
}

TEST_F(AdaptiveAvgPool3dGradTilingTest, test_case_float32_tiling)
{
    std::cout << "run case: " << "test_case_float32_tiling" << std::endl;

    gert::StorageShape yGradShape = {{64, 24, 24, 8192}, {64, 24, 24, 8192}};
    gert::StorageShape xShape = {{8192, 16, 12, 12}, {8192, 16, 12, 12}};
    gert::StorageShape xGradShape = {{16, 12, 12, 8192}, {16, 12, 12, 8192}};

    TestAdaptiveAvgPool3dGradTiling(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT,
        40,
        0,
        "8192 16 12 12 64 24 24 40 922 906 2 1 8192 8192 1 0 ");
}

TEST_F(AdaptiveAvgPool3dGradTilingTest, test_case_cast_tiling)
{
    std::cout << "run case: " << "test_case_cast_tiling" << std::endl;

    gert::StorageShape yGradShape = {{64, 24, 24, 8192}, {64, 24, 24, 8192}};
    gert::StorageShape xShape = {{8192, 16, 12, 12}, {8192, 16, 12, 12}};
    gert::StorageShape xGradShape = {{16, 12, 12, 8192}, {16, 12, 12, 8192}};

    TestAdaptiveAvgPool3dGradTiling(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT16,
        40,
        10,
        "8192 16 12 12 64 24 24 40 922 906 1 1 8192 8192 1 0 ");
}

TEST_F(AdaptiveAvgPool3dGradTilingTest, test_case_nc_large_float32_tiling)
{
    std::cout << "run case: " << "test_case_nc_large_float32_tiling" << std::endl;

    gert::StorageShape yGradShape = {{64, 24, 24, 40960}, {64, 24, 24, 40960}};
    gert::StorageShape xShape = {{40960, 16, 12, 12}, {40960, 16, 12, 12}};
    gert::StorageShape xGradShape = {{16, 12, 12, 40960}, {16, 12, 12, 40960}};

    TestAdaptiveAvgPool3dGradTiling(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT,
        40,
        1,
        "40960 16 12 12 64 24 24 40 1844 1812 1 2 20480 20480 1 0 ");
}

TEST_F(AdaptiveAvgPool3dGradTilingTest, test_case_nc_large_cast_tiling)
{
    std::cout << "run case: " << "test_case_nc_large_cast_tiling" << std::endl;

    gert::StorageShape yGradShape = {{64, 24, 24, 40960}, {64, 24, 24, 40960}};
    gert::StorageShape xShape = {{40960, 16, 12, 12}, {40960, 16, 12, 12}};
    gert::StorageShape xGradShape = {{16, 12, 12, 40960}, {16, 12, 12, 40960}};

    TestAdaptiveAvgPool3dGradTiling(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_BF16,
        40,
        21,
        "40960 16 12 12 64 24 24 40 3687 3663 1 4 13648 16 1 0 ");
}