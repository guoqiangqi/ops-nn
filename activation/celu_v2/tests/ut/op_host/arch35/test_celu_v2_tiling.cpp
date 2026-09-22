/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/celu_v2_tiling_data.h"

using namespace ge;
using namespace ut_util;

namespace optiling {
struct CeluV2CompileInfo {};
} // namespace optiling

namespace {

struct ExpectedTiling {
    uint32_t blockDim;
    int64_t totalNum;
    int64_t blockFactor;
    int64_t blockRemainder;
    int64_t tileDataNum;
    float alpha;
};

class CeluV2TilingTest : public testing::Test {};

void RunTilingCase(std::initializer_list<int64_t> dimensions, ge::DataType dtype, float alpha,
                   ge::graphStatus expectedStatus, const ExpectedTiling* expected = nullptr)
{
    gert::StorageShape shape = {dimensions, dimensions};
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    const std::string compileInfo = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    GetPlatFormInfos(compileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::CeluV2CompileInfo parsedCompileInfo;
    auto* implementation = gert::OpImplRegistry::GetInstance().GetOpImpl("CeluV2");
    ASSERT_NE(implementation, nullptr);
    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(1, 1)
                           .Inputs({const_cast<char*>(compileInfo.c_str()), reinterpret_cast<void*>(&platformInfo)})
                           .Outputs({&parsedCompileInfo})
                           .Build();
    auto* parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseContext->GetPlatformInfo()->SetPlatformRes("version", version);
    ASSERT_EQ(implementation->tiling_parse(parseHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto rawTiling = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(16);
    ASSERT_NE(rawTiling, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("CeluV2")
                             .NodeIoNum(1, 1)
                             .IrInstanceNum({1})
                             .InputShapes({&shape})
                             .OutputShapes({&shape})
                             .CompileInfo(&parsedCompileInfo)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)}})
                             .TilingData(rawTiling.get())
                             .Workspace(workspace)
                             .Build();
    auto* context = contextHolder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(implementation->tiling(context), expectedStatus);
    if (expectedStatus != ge::GRAPH_SUCCESS) {
        return;
    }
    ASSERT_NE(expected, nullptr);
    EXPECT_EQ(context->GetTilingKey(), 0U);
    EXPECT_EQ(context->GetBlockDim(), expected->blockDim);
    auto* serialized = context->GetRawTilingData();
    ASSERT_NE(serialized, nullptr);
    ASSERT_NE(serialized->GetData(), nullptr);
    ASSERT_GE(serialized->GetDataSize(), sizeof(CeluV2TilingData));
    CeluV2TilingData data{};
    std::memcpy(&data, serialized->GetData(), sizeof(data));
    EXPECT_EQ(data.smallCoreDataNum, 0);
    EXPECT_EQ(data.bigCoreDataNum, 0);
    EXPECT_EQ(data.finalBigTileNum, 0);
    EXPECT_EQ(data.finalSmallTileNum, 0);
    EXPECT_EQ(data.smallTailDataNum, 0);
    EXPECT_EQ(data.bigTailDataNum, 0);
    EXPECT_EQ(data.tailBlockNum, 0);
    EXPECT_FLOAT_EQ(data.invAlpha, 0.0f);
    EXPECT_EQ(data.totalNum, expected->totalNum);
    EXPECT_EQ(data.blockFactor, expected->blockFactor);
    EXPECT_EQ(data.blockRemainder, expected->blockRemainder);
    EXPECT_EQ(data.tileDataNum, expected->tileDataNum);
    EXPECT_FLOAT_EQ(data.alpha, expected->alpha);
    ASSERT_GE(workspace->GetSize(), 1U);
    const auto* workspaceSizes = reinterpret_cast<const size_t*>(workspace->GetData());
    ASSERT_NE(workspaceSizes, nullptr);
    EXPECT_GE(workspaceSizes[0], 512U);
}

TEST_F(CeluV2TilingTest, SmallTensorUsesOneCore)
{
    const ExpectedTiling expected{1, 64, 64, 0, 64, 1.0f};
    RunTilingCase({64}, ge::DT_FLOAT, 1.0f, ge::GRAPH_SUCCESS, &expected);
}

TEST_F(CeluV2TilingTest, BalancedLargeAndSmallCoresWithRealTail)
{
    const ExpectedTiling expected{4, 16403, 4100, 3, 4160, -1.0f};
    RunTilingCase({16403}, ge::DT_FLOAT, -1.0f, ge::GRAPH_SUCCESS, &expected);
}

TEST_F(CeluV2TilingTest, AllHardwareCoresUsedForLargeTensor)
{
    const ExpectedTiling expected{64, 524288, 8192, 0, 8192, 0.001f};
    RunTilingCase({524288}, ge::DT_FLOAT16, 0.001f, ge::GRAPH_SUCCESS, &expected);
}

TEST_F(CeluV2TilingTest, EmptyTensorSerializesZeroWork)
{
    const ExpectedTiling expected{1, 0, 0, 0, 0, 1.0f};
    RunTilingCase({0, 4}, ge::DT_BF16, 1.0f, ge::GRAPH_SUCCESS, &expected);
}

TEST_F(CeluV2TilingTest, RejectsUnsupportedDtype) { RunTilingCase({64}, ge::DT_INT8, 1.0f, ge::GRAPH_FAILED); }

TEST_F(CeluV2TilingTest, RejectsNegativeShape) { RunTilingCase({2, -1}, ge::DT_FLOAT, 1.0f, ge::GRAPH_FAILED); }

TEST_F(CeluV2TilingTest, RejectsShapeProductOverflow)
{
    RunTilingCase({std::numeric_limits<int64_t>::max(), 2}, ge::DT_FLOAT, 1.0f, ge::GRAPH_FAILED);
}

TEST_F(CeluV2TilingTest, RejectsNonFiniteAndZeroAlpha)
{
    RunTilingCase({64}, ge::DT_FLOAT, 0.0f, ge::GRAPH_FAILED);
    RunTilingCase({64}, ge::DT_FLOAT, -0.0f, ge::GRAPH_FAILED);
    RunTilingCase({64}, ge::DT_FLOAT, std::numeric_limits<float>::quiet_NaN(), ge::GRAPH_FAILED);
    RunTilingCase({64}, ge::DT_FLOAT, std::numeric_limits<float>::infinity(), ge::GRAPH_FAILED);
    RunTilingCase({64}, ge::DT_FLOAT, -std::numeric_limits<float>::infinity(), ge::GRAPH_FAILED);
}

} // namespace
