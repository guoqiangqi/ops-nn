/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/softplus_v2_tiling_data.h"

namespace SoftplusV2UT {

using namespace ge;
using namespace gert;
using namespace std;

struct SoftplusV2CompileInfo {};

class SoftplusV2TilingTest : public testing::Test {};

static ge::graphStatus RunTiling(gert::StorageShape& shape, ge::DataType dtype, float beta,
                                 SoftplusV2TilingData& outTiling, uint32_t& blockDim)
{
    const string compileInfoString = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    SoftplusV2CompileInfo compileInfo;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    gert::StorageShape outputShape = shape;
    const string opType = "SoftplusV2";
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr || param == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0f)}})
                      .TilingData(param.get())
                      .Workspace(workspace)
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", versionInfos);

    const ge::graphStatus status = opImpl->tiling(context);
    if (status == ge::GRAPH_SUCCESS) {
        const auto raw = context->GetRawTilingData();
        EXPECT_NE(raw, nullptr);
        if (raw != nullptr && raw->GetDataSize() >= sizeof(SoftplusV2TilingData)) {
            std::memcpy(&outTiling, raw->GetData(), sizeof(outTiling));
        }
        blockDim = context->GetBlockDim();
    }
    return status;
}

TEST_F(SoftplusV2TilingTest, ValidatesTailAndSixteenKbCorePolicy)
{
    gert::StorageShape shape = {{10001}, {10001}};
    SoftplusV2TilingData tiling{};
    uint32_t blockDim = 0;
    ASSERT_EQ(RunTiling(shape, ge::DT_FLOAT, 1.0f, tiling, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.totalLength, 10001);
    EXPECT_EQ(blockDim, 2U);
    EXPECT_EQ(tiling.blockFactor, 5001);
    EXPECT_EQ(tiling.tileLength % 64, 0);
}

TEST_F(SoftplusV2TilingTest, TinyNonzeroBetaIsNotTreatedAsZero)
{
    gert::StorageShape shape = {{65}, {65}};
    for (float beta : {1.0e-20f, -1.0e-20f}) {
        SoftplusV2TilingData tiling{};
        uint32_t blockDim = 0;
        ASSERT_EQ(RunTiling(shape, ge::DT_FLOAT, beta, tiling, blockDim), ge::GRAPH_SUCCESS);
        EXPECT_TRUE(std::isfinite(tiling.invBeta));
        EXPECT_EQ(std::signbit(tiling.invBeta), std::signbit(beta));
        EXPECT_FLOAT_EQ(tiling.invBeta, 1.0f / beta);
    }
}

TEST_F(SoftplusV2TilingTest, SignedZeroBetaPreservesInfinitySign)
{
    gert::StorageShape shape = {{1}, {1}};
    for (float beta : {0.0f, -0.0f}) {
        SoftplusV2TilingData tiling{};
        uint32_t blockDim = 0;
        ASSERT_EQ(RunTiling(shape, ge::DT_FLOAT, beta, tiling, blockDim), ge::GRAPH_SUCCESS);
        EXPECT_TRUE(std::isinf(tiling.invBeta));
        EXPECT_EQ(std::signbit(tiling.invBeta), std::signbit(beta));
    }
}

TEST_F(SoftplusV2TilingTest, RejectsRankNine)
{
    gert::StorageShape shape = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    SoftplusV2TilingData tiling{};
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTiling(shape, ge::DT_FLOAT, 1.0f, tiling, blockDim), ge::GRAPH_FAILED);
}

TEST_F(SoftplusV2TilingTest, RejectsNegativeDimension)
{
    gert::StorageShape shape = {{2, -1, 4}, {2, -1, 4}};
    SoftplusV2TilingData tiling{};
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTiling(shape, ge::DT_FLOAT, 1.0f, tiling, blockDim), ge::GRAPH_FAILED);
}

TEST_F(SoftplusV2TilingTest, RejectsShapeElementCountOverflow)
{
    gert::StorageShape shape = {{std::numeric_limits<int64_t>::max(), 2},
                                {std::numeric_limits<int64_t>::max(), 2}};
    SoftplusV2TilingData tiling{};
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTiling(shape, ge::DT_FLOAT, 1.0f, tiling, blockDim), ge::GRAPH_FAILED);
}

TEST_F(SoftplusV2TilingTest, RejectsUnsupportedDtype)
{
    gert::StorageShape shape = {{64}, {64}};
    SoftplusV2TilingData tiling{};
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTiling(shape, ge::DT_INT32, 1.0f, tiling, blockDim), ge::GRAPH_FAILED);
}

TEST_F(SoftplusV2TilingTest, EmptyTensorUsesOneCoreWithoutDivisionByZero)
{
    gert::StorageShape shape = {{0, 4}, {0, 4}};
    SoftplusV2TilingData tiling{};
    uint32_t blockDim = 0;
    ASSERT_EQ(RunTiling(shape, ge::DT_FLOAT, 1.0f, tiling, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.totalLength, 0);
    EXPECT_EQ(tiling.blockFactor, 0);
    EXPECT_EQ(blockDim, 1U);
}

} // namespace SoftplusV2UT
