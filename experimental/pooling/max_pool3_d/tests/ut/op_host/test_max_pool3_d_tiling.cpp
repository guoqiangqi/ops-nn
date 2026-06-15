/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "../../../op_kernel/max_pool3_d_tiling_data.h"
#include "../../../op_kernel/max_pool3_d_tiling_key.h"

using namespace std;
using namespace ge;

namespace {
struct TilingExpect {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    size_t blockDim = 0;
    uint64_t totalOut = 0;
    uint64_t normalCoreOut = 0;
    int64_t outD = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    uint32_t dataFormat = 0;
    uint32_t outputLayout = 0;
    int64_t outputC1 = 1;
    int64_t outputC0 = 0;
    int64_t outputC0Block = 0;
};

class MaxPool3DTilingTest : public testing::Test {};

static void ExecuteTestCase(
    const gert::StorageShape& xShape, const gert::StorageShape& yShape, ge::DataType dtype,
    const vector<int64_t>& ksize, const vector<int64_t>& strides, const string& padding,
    const vector<int64_t>& pads, const vector<int64_t>& dilation, int64_t ceilMode, const string& dataFormat,
    const TilingExpect& expect)
{
    const string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
    })";

    map<string, string> socInfos;
    map<string, string> aiCoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aiCoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    struct MaxPool3DCompileInfo {};
    MaxPool3DCompileInfo compileInfo;

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs({
                               const_cast<char*>(compileInfoString.c_str()),
                               reinterpret_cast<void*>(&platformInfo),
                           })
                           .Outputs({&compileInfo})
                           .Build();
    auto* parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    auto* parsePlatformInfo = parseContext->GetPlatformInfo();
    ASSERT_NE(parsePlatformInfo, nullptr);
    ASSERT_TRUE(parsePlatformInfo->Init());
    parsePlatformInfo->SetPlatformRes("SoCInfo", socInfos);
    parsePlatformInfo->SetPlatformRes("AICoreSpec", aiCoreSpec);
    parsePlatformInfo->SetCoreNumByCoreType("AICore");
    parsePlatformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(opImpl->tiling_parse(parseContext), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(param, nullptr);
    ASSERT_NE(workspace, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3D")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({const_cast<gert::StorageShape*>(&xShape)})
                      .OutputShapes({const_cast<gert::StorageShape*>(&yShape)})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(ksize)},
                          {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(strides)},
                          {"padding", Ops::NN::AnyValue::CreateFrom<string>(padding)},
                          {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(pads)},
                          {"dilation", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(dilation)},
                          {"ceil_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(ceilMode)},
                          {"data_format", Ops::NN::AnyValue::CreateFrom<string>(dataFormat)}})
                      .TilingData(param.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    auto* tilingPlatformInfo = tilingContext->GetPlatformInfo();
    ASSERT_NE(tilingPlatformInfo, nullptr);
    tilingPlatformInfo->SetPlatformRes("SoCInfo", socInfos);
    tilingPlatformInfo->SetPlatformRes("AICoreSpec", aiCoreSpec);
    tilingPlatformInfo->SetCoreNumByCoreType("AICore");
    tilingPlatformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(opImpl->tiling(tilingContext), expect.status);
    if (expect.status != ge::GRAPH_SUCCESS) {
        return;
    }

    EXPECT_EQ(tilingContext->GetTilingKey(), expect.tilingKey);
    EXPECT_EQ(tilingContext->GetBlockDim(), expect.blockDim);

    auto* tilingData = tilingContext->GetTilingData<MaxPool3DTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->totalOut, expect.totalOut);
    EXPECT_EQ(tilingData->normalCoreOut, expect.normalCoreOut);
    EXPECT_EQ(tilingData->outD, expect.outD);
    EXPECT_EQ(tilingData->outH, expect.outH);
    EXPECT_EQ(tilingData->outW, expect.outW);
    EXPECT_EQ(tilingData->dataFormat, expect.dataFormat);
    EXPECT_EQ(tilingData->outputLayout, expect.outputLayout);
    EXPECT_EQ(tilingData->outputC1, expect.outputC1);
    EXPECT_EQ(tilingData->outputC0, expect.outputC0);
    EXPECT_EQ(tilingData->outputC0Block, expect.outputC0Block);

    size_t* workspaceSizes = tilingContext->GetWorkspaceSizes(1);
    ASSERT_NE(workspaceSizes, nullptr);
    EXPECT_EQ(workspaceSizes[0], static_cast<size_t>(511));
}

TEST_F(MaxPool3DTilingTest, NdhwcValidSuccess)
{
    gert::StorageShape xShape = {{1, 4, 5, 6, 3}, {1, 4, 5, 6, 3}};
    gert::StorageShape yShape = {{1, 2, 2, 3, 3}, {1, 2, 2, 3, 3}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT16,
        {2, 3, 2},
        {2, 2, 2},
        "VALID",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NDHWC",
        {ge::GRAPH_SUCCESS,
            static_cast<uint64_t>(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL)),
            2,
            36,
            24,
            2,
            2,
            3,
            0,
            0,
            1,
            0,
            0});
}

TEST_F(MaxPool3DTilingTest, NcdhwSameSuccess)
{
    gert::StorageShape xShape = {{2, 8, 5, 6, 7}, {2, 8, 5, 6, 7}};
    gert::StorageShape yShape = {{2, 8, 3, 3, 4}, {2, 8, 3, 3, 4}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT,
        {1, 1, 2, 3, 2},
        {1, 1, 2, 2, 2},
        "SAME",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1, 1, 1},
        0,
        "NCDHW",
        {ge::GRAPH_SUCCESS,
            static_cast<uint64_t>(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL)),
            39,
            576,
            15,
            3,
            3,
            4,
            1,
            0,
            1,
            0,
            0});
}

TEST_F(MaxPool3DTilingTest, NcdhwNdc1hwc0OutputSuccess)
{
    gert::StorageShape xShape = {{5, 11, 7, 3, 9}, {5, 11, 7, 3, 9}};
    gert::StorageShape yShape = {{5, 7, 1, 3, 9, 32}, {5, 7, 1, 3, 9, 32}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT,
        {1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1},
        "SAME",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NCDHW",
        {ge::GRAPH_SUCCESS,
            static_cast<uint64_t>(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL)),
            40,
            30240,
            756,
            7,
            3,
            9,
            1,
            1,
            1,
            32,
            16});
}

TEST_F(MaxPool3DTilingTest, NdhwcFloat32Ndc1hwc0OutputSuccess)
{
    gert::StorageShape xShape = {{5, 7, 3, 9, 11}, {5, 7, 3, 9, 11}};
    gert::StorageShape yShape = {{5, 7, 1, 3, 9, 32}, {5, 7, 1, 3, 9, 32}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT,
        {1, 1, 1},
        {1, 1, 1},
        "SAME",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NDHWC",
        {ge::GRAPH_SUCCESS,
            static_cast<uint64_t>(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL)),
            40,
            30240,
            756,
            7,
            3,
            9,
            0,
            1,
            1,
            32,
            16});
}

TEST_F(MaxPool3DTilingTest, NcdhwFloat16Ndc1hwc0C1TwoSuccess)
{
    gert::StorageShape xShape = {{7, 27, 25, 5, 13}, {7, 27, 25, 5, 13}};
    gert::StorageShape yShape = {{7, 25, 2, 5, 13, 16}, {7, 25, 2, 5, 13, 16}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT16,
        {1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1},
        "VALID",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NCDHW",
        {ge::GRAPH_SUCCESS,
            static_cast<uint64_t>(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL)),
            40,
            364000,
            9100,
            25,
            5,
            13,
            1,
            1,
            2,
            16,
            16});
}

TEST_F(MaxPool3DTilingTest, NdhwcFloat16Ndc1hwc0OutputSuccess)
{
    gert::StorageShape xShape = {{5, 7, 3, 9, 11}, {5, 7, 3, 9, 11}};
    gert::StorageShape yShape = {{5, 7, 1, 3, 9, 16}, {5, 7, 1, 3, 9, 16}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT16,
        {1, 1, 1},
        {1, 1, 1},
        "SAME",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NDHWC",
        {ge::GRAPH_SUCCESS,
            static_cast<uint64_t>(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL)),
            40,
            15120,
            378,
            7,
            3,
            9,
            0,
            1,
            1,
            16,
            16});
}

TEST_F(MaxPool3DTilingTest, NdhwcBf16CalculatedSuccess)
{
    gert::StorageShape xShape = {{1, 3, 3, 3, 2}, {1, 3, 3, 3, 2}};
    gert::StorageShape yShape = {{1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_BF16,
        {2, 2, 2},
        {2, 2, 2},
        "CALCULATED",
        {1, 0, 1, 0, 1, 0},
        {1, 1, 1},
        1,
        "NDHWC",
        {ge::GRAPH_SUCCESS,
            static_cast<uint64_t>(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL)),
            1,
            16,
            16,
            2,
            2,
            2,
            0,
            0,
            1,
            0,
            0});
}

TEST_F(MaxPool3DTilingTest, InvalidNdc1hwc0ChannelCoverFail)
{
    gert::StorageShape xShape = {{7, 27, 25, 5, 13}, {7, 27, 25, 5, 13}};
    gert::StorageShape yShape = {{7, 25, 1, 5, 13, 16}, {7, 25, 1, 5, 13, 16}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT16,
        {1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1},
        "VALID",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NCDHW",
        {ge::GRAPH_FAILED});
}

TEST_F(MaxPool3DTilingTest, InvalidNdc1hwc0SpatialShapeFail)
{
    gert::StorageShape xShape = {{5, 11, 7, 3, 9}, {5, 11, 7, 3, 9}};
    gert::StorageShape yShape = {{5, 7, 1, 4, 9, 32}, {5, 7, 1, 4, 9, 32}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT,
        {1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1},
        "SAME",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NCDHW",
        {ge::GRAPH_FAILED});
}

TEST_F(MaxPool3DTilingTest, InvalidFiveDimOutputBatchFail)
{
    gert::StorageShape xShape = {{2, 8, 5, 6, 7}, {2, 8, 5, 6, 7}};
    gert::StorageShape yShape = {{3, 8, 3, 3, 4}, {3, 8, 3, 3, 4}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT,
        {1, 1, 2, 3, 2},
        {1, 1, 2, 2, 2},
        "SAME",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1, 1, 1},
        0,
        "NCDHW",
        {ge::GRAPH_FAILED});
}

TEST_F(MaxPool3DTilingTest, InvalidFiveDimOutputChannelFail)
{
    gert::StorageShape xShape = {{2, 8, 5, 6, 7}, {2, 8, 5, 6, 7}};
    gert::StorageShape yShape = {{2, 9, 3, 3, 4}, {2, 9, 3, 3, 4}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_FLOAT,
        {1, 1, 2, 3, 2},
        {1, 1, 2, 2, 2},
        "SAME",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1, 1, 1},
        0,
        "NCDHW",
        {ge::GRAPH_FAILED});
}

TEST_F(MaxPool3DTilingTest, InvalidDtypeFail)
{
    gert::StorageShape xShape = {{1, 4, 5, 6, 3}, {1, 4, 5, 6, 3}};
    gert::StorageShape yShape = {{1, 2, 2, 3, 3}, {1, 2, 2, 3, 3}};
    ExecuteTestCase(xShape,
        yShape,
        ge::DT_DOUBLE,
        {2, 3, 2},
        {2, 2, 2},
        "VALID",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1},
        0,
        "NDHWC",
        {ge::GRAPH_FAILED, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0});
}
} // namespace
