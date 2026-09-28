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
#include <cstring>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include "tiling_context_faker.h"
#include "tiling_parse_context_faker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../../../op_kernel/arch35/celu_tiling_data.h"

using namespace ut_util;

namespace optiling {
struct CeluCompileInfo {};
} // namespace optiling

namespace {
constexpr uint64_t FAKE_UB_SIZE = 245760;
constexpr int64_t FAKE_CORE_NUM = 64;

std::string BuildCompileInfoString()
{
    return R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": )" +
           std::to_string(FAKE_UB_SIZE) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": )" +
           std::to_string(FAKE_CORE_NUM) + R"(
      }
    })";
}

void CeluTilingTestCase(std::initializer_list<int64_t> inputShape, std::initializer_list<int64_t> outputShape,
                        ge::DataType dtype, float alpha1, float alpha2, float alpha3, ge::graphStatus expectedStatus,
                        uint32_t expectedBlockDim = 0, int64_t expectedTotalNum = 0, int64_t expectedBlockFactor = 0)
{
    gert::StorageShape input = {inputShape, inputShape};
    gert::StorageShape output = {outputShape, outputShape};

    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    const std::string compileInfoString = BuildCompileInfoString();

    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::CeluCompileInfo compileInfo;

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Celu")->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Celu")->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(1, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Celu")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&input})
                      .OutputShapes({&output})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .NodeAttrs({{"alpha1", Ops::NN::AnyValue::CreateFrom<float>(alpha1)},
                                  {"alpha2", Ops::NN::AnyValue::CreateFrom<float>(alpha2)},
                                  {"alpha3", Ops::NN::AnyValue::CreateFrom<float>(alpha3)}})
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tilingFunc(tilingContext), expectedStatus);
    if (expectedStatus != ge::GRAPH_SUCCESS) {
        return;
    }

    EXPECT_EQ(tilingContext->GetBlockDim(), expectedBlockDim);
    auto* rawTilingData = tilingContext->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(CeluTilingData));
    CeluTilingData actualTiling{};
    std::memcpy(&actualTiling, rawTilingData->GetData(), sizeof(actualTiling));
    EXPECT_EQ(actualTiling.totalNum, expectedTotalNum);
    EXPECT_EQ(actualTiling.blockFactor, expectedBlockFactor);
    if (expectedTotalNum != 0) {
        EXPECT_EQ(actualTiling.alpha1, alpha1);
        EXPECT_EQ(actualTiling.alpha2, alpha2);
        EXPECT_EQ(actualTiling.alpha3, alpha3);
    }
    if (expectedTotalNum == 0) {
        EXPECT_EQ(actualTiling.ubFactor, 0);
    } else {
        EXPECT_GT(actualTiling.ubFactor, 0);
    }
}
} // namespace

class CeluTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(CeluTilingTest, test_tiling_fp32_001)
{
    CeluTilingTestCase({10, 10}, {10, 10}, ge::DT_FLOAT, 1.0f, 1.0f, 1.0f, ge::GRAPH_SUCCESS, 50, 100, 2);
}

TEST_F(CeluTilingTest, test_tiling_fp16_002)
{
    CeluTilingTestCase({64, 64}, {64, 64}, ge::DT_FLOAT16, 1.0f, 2.0f, 1.0f, ge::GRAPH_SUCCESS, 64, 4096, 64);
}

TEST_F(CeluTilingTest, test_tiling_scalar_003)
{
    CeluTilingTestCase({}, {}, ge::DT_FLOAT, 1.0f, 1.0f, 1.0f, ge::GRAPH_SUCCESS, 1, 1, 1);
}

TEST_F(CeluTilingTest, test_tiling_empty_004)
{
    CeluTilingTestCase({0, 3, 4}, {0, 3, 4}, ge::DT_FLOAT, 1.0f, 1.0f, 1.0f, ge::GRAPH_SUCCESS, 1, 0, 0);
}

TEST_F(CeluTilingTest, test_tiling_alpha2_zero_rejected)
{
    CeluTilingTestCase({8, 8}, {8, 8}, ge::DT_FLOAT, 1.0f, 0.0f, 1.0f, ge::GRAPH_FAILED);
}

TEST_F(CeluTilingTest, test_tiling_alpha2_negative_rejected)
{
    CeluTilingTestCase({8, 8}, {8, 8}, ge::DT_FLOAT, 1.0f, -1.0f, 1.0f, ge::GRAPH_FAILED);
}

TEST_F(CeluTilingTest, test_tiling_alpha2_nan_rejected)
{
    CeluTilingTestCase({8, 8}, {8, 8}, ge::DT_FLOAT, 1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f,
                       ge::GRAPH_FAILED);
}

TEST_F(CeluTilingTest, test_tiling_unsupported_dtype_rejected)
{
    CeluTilingTestCase({8, 8}, {8, 8}, ge::DT_INT32, 1.0f, 1.0f, 1.0f, ge::GRAPH_FAILED);
}

TEST_F(CeluTilingTest, test_tiling_rank_exceeds_limit_rejected)
{
    CeluTilingTestCase({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 9}, ge::DT_FLOAT, 1.0f, 1.0f, 1.0f,
                       ge::GRAPH_FAILED);
}

TEST_F(CeluTilingTest, test_tiling_shape_size_mismatch_rejected)
{
    CeluTilingTestCase({8, 8}, {8, 9}, ge::DT_FLOAT, 1.0f, 1.0f, 1.0f, ge::GRAPH_FAILED);
}
