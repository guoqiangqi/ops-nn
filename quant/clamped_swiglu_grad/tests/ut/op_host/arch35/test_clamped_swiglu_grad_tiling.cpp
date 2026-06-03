/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_faker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace optiling {
struct ClampedSwigluGradCompileInfo {};
} // namespace optiling

class ClampedSwigluGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ClampedSwigluGradTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ClampedSwigluGradTilingTest TearDown" << std::endl; }
};

static void ClampedSwigluGradTilingTestCase(
    std::initializer_list<int64_t> dyShape, std::initializer_list<int64_t> xShape, ge::DataType dyDtype,
    float clampValue, bool hasTopkWeight, bool hasAvailToken, ge::graphStatus expectedStatus)
{
    gert::StorageShape dyStorageShape = {dyShape, dyShape};
    gert::StorageShape xStorageShape = {xShape, xStorageShape};
    gert::StorageShape dxStorageShape = {xShape, xStorageShape};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("ClampedSwigluGrad");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ClampedSwigluGradCompileInfo compile_info;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ClampedSwigluGrad")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ClampedSwigluGrad")->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(1, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    int64_t inputNum = 2;
    int64_t outputNum = 1;
    std::vector<gert::StorageShape*> inputShapes = {&dyStorageShape, &xStorageShape};
    std::vector<gert::StorageShape*> outputShapes = {&dxStorageShape};

    auto holder_builder = gert::TilingContextFaker()
                              .SetOpType(op_type)
                              .NodeIoNum(inputNum, outputNum)
                              .IrInstanceNum({1, 1})
                              .InputShapes(inputShapes)
                              .OutputShapes(outputShapes)
                              .CompileInfo(&compile_info)
                              .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                              .NodeInputTd(0, dyDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, dyDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, dyDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({{"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(clampValue)}})
                              .TilingData(param.get())
                              .Workspace(ws_size);

    if (hasTopkWeight) {
        holder_builder.NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (hasAvailToken) {
        holder_builder.NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    }

    auto holder = holder_builder.Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), expectedStatus);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_no_options_001)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_FLOAT, 0.0f, false, false, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp16_no_options_002)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_FLOAT16, 0.0f, false, false, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_bf16_no_options_003)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_BF16, 0.0f, false, false, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_with_clamp_004)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_FLOAT, 3.0f, false, false, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_with_topk_weight_005)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_FLOAT, 0.0f, true, false, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_with_avail_token_006)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_FLOAT, 0.0f, false, true, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_with_all_options_007)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_FLOAT, 3.0f, true, true, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_large_H_008)
{
    ClampedSwigluGradTilingTestCase({4, 1024}, {4, 2048}, ge::DT_FLOAT, 0.0f, false, false, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_empty_tensor_009)
{
    ClampedSwigluGradTilingTestCase({0, 16}, {0, 32}, ge::DT_FLOAT, 0.0f, false, false, ge::GRAPH_SUCCESS);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_unsupported_dtype_010)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 32}, ge::DT_INT8, 0.0f, false, false, ge::GRAPH_FAILED);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_h_not_aligned_011)
{
    ClampedSwigluGradTilingTestCase({4, 17}, {4, 34}, ge::DT_FLOAT, 0.0f, false, false, ge::GRAPH_FAILED);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_h_too_small_012)
{
    ClampedSwigluGradTilingTestCase({4, 8}, {4, 16}, ge::DT_FLOAT, 0.0f, false, false, ge::GRAPH_FAILED);
}

TEST_F(ClampedSwigluGradTilingTest, test_tiling_fp32_x_dim1_not_2h_013)
{
    ClampedSwigluGradTilingTestCase({4, 16}, {4, 17}, ge::DT_FLOAT, 0.0f, false, false, ge::GRAPH_FAILED);
}