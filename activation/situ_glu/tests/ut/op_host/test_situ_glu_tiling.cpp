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
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "../../../op_host/situ_glu_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "error_util.h"

using namespace std;
using namespace ge;

class SituGluTilingUT : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SituGluTilingUT SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SituGluTilingUT TearDown" << std::endl; }
};

static void ExecuteTestCase(ge::DataType xDtype, gert::StorageShape xShape, gert::StorageShape yShape, int64_t dim,
                            float beta, float linear_beta, bool activate_left,
                            ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 40, "socVersion": "Ascend910B"}
                            })";
    std::map<std::string, std::string> soc_version = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}};
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::SituGluCompileInfo compile_info{};
    std::string op_type("SituGlu");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(dim)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)},
                                  {"linear_beta", Ops::NN::AnyValue::CreateFrom<float>(linear_beta)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(activate_left)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), status);
    if (status == ge::GRAPH_SUCCESS) {
        ASSERT_EQ(tiling_context->GetTilingKey(), 1);
    }
}

TEST_F(SituGluTilingUT, test_SituGlu_fp16_3d)
{
    gert::StorageShape xShape = {{8, 128, 4096}, {8, 128, 4096}};
    gert::StorageShape yShape = {{8, 128, 2048}, {8, 128, 2048}};
    ExecuteTestCase(ge::DT_FLOAT16, xShape, yShape, -1, 1.0f, 0.0f, true, ge::GRAPH_SUCCESS);
}

TEST_F(SituGluTilingUT, test_SituGlu_fp32_2d)
{
    gert::StorageShape xShape = {{4096, 4096}, {4096, 4096}};
    gert::StorageShape yShape = {{4096, 2048}, {4096, 2048}};
    ExecuteTestCase(ge::DT_FLOAT, xShape, yShape, -1, 1.0f, 0.0f, true, ge::GRAPH_SUCCESS);
}

TEST_F(SituGluTilingUT, test_SituGlu_bf16_2d)
{
    gert::StorageShape xShape = {{16, 6}, {16, 6}};
    gert::StorageShape yShape = {{16, 3}, {16, 3}};
    ExecuteTestCase(ge::DT_BF16, xShape, yShape, -1, 1.0f, 0.0f, true, ge::GRAPH_SUCCESS);
}

TEST_F(SituGluTilingUT, test_SituGlu_illegal_odd_dim)
{
    gert::StorageShape xShape = {{8, 128, 4095}, {8, 128, 4095}};
    gert::StorageShape yShape = {{8, 128, 2048}, {8, 128, 2048}};
    ExecuteTestCase(ge::DT_FLOAT16, xShape, yShape, -1, 1.0f, 0.0f, true, ge::GRAPH_FAILED);
}

TEST_F(SituGluTilingUT, test_SituGlu_illegal_y_shape)
{
    gert::StorageShape xShape = {{8, 128, 4096}, {8, 128, 4096}};
    gert::StorageShape yShape = {{8, 128, 4096}, {8, 128, 4096}};
    ExecuteTestCase(ge::DT_FLOAT16, xShape, yShape, -1, 1.0f, 0.0f, true, ge::GRAPH_FAILED);
}

TEST_F(SituGluTilingUT, test_SituGlu_illegal_dim_out_of_range)
{
    gert::StorageShape xShape = {{4, 4}, {4, 4}};
    gert::StorageShape yShape = {{4, 2}, {4, 2}};
    ExecuteTestCase(ge::DT_FLOAT16, xShape, yShape, 2, 1.0f, 0.0f, true, ge::GRAPH_FAILED);
}
