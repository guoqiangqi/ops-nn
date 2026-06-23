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
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/acts_ulq_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class ActsUlqTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ActsUlqTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ActsUlqTilingTest TearDown" << std::endl;
    }
};

static void RunTilingParse(
    const std::string& compile_info_string,
    optiling::ActsUlqCompileInfo& compile_info,
    fe::PlatFormInfos& platform_info,
    std::map<std::string, std::string>& soc_infos,
    std::map<std::string, std::string>& aicore_spec,
    std::map<std::string, std::string>& intrinsics,
    std::map<std::string, std::string>& soc_version_infos)
{
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(3, 4)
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
}

static gert::TilingContextHolder BuildTilingContext(
    const std::string& op_type,
    std::vector<gert::StorageShape*>& input_shapes,
    std::vector<gert::StorageShape*>& output_shapes,
    optiling::ActsUlqCompileInfo& compile_info,
    fe::PlatFormInfos& platform_info,
    gert::TilingData* tiling_data,
    gert::ContinuousVector* ws_size,
    ge::DataType dtype,
    bool fixed_min,
    int64_t num_bits)
{
    return gert::TilingContextFaker()
        .SetOpType(op_type)
        .NodeIoNum(input_shapes.size(), output_shapes.size())
        .IrInstanceNum({1})
        .InputShapes(input_shapes)
        .OutputShapes(output_shapes)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .TilingData(tiling_data)
        .Workspace(ws_size)
        .NodeAttrs({
            {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(fixed_min)},
            {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(num_bits)}
        })
        .Build();
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp32_1d_fixedTrue_001)
{
    gert::StorageShape data_shape = {{128}, {128}};
    gert::StorageShape clamp_shape = {{1}, {1}};
    gert::StorageShape out_shape = {{128}, {128}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&data_shape, &clamp_shape, &clamp_shape};
    std::vector<gert::StorageShape*> output_shapes = {&out_shape, &out_shape, &out_shape, &out_shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT, true, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp16_2d_fixedFalse_002)
{
    gert::StorageShape data_shape = {{4, 8}, {4, 8}};
    gert::StorageShape clamp_shape = {{1}, {1}};
    gert::StorageShape out_shape = {{4, 8}, {4, 8}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&data_shape, &clamp_shape, &clamp_shape};
    std::vector<gert::StorageShape*> output_shapes = {&out_shape, &out_shape, &out_shape, &out_shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT16, false, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp32_3d_broadcast_003)
{
    gert::StorageShape data_shape = {{2, 4, 8}, {2, 4, 8}};
    gert::StorageShape clamp_min_shape = {{1, 1, 8}, {1, 1, 8}};
    gert::StorageShape clamp_max_shape = {{1, 1, 8}, {1, 1, 8}};
    gert::StorageShape out_shape = {{2, 4, 8}, {2, 4, 8}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&data_shape, &clamp_min_shape, &clamp_max_shape};
    std::vector<gert::StorageShape*> output_shapes = {&out_shape, &out_shape, &out_shape, &out_shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT, true, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp16_4d_004)
{
    gert::StorageShape shape = {{2, 3, 4, 8}, {2, 3, 4, 8}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&shape, &shape, &shape};
    std::vector<gert::StorageShape*> output_shapes = {&shape, &shape, &shape, &shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT16, false, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp32_scalar_005)
{
    gert::StorageShape shape = {{}, {}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&shape, &shape, &shape};
    std::vector<gert::StorageShape*> output_shapes = {&shape, &shape, &shape, &shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT, true, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp32_large_shape_006)
{
    gert::StorageShape data_shape = {{64, 1024, 256}, {64, 1024, 256}};
    gert::StorageShape clamp_shape = {{1}, {1}};
    gert::StorageShape out_shape = {{64, 1024, 256}, {64, 1024, 256}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&data_shape, &clamp_shape, &clamp_shape};
    std::vector<gert::StorageShape*> output_shapes = {&out_shape, &out_shape, &out_shape, &out_shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT, false, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp16_5d_007)
{
    gert::StorageShape shape = {{2, 2, 3, 4, 2}, {2, 2, 3, 4, 2}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&shape, &shape, &shape};
    std::vector<gert::StorageShape*> output_shapes = {&shape, &shape, &shape, &shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT16, true, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp32_8d_rank8_008)
{
    gert::StorageShape shape = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&shape, &shape, &shape};
    std::vector<gert::StorageShape*> output_shapes = {&shape, &shape, &shape, &shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT, false, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp32_broadcast_multi_009)
{
    gert::StorageShape data_shape = {{2, 4, 8}, {2, 4, 8}};
    gert::StorageShape clamp_min_shape = {{4, 1}, {4, 1}};
    gert::StorageShape clamp_max_shape = {{1, 8}, {1, 8}};
    gert::StorageShape out_shape = {{2, 4, 8}, {2, 4, 8}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&data_shape, &clamp_min_shape, &clamp_max_shape};
    std::vector<gert::StorageShape*> output_shapes = {&out_shape, &out_shape, &out_shape, &out_shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT, true, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}

TEST_F(ActsUlqTilingTest, test_acts_ulq_tiling_fp16_6d_010)
{
    gert::StorageShape shape = {{2, 2, 2, 3, 2, 2}, {2, 2, 2, 3, 2, 2}};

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
    std::string op_type("ActsUlq");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ActsUlqCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ActsUlq")->tiling_parse;

    RunTilingParse(compile_info_string, compile_info, platform_info, soc_infos, aicore_spec, intrinsics, soc_version_infos);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::StorageShape*> input_shapes = {&shape, &shape, &shape};
    std::vector<gert::StorageShape*> output_shapes = {&shape, &shape, &shape, &shape};

    auto holder = BuildTilingContext(op_type, input_shapes, output_shapes, compile_info,
        platform_info, param.get(), ws_size, ge::DT_FLOAT16, false, 8);
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_GT(tiling_key, 0);
}
