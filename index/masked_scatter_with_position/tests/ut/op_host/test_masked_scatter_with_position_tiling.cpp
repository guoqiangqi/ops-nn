/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "../../../op_host/masked_scatter_with_position_tiling.h"

#include <vector>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

class MaskedScatterWithPositionTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaskedScatterWithPosition SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaskedScatterWithPosition TearDown" << std::endl; }
};

TEST_F(MaskedScatterWithPositionTiling, masked_scatter_with_position_tiling_100)
{
    std::string op_type("MaskedScatterWithPosition");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedScatterWithPositionCompileInfo {
        int64_t totalCoreNum = 0;
        uint64_t ubSize = 0;
    } compile_info;
    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(4, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape position_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x_shape, &mask_shape, &position_shape, &updates_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 100);
}

TEST_F(MaskedScatterWithPositionTiling, masked_scatter_with_position_tiling_200)
{
    std::string op_type("MaskedScatterWithPosition");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedScatterWithPositionCompileInfo {
        int64_t totalCoreNum = 0;
        uint64_t ubSize = 0;
    } compile_info;
    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(4, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{64, 32, 1, 1}, {64, 32, 1, 1}};
    gert::StorageShape position_shape = {{64, 32, 1, 1}, {64, 32, 1, 1}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x_shape, &mask_shape, &position_shape, &updates_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 200);
}

TEST_F(MaskedScatterWithPositionTiling, masked_scatter_with_position_tiling_101)
{
    std::string op_type("MaskedScatterWithPosition");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedScatterWithPositionCompileInfo {
        int64_t totalCoreNum = 0;
        uint64_t ubSize = 0;
    } compile_info;
    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(4, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x_shape = {{65536, 65538}, {65536, 65538}};
    gert::StorageShape mask_shape = {{1, 65538}, {1, 65538}};
    gert::StorageShape position_shape = {{1, 65538}, {1, 65538}};
    gert::StorageShape updates_shape = {{65536, 65538}, {65536, 65538}};
    gert::StorageShape out_shape = {{65536, 65538}, {65536, 65538}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x_shape, &mask_shape, &position_shape, &updates_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 101);
}

TEST_F(MaskedScatterWithPositionTiling, masked_scatter_with_position_tiling_201)
{
    std::string op_type("MaskedScatterWithPosition");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedScatterWithPositionCompileInfo {
        int64_t totalCoreNum = 0;
        uint64_t ubSize = 0;
    } compile_info;
    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(4, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x_shape = {{65536, 65538}, {65536, 65538}};
    gert::StorageShape mask_shape = {{65536, 1}, {65536, 1}};
    gert::StorageShape position_shape = {{65536, 1}, {65536, 1}};
    gert::StorageShape updates_shape = {{65536, 65538}, {65536, 65538}};
    gert::StorageShape out_shape = {{65536, 65538}, {65536, 65538}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x_shape, &mask_shape, &position_shape, &updates_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 201);
}

static ge::graphStatus RunMaskedScatterWithPositionTilingFailureTest(
    gert::StorageShape x_shape, gert::StorageShape mask_shape, gert::StorageShape position_shape,
    gert::StorageShape updates_shape, gert::StorageShape out_shape, ge::DataType x_dtype, ge::DataType mask_dtype,
    ge::DataType position_dtype, ge::DataType updates_dtype, ge::DataType out_dtype)
{
    std::string op_type("MaskedScatterWithPosition");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                        "Intrinsic_fix_pipe_l0c2out": false,
                                                        "Intrinsic_data_move_l12ub": true,
                                                        "Intrinsic_data_move_l0c2ub": true,
                                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                                        "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                        "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct MaskedScatterWithPositionCompileInfo {
        int64_t totalCoreNum = 0;
        uint64_t ubSize = 0;
    } compile_info;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(4, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>());

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x_shape, &mask_shape, &position_shape, &updates_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, mask_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, position_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, updates_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, out_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    return tiling_func(tiling_context);
}

// ======================== Failure Cases: DataType ========================

TEST_F(MaskedScatterWithPositionTiling, fail_x_unsupported_dtype)
{
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape position_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_STRING, ge::DT_BOOL, ge::DT_INT64,
            ge::DT_STRING, ge::DT_STRING),
        ge::GRAPH_FAILED);
}

TEST_F(MaskedScatterWithPositionTiling, fail_mask_not_bool_dtype)
{
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape position_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT64,
            ge::DT_FLOAT, ge::DT_FLOAT),
        ge::GRAPH_FAILED);
}

TEST_F(MaskedScatterWithPositionTiling, fail_position_not_int64_dtype)
{
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape position_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_FLOAT, ge::DT_BOOL, ge::DT_INT32,
            ge::DT_FLOAT, ge::DT_FLOAT),
        ge::GRAPH_FAILED);
}

TEST_F(MaskedScatterWithPositionTiling, fail_x_updates_dtype_mismatch)
{
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape position_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_FLOAT, ge::DT_BOOL, ge::DT_INT64,
            ge::DT_FLOAT16, ge::DT_FLOAT),
        ge::GRAPH_FAILED);
}

// ======================== Failure Cases: Shape ========================

TEST_F(MaskedScatterWithPositionTiling, fail_position_mask_shape_not_equal)
{
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape position_shape = {{1, 1, 16, 512}, {1, 1, 16, 512}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_FLOAT, ge::DT_BOOL, ge::DT_INT64,
            ge::DT_FLOAT, ge::DT_FLOAT),
        ge::GRAPH_FAILED);
}

TEST_F(MaskedScatterWithPositionTiling, fail_mask_dim_greater_than_x_dim)
{
    gert::StorageShape x_shape = {{64, 32}, {64, 32}};
    gert::StorageShape mask_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape position_shape = {{1, 1, 16, 1024}, {1, 1, 16, 1024}};
    gert::StorageShape updates_shape = {{64, 32}, {64, 32}};
    gert::StorageShape out_shape = {{64, 32}, {64, 32}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_FLOAT, ge::DT_BOOL, ge::DT_INT64,
            ge::DT_FLOAT, ge::DT_FLOAT),
        ge::GRAPH_FAILED);
}

TEST_F(MaskedScatterWithPositionTiling, fail_mask_shape_0d)
{
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{}, {}};
    gert::StorageShape position_shape = {{}, {}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_FLOAT, ge::DT_BOOL, ge::DT_INT64,
            ge::DT_FLOAT, ge::DT_FLOAT),
        ge::GRAPH_FAILED);
}

TEST_F(MaskedScatterWithPositionTiling, fail_x_mask_shape_incompatible)
{
    gert::StorageShape x_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape mask_shape = {{32, 64, 8, 512}, {32, 64, 8, 512}};
    gert::StorageShape position_shape = {{32, 64, 8, 512}, {32, 64, 8, 512}};
    gert::StorageShape updates_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    gert::StorageShape out_shape = {{64, 32, 16, 1024}, {64, 32, 16, 1024}};
    EXPECT_EQ(
        RunMaskedScatterWithPositionTilingFailureTest(
            x_shape, mask_shape, position_shape, updates_shape, out_shape, ge::DT_FLOAT, ge::DT_BOOL, ge::DT_INT64,
            ge::DT_FLOAT, ge::DT_FLOAT),
        ge::GRAPH_FAILED);
}