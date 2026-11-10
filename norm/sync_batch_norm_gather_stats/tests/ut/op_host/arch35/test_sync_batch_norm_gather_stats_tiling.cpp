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
 * \file test_sync_batch_norm_backward_elemt_tiling.cpp
 * \brief
 */

#include "../../../../op_host/arch35/sync_batch_norm_gather_stats_tiling_arch35.h"
#include <gtest/gtest.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdio>
#include <string>
#include "log/log.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"

using namespace ge;
using namespace ut_util;
using namespace std;

class SyncBatchNormGatherStatsTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SyncBatchNormGatherStatsTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SyncBatchNormGatherStatsTiling TearDown" << std::endl; }
};

TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTiling5)
{
    gert::StorageShape total_sum_shape = {{16, 100}, {16, 100}};
    gert::StorageShape total_square_sum_shape = {{16, 100}, {16, 100}};
    gert::StorageShape sample_count_shape = {{16}, {16}};
    gert::StorageShape mean_shape = {{100}, {100}};
    gert::StorageShape var_shape = {{100}, {100}};
    gert::StorageShape batch_mean_shape = {{100}, {100}};
    gert::StorageShape batch_invstd_shape = {{100}, {100}};
    gert::StorageShape running_mean_update = {{100}, {100}};
    gert::StorageShape running_var_update = {{100}, {100}};
    ge::DataType dataType = ge::DT_FLOAT;
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTiling6)
{
    gert::StorageShape total_sum_shape = {{16, 10000}, {16, 10000}};
    gert::StorageShape total_square_sum_shape = {{16, 10000}, {16, 10000}};
    gert::StorageShape sample_count_shape = {{16}, {16}};
    gert::StorageShape mean_shape = {{10000}, {10000}};
    gert::StorageShape var_shape = {{10000}, {10000}};
    gert::StorageShape batch_mean_shape = {{10000}, {10000}};
    gert::StorageShape batch_invstd_shape = {{10000}, {10000}};
    gert::StorageShape running_mean_update = {{10000}, {10000}};
    gert::StorageShape running_var_update = {{10000}, {10000}};
    ge::DataType dataType = ge::DT_FLOAT;
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTiling7)
{
    gert::StorageShape total_sum_shape = {{16, 100}, {16, 100}};
    gert::StorageShape total_square_sum_shape = {{16, 100}, {16, 100}};
    gert::StorageShape sample_count_shape = {{16}, {16}};
    gert::StorageShape mean_shape = {{100}, {100}};
    gert::StorageShape var_shape = {{100}, {100}};
    gert::StorageShape batch_mean_shape = {{100}, {100}};
    gert::StorageShape batch_invstd_shape = {{100}, {100}};
    gert::StorageShape running_mean_update = {{100}, {100}};
    gert::StorageShape running_var_update = {{100}, {100}};
    ge::DataType dataType = ge::DT_FLOAT16;
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTiling8)
{
    gert::StorageShape total_sum_shape = {{16, 10000}, {16, 10000}};
    gert::StorageShape total_square_sum_shape = {{16, 10000}, {16, 10000}};
    gert::StorageShape sample_count_shape = {{16}, {16}};
    gert::StorageShape mean_shape = {{10000}, {10000}};
    gert::StorageShape var_shape = {{10000}, {10000}};
    gert::StorageShape batch_mean_shape = {{10000}, {10000}};
    gert::StorageShape batch_invstd_shape = {{10000}, {10000}};
    gert::StorageShape running_mean_update = {{10000}, {10000}};
    gert::StorageShape running_var_update = {{10000}, {10000}};
    ge::DataType dataType = ge::DT_FLOAT16;
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTiling9)
{
    gert::StorageShape total_sum_shape = {{5089, 1678}, {5089, 1678}};
    gert::StorageShape total_square_sum_shape = {{5089, 1678}, {5089, 1678}};
    gert::StorageShape sample_count_shape = {{5089}, {5089}};
    gert::StorageShape mean_shape = {{1678}, {1678}};
    gert::StorageShape var_shape = {{1678}, {1678}};
    gert::StorageShape batch_mean_shape = {{1678}, {1678}};
    gert::StorageShape batch_invstd_shape = {{1678}, {1678}};
    gert::StorageShape running_mean_update = {{1678}, {1678}};
    gert::StorageShape running_var_update = {{1678}, {1678}};
    ge::DataType dataType = ge::DT_FLOAT16;
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

// N==0：tiling 应成功并路由到空模板 tilingKey(30001)
TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTilingNEmpty)
{
    gert::StorageShape total_sum_shape = {{0, 100}, {0, 100}};
    gert::StorageShape total_square_sum_shape = {{0, 100}, {0, 100}};
    gert::StorageShape sample_count_shape = {{0}, {0}};
    gert::StorageShape mean_shape = {{100}, {100}};
    gert::StorageShape var_shape = {{100}, {100}};
    gert::StorageShape batch_mean_shape = {{100}, {100}};
    gert::StorageShape batch_invstd_shape = {{100}, {100}};
    gert::StorageShape running_mean_update = {{100}, {100}};
    gert::StorageShape running_var_update = {{100}, {100}};
    ge::DataType dataType = ge::DT_FLOAT;
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), static_cast<uint64_t>(30001));
}

// 空模板 tiling 结构镜像，与 op_host/arch35 tiling 头文件定义保持一致
#pragma pack(push, 8)
struct NEmptyTilingDataForUt {
    float momentum;
    int64_t blockFormer;
    int64_t ubFormer;
    int64_t ubLoopOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubTailOfTailBlock;
};
#pragma pack(pop)

// 空模板 tiling 不变量校验：覆盖完备、循环有效、UB 预算
static void RunNEmptyTilingInvariantCheck(ge::DataType dataType, int64_t cLen, uint64_t ubSize, int64_t coreNum,
                                          NEmptyTilingDataForUt* tdOut = nullptr, int64_t* blockDimOut = nullptr)
{
    gert::StorageShape total_sum_shape = {{0, cLen}, {0, cLen}};
    gert::StorageShape total_square_sum_shape = {{0, cLen}, {0, cLen}};
    gert::StorageShape sample_count_shape = {{0}, {0}};
    gert::StorageShape mean_shape = {{cLen}, {cLen}};
    gert::StorageShape var_shape = {{cLen}, {cLen}};
    gert::StorageShape batch_mean_shape = {{cLen}, {cLen}};
    gert::StorageShape batch_invstd_shape = {{cLen}, {cLen}};
    gert::StorageShape running_mean_update = {{cLen}, {cLen}};
    gert::StorageShape running_var_update = {{cLen}, {cLen}};
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    std::string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": )" +
                                      std::to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": )" +
                                      std::to_string(coreNum) + R"(, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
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
    auto ws_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_size_holer.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.1f)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling_context->GetTilingKey(), static_cast<uint64_t>(30001));

    auto rawTilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_EQ(rawTilingData->GetDataSize(), sizeof(NEmptyTilingDataForUt));
    const NEmptyTilingDataForUt* td = reinterpret_cast<const NEmptyTilingDataForUt*>(rawTilingData->GetData());

    // 覆盖完备性：former 块 + 尾块元素数之和 == C
    const int64_t blockDim = static_cast<int64_t>(tiling_context->GetBlockDim());
    ASSERT_GE(blockDim, 1);
    ASSERT_GE(td->blockFormer, 1);
    ASSERT_GE(td->ubFormer, 1);
    ASSERT_GE(td->ubLoopOfFormerBlock, 1);
    ASSERT_GE(td->ubLoopOfTailBlock, 1);
    ASSERT_GE(td->ubTailOfFormerBlock, 1);
    ASSERT_GE(td->ubTailOfTailBlock, 1);
    ASSERT_LE(td->ubTailOfFormerBlock, td->ubFormer);
    ASSERT_LE(td->ubTailOfTailBlock, td->ubFormer);
    const int64_t formerSize = (td->ubLoopOfFormerBlock - 1) * td->ubFormer + td->ubTailOfFormerBlock;
    ASSERT_EQ(formerSize, td->blockFormer);
    const int64_t tailSize = (td->ubLoopOfTailBlock - 1) * td->ubFormer + td->ubTailOfTailBlock;
    ASSERT_EQ((blockDim - 1) * td->blockFormer + tailSize, cLen);

    // UB 预算：ubFormer * bits/元素 <= ubSize*8（双队列 4 个 T 级 slot）
    const int64_t dtypeBits = (dataType == ge::DT_FLOAT) ? 32 : 16;
    const int64_t divisorBits = 4 * dtypeBits;
    ASSERT_LE(static_cast<uint64_t>(td->ubFormer) * static_cast<uint64_t>(divisorBits), ubSize * 8ULL);
    ASSERT_FLOAT_EQ(td->momentum, 0.1f);
    if (tdOut != nullptr) {
        *tdOut = *td;
    }
    if (blockDimOut != nullptr) {
        *blockDimOut = blockDim;
    }
}

// tiling 不变量：C 覆盖单块/多块/多循环/核数饱和/极值，fp32/bf16 双 dtype
TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTilingNEmptyInvariants)
{
    const int64_t cLens[] = {1,    2,    3,    7,    8,     16,    31,    32,    64,    100,   128,    255,    256,
                             1000, 2048, 4096, 8192, 16000, 16384, 20480, 32768, 65536, 99999, 100000, 1000000};
    for (int64_t cLen : cLens) {
        RunNEmptyTilingInvariantCheck(ge::DT_FLOAT, cLen, 245760, 64);
        RunNEmptyTilingInvariantCheck(ge::DT_BF16, cLen, 245760, 64);
    }
}

// 切分精确值用例：典型 C 的切分结果钉进 CI，防止切分算法漂移
TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTilingNEmptyExactValues)
{
    auto check = [](ge::DataType dataType, int64_t cLen, int64_t expBlockDim, int64_t expBlockFormer,
                    int64_t expUbFormer, int64_t expLoopF, int64_t expLoopT, int64_t expTailF, int64_t expTailT) {
        NEmptyTilingDataForUt td;
        int64_t blockDim = 0;
        RunNEmptyTilingInvariantCheck(dataType, cLen, 245760, 64, &td, &blockDim);
        EXPECT_EQ(blockDim, expBlockDim);
        EXPECT_EQ(td.blockFormer, expBlockFormer);
        EXPECT_EQ(td.ubFormer, expUbFormer);
        EXPECT_EQ(td.ubLoopOfFormerBlock, expLoopF);
        EXPECT_EQ(td.ubLoopOfTailBlock, expLoopT);
        EXPECT_EQ(td.ubTailOfFormerBlock, expTailF);
        EXPECT_EQ(td.ubTailOfTailBlock, expTailT);
    };
    // fp32：UB 因子 245760*8/128=15360
    check(ge::DT_FLOAT, 1, 1, 512, 15360, 1, 1, 512, 1);            // 4KB 闸门下单核
    check(ge::DT_FLOAT, 1000, 1, 1024, 15360, 1, 1, 1024, 1000);    // 闸门临界（4KB）单核
    check(ge::DT_FLOAT, 32768, 32, 1024, 15360, 1, 1, 1024, 1024);  // 闸门压至半数核
    check(ge::DT_FLOAT, 100000, 49, 2048, 15360, 1, 1, 2048, 1696); // 核数饱和后 512 量子升档
    check(ge::DT_FLOAT, 1000000, 64, 15872, 15360, 2, 1, 512, 64);  // 饱和 + 多循环
    // bf16：UB 因子 245760*8/64=30720
    check(ge::DT_BF16, 20480, 10, 2048, 30720, 1, 1, 2048, 2048);   // 闸门整除点
    check(ge::DT_BF16, 1000000, 64, 15872, 30720, 1, 1, 15872, 64); // 饱和（15872<=30720 单循环）
}

TEST_F(SyncBatchNormGatherStatsTiling, SyncBatchNormGatherStatsTiling10)
{
    gert::StorageShape total_sum_shape = {{5089, 1678}, {5089, 1678}};
    gert::StorageShape total_square_sum_shape = {{5089, 1678}, {5089, 1678}};
    gert::StorageShape sample_count_shape = {{5089}, {5089}};
    gert::StorageShape mean_shape = {{1678}, {1678}};
    gert::StorageShape var_shape = {{1678}, {1678}};
    gert::StorageShape batch_mean_shape = {{1678}, {1678}};
    gert::StorageShape batch_invstd_shape = {{1678}, {1678}};
    gert::StorageShape running_mean_update = {{1678}, {1678}};
    gert::StorageShape running_var_update = {{1678}, {1678}};
    ge::DataType dataType = ge::DT_FLOAT;
    ge::DataType countType = ge::DT_INT32;
    ge::Format dataFormat = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, dataFormat, dataFormat)
                      .NodeInputTd(1, dataType, dataFormat, dataFormat)
                      .NodeInputTd(2, countType, dataFormat, dataFormat)
                      .NodeInputTd(3, dataType, dataFormat, dataFormat)
                      .NodeInputTd(4, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(0, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(1, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(2, dataType, dataFormat, dataFormat)
                      .NodeOutputTd(3, dataType, dataFormat, dataFormat)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
