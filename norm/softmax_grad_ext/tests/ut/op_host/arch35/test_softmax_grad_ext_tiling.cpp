// /**
//  * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */

// /*!
//  * \file test_softmax_grad_ext_tiling.cpp
//  * \brief
//  */

// #include <iostream>
// #include <fstream>
// #include <vector>
// #include <gtest/gtest.h>
// #include "op_log.h"
// #include "register/op_tiling_registry.h"
// #include "test_common.h"
// #include "pad_ops.h"
// #include "array_ops.h"
// #include "common/utils/ut_op_util.h"
// #include "op_tiling/op_tiling_util.h"
// #include "common_unittest.h"
// #include "../../../op_host/arch35/softmax_grad_ext_tiling.h"
// #include "kernel_run_context_facker.h"
// #include "test_cube_util.h"
// #include "experiment_ops.h"
// #include "exe_graph/runtime/storage_format.h"
// #include "exe_graph/runtime/storage_shape.h"

// using namespace ut_util;
// using namespace std;
// using namespace ge;

// class SoftmaxGradExtTiling : public testing::Test {
// protected:
//     static void SetUpTestCase()
//     {
//         setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", true);
//         setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true);
//         std::cout << " SoftmaxGradExtTiling SetUp" << std::endl;
//     }

//     static void TearDownTestCase()
//     {
//         setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "0", true);
//         setenv("ASCEND_GLOBAL_LOG_LEVEL", "1", true);
//         std::cout << " SoftmaxGradExtTiling TearDown" << std::endl;
//     }
// };

// TEST_F(SoftmaxGradExtTiling, softmax_grad_ext_float32_ar_base)
// {
//     dlog_setlevel(0, 0, 0);
//     gert::StorageShape x_shape = {{2, 2, 20}, {2, 2, 20}};
//     gert::StorageShape y_shape = {{2, 2, 20}, {2, 2, 20}};

//     string compile_info_string = R"({
//           "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
//                             "Intrinsic_fix_pipe_l0c2out": false,
//                             "Intrinsic_data_move_l12ub": true,
//                             "Intrinsic_data_move_l0c2ub": true,
//                             "Intrinsic_data_move_out2l1_nd2nz": false,
//                             "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
//                             "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
//                             "CORE_NUM": 64, "socVersion": "Ascend950"}
//                             })";
//     map<string, string> soc_infos;
//     map<string, string> aicore_spec;
//     map<string, string> intrinsics;
//     map<string, string> soc_version;
//     GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

//     // platform info
//     fe::PlatFormInfos platform_info;
//     platform_info.Init();
//     // compile info
//     optiling::SoftmaxGradExtCompileInfo compile_info;
//     compile_info.isAscendC = true;
//     std::string op_type("SoftmaxGradExt");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
//     auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

//     // tilingParseFunc simulate
//     auto kernel_holder =
//         gert::KernelRunContextFaker()
//             .KernelIONum(3, 1)
//             .Inputs(
//                 {const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info),
//                  const_cast<char*>(compile_info_string.c_str())})
//             .Outputs({&compile_info})
//             .Build();

//     ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
//         "AICoreintrinsicDtypeMap", intrinsics);

//     ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     ASSERT_NE(param, nullptr);

//     std::vector<int64_t> axes = {-1};
//     auto holder = gert::TilingContextFaker()
//                       .SetOpType(op_type)
//                       .NodeIoNum(3, 1)
//                       .IrInstanceNum({1, 1, 1})
//                       .InputShapes({&x_shape, &x_shape, &x_shape})
//                       .OutputShapes({&y_shape})
//                       .CompileInfo(&compile_info)
//                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
//                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeAttrs({{"axes", ge::AnyValue::CreateFrom<std::vector<int64_t>>(axes)}})
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();

//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
//     ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
//     auto tilingData = tiling_context->GetRawTilingData();
//     ASSERT_NE(tilingData, nullptr);
//     EXPECT_EQ(to_string<int32_t>(tilingData->GetData(), tilingData->GetDataSize()), "4 0 20 0 24 0 1 0 1 0 1 0 0 0 ");
//     dlog_setlevel(0, 3, 0);
// }

// TEST_F(SoftmaxGradExtTiling, softmax_grad_ext_bfloat16_ar_base)
// {
//     dlog_setlevel(0, 0, 0);
//     gert::StorageShape x_shape = {{9, 20}, {9, 20}};
//     gert::StorageShape y_shape = {{9, 20}, {9, 20}};

//     string compile_info_string = R"({
//           "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
//                             "Intrinsic_fix_pipe_l0c2out": false,
//                             "Intrinsic_data_move_l12ub": true,
//                             "Intrinsic_data_move_l0c2ub": true,
//                             "Intrinsic_data_move_out2l1_nd2nz": false,
//                             "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
//                             "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
//                             "CORE_NUM": 64, "socVersion": "Ascend950"}
//                             })";
//     map<string, string> soc_infos;
//     map<string, string> aicore_spec;
//     map<string, string> intrinsics;
//     map<string, string> soc_version;
//     GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

//     // platform info
//     fe::PlatFormInfos platform_info;
//     platform_info.Init();
//     // compile info
//     optiling::SoftmaxGradExtCompileInfo compile_info;
//     compile_info.isAscendC = true;
//     std::string op_type("SoftmaxGradExt");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
//     auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

//     // tilingParseFunc simulate
//     auto kernel_holder =
//         gert::KernelRunContextFaker()
//             .KernelIONum(3, 1)
//             .Inputs(
//                 {const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info),
//                  const_cast<char*>(compile_info_string.c_str())})
//             .Outputs({&compile_info})
//             .Build();

//     ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
//         "AICoreintrinsicDtypeMap", intrinsics);

//     ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     ASSERT_NE(param, nullptr);

//     std::vector<int64_t> axes = {-1};
//     auto holder = gert::TilingContextFaker()
//                       .SetOpType(op_type)
//                       .NodeIoNum(3, 1)
//                       .IrInstanceNum({1, 1, 1})
//                       .InputShapes({&x_shape, &x_shape, &x_shape})
//                       .OutputShapes({&y_shape})
//                       .CompileInfo(&compile_info)
//                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
//                       .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeAttrs({{"axes", ge::AnyValue::CreateFrom<std::vector<int64_t>>(axes)}})
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();

//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
//     ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
//     auto tilingData = tiling_context->GetRawTilingData();
//     ASSERT_NE(tilingData, nullptr);
//     EXPECT_EQ(to_string<int32_t>(tilingData->GetData(), tilingData->GetDataSize()), "9 0 20 0 32 0 1 0 1 0 1 0 0 0 ");
//     dlog_setlevel(0, 3, 0);
// }

// TEST_F(SoftmaxGradExtTiling, softmax_grad_ext_ar_recompute)
// {
//     dlog_setlevel(0, 0, 0);
//     gert::StorageShape x_shape = {{16, 20000}, {16, 20000}};
//     gert::StorageShape y_shape = {{16, 20000}, {16, 20000}};
//     std::vector<int64_t> axes = {-1};

//     string compile_info_string = R"({
//           "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
//                             "Intrinsic_fix_pipe_l0c2out": false,
//                             "Intrinsic_data_move_l12ub": true,
//                             "Intrinsic_data_move_l0c2ub": true,
//                             "Intrinsic_data_move_out2l1_nd2nz": false,
//                             "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
//                             "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
//                             "CORE_NUM": 64, "socVersion": "Ascend950"}
//                             })";
//     map<string, string> soc_infos;
//     map<string, string> aicore_spec;
//     map<string, string> intrinsics;
//     map<string, string> soc_version;
//     GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

//     // platform info
//     fe::PlatFormInfos platform_info;
//     platform_info.Init();
//     // compile info
//     optiling::SoftmaxGradExtCompileInfo compile_info;
//     compile_info.isAscendC = true;
//     std::string op_type("SoftmaxGradExt");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
//     auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

//     // tilingParseFunc simulate
//     auto kernel_holder =
//         gert::KernelRunContextFaker()
//             .KernelIONum(3, 1)
//             .Inputs(
//                 {const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info),
//                  const_cast<char*>(compile_info_string.c_str())})
//             .Outputs({&compile_info})
//             .Build();

//     ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
//         "AICoreintrinsicDtypeMap", intrinsics);

//     ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     ASSERT_NE(param, nullptr);

//     auto holder = gert::TilingContextFaker()
//                       .SetOpType(op_type)
//                       .NodeIoNum(3, 1)
//                       .IrInstanceNum({1, 1, 1})
//                       .InputShapes({&x_shape, &x_shape, &x_shape})
//                       .OutputShapes({&y_shape})
//                       .CompileInfo(&compile_info)
//                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
//                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeAttrs({{"axes", ge::AnyValue::CreateFrom<std::vector<int64_t>>(axes)}})
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();

//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
//     ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
//     auto tilingData = tiling_context->GetRawTilingData();
//     ASSERT_NE(tilingData, nullptr);
//     EXPECT_EQ(
//         to_string<int32_t>(tilingData->GetData(), tilingData->GetDataSize()),
//         "16 0 20000 0 12128 0 7872 0 1 0 2 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ");
//     dlog_setlevel(0, 3, 0);
// }

// TEST_F(SoftmaxGradExtTiling, softmax_grad_ext_ar_small_r)
// {
//     dlog_setlevel(0, 0, 0);
//     gert::StorageShape x_shape = {{20000, 4}, {20000, 4}};
//     gert::StorageShape y_shape = {{20000, 4}, {20000, 4}};
//     std::vector<int64_t> axes = {-1};

//     string compile_info_string = R"({
//           "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
//                             "Intrinsic_fix_pipe_l0c2out": false,
//                             "Intrinsic_data_move_l12ub": true,
//                             "Intrinsic_data_move_l0c2ub": true,
//                             "Intrinsic_data_move_out2l1_nd2nz": false,
//                             "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
//                             "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
//                             "CORE_NUM": 64, "socVersion": "Ascend950"}
//                             })";
//     map<string, string> soc_infos;
//     map<string, string> aicore_spec;
//     map<string, string> intrinsics;
//     map<string, string> soc_version;
//     GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

//     // platform info
//     fe::PlatFormInfos platform_info;
//     platform_info.Init();
//     // compile info
//     optiling::SoftmaxGradExtCompileInfo compile_info;
//     compile_info.isAscendC = true;
//     std::string op_type("SoftmaxGradExt");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
//     auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

//     // tilingParseFunc simulate
//     auto kernel_holder =
//         gert::KernelRunContextFaker()
//             .KernelIONum(3, 1)
//             .Inputs(
//                 {const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info),
//                  const_cast<char*>(compile_info_string.c_str())})
//             .Outputs({&compile_info})
//             .Build();

//     ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
//         "AICoreintrinsicDtypeMap", intrinsics);

//     ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     ASSERT_NE(param, nullptr);

//     auto holder = gert::TilingContextFaker()
//                       .SetOpType(op_type)
//                       .NodeIoNum(3, 1)
//                       .IrInstanceNum({1, 1, 1})
//                       .InputShapes({&x_shape, &x_shape, &x_shape})
//                       .OutputShapes({&y_shape})
//                       .CompileInfo(&compile_info)
//                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
//                       .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeAttrs({{"axes", ge::AnyValue::CreateFrom<std::vector<int64_t>>(axes)}})
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();

//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
//     ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//     holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
//     auto tilingData = tiling_context->GetRawTilingData();
//     ASSERT_NE(tilingData, nullptr);
//     EXPECT_EQ(
//         to_string<int32_t>(tilingData->GetData(), tilingData->GetDataSize()),
//         "20000 0 4 0 736 0 313 0 281 0 64 0 0 0 ");
//     dlog_setlevel(0, 3, 0);
// }