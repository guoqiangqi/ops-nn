/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_unsorted_segment_sum_tiling.cpp
 * \brief dynamic tiling test of unsorted_segment_sum
 */
#include <iostream>
#include <fstream>
#include <vector>
#include "op_log.h"
#include <gtest/gtest.h>
#include "register/op_tiling_registry.h"
#include "op_tiling/op_tiling_util.h"
#include "math_ops.h"
#include "array_ops.h"
#include "common/utils/ut_op_util.h"
#include "common_unittest.h"
#include "runtime/diag_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../op_host/arch35/unsorted_segment_sum_tiling_arch35.h"

class USSTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "USSTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "USSTiling TearDown" << std::endl;
  }
};

static std::string to_string(const std::stringstream& tiling_data) {
  auto data = tiling_data.str();
  std::string result;
  int64_t tmp = 0;
  for (size_t i = 0; i < data.length(); i += sizeof(int64_t)) {
    memcpy(&tmp, data.c_str() + i, sizeof(tmp));
    result += std::to_string(tmp);
    result += " ";
  }

  return result;
}

using namespace ge;
#include "test_common.h"

TEST_F(USSTiling, USS_AC_tiling_1) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 245760,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64
                                        }
                                    })";
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
compile_info.isAscendc = true;
compile_info.max_thread = 1024;
compile_info.core_num = 64;

std::string op_type("UnsortedSegmentSum");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{2,4}, {2,4}};
gert::StorageShape id = {{2}, {2}};
gert::StorageShape numSegments = {{1}, {1}};
gert::StorageShape y = {{1, 4}, {1, 4}};
int32_t deterministic = 1;

auto holder = gert::TilingContextFaker()
    .SetOpType(op_type)
    .NodeIoNum(3, 1)
    .IrInstanceNum({1,1,1})
    .InputShapes({&x, &id, &numSegments})
    .OutputShapes({&y})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
    .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
ASSERT_EQ(tiling_key, 3101);
}

TEST_F(USSTiling, USS_AC_tiling_2) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 245760,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64
                                        }
                                    })";
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
compile_info.isAscendc = true;
compile_info.max_thread = 1024;
compile_info.core_num = 64;

std::string op_type("UnsortedSegmentSum");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{24,4}, {24,4}};
gert::StorageShape id = {{24}, {24}};
gert::StorageShape numSegments = {{1}, {1}};
gert::StorageShape y = {{3, 4}, {3, 4}};
int32_t deterministic = 1;

auto holder = gert::TilingContextFaker()
    .SetOpType(op_type)
    .NodeIoNum(3, 1)
    .IrInstanceNum({1,1,1})
    .InputShapes({&x, &id, &numSegments})
    .OutputShapes({&y})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
ASSERT_EQ(tiling_key, 3200);
}

TEST_F(USSTiling, USS_AC_tiling_3) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 245760,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64
                                        }
                                    })";
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
compile_info.isAscendc = true;
compile_info.max_thread = 1024;
compile_info.core_num = 64;

std::string op_type("UnsortedSegmentSum");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{2,2,7}, {2,2,7}};
gert::StorageShape id = {{2}, {2}};
gert::StorageShape numSegments = {{1}, {1}};
gert::StorageShape y = {{810,2,7}, {810,2,7}};
int32_t deterministic = 0;

auto holder = gert::TilingContextFaker()
    .SetOpType(op_type)
    .NodeIoNum(3, 1)
    .IrInstanceNum({1,1,1})
    .InputShapes({&x, &id, &numSegments})
    .OutputShapes({&y})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
ASSERT_EQ(tiling_key, 1000);
}

TEST_F(USSTiling, USS_AC_tiling_4) {
  string compile_info_string = R"({
                                          "hardware_info": {
                                              "BT_SIZE": 0,
                                              "load3d_constraints": "1",
                                              "Intrinsic_fix_pipe_l0c2out": false,
                                              "Intrinsic_data_move_l12ub": true,
                                              "Intrinsic_data_move_l0c2ub": true,
                                              "Intrinsic_data_move_out2l1_nd2nz": false,
                                              "UB_SIZE": 245760,
                                              "L2_SIZE": 33554432,
                                              "L1_SIZE": 524288,
                                              "L0A_SIZE": 65536,
                                              "L0B_SIZE": 65536,
                                              "L0C_SIZE": 131072,
                                              "CORE_NUM": 64
                                          }
                                      })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();
  // compile info
  optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
  compile_info.isAscendc = true;
  compile_info.max_thread = 1024;
  compile_info.core_num = 64;

  std::string op_type("UnsortedSegmentSum");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  ASSERT_NE(param, nullptr);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
  gert::StorageShape x = {{9844,29}, {9844,29}};
  gert::StorageShape id = {{9844}, {9844}};
  gert::StorageShape numSegments = {{1}, {1}};
  gert::StorageShape y = {{533, 29}, {533, 29}};
  int32_t deterministic = 0;

  auto holder = gert::TilingContextFaker()
      .SetOpType(op_type)
      .NodeIoNum(3, 1)
      .IrInstanceNum({1,1,1})
      .InputShapes({&x, &id, &numSegments})
      .OutputShapes({&y})
      .CompileInfo(&compile_info)
      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
  ASSERT_EQ(tiling_key, 4100);
  }

TEST_F(USSTiling, USS_AC_tiling_FullLoad_UBAdd) {
  string compile_info_string = R"({
                                          "hardware_info": {
                                              "BT_SIZE": 0,
                                              "load3d_constraints": "1",
                                              "Intrinsic_fix_pipe_l0c2out": false,
                                              "Intrinsic_data_move_l12ub": true,
                                              "Intrinsic_data_move_l0c2ub": true,
                                              "Intrinsic_data_move_out2l1_nd2nz": false,
                                              "UB_SIZE": 245760,
                                              "L2_SIZE": 33554432,
                                              "L1_SIZE": 524288,
                                              "L0A_SIZE": 65536,
                                              "L0B_SIZE": 65536,
                                              "L0C_SIZE": 131072,
                                              "CORE_NUM": 64
                                          }
                                      })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();
  // compile info
  optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
  compile_info.isAscendc = true;
  compile_info.max_thread = 1024;
  compile_info.core_num = 64;

  std::string op_type("UnsortedSegmentSum");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  ASSERT_NE(param, nullptr);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
  gert::StorageShape x = {{16,64}, {16,64}};
  gert::StorageShape id = {{16}, {16}};
  gert::StorageShape numSegments = {{8}, {8}};
  gert::StorageShape y = {{8, 64}, {8, 64}};
  int32_t deterministic = 0;

  auto holder = gert::TilingContextFaker()
      .SetOpType(op_type)
      .NodeIoNum(3, 1)
      .IrInstanceNum({1,1,1})
      .InputShapes({&x, &id, &numSegments})
      .OutputShapes({&y})
      .CompileInfo(&compile_info)
      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
  ASSERT_EQ(tiling_key, 4000);
}

TEST_F(USSTiling, USS_AC_tiling_simd_split_col) {
  string compile_info_string = R"({
                                          "hardware_info": {
                                              "BT_SIZE": 0,
                                              "load3d_constraints": "1",
                                              "Intrinsic_fix_pipe_l0c2out": false,
                                              "Intrinsic_data_move_l12ub": true,
                                              "Intrinsic_data_move_l0c2ub": true,
                                              "Intrinsic_data_move_out2l1_nd2nz": false,
                                              "UB_SIZE": 245760,
                                              "L2_SIZE": 33554432,
                                              "L1_SIZE": 524288,
                                              "L0A_SIZE": 65536,
                                              "L0B_SIZE": 65536,
                                              "L0C_SIZE": 131072,
                                              "CORE_NUM": 64
                                          }
                                      })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();
  // compile info
  optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
  compile_info.isAscendc = true;
  compile_info.max_thread = 1024;
  compile_info.core_num = 64;

  std::string op_type("UnsortedSegmentSum");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  ASSERT_NE(param, nullptr);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
  gert::StorageShape x = {{130,6,6,564}, {130,6,6,564}};
  gert::StorageShape id = {{130}, {130}};
  gert::StorageShape numSegments = {{252}, {252}};
  gert::StorageShape y = {{252,6,6,564}, {252,6,6,564}};
  int32_t deterministic = 0;

  auto holder = gert::TilingContextFaker()
      .SetOpType(op_type)
      .NodeIoNum(3, 1)
      .IrInstanceNum({1,1,1})
      .InputShapes({&x, &id, &numSegments})
      .OutputShapes({&y})
      .CompileInfo(&compile_info)
      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
  ASSERT_EQ(tiling_key, 6000);
}

TEST_F(USSTiling, USS_AC_tiling_simd_dyn_sort) {
  string compile_info_string = R"({
                                          "hardware_info": {
                                              "BT_SIZE": 0,
                                              "load3d_constraints": "1",
                                              "Intrinsic_fix_pipe_l0c2out": false,
                                              "Intrinsic_data_move_l12ub": true,
                                              "Intrinsic_data_move_l0c2ub": true,
                                              "Intrinsic_data_move_out2l1_nd2nz": false,
                                              "UB_SIZE": 245760,
                                              "L2_SIZE": 33554432,
                                              "L1_SIZE": 524288,
                                              "L0A_SIZE": 65536,
                                              "L0B_SIZE": 65536,
                                              "L0C_SIZE": 131072,
                                              "CORE_NUM": 64
                                          }
                                      })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();
  // compile info
  optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
  compile_info.isAscendc = true;
  compile_info.max_thread = 1024;
  compile_info.core_num = 64;

  std::string op_type("UnsortedSegmentSum");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  ASSERT_NE(param, nullptr);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
  gert::StorageShape x = {{174,78,161}, {174,78,161}};
  gert::StorageShape id = {{174,78}, {174,78}};
  gert::StorageShape numSegments = {{583}, {583}};
  gert::StorageShape y = {{583,161}, {583,161}};
  int32_t deterministic = 0;

  auto holder = gert::TilingContextFaker()
      .SetOpType(op_type)
      .NodeIoNum(3, 1)
      .IrInstanceNum({1,1,1})
      .InputShapes({&x, &id, &numSegments})
      .OutputShapes({&y})
      .CompileInfo(&compile_info)
      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
  ASSERT_EQ(tiling_key, 7000);
}

TEST_F(USSTiling, USS_AC_tiling_simd_non_sort) {
  string compile_info_string = R"({
                                          "hardware_info": {
                                              "BT_SIZE": 0,
                                              "load3d_constraints": "1",
                                              "Intrinsic_fix_pipe_l0c2out": false,
                                              "Intrinsic_data_move_l12ub": true,
                                              "Intrinsic_data_move_l0c2ub": true,
                                              "Intrinsic_data_move_out2l1_nd2nz": false,
                                              "UB_SIZE": 245760,
                                              "L2_SIZE": 33554432,
                                              "L1_SIZE": 524288,
                                              "L0A_SIZE": 65536,
                                              "L0B_SIZE": 65536,
                                              "L0C_SIZE": 131072,
                                              "CORE_NUM": 64
                                          }
                                      })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();
  // compile info
  optiling::TilingPrepareForUnsortedSegmentSumCompileInfo compile_info;
  compile_info.isAscendc = true;
  compile_info.max_thread = 1024;
  compile_info.core_num = 64;

  std::string op_type("UnsortedSegmentSum");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  ASSERT_NE(param, nullptr);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
  gert::StorageShape x = {{28,1849}, {28,1849}};
  gert::StorageShape id = {{28}, {28}};
  gert::StorageShape numSegments = {{267}, {267}};
  gert::StorageShape y = {{267,1849}, {267,1849}};
  int32_t deterministic = 0;

  auto holder = gert::TilingContextFaker()
      .SetOpType(op_type)
      .NodeIoNum(3, 1)
      .IrInstanceNum({1,1,1})
      .InputShapes({&x, &id, &numSegments})
      .OutputShapes({&y})
      .CompileInfo(&compile_info)
      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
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
  ASSERT_EQ(tiling_key, 6000);
}