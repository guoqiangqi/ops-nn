/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_avg_pool_regbase_tiling.cpp
 * \brief
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "array_ops.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "conv/common/op_host/op_tiling/cube_tiling.h"
#include "log/log.h"

template <typename T>
static std::string to_string(void* buf, size_t size) {
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

using namespace std;
using namespace ge;

struct AvgPoolTilingParseInfo: optiling::CubeTilingCommonParseInfo {
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t filter = 0;
    int64_t ub_ele = 0;
    int64_t core_num = 0;
    int64_t ksize_h = 0;
    int64_t ksize_w = 0;
    int64_t strides_h = 0;
    int64_t strides_w = 0;
    int64_t padding = 0;
};

class AvgPoolRegbaseTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "AvgPoolRegbaseTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "AvgPoolRegbaseTiling TearDown" << std::endl;
  }
};

static void ExecuteTestCase(gert::StorageShape xShape,
                            gert::StorageShape yShape, std::vector<int64_t> ksize,
                            std::vector<int64_t> strides, std::string padding_mode,
                            std::string data_format, ge::DataType dtype,
                            uint64_t except_tilingkey, std::string expect) {
  string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();
  // compile info
  AvgPoolTilingParseInfo compile_info;

  std::string op_type("AvgPool");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingParseFunc simulate
  auto kernel_holder =
      gert::KernelRunContextFaker()
          .KernelIONum(2, 1)
          .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
          .Outputs({&compile_info})
          .Build();

  ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                          intrinsics);
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                          soc_version_infos);

  ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

  // tilingFunc simulate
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
                    .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding_mode)},
                                {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}
                                })
                    .TilingData(param.get())
                    .Workspace(ws_size)
                    .Build();

  gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
  ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
  tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

  // workspaces nullptr return failed
  EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
  auto tiling_key = tiling_context->GetTilingKey();
  ASSERT_EQ(tiling_key, except_tilingkey);
  auto tilingData = tiling_context->GetRawTilingData();
  ASSERT_NE(tilingData, nullptr);
  auto tiling_data_result = to_string<int64_t>(tilingData->GetData(), tilingData->GetDataSize());
  std::cout<<tiling_data_result<<std::endl;
  EXPECT_EQ(tiling_data_result, expect);
}

TEST_F(AvgPoolRegbaseTiling, AvgPoolRegbaseTiling_NHWC_Test0) {
  gert::StorageShape xShape = {{1,4,256,128}, {1,4,256,128}};
  gert::StorageShape yShape = {{1, 4, 4, 128}, {1, 4, 4, 128}};
  std::vector<int64_t> ksize = {1, 1, 64, 1};
  std::vector<int64_t> strides = {1, 1, 64, 1};
  std::vector<int64_t> pads = {0, 0, 0, 0};
  ge::DataType dtype = ge::DT_FLOAT;

  std::string data_format = "NHWC";
  std::string padding_mode = "VALID";
  uint64_t except_tilingkey = 200001;
  std::string expect = "4 256 1 4 4 64 1 64 1 0 0 0 0 0 16 1 1 1 1 4 4 128 8192 128 1001 2 1 1 64 0 10 ";
  ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, data_format, dtype, except_tilingkey, expect);
}

TEST_F(AvgPoolRegbaseTiling, AvgPoolRegbaseTiling_NHWC_Test1) {
  gert::StorageShape xShape = {{1,4,256,128}, {1,4,256,128}};
  gert::StorageShape yShape = {{1, 4, 64, 128}, {1, 4, 64, 128}};
  std::vector<int64_t> ksize = {1, 1, 4, 1};
  std::vector<int64_t> strides = {1, 1, 4, 1};
  std::vector<int64_t> pads = {0, 0, 0, 0};
  ge::DataType dtype = ge::DT_FLOAT;

  std::string data_format = "NHWC";
  std::string padding_mode = "VALID";
  uint64_t except_tilingkey = 200001;
  std::string expect = "4 256 1 4 64 4 1 4 1 0 0 0 0 1 0 1 1 4 1 4 16 128 2048 512 1001 2 1 1 4 0 10 ";
  ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, data_format, dtype, except_tilingkey, expect);
}

TEST_F(AvgPoolRegbaseTiling, AvgPoolRegbaseTiling_NHWC_Test2) {
  gert::StorageShape xShape = {{264,4,255,2}, {264,4,255,2}};
  gert::StorageShape yShape = {{264, 4, 128, 2}, {264, 4, 128, 2}};
  std::vector<int64_t> ksize = {1, 1, 2, 1};
  std::vector<int64_t> strides = {1, 1, 2, 1};
  ge::DataType dtype = ge::DT_FLOAT;

  std::string data_format = "NHWC";
  std::string padding_mode = "SAME";
  uint64_t except_tilingkey = 211111;
  std::string expect = "4 255 264 4 128 2 1 2 1 0 0 0 1 1 2 4 4 128 66 1 1 2 8192 4096 0 2 1 3 0 2048 0 ";
  ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, data_format, dtype, except_tilingkey, expect);
}

TEST_F(AvgPoolRegbaseTiling, AvgPoolRegbaseTiling_NHWC_Test3) {
  gert::StorageShape xShape = {{1,4,256,2}, {1,4,256,2}};
  gert::StorageShape yShape = {{1, 4, 64, 2}, {1, 4, 64, 2}};
  std::vector<int64_t> ksize = {1, 1, 4, 1};
  std::vector<int64_t> strides = {1, 1, 4, 1};
  ge::DataType dtype = ge::DT_FLOAT;

  std::string data_format = "NHWC";
  std::string padding_mode = "SAME";
  bool global_pooling = false;
  uint64_t except_tilingkey = 200001;
  std::string expect = "4 256 1 4 64 4 1 4 1 0 0 0 0 0 4 1 1 64 1 4 1 2 512 128 0 2 1 2 4 0 10 ";
  ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, data_format, dtype, except_tilingkey, expect);
}
