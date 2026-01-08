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
 * \file test_max_pool_v3_tiling.cpp
 * \brief
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "pooling/pool_3d_common/op_host/arch35/max_pool_3d_tiling_common.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class MaxPool3DTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "MaxPool3DTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "MaxPool3DTiling TearDown" << std::endl;
  }
};

template <typename T>
static string to_string(void* buf, size_t size) {
  std::string result;
  const T* data = reinterpret_cast<const T*>(buf);
  size_t len = size / sizeof(T);
  for (size_t i = 0; i < len; i++) {
    result += std::to_string(data[i]);
    result += " ";
  }
  return result;
}

static void ExecuteTestCase(gert::StorageShape xShape, gert::StorageShape yShape, std::vector<int64_t> ksize,
                            std::vector<int64_t> strides, std::string padding, std::vector<int64_t> pads,
                            std::vector<int64_t> dilation, std::string data_format, int64_t ceil_mode,
                            ge::DataType dtype, uint64_t except_tilingkey, std::string expect)
{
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
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::MaxPool3DCompileInfo compile_info;

    std::string op_type("MaxPool3D");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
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
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(ceil_mode)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}})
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
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, except_tilingkey);
    auto tilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
    auto tiling_data_result = to_string<int64_t>(tilingData->GetData(), tilingData->GetDataSize());
    std::cout << tiling_data_result << std::endl;
    EXPECT_EQ(tiling_data_result, expect);
}

static void ExecuteTestCaseFaild(gert::StorageShape xShape, gert::StorageShape yShape, std::vector<int64_t> ksize,
                                 std::vector<int64_t> strides, std::string padding, std::vector<int64_t> pads,
                                 std::vector<int64_t> dilation, std::string data_format, int64_t ceil_mode,
                                 ge::DataType dtype, uint64_t except_tilingkey, std::string expect)
{
    dlog_setlevel(0, 0, 0);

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
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::MaxPool3DCompileInfo compile_info;

    std::string op_type("MaxPool3D");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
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
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(ceil_mode)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}})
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
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_test_case_001)
{
    gert::StorageShape xShape = {{17, 21, 12, 7, 4}, {17, 21, 12, 7, 4}};
    gert::StorageShape yShape = {{17, 3, 2, 3, 4}, {17, 3, 2, 3, 4}};
    std::vector<int64_t> ksize = {1, 5, 4, 2, 1};
    std::vector<int64_t> strides = {1, 5, 4, 3, 1};
    std::vector<int64_t> pads = {1, 3, 3, 2, 1, 1};
    std::vector<int64_t> dilation = {1, 4, 4, 4, 5};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 211110;
    std::string expect =
        "21 12 7 17 3 2 3 5 4 2 5 4 3 4 4 4 1 3 3 2 1 1 1 38 1 1 1 3 17 3 2 1 4 10608 16 0 1 0 2 2 0 0 0 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_NotEq)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{3, 163, 2, 2, 2}, {3, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {1, 1, 324, 457, 457};
    std::vector<int64_t> strides = {1, 1, 858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCaseFaild(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_InOutNotEq)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{3, 163, 2, 2}, {3, 163, 2, 2}};
    std::vector<int64_t> ksize = {1, 1, 324, 457, 457};
    std::vector<int64_t> strides = {1, 1, 858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCaseFaild(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_DtypeVaild)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 2, 2}, {4, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {1, 1, 324, 457, 457};
    std::vector<int64_t> strides = {1, 1, 858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_INT32;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCaseFaild(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_FormatVaild)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 2, 2}, {4, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {1, 1, 324, 457, 457};
    std::vector<int64_t> strides = {1, 1, 858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHWD";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCaseFaild(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_OneDim)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 2, 2}, {4, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {324};
    std::vector<int64_t> strides = {858};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCaseFaild(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_TreeDim)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 2, 2}, {4, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {324, 457, 457};
    std::vector<int64_t> strides = {858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_Same)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 2, 2}, {4, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {1, 1, 324, 457, 457};
    std::vector<int64_t> strides = {1, 1, 858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "SAME";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 79 79 157 157 157 157 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_VALID)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 2, 2}, {4, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {1, 1, 324, 457, 457};
    std::vector<int64_t> strides = {1, 1, 858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "VALID";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCaseFaild(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_DimOne)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 1, 1}, {4, 163, 2, 1, 1}};
    std::vector<int64_t> ksize = {324};
    std::vector<int64_t> strides = {858};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 1 1 324 192 192 858 600 600 1 1 1 30 30 0 0 0 0 0 0 20 24 1304 64 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_DimOneElse)
{
    gert::StorageShape xShape = {{4, 163, 1024, 1024, 1024}, {4, 163, 1024, 1024, 1024}};
    gert::StorageShape yShape = {{4, 163, 1, 1, 1}, {4, 163, 1, 1, 1}};
    std::vector<int64_t> ksize = {2000};
    std::vector<int64_t> strides = {858};
    std::vector<int64_t> pads = {132, 132, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 1024 1024 1 1 1 1024 1024 1024 1024 1024 1024 1 1 1 0 0 0 0 0 0 0 0 10 12 652 64 30144 1 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                         except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCHW_Test0)
{
    gert::StorageShape xShape = {{4, 163, 1024, 600, 600}, {4, 163, 1024, 600, 600}};
    gert::StorageShape yShape = {{4, 163, 2, 2, 2}, {4, 163, 2, 2, 2}};
    std::vector<int64_t> ksize = {1, 1, 324, 457, 457};
    std::vector<int64_t> strides = {1, 1, 858, 457, 457};
    std::vector<int64_t> pads = {30, 30, 132, 132, 132, 132};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 600 600 2 2 2 324 457 457 858 457 457 1 1 1 30 30 132 132 132 132 0 0 81 32 5216 64 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCHW_Test1)
{
    gert::StorageShape xShape = {{4, 833, 1024, 640, 640}, {4, 833, 1024, 640, 640}};
    gert::StorageShape yShape = {{4, 833, 3, 3, 3}, {4, 833, 3, 3, 3}};
    std::vector<int64_t> ksize = {1, 1, 455, 513, 513};
    std::vector<int64_t> strides = {1, 1, 455, 256, 256};
    std::vector<int64_t> pads = {106, 106, 163, 163, 163, 163};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect =
        "1024 640 640 3 3 3 455 513 513 455 256 256 1 1 1 106 106 163 163 163 163 0 0 1405 44 89964 64 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCHW_Test4)
{
    gert::StorageShape xShape = {{1, 1, 68, 22, 22}, {1, 1, 68, 22, 22}};
    gert::StorageShape yShape = {{1, 1, 3, 4, 4}, {1, 1, 3, 4, 4}};
    std::vector<int64_t> ksize = {1, 1, 64, 16, 16};
    std::vector<int64_t> strides = {1, 1, 2, 2, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect = "68 22 22 3 4 4 64 16 16 2 2 2 1 1 1 0 0 0 0 0 0 0 0 0 48 48 48 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCHW_Test5)
{
    gert::StorageShape xShape = {{1, 1, 4, 522, 522}, {1, 1, 4, 522, 522}};
    gert::StorageShape yShape = {{1, 1, 2, 4, 4}, {1, 1, 2, 4, 4}};
    std::vector<int64_t> ksize = {1, 1, 2, 516, 516};
    std::vector<int64_t> strides = {1, 1, 2, 2, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect = "4 522 522 2 4 4 2 516 516 2 2 2 1 1 1 0 0 0 0 0 0 0 0 0 32 32 32 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCHW_Test6)
{
    gert::StorageShape xShape = {{1, 1, 68, 22, 22}, {1, 1, 68, 22, 22}};
    gert::StorageShape yShape = {{1, 1, 3, 4, 4}, {1, 1, 3, 4, 4}};
    std::vector<int64_t> ksize = {1, 1, 64, 16, 16};
    std::vector<int64_t> strides = {1, 1, 2, 2, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    ge::DataType dtype = ge::DT_FLOAT;

    int64_t ceil_mode = 1;
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    bool global_pooling = false;
    uint64_t except_tilingkey = 511110;
    std::string expect = "68 22 22 3 4 4 64 16 16 2 2 2 1 1 1 0 0 0 0 0 0 0 0 0 48 48 48 30144 0 ";
    
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_Kernel1) {
    gert::StorageShape xShape = {{20, 16, 50, 44, 31}, {20, 16, 50, 44, 31}};
    gert::StorageShape yShape = {{20, 16, 25, 22, 15}, {20, 16, 25, 22, 15}};
    std::vector<int64_t> ksize = {2};
    std::vector<int64_t> strides = {2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300001;
    std::string expect = "50 44 31 320 25 22 15 1 2 2 2 2 2 2 1 1 1 0 0 0 0 0 0 8 15 0 1 9 22 15 320 3 1 1 25344 2976 0 12884901889 10 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}
 
TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_Kernel3) {
    gert::StorageShape xShape = {{20, 16, 50, 44, 31}, {20, 16, 50, 44, 31}};
    gert::StorageShape yShape = {{20, 16, 24, 43, 15}, {20, 16, 24, 43, 15}};
    std::vector<int64_t> ksize = {3, 2, 2};
    std::vector<int64_t> strides = {2, 1, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300001;
    std::string expect = "50 44 31 320 24 43 15 1 3 2 2 2 1 2 1 1 1 0 0 0 0 0 0 12 15 0 1 8 43 15 320 3 1 1 23936 5160 0 12884901889 10 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_Kernel5) {
    gert::StorageShape xShape = {{20, 16, 50, 44, 31}, {20, 16, 50, 44, 31}};
    gert::StorageShape yShape = {{20, 16, 24, 43, 15}, {20, 16, 24, 43, 15}};
    std::vector<int64_t> ksize = {1, 1, 3, 2, 2};
    std::vector<int64_t> strides = {1, 1, 2, 1, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300001;
    std::string expect = "50 44 31 320 24 43 15 1 3 2 2 2 1 2 1 1 1 0 0 0 0 0 0 12 15 0 1 8 43 15 320 3 1 1 23936 5160 0 12884901889 10 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_Kernel1) {
    gert::StorageShape xShape = {{20, 50, 44, 31, 16}, {20, 50, 44, 31, 16}};
    gert::StorageShape yShape = {{20, 25, 22, 15, 16}, {20, 25, 22, 15, 16}};
    std::vector<int64_t> ksize = {2};
    std::vector<int64_t> strides = {2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 222220;
    std::string expect = "50 44 31 20 25 22 15 2 2 2 2 2 2 1 1 1 0 0 0 0 0 0 15 40 1 1 12 15 20 25 2 1 16 23808 2880 0 1001 0 1 2 8 10 0 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
    }

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_Kernel3) {
    gert::StorageShape xShape = {{20, 50, 44, 31, 16}, {20, 50, 44, 31, 16}};
    gert::StorageShape yShape = {{20, 24, 43, 11, 16}, {20, 24, 43, 11, 16}};
    std::vector<int64_t> ksize = {3, 2, 3};
    std::vector<int64_t> strides = {2, 1, 3};
    std::vector<int64_t> pads = {0, 0, 0, 0, 1, 1};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 222221;
    std::string expect = "50 44 31 20 24 43 11 3 2 3 2 1 3 1 1 1 0 0 0 0 1 1 37 32 1 1 9 11 20 24 5 1 16 15840 1584 0 1001 0 1 2 0 0 1 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_Kernel5) {
    gert::StorageShape xShape = {{20, 50, 44, 31, 16}, {20, 50, 44, 31, 16}};
    gert::StorageShape yShape = {{20, 24, 43, 15, 16}, {20, 24, 43, 15, 16}};
    std::vector<int64_t> ksize = {1, 3, 2, 2, 1};
    std::vector<int64_t> strides = {1, 2, 1, 2, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 222220;
    std::string expect = "50 44 31 20 24 43 15 3 2 2 2 1 2 1 1 1 0 0 0 0 0 0 30 0 1 1 13 15 20 24 4 1 16 20832 3120 0 1001 0 1 2 12 10 0 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_PADDING) {
    gert::StorageShape xShape = {{128, 1, 12, 16, 4096}, {128, 1, 12, 16, 4096}};
    gert::StorageShape yShape = {{128, 1, 3, 6, 1025}, {128, 1, 3, 6, 1025}};
    std::vector<int64_t> ksize = {1, 1, 6, 3, 4};
    std::vector<int64_t> strides = {1, 1, 6, 3, 4};
    std::vector<int64_t> pads = {3, 3, 1, 1, 2, 2};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300002;
    std::string expect = "12 16 4096 128 3 6 1025 1 6 3 4 6 3 4 1 1 1 3 3 1 1 2 2 0 144 0 1 1 1 280 128 3 6 4 20160 280 0 4294967296 0 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_PADDING_SPLIT_BATCH) {
    gert::StorageShape xShape = {{1280, 1, 4, 16, 8}, {1280, 1, 4, 16, 8}};
    gert::StorageShape yShape = {{1280, 1, 2, 8, 4}, {1280, 1, 2, 8, 4}};
    std::vector<int64_t> ksize = {2, 2, 2};
    std::vector<int64_t> strides = {2, 2, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;
    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300001;
    std::string expect = "4 16 8 1280 2 8 4 1 2 2 2 2 2 2 1 1 1 0 0 0 0 0 0 8 1 0 20 2 8 4 64 1 1 1 10240 1280 0 17179869187 10 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_PADDING_SPLIT_ROW) {
    gert::StorageShape xShape = {{1280, 1, 4, 1600, 8}, {1280, 1, 4, 1600, 8}};
    gert::StorageShape yShape = {{1280, 1, 2, 800, 4}, {1280, 1, 2, 800, 4}};
    std::vector<int64_t> ksize = {2, 2, 2};
    std::vector<int64_t> strides = {2, 2, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;
    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300001;
    std::string expect = "4 1600 8 1280 2 800 4 1 2 2 2 2 2 2 1 1 1 0 0 0 0 0 0 8 40 0 1 1 800 4 1280 2 1 1 25600 3200 0 12884901889 10 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_big_kernel) {
    gert::StorageShape xShape = {{2, 4, 2, 4096, 15}, {2, 4, 2, 4096, 15}};
    gert::StorageShape yShape = {{2, 2, 1, 2, 15}, {2, 2, 1, 2, 15}};
    std::vector<int64_t> ksize = {1, 2, 2, 2048, 1};
    std::vector<int64_t> strides = {1, 2, 2, 2048, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 411110;
    std::string expect = "4 2 4096 2 1 2 2 2 2048 2 2 2048 0 0 0 0 0 0 1 1 1 0 0 15 0 8 8 8 28608 2112 0 2 256 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_small_kernel_1) {
    gert::StorageShape xShape = {{2, 20, 10, 8, 2}, {2, 20, 10, 8, 2}};
    gert::StorageShape yShape = {{2, 11, 6, 5, 2}, {2, 11, 6, 5, 2}};
    std::vector<int64_t> ksize = {1, 2, 2, 2, 1};
    std::vector<int64_t> strides = {1, 2, 2, 2, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1, 1, 1};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;
    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 211110;
    std::string expect = "20 10 8 2 11 6 5 2 2 2 2 2 2 1 1 1 1 1 1 1 1 1 0 22 1 1 6 5 2 11 1 1 2 576 64 0 2 0 4 3 0 0 1 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_small_kernel_2) {
    gert::StorageShape xShape = {{2, 20, 10, 8, 2}, {2, 20, 10, 8, 2}};
    gert::StorageShape yShape = {{2, 11, 6, 5, 2}, {2, 11, 6, 5, 2}};
    std::vector<int64_t> ksize = {1, 2, 2, 2, 1};
    std::vector<int64_t> strides = {1, 2, 2, 2, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1, 1, 1};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 211110;
    std::string expect = "20 10 8 2 11 6 5 2 2 2 2 2 2 1 1 1 1 1 1 1 1 1 0 22 1 1 6 5 2 11 1 1 2 576 64 0 2 0 4 3 0 0 1 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_small_kernel_3) {
    gert::StorageShape xShape = {{2, 20, 10, 8, 2}, {2, 20, 10, 8, 2}};
    gert::StorageShape yShape = {{2, 10, 4, 4, 2}, {2, 10, 4, 4, 2}};
    std::vector<int64_t> ksize = {1, 2, 3, 2, 1};
    std::vector<int64_t> strides = {1, 2, 3, 2, 1};
    std::vector<int64_t> pads = {0, 0, 1, 1, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 211110;
    std::string expect = "20 10 8 2 10 4 4 2 3 2 2 3 2 1 1 1 0 0 1 1 0 0 0 20 1 1 4 4 2 10 1 1 2 384 32 0 2 0 4 3 0 0 1 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_small_kernel_4) {
    gert::StorageShape xShape = {{2, 20, 10, 8, 32}, {2, 20, 10, 8, 32}};
    gert::StorageShape yShape = {{2, 10, 5, 4, 32}, {2, 10, 5, 4, 32}};
    std::vector<int64_t> ksize = {1, 2, 2, 2, 1};
    std::vector<int64_t> strides = {1, 2, 2, 2, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 222220;
    std::string expect = "20 10 8 2 10 5 4 2 2 2 2 2 2 1 1 1 0 0 0 0 0 0 1 36 1 1 1 4 2 10 5 1 32 1024 128 0 1001 0 1 2 8 10 0 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_small_kernel_5) {
    gert::StorageShape xShape = {{2, 20, 1024, 8192, 2}, {2, 20, 1024, 8192, 2}};
    gert::StorageShape yShape = {{2, 10, 512, 4096, 2}, {2, 10, 512, 4096, 2}};
    std::vector<int64_t> ksize = {1, 2, 2, 2, 1};
    std::vector<int64_t> strides = {1, 2, 2, 2, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;

    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300001;
    std::string expect = "20 1024 8192 2 10 512 4096 2 2 2 2 2 2 2 1 1 1 0 0 0 0 0 0 8 480 0 1 1 1 1696 2 10 512 3 27136 3392 0 4294967296 10 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_big_kernel) {
    gert::StorageShape xShape = {{2, 15, 4, 2, 4096}, {2, 15, 4, 2, 4096}};
    gert::StorageShape yShape = {{2, 15, 2, 1, 2}, {2, 15, 2, 1, 2}};
    std::vector<int64_t> ksize = {1, 1, 2, 2, 2048};
    std::vector<int64_t> strides = {1, 1, 2, 2, 2048};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 511110;
    std::string expect = "4 2 4096 2 1 2 2 2 2048 2 2 2048 1 1 1 0 0 0 0 0 0 0 0 1 56 120 64 30144 0 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NDHWC_kszie_one) {
    gert::StorageShape xShape = {{728, 643, 1, 1, 16}, {728, 643, 1, 1, 16}};
    gert::StorageShape yShape = {{728, 2, 1, 1, 16}, {728, 2, 1, 1, 16}};
    std::vector<int64_t> ksize = {1, 1, 1, 1, 1};
    std::vector<int64_t> strides = {1, 407, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NDHWC";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 100001;
    std::string expect = "448 1 0 52 14 2 1 1 52 1 1 1 16 643 1 1 728 2 1 1 407 1 1 1 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}

TEST_F(MaxPool3DTiling, MaxPool3DTiling_NCDHW_sparse) {
    gert::StorageShape xShape = {{409, 16, 64, 192, 5}, {409, 16, 64, 192, 5}};
    gert::StorageShape yShape = {{409, 16, 2, 3, 1}, {409, 16, 2, 3, 1}};
    std::vector<int64_t> ksize = {1, 1, 5, 5, 5};
    std::vector<int64_t> strides = {1, 1, 41, 69, 3};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1, 1, 1};
    int64_t ceil_mode = 0;

    ge::DataType dtype = ge::DT_FLOAT;
    
    std::string data_format = "NCDHW";
    std::string padding_mode = "CALCULATED";
    uint64_t except_tilingkey = 300004;
    std::string expect = "64 192 5 6544 2 3 1 1 5 5 5 41 69 5 1 1 1 0 0 0 0 0 0 125 4 6 25 2 3 1 262 1 1 1 30000 152 0 17179869187 10 25769803777 ";
    ExecuteTestCase(xShape, yShape, ksize, strides, padding_mode, pads, dilation, data_format, ceil_mode, dtype,
                    except_tilingkey, expect);
}