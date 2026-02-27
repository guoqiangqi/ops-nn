/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
 
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
 
#include "op_log.h"

#include "array_ops.h"
#include "common/utils/ut_op_util.h"
#include "common_unittest.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "kernel_run_context_facker.h"
#include "op_tiling/op_tiling_util.h"
#include "test_cube_util.h"
#include <stdio.h>

#include "runtime2_util.h"
#include "ifmr/ifmr_tiling_base.h"
 
using namespace ge;
using namespace ut_util;
using namespace std;
 
class IFMRTilingTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "IFMRTilingTest SetUp" << std::endl;
  }
 
  static void TearDownTestCase() {
    std::cout << "IFMRTilingTest TearDown" << std::endl;
  }
};
 
struct IFMRAttrs {
  float minPercentile;
  float maxPercentile;
  std::vector<float> searchRange;
  float searchStep;
  bool withOffset;
  int64_t quantBits;
};
 
struct IfmrTilingData {
    float minPercentile;
    float maxPercentile;
    float searchRange1;
    float searchRange2;
    float searchStep;
    bool withOffset;
    int quantBits;
    int dataLength;
    int cumsumLength;
};
 
ge::graphStatus IFMRTestCase(vector<vector<int64_t>> input_shapes, vector<vector<int64_t>> output_shapes,
                  IFMRAttrs attrs, ge::DataType data_type, IfmrTilingData &tilingParam) {
    std::string op_type = "IFMR";
 
    gert::StorageShape data = {{input_shapes[0][0]}, {input_shapes[0][0]}};
    gert::StorageShape data_min = {{input_shapes[1][0]}, {input_shapes[1][0]}};
    gert::StorageShape data_max = {{input_shapes[2][0]}, {input_shapes[2][0]}};
    gert::StorageShape cumsum = {{input_shapes[3][0]}, {input_shapes[3][0]}};
    gert::StorageShape scale = {{output_shapes[0][0]}, {output_shapes[0][0]}};
    gert::StorageShape offset = {{output_shapes[0][0]}, {output_shapes[0][0]}};
 
    // ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()) == nullptr) {
      std::cout << "gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()) is nullptr" << std::endl;
      return ge::GRAPH_FAILED;
    }
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    uint64_t L1_SIZE = 524288;
    uint64_t L0a_SIZE = 65536;
    uint64_t L0b_SIZE = 65536;
    uint64_t L0c_SIZE = 262144;
    uint64_t aicoreNum = 32;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", 
                            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, 
                            "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288, 
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, 
                            "CORE_NUM": 32}
                            })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // optiling::Conv2DTilingParseInfo compile_info;
    // compile_info.opType = op_type;
    // compile_info.aicoreNum = aicoreNum;
    // compile_info.shortSocVersion = "Ascend910D";
    auto tilingDataPtr = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(workspace_size_holer.get());
    if (tilingDataPtr == nullptr) {
      std::cout << "tilingDataPtr is nullptr" << std::endl;
      return ge::GRAPH_FAILED;
    }
    // ASSERT_NE(tilingDataPtr, nullptr);
 
    std::vector<void*> input_shape_ref = {&data, &data_min, &data_max, &cumsum};
    std::vector<void*> output_shapes_ref = {&scale, &offset};
 
    // compile info
    struct IFMRCompileInfo {
      int32_t totalCoreNum = 0;
      uint64_t ubSizePlatForm = 0;
      uint64_t sysWorkspaceSize = 0;
      platform_ascendc::SocVersion socVersion;};
    IFMRCompileInfo compile_info;
 
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
 
    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                      .Outputs({&compile_info})
                      .Build();
 
    // ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    auto holder = gert::TilingContextFaker().SetOpType(op_type)
                              .NodeIoNum(4, 2)
                              .IrInstanceNum({1, 1, 1, 1})
                              .InputShapes(input_shape_ref)
                              .OutputShapes(output_shapes_ref)
                              // .CompileInfo(&compile_info)
                              .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                              .NodeInputTd(0, data_type, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, data_type, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, data_type, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({
                                {"min_percentile", ge::AnyValue::CreateFrom<float>(attrs.minPercentile)},
                                {"max_percentile", ge::AnyValue::CreateFrom<float>(attrs.maxPercentile)},
                                {"search_range", ge::AnyValue::CreateFrom<std::vector<float>>(attrs.searchRange)},
                                {"search_step", ge::AnyValue::CreateFrom<float>(attrs.searchStep)},
                                {"with_offset", ge::AnyValue::CreateFrom<bool>(attrs.withOffset)},
                                {"quant_bits", ge::AnyValue::CreateFrom<int64_t>(attrs.quantBits)}
                                })
                              .TilingData(tilingDataPtr.get())
                              .Workspace(ws_size)
                              .Build();
 
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context->GetPlatformInfo() == nullptr) {
      std::cout << "tiling_context->GetPlatformInfo() is nullptr" << std::endl;
      return ge::GRAPH_FAILED;
    }
    // ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
 
    auto ret = tiling_func(tiling_context);
    auto buf = (IfmrTilingData*)tiling_context->GetRawTilingData()->GetData();
    tilingParam = *buf;
 
    return ret;
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_0) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = true;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  
  EXPECT_EQ(attrs.minPercentile, tilingdata.minPercentile);
  EXPECT_EQ(attrs.maxPercentile, tilingdata.maxPercentile);
  EXPECT_EQ(attrs.searchRange[0], tilingdata.searchRange1);
  EXPECT_EQ(attrs.searchRange[1], tilingdata.searchRange2);
  EXPECT_EQ(attrs.searchStep, tilingdata.searchStep);
  EXPECT_EQ(attrs.withOffset, tilingdata.withOffset);
  EXPECT_EQ(attrs.quantBits, tilingdata.quantBits);
 
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_1) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = true;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT16;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
 
  EXPECT_EQ(attrs.minPercentile, tilingdata.minPercentile);
  EXPECT_EQ(attrs.maxPercentile, tilingdata.maxPercentile);
  EXPECT_EQ(attrs.searchRange[0], tilingdata.searchRange1);
  EXPECT_EQ(attrs.searchRange[1], tilingdata.searchRange2);
  EXPECT_EQ(attrs.searchStep, tilingdata.searchStep);
  EXPECT_EQ(attrs.withOffset, tilingdata.withOffset);
  EXPECT_EQ(attrs.quantBits, tilingdata.quantBits);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_2) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT16;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
 
  EXPECT_EQ(attrs.minPercentile, tilingdata.minPercentile);
  EXPECT_EQ(attrs.maxPercentile, tilingdata.maxPercentile);
  EXPECT_EQ(attrs.searchRange[0], tilingdata.searchRange1);
  EXPECT_EQ(attrs.searchRange[1], tilingdata.searchRange2);
  EXPECT_EQ(attrs.searchStep, tilingdata.searchStep);
  EXPECT_EQ(attrs.withOffset, tilingdata.withOffset);
  EXPECT_EQ(attrs.quantBits, tilingdata.quantBits);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_3) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
 
  EXPECT_EQ(attrs.minPercentile, tilingdata.minPercentile);
  EXPECT_EQ(attrs.maxPercentile, tilingdata.maxPercentile);
  EXPECT_EQ(attrs.searchRange[0], tilingdata.searchRange1);
  EXPECT_EQ(attrs.searchRange[1], tilingdata.searchRange2);
  EXPECT_EQ(attrs.searchStep, tilingdata.searchStep);
  EXPECT_EQ(attrs.withOffset, tilingdata.withOffset);
  EXPECT_EQ(attrs.quantBits, tilingdata.quantBits);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_minpercentile_01) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.1;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_minpercentile_02) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 1.1;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_maxpercentile_01) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.1;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_maxpercentile_02) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 1.1;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_searchRange_01) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0, 1};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_searchRange_02) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {1.1, 1.1};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_searchStep_01) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {1, 8193};
  attrs.searchStep = 1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_quantBits_01) {
  vector<vector<int64_t>> input_shapes = {{1024}, {1}, {1}, {1024}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 9;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

 
TEST_F(IFMRTilingTest, run_IFMR_case_invalid_data_length) {
  vector<vector<int64_t>> input_shapes = {{0}, {0}, {0}, {0}};
  vector<vector<int64_t>> output_shapes = {{1}, {1}};
  IFMRAttrs attrs;
  attrs.minPercentile = 0.9;
  attrs.maxPercentile = 0.9;
  attrs.searchRange = {0.7, 1.3};
  attrs.searchStep = 0.1;
  attrs.withOffset = false;
  attrs.quantBits = 8;
  ge::DataType data_type = ge::DT_FLOAT;
 
  IfmrTilingData tilingdata;
 
  auto ret = IFMRTestCase(input_shapes, output_shapes, attrs, data_type, tilingdata);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
