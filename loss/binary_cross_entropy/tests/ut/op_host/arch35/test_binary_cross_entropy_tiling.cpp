/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.

 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.You may not use this file except in compliance with the License.

 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 */
#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include "register/op_tiling_registry.h"
#include "nn_norm_ops.h"
#include "array_ops.h"
#include "common_unittest.h"
#include "test_cube_util.h"
#include "../../../op_host/binary_cross_entropy_tiling.h"

using namespace std;

class BinaryCrossEntropyTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "BinaryCrossEntropyTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "BinaryCrossEntropyTiling TearDown" << std::endl;
  }
};

static string to_string(const std::stringstream &tiling_data) {
  auto data = tiling_data.str();
  string result;
  int32_t tmp = 0;
  for (size_t i = 0; i < data.length(); i += sizeof(int32_t)) {
    memcpy(&tmp, data.c_str() + i, sizeof(tmp));
    result += std::to_string(tmp);
    result += " ";
  }

  return result;
}

using namespace ge;
#include "common/utils/ut_op_util.h"
using namespace ut_util;

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_1) {
  auto opParas = op::BinaryCrossEntropy("BinaryCrossEntropy");

  vector<vector<int64_t>> input_shapes = {
      {11},
      {11},
      {11},
  };

  vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, weight, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, output, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {});
  std::string compileInfo = R"({"reduction": "mean",
  "_reduce_vars": {"400": [20000,20001,30000, 40000]},
  "_ori_axis": [0], "reduce_mean_cof_dtype": "float32", "_pattern": "CommReduce", "_zero_ub_factor": 7936,
  "_common_info": [32, 1, 8, 1, 1], "_pattern_info": [5, 4], 
  "_ub_info": [[8064, 7936],[8064, 7936]], "_ub_info_rf": [[8064, 7936],[8064, 7936]],
  "_idx_before_reduce": 0, "push_status": 1, "_var":{"-1000500": ["_dim_1","_block_factor", "_ub_factor", "cof"], "-1100500": ["_dim_1","_block_factor", "_ub_factor", "cof"], "500": ["_dim_1","_block_factor", "_ub_factor", "cof"], "100500": ["_dim_1","_block_factor", "_ub_factor", "cof"], "2147483647": ["_dim_1", "cof"], "-400": ["_dim_0", "_dim_1","_block_factor", "_ub_factor", "cof"], "-100400": ["_dim_0", "_dim_1","_block_factor", "_ub_factor", "cof"], "1000400": ["_dim_0", "_dim_1","_block_factor", "_ub_factor", "cof"], "1100400": ["_dim_0", "_dim_1","_block_factor", "_ub_factor", "cof"]}, "_normal_vars": {"-1000500": ["_dim_1", "_block_factor", "_ub_factor"], "-1100500": ["_dim_1", "_block_factor", "_ub_factor"], "500": ["_dim_1", "_block_factor", "_ub_factor"], "100500": ["_dim_1", "_block_factor", "_ub_factor"], "2147483647": ["_dim_1"], "-400": ["_dim_0", "_dim_1", "_block_factor", "_ub_factor"], "-100400": ["_dim_0", "_dim_1", "_block_factor", "_ub_factor"], "1000400": ["_dim_0", "_dim_1", "_block_factor", "_ub_factor"], "1100400": ["_dim_0", "_dim_1", "_block_factor", "_ub_factor"]}, "_attr_vars":{"-1000500": [], "-1100500": [], "500": [], "100500": [], "2147483647": [], "-400": [], "-100400": [], "1000400": [], "1100400": []}, "_custom_vars": {"-1000500": ["cof"], "-1100500": ["cof"], "500": ["cof"], "100500": ["cof"], "2147483647": ["cof"], "-400": ["cof"], "-100400": ["cof"], "1000400": ["cof"], "1100400": ["cof"]}})";

  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::BinaryCrossEntropyCompileInfo info;
  EXPECT_EQ(TilingParseTest("BinaryCrossEntropy", compileInfo, &info), ge::GRAPH_SUCCESS);
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "1 11 1 1 1035611788 ");
}

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_2) {
  auto opParas = op::BinaryCrossEntropy("BinaryCrossEntropy");

  vector<vector<int64_t>> input_shapes = {
      {11},
      {11},
      {11},
  };

  vector<ge::DataType> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, weight, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, output, {1}, ge::DT_FLOAT16, ge::FORMAT_ND, {});
  std::string compileInfo = R"({"reduction": "mean",
  "_reduce_vars": {"400": [20000,20001,30000, 40000]},
  "_ori_axis": [0], "reduce_mean_cof_dtype": "float16", "_pattern": "CommReduce", "_zero_ub_factor": 16000,
  "_common_info": [32, 1, 16, 0, 1], "_pattern_info": [5, 4], "_ub_info": [[16256, 16000],[16256, 16000]], "_ub_info_rf": [[16256, 16000],[16256, 16000]],
  "_idx_before_reduce": 0, "push_status": 1, "_var":{"-1000500": ["_dim_1","_block_factor", "_ub_factor", "cof", "cof_empty"], "-1100500": ["_dim_1","_block_factor", "_ub_factor", "cof", "cof_empty"], "2147483647": ["_dim_1", "cof", "cof_empty"], "-400": ["_dim_0", "_dim_1","_block_factor", "_ub_factor", "cof", "cof_empty"], "-100400": ["_dim_0", "_dim_1","_block_factor", "_ub_factor", "cof", "cof_empty"]}, "_normal_vars": {"-1000500": ["_dim_1", "_block_factor", "_ub_factor"], "-1100500": ["_dim_1", "_block_factor", "_ub_factor"], "2147483647": ["_dim_1"], "-400": ["_dim_0", "_dim_1", "_block_factor", "_ub_factor"], "-100400": ["_dim_0", "_dim_1", "_block_factor", "_ub_factor"]}, "_attr_vars":{"-1000500": [], "-1100500": [], "2147483647": [], "-400": [], "-100400": []}, "_custom_vars": {"-1000500": ["cof", "cof_empty"], "-1100500": ["cof", "cof_empty"], "2147483647": ["cof", "cof_empty"], "-400": ["cof", "cof_empty"], "-100400": ["cof", "cof_empty"]}})";

  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::BinaryCrossEntropyCompileInfo info;
  EXPECT_EQ(TilingParseTest("BinaryCrossEntropy", compileInfo, &info), ge::GRAPH_SUCCESS);
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "1 11 1 1 11729 ");
}


TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_3) {
  auto opParas = op::BinaryCrossEntropy("BinaryCrossEntropy");

  vector<vector<int64_t>> input_shapes = {
      {0},
      {11},
      {11},
  };

  vector<ge::DataType> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, weight, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, output, {1}, ge::DT_FLOAT16, ge::FORMAT_ND, {});
  std::string compileInfo = R"({"reduction": "mean",
  "_reduce_vars": {"9223372036854775807": [20000, 30000, 40000]},
  "_ori_axis": [0, 1, 2, 3], "reduce_mean_cof_dtype": "float32", "_pattern": "CommReduce", "_common_info": [32, 1, 16, 0, 1],
  "_empty_tensor_info": [32, 16, 4, 128, 6536], "_idx_before_reduce": 0, "_vars":{"9223372036854775807": ["_dim_0", "_block_factor_0", "_ub_factor_0", "cof"]}, "_normal_vars": {"9223372036854775807": ["_dim_0", "_block_factor_0", "_ub_factor_0"]}, "_custom_vars": {"9223372036854775807": ["cof"]}})";

  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::BinaryCrossEntropyCompileInfo info;
  EXPECT_EQ(TilingParseTest("BinaryCrossEntropy", compileInfo, &info), ge::GRAPH_SUCCESS);
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "1 1 1 ");
}


TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_4) {
  auto opParas = op::BinaryCrossEntropy("BinaryCrossEntropy");

  vector<vector<int64_t>> input_shapes = {
      {64, 1, 1, 1},
      {64, 1, 1, 1},
      {64, 1, 1, 1},
  };

  vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(opParas, weight, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, output, input_shapes[0], ge::DT_FLOAT, ge::FORMAT_ND, {});
  std::string compileInfo = R"({"_base_info":{"100":[48,4,9816,4904]},"_custom_vars":{"210000000":[],"210010000":[],"2147483647":[]},"_elewise_disable_fuse":false,"_elewise_vars":{"210000000":[10000,20000,30000],"210010000":[10000,20000,30000]},"_enable_fractal_format":false,"_enable_vector_core":false,"_inputs_ele_in_block":[16,16],"_int64_mode":true,"_is_const_shapes":false,"_is_pure_elewise":true,"_max_out_dtype_num":8,"_normal_vars":{"210000000":["_dim_0_0","_block_factor_0","_ub_factor_0"],"210010000":["_dim_0_0","_block_factor_0","_ub_factor_0"],"2147483647":[]},"_pattern":"ElemWise","_sgt_cube_vector_core_type":"VectorCore","_ub_block_size":32,"_ub_factor_align":128,"_vars":{"210000000":["_dim_0_0","_block_factor_0","_ub_factor_0"],"210010000":["_dim_0_0","_block_factor_0","_ub_factor_0"],"2147483647":[]},"reduction":"none","tiling_type":null})";

  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::BinaryCrossEntropyCompileInfo info;
  EXPECT_EQ(TilingParseTest("BinaryCrossEntropy", compileInfo, &info), ge::GRAPH_SUCCESS);
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "64 0 64 0 64 0 ");
}

static void DoBinaryCrossEntropyTilingCase(std::initializer_list<int64_t>& xShape, std::initializer_list<int64_t>& yShape,
                                          std::initializer_list<int64_t>& weightShape, std::initializer_list<int64_t>& outputShape,
                                          ge::DataType inputDtype, std::string reduction)
{
  gert::StorageShape input0_shape = {xShape, xShape};
  gert::StorageShape input1_shape = {yShape, yShape};
  gert::StorageShape input2_shape = {weightShape, weightShape};
  gert::StorageShape output0_shape = {outputShape, outputShape};
  string compile_info_string = R"({
    "hardware_info": {"UB_SIZE": 253952, "CORE_NUM": 64}
                                })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  map<string, string> soc_version_infos = { { "Short_SoC_version", "Ascend910_95" } };
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();

  // compile info
  optiling::BinaryCrossEntropyCompileInfo compile_info;
  compile_info.isAscendC = true;
  compile_info.coreNum = 64;

  string op_type("BinaryCrossEntropy");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingParseFunc simulate
  compile_info_string = R"({"device_id": null})";
  auto kernel_holder =
      gert::KernelRunContextFaker()
          .KernelIONum(2, 1)
          .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
          .Outputs({&compile_info})
          .Build();
  ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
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
                    .NodeIoNum(3, 1)
                    .IrInstanceNum({1, 1, 1})
                    .InputShapes({&input0_shape, &input1_shape, &input2_shape})
                    .OutputShapes({&output0_shape})
                    .CompileInfo(&compile_info)
                    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                    .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeAttrs({{"reduction", ge::AnyValue::CreateFrom<std::string>(reduction)}})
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

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_5) {
  std::initializer_list<int64_t> xShape = {11};
  std::initializer_list<int64_t> yShape = {11};
  std::initializer_list<int64_t> weightShape = {11};
  std::initializer_list<int64_t> outputShape = {11};
  std::string reduction = "mean";
  DoBinaryCrossEntropyTilingCase(xShape, yShape, weightShape, outputShape, ge::DT_FLOAT16, reduction);
}

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_6) {
  std::initializer_list<int64_t> xShape = {11};
  std::initializer_list<int64_t> yShape = {11};
  std::initializer_list<int64_t> weightShape = {11};
  std::initializer_list<int64_t> outputShape = {11};
  std::string reduction = "none";
  DoBinaryCrossEntropyTilingCase(xShape, yShape, weightShape, outputShape, ge::DT_FLOAT16, reduction);
}

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_7) {
  std::initializer_list<int64_t> xShape = {11};
  std::initializer_list<int64_t> yShape = {11};
  std::initializer_list<int64_t> weightShape = {11};
  std::initializer_list<int64_t> outputShape = {11};
  std::string reduction = "sum";
  DoBinaryCrossEntropyTilingCase(xShape, yShape, weightShape, outputShape, ge::DT_FLOAT16, reduction);
}

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_8) {
  std::initializer_list<int64_t> xShape = {11};
  std::initializer_list<int64_t> yShape = {11};
  std::initializer_list<int64_t> weightShape = {11};
  std::initializer_list<int64_t> outputShape = {11};
  std::string reduction = "mean";
  DoBinaryCrossEntropyTilingCase(xShape, yShape, weightShape, outputShape, ge::DT_FLOAT, reduction);
}

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_9) {
  std::initializer_list<int64_t> xShape = {11};
  std::initializer_list<int64_t> yShape = {11};
  std::initializer_list<int64_t> weightShape = {11};
  std::initializer_list<int64_t> outputShape = {11};
  std::string reduction = "none";
  DoBinaryCrossEntropyTilingCase(xShape, yShape, weightShape, outputShape, ge::DT_FLOAT, reduction);
}

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_10) {
  std::initializer_list<int64_t> xShape = {11};
  std::initializer_list<int64_t> yShape = {11};
  std::initializer_list<int64_t> weightShape = {11};
  std::initializer_list<int64_t> outputShape = {11};
  std::string reduction = "sum";
  DoBinaryCrossEntropyTilingCase(xShape, yShape, weightShape, outputShape, ge::DT_FLOAT, reduction);
}

TEST_F(BinaryCrossEntropyTiling, BinaryCrossEntropy_tiling_test_11) {
  std::initializer_list<int64_t> xShape = {11};
  std::initializer_list<int64_t> yShape = {11};
  std::initializer_list<int64_t> weightShape = {11};
  std::initializer_list<int64_t> outputShape = {11};
  std::string reduction = "mean";
  DoBinaryCrossEntropyTilingCase(xShape, yShape, weightShape, outputShape, ge::DT_BF16, reduction);
}