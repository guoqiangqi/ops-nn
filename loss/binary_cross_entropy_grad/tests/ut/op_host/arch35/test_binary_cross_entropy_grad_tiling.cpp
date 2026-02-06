/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "norm/lp_norm_v2/op_host/arch35/lp_norm_v2_tiling_arch35.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;
using namespace ut_util;

using namespace std;

class BinaryCrossEntropyGradTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "BinaryCrossEntropyGradTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "BinaryCrossEntropyGradTiling TearDown" << std::endl;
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


TEST_F(BinaryCrossEntropyGradTiling, BinaryCrossEntropyGrad_tiling_test_1)
{
    std::string opType("BinaryCrossEntropyGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    string compileInfoString = R"({
                                            "hardware_info": {
                                                "UB_SIZE": 253952,
                                                "CORE_NUM": 64,
                                                "socVersion": "Ascend950"
                                            }
                                        })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    // compile info
    Ops::Base::ReduceOpCompileInfo compileInfo;
    compileInfo.vectorCoreNum = 64;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(16 * 4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape xShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape yShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape gradOutShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape outputShape = {{16, 8, 375}, {16, 8, 375}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(
                          {{"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    std::cout << "test>> holder.GetContext end" << std::endl;

    if (tilingFunc == nullptr) {
        std::cout << "test>> tilingFunc is invalid" << std::endl;
    } else {
        std::cout << "test>> tilingFunc is valid" << std::endl;
        EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    }
}

// TEST_F(BinaryCrossEntropyGradTiling, BinaryCrossEntropyGrad_tiling_test_1) {
//   auto opParas = op::BinaryCrossEntropyGrad("BinaryCrossEntropyGrad");

//   vector<vector<int64_t>> input_shapes = {
//       {16, 8, 375},
//       {16, 8, 375},
//       {16, 8, 375},
//   };

//   vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
//   TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, grad_output, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
//   TENSOR_OUTPUT_WITH_SHAPE(opParas, output, input_shapes[0], ge::DT_FLOAT, ge::FORMAT_ND, {});

//   std::string compileInfo = R"({"_fusion_index": [[0], [1, 2]],"reduce_mean_cof_dtype": "float32", "_pattern": "Broadcast", "_ub_factor_align":128, "_flag_info": [false, false, true, true, false, false, false], "_base_info": {"100": [32, 4, 8184, 4088], "210": [32, 4, 10920, 5456]}, "_elewise_vars": {"210000000": [10000, 20000, 30000], "210010000": [10000, 20000, 30000], "221000000": [10000, 10001], "221000001": [10000, 10001, 20000, 30000], "221000002": [10000, 10001, 20000, 30001], "210000004": [10000, 10001, 20001, 30001]}, "_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof"], "221000000": ["_dim_0_0", "_dim_0_1", "cof"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0", "cof"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1", "cof"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1", "cof"]}, "_normal_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "221000000": ["_dim_0_0", "_dim_0_1"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1"]}, "_attr_vars": {"210000000": [], "210010000": [], "221000000": [], "221000001": [], "221000002": [], "221000004": []}, "_custom_vars": {"210000000": ["cof"], "210010000": ["cof"], "221000000": ["cof"], "221000001": ["cof"], "221000002": ["cof"], "221000004": ["cof"]}})";

//   // do tilling, get runInfo
//   std::unique_ptr<uint8_t[]> tilingdata;
//   optiling::BinaryCrossEntropyGradCompileInfo info;
//   EXPECT_EQ(TilingParseTest("BinaryCrossEntropyGrad", compileInfo, &info), ge::GRAPH_SUCCESS);
//   EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
//   gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
//   ASSERT_NE(raw_tiling_data, nullptr);
//   EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "48000 1 1536 934200126 ");
// }

// TEST_F(BinaryCrossEntropyGradTiling, BinaryCrossEntropyGrad_tiling_test_2) {
//   auto opParas = op::BinaryCrossEntropyGrad("BinaryCrossEntropyGrad");

//   vector<vector<int64_t>> input_shapes = {
//       {16, 8, 375},
//       {16, 8, 375},
//       {16, 8, 375},
//   };

//   vector<ge::DataType> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
//   TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, grad_output, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
//   TENSOR_OUTPUT_WITH_SHAPE(opParas, output, input_shapes[0], ge::DT_FLOAT16, ge::FORMAT_ND, {});

//   std::string compileInfo = R"({"_fusion_index": [[0], [1, 2]],"reduce_mean_cof_dtype": "float16", "_pattern": "Broadcast", "_ub_factor_align":128, "_flag_info": [false, false, true, true, false, false, false], "_base_info": {"100": [32, 2, 21840, 10912], "210": [32, 2, 21840, 10912]}, "_elewise_vars": {"210000000": [10000, 20000, 30000], "210010000": [10000, 20000, 30000], "221000000": [10000, 10001], "221000001": [10000, 10001, 20000, 30000], "221000002": [10000, 10001, 20000, 30001], "210000004": [10000, 10001, 20001, 30001]}, "push_status": 1, "_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof", "cof_empty"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof", "cof_empty"], "221000000": ["_dim_0_0", "_dim_0_1", "cof", "cof_empty"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0", "cof", "cof_empty"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1", "cof", "cof_empty"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1", "cof", "cof_empty"]}, "_normal_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "221000000": ["_dim_0_0", "_dim_0_1"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1"]}, "_attr_vars": {"210000000": [], "210010000": [], "221000000": [], "221000001": [], "221000002": [], "221000004": []}, "_custom_vars": {"210000000": ["cof", "cof_empty"], "210010000": ["cof", "cof_empty"], "221000000": ["cof", "cof_empty"], "221000001": ["cof", "cof_empty"], "221000002": ["cof", "cof_empty"], "221000004": ["cof", "cof_empty"]}})";

//   // do tilling, get runInfo
//   std::unique_ptr<uint8_t[]> tilingdata;
//   optiling::BinaryCrossEntropyGradCompileInfo info;
//   EXPECT_EQ(TilingParseTest("BinaryCrossEntropyGrad", compileInfo, &info), ge::GRAPH_SUCCESS);
//   EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
//   gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
//   ASSERT_NE(raw_tiling_data, nullptr);
//   EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "48000 1 1536 350 ");
// }

// TEST_F(BinaryCrossEntropyGradTiling, BinaryCrossEntropyGrad_tiling_test_3) {
//   auto opParas = op::BinaryCrossEntropyGrad("BinaryCrossEntropyGrad");

//   vector<vector<int64_t>> input_shapes = {
//       {16, 8, 375},
//       {16, 8, 375},
//       {8, 375},
//   };

//   vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
//   TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, grad_output, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
//   TENSOR_OUTPUT_WITH_SHAPE(opParas, output, input_shapes[0], ge::DT_FLOAT, ge::FORMAT_ND, {});

//   std::string compileInfo = R"({"_support_broadcast": true, "_use_special_pattern": true, "_fusion_index": [[0], [1, 2]],"reduce_mean_cof_dtype": "float32", "_pattern": "Broadcast", "_ub_factor_align":128, "_base_info": {"100": [32, 4, 8184, 4088], "210": [32, 4, 10920, 5456]}, "_elewise_vars": {"210000000": [10000, 20000, 30000], "210010000": [10000, 20000, 30000], "221000000": [10000, 10001], "221000001": [10000, 10001, 20000, 30000], "221000002": [10000, 10001, 20000, 30001], "210000004": [10000, 10001, 20001, 30001]}, "_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof"], "221000000": ["_dim_0_0", "_dim_0_1", "cof"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0", "cof"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1", "cof"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1", "cof"]}, "_normal_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "221000000": ["_dim_0_0", "_dim_0_1"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1"]}, "_attr_vars": {"210000000": [], "210010000": [], "221000000": [], "221000001": [], "221000002": [], "221000004": []}, "_custom_vars": {"210000000": ["cof"], "210010000": ["cof"], "221000000": ["cof"], "221000001": ["cof"], "221000002": ["cof"], "221000004": ["cof"]}})";

//   // do tilling, get runInfo
//   std::unique_ptr<uint8_t[]> tilingdata;
//   optiling::BinaryCrossEntropyGradCompileInfo info;
//   EXPECT_EQ(TilingParseTest("BinaryCrossEntropyGrad", compileInfo, &info), ge::GRAPH_SUCCESS);
//   EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
//   gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
//   ASSERT_NE(raw_tiling_data, nullptr);
//   EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "16 1 1 1500 934200126 ");
// }

// TEST_F(BinaryCrossEntropyGradTiling, BinaryCrossEntropyGrad_tiling_test_4) {
//   auto opParas = op::BinaryCrossEntropyGrad("BinaryCrossEntropyGrad");

//   vector<vector<int64_t>> input_shapes = {
//       {16, 8, 375},
//       {16, 8, 375},
//       {8, 375},
//   };

//   vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
//   TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shapes[0], dtypes[0], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, y, input_shapes[1], dtypes[1], ge::FORMAT_ND, {});
//   TENSOR_INPUT_WITH_SHAPE(opParas, grad_output, input_shapes[2], dtypes[2], ge::FORMAT_ND, {});
//   TENSOR_OUTPUT_WITH_SHAPE(opParas, output, input_shapes[0], ge::DT_FLOAT, ge::FORMAT_ND, {});

//   std::string compileInfo = R"({"_support_broadcast": true, "_use_special_pattern": true, "_fusion_index": [[0], [1, 2]], "_pattern": "Broadcast", "_ub_factor_align":128, "_flag_info": [false, false, true, true, false, false, false], "_base_info": {"100": [32, 4, 8184, 4088], "210": [32, 4, 10920, 5456]}, "_elewise_vars": {"210000000": [10000, 20000, 30000], "210010000": [10000, 20000, 30000], "221000000": [10000, 10001], "221000001": [10000, 10001, 20000, 30000], "221000002": [10000, 10001, 20000, 30001], "210000004": [10000, 10001, 20001, 30001]}, "_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0", "cof"], "221000000": ["_dim_0_0", "_dim_0_1", "cof"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0", "cof"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1", "cof"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1", "cof"]}, "_normal_vars": {"210000000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "210010000": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"], "221000000": ["_dim_0_0", "_dim_0_1"], "221000001": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_0"], "221000002": ["_dim_0_0", "_dim_0_1", "_block_factor_0", "_ub_factor_1"], "221000004": ["_dim_0_0", "_dim_0_1", "_block_factor_1", "_ub_factor_1"]}, "_attr_vars": {"210000000": [], "210010000": [], "221000000": [], "221000001": [], "221000002": [], "221000004": []}, "_custom_vars": {"210000000": ["cof"], "210010000": ["cof"], "221000000": ["cof"], "221000001": ["cof"], "221000002": ["cof"], "221000004": ["cof"]}})";

//   // do tilling, get runInfo
//   std::unique_ptr<uint8_t[]> tilingdata;
//   optiling::BinaryCrossEntropyGradCompileInfo info;
//   EXPECT_EQ(TilingParseTest("BinaryCrossEntropyGrad", compileInfo, &info), ge::GRAPH_SUCCESS);
//   EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
//   gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
//   ASSERT_NE(raw_tiling_data, nullptr);
//   EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), "16 1 1 1500 ");
// }