/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /* !
 * \file test_scatter_elements_with_sorted_tiling.cpp
 * \brief the ut of scatter_elements_with_sorted_tiling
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
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class ScatterElementsWithSortedTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ScatterElementsWithSortedTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ScatterElementsWithSortedTiling TearDown" << std::endl;
  }
};

static string to_string(const std::stringstream& tiling_data) {
  auto data = tiling_data.str();
  string result;
  int64_t tmp = 0;
  for (size_t i = 0; i < data.length(); i += sizeof(int64_t)) {
    memcpy(&tmp, data.c_str() + i, sizeof(tmp));
    result += std::to_string(tmp);
    result += " ";
  }

  return result;
}

struct ScatterElementsWithSortedOpsParamInfos {
  ge::DataType dataDtype;
  ge::DataType indicesDtype;
  gert::StorageShape dataShape;
  gert::StorageShape indicesShape;
  int64_t axis;
  int64_t reduction;
};

static void ExecuteTestCase(const ScatterElementsWithSortedOpsParamInfos& paramInfos,
  ge::graphStatus status = ge::GRAPH_SUCCESS)
{
  string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
  map<string, string> socInfos;
  map<string, string> aicoreSpec;
  map<string, string> intrinsics;

  GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

  fe::PlatFormInfos platformInfo;
  platformInfo.Init();

  struct ScatterElementsWithSortedCompileInfo {} compileInfo;

  std::string opType("ScatterElementsWithSorted");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
  auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

  auto param = gert::TilingData::CreateCap(4096);
  auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
  auto wsSize = reinterpret_cast<gert::ContinuousVector *>(workspaceSizeHoler.get());
  ASSERT_NE(param, nullptr);
  gert::StorageShape dataShape = paramInfos.dataShape;
  gert::StorageShape indicesShape = paramInfos.indicesShape;
  int64_t axis = paramInfos.axis;
  int64_t reduction = paramInfos.reduction;

  auto holder = gert::TilingContextFaker()
                  .NodeIoNum(2, 1)
                  .IrInstanceNum({1, 1})
                  .InputShapes({&dataShape, &indicesShape})
                  .OutputShapes({&dataShape})
                  .CompileInfo(&compileInfo)
                  .PlatformInfo(reinterpret_cast<char *>(&platformInfo))
                  .NodeInputTd(0, paramInfos.dataDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeInputTd(1, paramInfos.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeOutputTd(0, paramInfos.dataDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)},
                              {"reduction", Ops::NN::AnyValue::CreateFrom<int64_t>(reduction)}})
                  .TilingData(param.get())
                  .Workspace(wsSize)
                  .Build();
  gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
  ASSERT_NE(tilingContext, nullptr);
  auto infos = tilingContext->GetPlatformInfo();
  ASSERT_NE(infos, nullptr);
  infos->SetPlatformRes("SoCInfo", socInfos);
  infos->SetPlatformRes("AICoreSpec", aicoreSpec);
  infos->SetCoreNumByCoreType("AICore");
  infos->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

  EXPECT_EQ(tilingFunc(tilingContext), status);
}

TEST_F(ScatterElementsWithSortedTiling, ScatterElementsWithSorted_tiling_fp32_int32_axis0) {
  ScatterElementsWithSortedOpsParamInfos paramInfos;
  paramInfos.dataDtype = ge::DT_FLOAT;
  paramInfos.indicesDtype = ge::DT_INT32;
  paramInfos.dataShape = {{128, 256}, {128, 256}};
  paramInfos.indicesShape = {{64, 256}, {64, 256}};
  paramInfos.axis = 0;
  paramInfos.reduction = 0;

  ExecuteTestCase(paramInfos);
}

TEST_F(ScatterElementsWithSortedTiling, ScatterElementsWithSorted_tiling_fp32_int32_axis1) {
  ScatterElementsWithSortedOpsParamInfos paramInfos;
  paramInfos.dataDtype = ge::DT_FLOAT;
  paramInfos.indicesDtype = ge::DT_INT32;
  paramInfos.dataShape = {{128, 256}, {128, 256}};
  paramInfos.indicesShape = {{128, 64}, {128, 64}};
  paramInfos.axis = 1;
  paramInfos.reduction = 0;

  ExecuteTestCase(paramInfos);
}

TEST_F(ScatterElementsWithSortedTiling, ScatterElementsWithSorted_tiling_fp32_int64_axis0) {
  ScatterElementsWithSortedOpsParamInfos paramInfos;
  paramInfos.dataDtype = ge::DT_FLOAT;
  paramInfos.indicesDtype = ge::DT_INT64;
  paramInfos.dataShape = {{64, 128}, {64, 128}};
  paramInfos.indicesShape = {{32, 128}, {32, 128}};
  paramInfos.axis = 0;
  paramInfos.reduction = 0;

  ExecuteTestCase(paramInfos);
}

TEST_F(ScatterElementsWithSortedTiling, ScatterElementsWithSorted_tiling_fp16_int32_axis0) {
  ScatterElementsWithSortedOpsParamInfos paramInfos;
  paramInfos.dataDtype = ge::DT_FLOAT16;
  paramInfos.indicesDtype = ge::DT_INT32;
  paramInfos.dataShape = {{256, 512}, {256, 512}};
  paramInfos.indicesShape = {{128, 512}, {128, 512}};
  paramInfos.axis = 0;
  paramInfos.reduction = 0;

  ExecuteTestCase(paramInfos);
}

TEST_F(ScatterElementsWithSortedTiling, ScatterElementsWithSorted_tiling_int32_int32_axis0) {
  ScatterElementsWithSortedOpsParamInfos paramInfos;
  paramInfos.dataDtype = ge::DT_INT32;
  paramInfos.indicesDtype = ge::DT_INT32;
  paramInfos.dataShape = {{64, 128}, {64, 128}};
  paramInfos.indicesShape = {{32, 128}, {32, 128}};
  paramInfos.axis = 0;
  paramInfos.reduction = 0;

  ExecuteTestCase(paramInfos);
}

TEST_F(ScatterElementsWithSortedTiling, ScatterElementsWithSorted_tiling_fp32_int32_3d_axis1) {
  ScatterElementsWithSortedOpsParamInfos paramInfos;
  paramInfos.dataDtype = ge::DT_FLOAT;
  paramInfos.indicesDtype = ge::DT_INT32;
  paramInfos.dataShape = {{32, 64, 128}, {32, 64, 128}};
  paramInfos.indicesShape = {{32, 32, 128}, {32, 32, 128}};
  paramInfos.axis = 1; 
  paramInfos.reduction = 0;

  ExecuteTestCase(paramInfos);
}

TEST_F(ScatterElementsWithSortedTiling, ScatterElementsWithSorted_tiling_fp32_int32_reduction_add) {
  ScatterElementsWithSortedOpsParamInfos paramInfos;
  paramInfos.dataDtype = ge::DT_FLOAT;
  paramInfos.indicesDtype = ge::DT_INT32;
  paramInfos.dataShape = {{128, 256}, {128, 256}};
  paramInfos.indicesShape = {{64, 256}, {64, 256}};
  paramInfos.axis = 0;
  paramInfos.reduction = 1;

  ExecuteTestCase(paramInfos);
}