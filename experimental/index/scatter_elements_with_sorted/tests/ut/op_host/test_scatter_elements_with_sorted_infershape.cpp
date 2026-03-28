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
 * \file test_scatter_elements_with_sorted_infershape.cpp
 * \brief the ut of scatter_elements_with_sorted infershape
 */

#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

using namespace ge;

class ScatterElementsWithSortedInferShape : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ScatterElementsWithSortedInferShape SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ScatterElementsWithSortedInferShape TearDown" << std::endl;
  }
};

TEST_F(ScatterElementsWithSortedInferShape, infer_shape_test_2d) {
  fe::PlatformInfo platformInfo;
  fe::OptionalInfo optiCompilationInfo;
  platformInfo.soc_info.ai_core_cnt = 40;
  platformInfo.str_info.short_soc_version = "Ascend950";
  optiCompilationInfo.soc_version = "Ascend950";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterElementsWithSorted"), nullptr);
  auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterElementsWithSorted")->infer_shape;
  ASSERT_NE(inferShapeFunc, nullptr);

  gert::Shape dataShape = {128, 256};
  gert::Shape indicesShape = {64, 256};
  gert::Shape outputShape = {};

  auto holder = gert::InferShapeContextFaker()
                  .NodeIoNum(2, 1)
                  .IrInputNum({2})
                  .InputShapes({&dataShape, &indicesShape})
                  .OutputShapes({&outputShape})
                  .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                              {"reduction", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                  .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .Build();

  ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

  auto resultShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
  ASSERT_EQ(resultShape->GetDimNum(), 2);
  ASSERT_EQ(resultShape->GetDim(0), 128);
  ASSERT_EQ(resultShape->GetDim(1), 256);
}

TEST_F(ScatterElementsWithSortedInferShape, infer_shape_test_3d) {
  fe::PlatformInfo platformInfo;
  fe::OptionalInfo optiCompilationInfo;
  platformInfo.soc_info.ai_core_cnt = 40;
  platformInfo.str_info.short_soc_version = "Ascend950";
  optiCompilationInfo.soc_version = "Ascend950";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterElementsWithSorted"), nullptr);
  auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterElementsWithSorted")->infer_shape;
  ASSERT_NE(inferShapeFunc, nullptr);

  gert::Shape dataShape = {32, 64, 128};
  gert::Shape indicesShape = {32, 32, 128};
  gert::Shape outputShape = {};

  auto holder = gert::InferShapeContextFaker()
                  .NodeIoNum(2, 1)
                  .IrInputNum({2})
                  .InputShapes({&dataShape, &indicesShape})
                  .OutputShapes({&outputShape})
                  .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                              {"reduction", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                  .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .Build();

  ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

  auto resultShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
  ASSERT_EQ(resultShape->GetDimNum(), 3);
  ASSERT_EQ(resultShape->GetDim(0), 32);
  ASSERT_EQ(resultShape->GetDim(1), 64);
  ASSERT_EQ(resultShape->GetDim(2), 128);
}

TEST_F(ScatterElementsWithSortedInferShape, infer_shape_test_1d) {
  fe::PlatformInfo platformInfo;
  fe::OptionalInfo optiCompilationInfo;
  platformInfo.soc_info.ai_core_cnt = 40;
  platformInfo.str_info.short_soc_version = "Ascend950";
  optiCompilationInfo.soc_version = "Ascend950";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterElementsWithSorted"), nullptr);
  auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterElementsWithSorted")->infer_shape;
  ASSERT_NE(inferShapeFunc, nullptr);

  gert::Shape dataShape = {256};
  gert::Shape indicesShape = {64};
  gert::Shape outputShape = {};

  auto holder = gert::InferShapeContextFaker()
                  .NodeIoNum(2, 1)
                  .IrInputNum({2})
                  .InputShapes({&dataShape, &indicesShape})
                  .OutputShapes({&outputShape})
                  .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                              {"reduction", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                  .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .Build();

  ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

  auto resultShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
  ASSERT_EQ(resultShape->GetDimNum(), 1);
  ASSERT_EQ(resultShape->GetDim(0), 256);
}