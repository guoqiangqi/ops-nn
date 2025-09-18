/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <gtest/gtest.h>
#include "register/op_impl_registry_base.h"
#include "kernel_run_context_facker.h"
#include "common/utils/ut_op_common.h"

class AssertRt2UTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "AssertRt2UTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "AssertRt2UTest TearDown" << std::endl;
  }
};

TEST_F(AssertRt2UTest, InferShape4PrintV3_SUCCESS) {
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV3"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV3")->infer_shape;
  ASSERT_NE(infer_shape_func, nullptr);

  gert::StorageShape x0_shape = {{3}, {3}};
  gert::StorageShape y0_shape = {{3}, {3}};
  auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(1, 1)
                    .IrInputNum(1)
                    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .InputShapes({&x0_shape})
                    .OutputShapes({&y0_shape})
                    .Build();
  EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}


TEST_F(AssertRt2UTest, InferDataType4PrintV3_SUCCESS) {
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV3"), nullptr);
    auto infer_datatype_func = gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV3")->infer_datatype;
    ASSERT_NE(infer_datatype_func, nullptr);
    auto context_holder = gert::InferDataTypeContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .NodeInputTd(0, ge::DT_STRING, ge::FORMAT_ND, ge::FORMAT_ND)
                            .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_datatype_func(context), ge::GRAPH_SUCCESS);
  }

  TEST_F(AssertRt2UTest, InferShape4PrintV2_SUCCESS) {
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV2"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV2")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);
  
    gert::StorageShape x0_shape = {{}, {}};
  
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 0)
                      .IrInputNum(1)
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes({&x0_shape})
                      .Build();
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
  }

  TEST_F(AssertRt2UTest, InferShape4PrintV2_Failed) {
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV2"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("PrintV2")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);
  
    gert::StorageShape x0_shape = {{3}, {3}};
  
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 0)
                      .IrInputNum(1)
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes({&x0_shape})
                      .Build();
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
  }

  TEST_F(AssertRt2UTest, InferShape4Assert_succ) {
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Assert"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Assert")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);
  
    gert::StorageShape x0_shape = {{3}, {3}};
  
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 0)
                      .IrInputNum(1)
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes({&x0_shape})
                      .Build();
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
  }