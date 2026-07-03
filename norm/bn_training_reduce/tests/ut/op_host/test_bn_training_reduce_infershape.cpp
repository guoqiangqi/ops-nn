/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"

std::vector<int64_t> ToVectorForBNTrainingReduce(const gert::Shape& shape) {
  size_t shape_size = shape.GetDimNum();
  std::vector<int64_t> shape_vec(shape_size, 0);

  for (size_t i = 0; i < shape_size; i++) {
    shape_vec[i] = shape.GetDim(i);
  }
  return shape_vec;
}

class BNTrainingReduce : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "BNTrainingReduce Proto Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "BNTrainingReduce Proto Test TearDown" << std::endl;
    }
};

TEST_F(BNTrainingReduce, BNTrainingReduce_infershape_nchw_case_0)
{
    gert::StorageShape input_shape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape sum_shape = {{3}, {3}};
    gert::StorageShape square_sum_shape = {{3}, {3}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&sum_shape, &square_sum_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->infer_shape;
    ge::graphStatus ret = infer_shape_func(context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected_sum_shape = {3};
    auto sum_shape_out = context->GetOutputShape(0);
    EXPECT_EQ(ToVectorForBNTrainingReduce(*sum_shape_out), expected_sum_shape);

    auto square_sum_shape_out = context->GetOutputShape(1);
    EXPECT_EQ(ToVectorForBNTrainingReduce(*square_sum_shape_out), expected_sum_shape);
}

TEST_F(BNTrainingReduce, BNTrainingReduce_infershape_nhwc_case_0)
{
    gert::StorageShape input_shape = {{2, 4, 5, 3}, {2, 4, 5, 3}};
    gert::StorageShape sum_shape = {{3}, {3}};
    gert::StorageShape square_sum_shape = {{3}, {3}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&sum_shape, &square_sum_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->infer_shape;
    ge::graphStatus ret = infer_shape_func(context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected_sum_shape = {3};
    auto sum_shape_out = context->GetOutputShape(0);
    EXPECT_EQ(ToVectorForBNTrainingReduce(*sum_shape_out), expected_sum_shape);
}

TEST_F(BNTrainingReduce, BNTrainingReduce_infershape_ncdhw_case_0)
{
    gert::StorageShape input_shape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape sum_shape = {{3}, {3}};
    gert::StorageShape square_sum_shape = {{3}, {3}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&sum_shape, &square_sum_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->infer_shape;
    ge::graphStatus ret = infer_shape_func(context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    std::vector<int64_t> expected_sum_shape = {3};
    auto sum_shape_out = context->GetOutputShape(0);
    EXPECT_EQ(ToVectorForBNTrainingReduce(*sum_shape_out), expected_sum_shape);
}

TEST_F(BNTrainingReduce, BNTrainingReduce_infershape_bf16_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingReduce")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_BF16;
        ge::DataType output_sum_ref = ge::DT_FLOAT;
        ge::DataType output_square_sum_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(1)
                                  .NodeIoNum(1, 2)
                                  .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&input_ref})
                                  .OutputDataTypes({&output_sum_ref, &output_square_sum_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_sum_ref);
        EXPECT_EQ(context->GetOutputDataType(1), output_square_sum_ref);
    }
}
