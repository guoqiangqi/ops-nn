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

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "runtime/infer_shape_range_context.h"
#include "../../../op_graph/sparse_fill_empty_rows_proto.h"

namespace {
class SparseFillEmptyRowsInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SparseFillEmptyRowsInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SparseFillEmptyRowsInfershapeTest TearDown" << std::endl; }
};
} // namespace

TEST_F(SparseFillEmptyRowsInfershapeTest, InferShapeRangeWithConstDenseShape)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseFillEmptyRows");
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeRangeFunc = opImpl->infer_shape_range;
    ASSERT_NE(inferShapeRangeFunc, nullptr);

    int64_t denseShapeData[] = {3, 4};
    gert::Tensor denseShapeTensor = {
        {{2}, {2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_INT64, denseShapeData};
    gert::Range<gert::Tensor> denseShapeTensorRange(&denseShapeTensor, &denseShapeTensor);

    gert::Shape indicesMin{2, 2};
    gert::Shape indicesMax{5, 2};
    gert::Range<gert::Shape> indicesRange(&indicesMin, &indicesMax);
    gert::Shape valuesMin{2};
    gert::Shape valuesMax{5};
    gert::Range<gert::Shape> valuesRange(&valuesMin, &valuesMax);
    gert::Shape denseShapeMin{2};
    gert::Shape denseShapeMax{2};
    gert::Range<gert::Shape> denseShapeRange(&denseShapeMin, &denseShapeMax);
    gert::Shape defaultValueShape{};
    gert::Range<gert::Shape> defaultValueRange(&defaultValueShape, &defaultValueShape);

    gert::Tensor dummyTensor = {{{1}, {1}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_INT64, nullptr};
    gert::Range<gert::Tensor> dummyTensorRange(&dummyTensor, &dummyTensor);

    gert::Shape nullShape{};
    gert::Range<gert::Shape> yIndicesRange(&nullShape, &nullShape);
    gert::Range<gert::Shape> yValuesRange(&nullShape, &nullShape);
    gert::Range<gert::Shape> emptyRowIndicatorRange(&nullShape, &nullShape);
    gert::Range<gert::Shape> reverseIndexMapRange(&nullShape, &nullShape);

    gert::InferShapeRangeContextFaker faker;
    faker.IrInputNum(4)
        .NodeIoNum(4, 4)
        .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputShapeRanges({&indicesRange, &valuesRange, &denseShapeRange, &defaultValueRange})
        .OutputShapeRanges({&yIndicesRange, &yValuesRange, &emptyRowIndicatorRange, &reverseIndexMapRange})
        .InputTensorsRange({&dummyTensorRange, &dummyTensorRange, &denseShapeTensorRange, &dummyTensorRange});
    auto contextHolder = std::move(static_cast<gert::OpInferShapeRangeContextBuilder&>(faker)).Build();
    auto context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    ASSERT_EQ(inferShapeRangeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMin()->GetDim(0), 1);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMin()->GetDim(1), 2);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMax()->GetDim(0), 12);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMax()->GetDim(1), 2);
    EXPECT_EQ(context->GetOutputShapeRange(1)->GetMin()->GetDim(0), 1);
    EXPECT_EQ(context->GetOutputShapeRange(1)->GetMax()->GetDim(0), 12);
    EXPECT_EQ(context->GetOutputShapeRange(2)->GetMin()->GetDim(0), 3);
    EXPECT_EQ(context->GetOutputShapeRange(2)->GetMax()->GetDim(0), 3);
    EXPECT_EQ(context->GetOutputShapeRange(3)->GetMin()->GetDim(0), 5);
    EXPECT_EQ(context->GetOutputShapeRange(3)->GetMax()->GetDim(0), 5);
}
