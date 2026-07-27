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

    gert::Tensor indicesMinTensor = {
        {{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_INT64, nullptr};
    gert::Tensor indicesMaxTensor = {
        {{5, 2}, {5, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_INT64, nullptr};
    gert::Range<gert::Tensor> indicesTensorRange(&indicesMinTensor, &indicesMaxTensor);

    gert::Tensor valuesMinTensor = {
        {{2}, {2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_FLOAT, nullptr};
    gert::Tensor valuesMaxTensor = {
        {{5}, {5}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_FLOAT, nullptr};
    gert::Range<gert::Tensor> valuesTensorRange(&valuesMinTensor, &valuesMaxTensor);

    int64_t denseShapeData[] = {3, 4};
    gert::Tensor denseShapeTensor = {
        {{2}, {2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_INT64, denseShapeData};
    gert::Range<gert::Tensor> denseShapeTensorRange(&denseShapeTensor, &denseShapeTensor);

    gert::Tensor defaultValueTensor = {
        {{}, {}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, ge::DT_FLOAT, nullptr};
    gert::Range<gert::Tensor> defaultValueTensorRange(&defaultValueTensor, &defaultValueTensor);

    gert::InferShapeRangeContextFaker faker;
    faker.SetOpType("SparseFillEmptyRows")
        .IrInputNum(4)
        .NodeIoNum(4, 4)
        .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputTensorsRange({&indicesTensorRange, &valuesTensorRange, &denseShapeTensorRange, &defaultValueTensorRange});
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
