/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gather_nd_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <vector>
#include "infer_shape_context_faker.h"
#include "infer_shape_case_executor.h"

namespace {
const std::vector<uint32_t> kInputIrInstance{1, 1};
const std::vector<uint32_t> kOutputIrInstance{1};

using TensorDesc = gert::InfershapeContextPara::TensorDescription;
using OpAttr = gert::InfershapeContextPara::OpAttr;
} // namespace

class GatherNdProto : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Basic: x=[4,3], indices=[2,2] -> y=[2]
// last_dim=2 == x dims, so all x dims are indexed, only batch dim remains
TEST_F(GatherNdProto, case_basic)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// x=[4,3,5], indices=[2,2] -> y=[2,5]
// last_dim=2, skip x[0]=4, x[1]=3, keep x[2]=5
TEST_F(GatherNdProto, case_x3d_indices2d)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3, 5}, {4, 3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2, 5}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// x=[4,3,5,6], indices=[2,3,2] -> y=[2,3,5,6]
// batch=[2,3], last_dim=2, skip x[0]=4, x[1]=3, keep x[2]=5, x[3]=6
TEST_F(GatherNdProto, case_x4d_indices3d)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3, 5, 6}, {4, 3, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{2, 3, 2}, {2, 3, 2}}, ge::DT_INT64, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2, 3, 5, 6}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// x=[4,3,5], indices=[2,1] -> y=[2,3,5]
// last_dim=1, skip x[0]=4, keep x[1]=3, x[2]=5
TEST_F(GatherNdProto, case_x3d_indices_last1)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3, 5}, {4, 3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 1}, {2, 1}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2, 3, 5}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// x=[4,3,5,6], indices=[2,3,3] -> y=[2,3,6]
// last_dim=3, skip x[0]=4, x[1]=3, x[2]=5, keep x[3]=6
TEST_F(GatherNdProto, case_x4d_indices_last3)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3, 5, 6}, {4, 3, 5, 6}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2, 3, 3}, {2, 3, 3}}, ge::DT_INT64, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2, 3, 6}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// Negative: indices rank < 1 (0D indices) -> GRAPH_FAILED
TEST_F(GatherNdProto, case_indices_rank_0)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {};
    ExecuteTestCase(para, ge::GRAPH_FAILED, expectShapes);
}

// Negative: indices last dim > x dims -> GRAPH_FAILED
TEST_F(GatherNdProto, case_indices_last_dim_too_large)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{2, 3}, {2, 3}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {};
    ExecuteTestCase(para, ge::GRAPH_FAILED, expectShapes);
}

// x=[4,3,5], indices=[2,2] with negative_index_support=true -> y=[2,5]
TEST_F(GatherNdProto, case_negative_index_support)
{
    std::vector<TensorDesc> inputs = {
        {{{4, 3, 5}, {4, 3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(true)},
    };

    gert::InfershapeContextPara para("GatherNd", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2, 5}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}