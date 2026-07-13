/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quant_update_scatter_infershape.cpp
 * \brief infershape UT for quant_update_scatter
 */

#include <gtest/gtest.h>
#include <vector>
#include "infer_shape_context_faker.h"
#include "infer_shape_case_executor.h"

namespace {
using TensorDesc = gert::InfershapeContextPara::TensorDescription;
using OpAttr = gert::InfershapeContextPara::OpAttr;
} // namespace

class QuantUpdateScatterProto : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Basic case: 4D var shape [2, 4, 8, 16], output shape = var shape
TEST_F(QuantUpdateScatterProto, case_basic_4d)
{
    std::vector<TensorDesc> inputs = {
        // var
        {{{2, 4, 8, 16}, {2, 4, 8, 16}}, ge::DT_INT8, ge::FORMAT_ND},
        // indices
        {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
        // updates
        {{{2, 4, 8, 16}, {2, 4, 8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        // quant_scales
        {{{2, 1, 1, 16}, {2, 1, 1, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_INT8, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"reduce", Ops::Transformer::AnyValue::CreateFrom<const char*>("sum")},
    };

    gert::InfershapeContextPara para("QuantUpdateScatter", inputs, outputs, attrs,
                                     {1, 1, 1, 1}, {1});
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2, 4, 8, 16}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// 2D var shape [3, 64], output shape = var shape
TEST_F(QuantUpdateScatterProto, case_basic_2d)
{
    std::vector<TensorDesc> inputs = {
        // var
        {{{3, 64}, {3, 64}}, ge::DT_INT8, ge::FORMAT_ND},
        // indices
        {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND},
        // updates
        {{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        // quant_scales
        {{{3, 1}, {3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_INT8, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"reduce", Ops::Transformer::AnyValue::CreateFrom<const char*>("sum")},
    };

    gert::InfershapeContextPara para("QuantUpdateScatter", inputs, outputs, attrs,
                                     {1, 1, 1, 1}, {1});
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({3, 64}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// 3D var shape [4, 32, 128], output shape = var shape
TEST_F(QuantUpdateScatterProto, case_basic_3d)
{
    std::vector<TensorDesc> inputs = {
        // var
        {{{4, 32, 128}, {4, 32, 128}}, ge::DT_INT8, ge::FORMAT_ND},
        // indices
        {{{4, 2}, {4, 2}}, ge::DT_INT64, ge::FORMAT_ND},
        // updates
        {{{4, 32, 128}, {4, 32, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        // quant_scales
        {{{4, 1, 128}, {4, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_INT8, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"reduce", Ops::Transformer::AnyValue::CreateFrom<const char*>("sum")},
    };

    gert::InfershapeContextPara para("QuantUpdateScatter", inputs, outputs, attrs,
                                     {1, 1, 1, 1}, {1});
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({4, 32, 128}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// Dynamic shape: var shape with -1, output shape = var shape
TEST_F(QuantUpdateScatterProto, case_dynamic_shape)
{
    std::vector<TensorDesc> inputs = {
        // var
        {{{-1, 4, 8, 16}, {-1, 4, 8, 16}}, ge::DT_INT8, ge::FORMAT_ND},
        // indices
        {{{-1, 2}, {-1, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        // updates
        {{{-1, 4, 8, 16}, {-1, 4, 8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        // quant_scales
        {{{-1, 1, 1, 16}, {-1, 1, 1, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_INT8, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"reduce", Ops::Transformer::AnyValue::CreateFrom<const char*>("sum")},
    };

    gert::InfershapeContextPara para("QuantUpdateScatter", inputs, outputs, attrs,
                                     {1, 1, 1, 1}, {1});
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({-1, 4, 8, 16}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}

// Different var dtype: HIFLOAT8
TEST_F(QuantUpdateScatterProto, case_dtype_hifloat8)
{
    std::vector<TensorDesc> inputs = {
        // var
        {{{2, 3, 4}, {2, 3, 4}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
        // indices
        {{{2, 1}, {2, 1}}, ge::DT_INT32, ge::FORMAT_ND},
        // updates
        {{{2, 3, 4}, {2, 3, 4}}, ge::DT_BF16, ge::FORMAT_ND},
        // quant_scales
        {{{2, 1, 4}, {2, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{}, {}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"reduce", Ops::Transformer::AnyValue::CreateFrom<const char*>("sum")},
    };

    gert::InfershapeContextPara para("QuantUpdateScatter", inputs, outputs, attrs,
                                     {1, 1, 1, 1}, {1});
    std::vector<gert::Shape> expectShapes = {
        gert::Shape({2, 3, 4}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}