// /**
//  * Copyright (C) 2021. Huawei Technologies Co., Ltd. All rights reserved.

//  * This program is free software; you can redistribute it and/or modify
//  * it under the terms of the Apache License Version 2.0. You may not use this file except in compliance with the
//  License.

//  * This program is distributed in the hope that it will be useful,
//  * but WITHOUT ANY WARRANTY; without even the implied warranty of
//  * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
//  * Apache License for more details at
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * @file test_soft_margin_loss_grad_proto.cpp
//  *
//  * @brief
//  *
//  * @version 1.0
//  *
//  */
// #include <gtest/gtest.h>
// #include <vector>
// #include "op_proto_test_util.h"
// #include "nn_norm_ops.h"
// #include "array_ops.h"
// #include "util/util.h"
// #include "graph_dsl/graph_dsl.h"
// #include "graph/debug/ge_attr_define.h"
// #include "graph/graph.h"
// #include "graph/utils/graph_utils.h"
// #include "graph/utils/op_desc_utils.h"
// #include "common/utils/ut_op_common.h"

// class SoftmaxGradExtTest : public testing::Test {
// protected:
//     static void SetUpTestCase()
//     {
//         std::cout << "softmax_grad_ext test SetUp" << std::endl;
//     }

//     static void TearDownTestCase()
//     {
//         std::cout << "softmax_grad_ext test TearDown" << std::endl;
//     }
// };

// TEST_F(SoftmaxGradExtTest, softmax_grad_ext_test_case_1)
// {
//     ge::op::SoftmaxGradExt softmax_grad_ext_op;
//     ge::TensorDesc tensor_desc;
//     ge::Shape shape({10, 20, 30});
//     tensor_desc.SetDataType(ge::DT_FLOAT16);
//     tensor_desc.SetShape(shape);
//     tensor_desc.SetOriginShape(shape);

//     softmax_grad_ext_op.UpdateInputDesc("grad", tensor_desc);
//     softmax_grad_ext_op.UpdateInputDesc("x1", tensor_desc);
//     softmax_grad_ext_op.UpdateInputDesc("x2", tensor_desc);

//     auto ret = softmax_grad_ext_op.InferShapeAndType();
//     EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

//     auto output_desc = softmax_grad_ext_op.GetOutputDesc("y");
//     EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
//     std::vector<int64_t> expected_output_shape = {10, 20, 30};
//     EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
// }

// static ge::Operator BuildGraph4InferAxisType(
//     const initializer_list<int64_t>& x_shape0, const initializer_list<int64_t>& x_shape1,
//     const initializer_list<int64_t>& x_shape2, const ge::DataType& dtype, const vector<int64_t>& axes,
//     const bool keep_dims)
// {
//     auto test_op = op::SoftmaxGradExt("SoftmaxGradExt");

//     TENSOR_INPUT_WITH_SHAPE(test_op, grad, x_shape0, dtype, ge::FORMAT_ND, {});
//     TENSOR_INPUT_WITH_SHAPE(test_op, x1, x_shape1, dtype, ge::FORMAT_ND, {});
//     TENSOR_INPUT_WITH_SHAPE(test_op, x2, x_shape2, dtype, ge::FORMAT_ND, {});

//     test_op.SetAttr("axes", axes);
//     test_op.SetAttr("keep_dims", keep_dims);

//     auto ret = test_op.InferShapeAndType();
//     EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

//     return test_op;
// }

// TEST_F(SoftmaxGradExtTest, infer_axis_type_test_01)
// {
//     auto op1 = BuildGraph4InferAxisType({6, 7, 8, 9}, {7, 8, 9}, {1}, ge::DT_FLOAT16, {-1}, true);

//     ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("SoftmaxGradExt");
//     EXPECT_NE(infer_func, nullptr);

//     std::vector<ge::AxisTypeInfo> infos;
//     const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
//     EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

//     std::vector<ge::AxisTypeInfo> expect_infos = {
//         ge::AxisTypeInfoBuilder()
//             .AxisType(ge::AxisType::ELEMENTWISE)
//             .AddInputCutInfo({0, {0}})
//             .AddOutputCutInfo({0, {0}})
//             .Build(),
//         ge::AxisTypeInfoBuilder()
//             .AxisType(ge::AxisType::ELEMENTWISE)
//             .AddInputCutInfo({0, {1}})
//             .AddInputCutInfo({1, {0}})
//             .AddOutputCutInfo({0, {1}})
//             .Build(),
//         ge::AxisTypeInfoBuilder()
//             .AxisType(ge::AxisType::ELEMENTWISE)
//             .AddInputCutInfo({0, {2}})
//             .AddInputCutInfo({1, {1}})
//             .AddOutputCutInfo({0, {2}})
//             .Build()};
// }

// TEST_F(SoftmaxGradExtTest, infer_axis_type_test_02)
// {
//     auto op1 = BuildGraph4InferAxisType({6, 7, 8, 9}, {7, 8, 9}, {1}, ge::DT_FLOAT16, {2}, true);

//     ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("SoftmaxGradExt");
//     EXPECT_NE(infer_func, nullptr);

//     std::vector<ge::AxisTypeInfo> infos;
//     const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
//     EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

//     std::vector<ge::AxisTypeInfo> expect_infos = {
//         ge::AxisTypeInfoBuilder()
//             .AxisType(ge::AxisType::ELEMENTWISE)
//             .AddInputCutInfo({0, {0}})
//             .AddOutputCutInfo({0, {0}})
//             .Build(),
//         ge::AxisTypeInfoBuilder()
//             .AxisType(ge::AxisType::ELEMENTWISE)
//             .AddInputCutInfo({0, {1}})
//             .AddInputCutInfo({1, {0}})
//             .AddOutputCutInfo({0, {1}})
//             .Build(),
//         ge::AxisTypeInfoBuilder()
//             .AxisType(ge::AxisType::ELEMENTWISE)
//             .AddInputCutInfo({0, {3}})
//             .AddInputCutInfo({1, {2}})
//             .AddInputCutInfo({2, {0}})
//             .AddOutputCutInfo({0, {3}})
//             .Build()};
// }