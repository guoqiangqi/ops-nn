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
#include <array>
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/lamb_next_right_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

using namespace ge;

class LambNextRightProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(LambNextRightProtoTest, lamb_next_right_case_2d)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LambNextRight")->infer_shape;
    gert::Shape inShape = {-1, -1};
    gert::Shape outShape = {};
    gert::Shape expShape = {-1, -1};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&inShape, &inShape, &inShape, &inShape, &inShape, &inShape})
                      .OutputShapes({&outShape, &outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto od0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*od0), Ops::Base::ToString(expShape));
    auto od1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*od1), Ops::Base::ToString(expShape));
}

TEST_F(LambNextRightProtoTest, lamb_next_right_case_fp16_4d)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LambNextRight")->infer_shape;
    gert::Shape inShape = {-1, -1, -1, -1};
    gert::Shape outShape = {};
    gert::Shape expShape = {-1, -1, -1, -1};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&inShape, &inShape, &inShape, &inShape, &inShape, &inShape})
                      .OutputShapes({&outShape, &outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto od0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*od0), Ops::Base::ToString(expShape));
    auto od1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*od1), Ops::Base::ToString(expShape));
}

TEST_F(LambNextRightProtoTest, lambnextright_infer_datatype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("LambNextRight"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LambNextRight")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);
    ge::DataType in0 = ge::DT_FLOAT;
    ge::DataType in1 = ge::DT_FLOAT;
    ge::DataType in2 = ge::DT_FLOAT;
    ge::DataType in3 = ge::DT_FLOAT;
    ge::DataType in4 = ge::DT_FLOAT;
    ge::DataType in5 = ge::DT_FLOAT;
    ge::DataType expOut0 = ge::DT_FLOAT;
    ge::DataType expOut1 = ge::DT_FLOAT;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(6, 2)
                             .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&in0, &in1, &in2, &in3, &in4, &in5})
                             .OutputDataTypes({&expOut0, &expOut1})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

namespace {
void CheckConcreteInferShape(std::array<gert::Shape, 6> inputs, const gert::Shape& expected)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LambNextRight")->infer_shape;
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        gert::Shape y1;
        gert::Shape y2;
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(6, 2)
                          .IrInstanceNum({1, 1, 1, 1, 1, 1})
                          .InputShapes({&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5]})
                          .OutputShapes({&y1, &y2})
                          .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(4, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(5, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
        auto* context = holder.GetContext<gert::InferShapeContext>();
        EXPECT_EQ(*context->GetOutputShape(0), expected);
        EXPECT_EQ(*context->GetOutputShape(1), expected);
    }
}
} // namespace

TEST_F(LambNextRightProtoTest, all_scalar_inputs_produce_one_element_outputs)
{
    CheckConcreteInferShape({}, gert::Shape{1});
}

TEST_F(LambNextRightProtoTest, empty_inputs_preserve_broadcast_dimensions)
{
    CheckConcreteInferShape({gert::Shape{0}, gert::Shape{5, 3, 3, 0}, {}, {}, {}, {}}, gert::Shape{5, 3, 3, 0});
}

TEST_F(LambNextRightProtoTest, empty_coefficient_produces_empty_outputs)
{
    CheckConcreteInferShape({gert::Shape{1}, gert::Shape{1}, {}, {}, gert::Shape{2, 0, 3}, {}}, gert::Shape{2, 0, 3});
}

TEST_F(LambNextRightProtoTest, mixed_scalar_inputs_preserve_tensor_shape)
{
    CheckConcreteInferShape({gert::Shape{2, 3}, {}, {}, {}, {}, {}}, gert::Shape{2, 3});
}
