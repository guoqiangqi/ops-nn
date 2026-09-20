/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

TEST(SoftsignGradHostTest, InferShapeCopiesAllDimensions)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftsignGrad");
    ASSERT_NE(impl, nullptr);
    gert::Shape gradients = {2, 3, 4};
    gert::Shape features = {2, 3, 4};
    gert::Shape output = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&gradients, &features})
                      .OutputShapes({&output})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context->GetOutputShape(0), nullptr);
    EXPECT_EQ(*context->GetOutputShape(0), gradients);
}

TEST(SoftsignGradHostTest, InferDataTypeCopiesGradientsType)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftsignGrad");
    ASSERT_NE(impl, nullptr);
    ge::DataType inputType = ge::DT_BF16;
    ge::DataType outputType = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(2)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputDataTypes({&inputType, &inputType})
                      .OutputDataTypes({&outputType})
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}
