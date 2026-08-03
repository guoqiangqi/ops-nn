/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <vector>

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

namespace {

ge::graphStatus RunInferShape(const gert::Shape& xShape, const gert::Shape& valuesShape, gert::Shape& outputShape)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Heaviside");
    if (opImpl == nullptr || opImpl->infer_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape xInput = xShape;
    gert::Shape valuesInput = valuesShape;
    std::vector<gert::Shape*> inputShapes = {&xInput, &valuesInput};
    std::vector<gert::Shape*> outputShapes = {&outputShape};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("Heaviside")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::graphStatus status = opImpl->infer_shape(context);
    if (status == ge::GRAPH_SUCCESS) {
        const gert::Shape* inferredShape = context->GetOutputShape(0);
        if (inferredShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        outputShape = *inferredShape;
    }
    return status;
}

void ExpectSameShape(const gert::Shape& actual, const gert::Shape& expected)
{
    ASSERT_EQ(actual.GetDimNum(), expected.GetDimNum());
    for (size_t index = 0; index < expected.GetDimNum(); ++index) {
        EXPECT_EQ(actual.GetDim(index), expected.GetDim(index));
    }
}

TEST(HeavisideInferShapeTest, CopiesNormalNdShape)
{
    const gert::Shape xShape({2, 3, 5});
    gert::Shape outputShape;
    ASSERT_EQ(RunInferShape(xShape, xShape, outputShape), ge::GRAPH_SUCCESS);
    ExpectSameShape(outputShape, xShape);
}

TEST(HeavisideInferShapeTest, CopiesScalarShape)
{
    const gert::Shape xShape;
    gert::Shape outputShape({1});
    ASSERT_EQ(RunInferShape(xShape, xShape, outputShape), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputShape.GetDimNum(), 0U);
}

TEST(HeavisideInferShapeTest, CopiesEmptyTensorShape)
{
    const gert::Shape xShape({2, 0, 4});
    gert::Shape outputShape;
    ASSERT_EQ(RunInferShape(xShape, xShape, outputShape), ge::GRAPH_SUCCESS);
    ExpectSameShape(outputShape, xShape);
}

} // namespace
