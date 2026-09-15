/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

namespace {

constexpr const char* OP_TYPE = "L2Normalize";

ge::graphStatus RunInferShape(gert::Shape& inputShape, gert::Shape& outputShape)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    if (opImpl == nullptr || opImpl->infer_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outputShape})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    const ge::graphStatus status = opImpl->infer_shape(context);
    if (status == ge::GRAPH_SUCCESS && context != nullptr && context->GetOutputShape(0) != nullptr) {
        outputShape = *context->GetOutputShape(0);
    }
    return status;
}

std::vector<int64_t> ShapeToVector(const gert::Shape& shape)
{
    std::vector<int64_t> result;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        result.push_back(shape.GetDim(i));
    }
    return result;
}

} // namespace

TEST(L2NormalizeInferShape, CopiesStaticShape)
{
    gert::Shape inputShape = {2, 3, 4, 5};
    gert::Shape outputShape = {};
    ASSERT_EQ(RunInferShape(inputShape, outputShape), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ShapeToVector(outputShape), (std::vector<int64_t>{2, 3, 4, 5}));
}

TEST(L2NormalizeInferShape, CopiesDynamicDimensionAndUnknownRank)
{
    gert::Shape dynamicShape = {-1, 32};
    gert::Shape dynamicOutput = {};
    ASSERT_EQ(RunInferShape(dynamicShape, dynamicOutput), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ShapeToVector(dynamicOutput), (std::vector<int64_t>{-1, 32}));

    gert::Shape unknownRankShape = {-2};
    gert::Shape unknownRankOutput = {};
    ASSERT_EQ(RunInferShape(unknownRankShape, unknownRankOutput), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ShapeToVector(unknownRankOutput), (std::vector<int64_t>{-2}));
}

TEST(L2NormalizeInferShape, RejectsScalarAndRankAboveEight)
{
    gert::Shape scalarShape = {};
    gert::Shape scalarOutput = {};
    EXPECT_EQ(RunInferShape(scalarShape, scalarOutput), ge::GRAPH_FAILED);

    gert::Shape rankNineShape = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    gert::Shape rankNineOutput = {};
    EXPECT_EQ(RunInferShape(rankNineShape, rankNineOutput), ge::GRAPH_FAILED);
}
