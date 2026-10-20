/**
 * Copyright (c) 2026 dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>
#include "infershape_test_util.h"
#include "ut_op_common.h"

namespace {
struct CtcLossShapeCase {
    std::vector<int64_t> shape;
    std::string reduction;
    bool valid;
    int64_t outputLength;
};

class CtcLossInferShape : public testing::TestWithParam<CtcLossShapeCase> {};

TEST_P(CtcLossInferShape, ChecksRankAndReduction)
{
    const auto& parameter = GetParam();
    auto logProbs = CreateStorageShape(parameter.shape);
    auto targets = CreateStorageShape({3, 2});
    auto lengths = CreateStorageShape({3});
    auto output = CreateStorageShape({99, 99});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("CtcLoss")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&logProbs, &targets, &lengths, &lengths})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"blank", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(parameter.reduction)},
                                  {"zero_infinity", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    const auto* implementation = gert::OpImplRegistry::GetInstance().GetOpImpl("CtcLoss");
    ASSERT_NE(context, nullptr);
    ASSERT_NE(implementation, nullptr);
    ASSERT_NE(implementation->infer_shape, nullptr);
    const auto result = implementation->infer_shape(context);
    if (!parameter.valid) {
        EXPECT_EQ(result, ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(result, ge::GRAPH_SUCCESS);
    const auto* shape = context->GetOutputShape(0);
    ASSERT_NE(shape, nullptr);
    ASSERT_EQ(shape->GetDimNum(), 1U);
    EXPECT_EQ(shape->GetDim(0), parameter.outputLength);
}

INSTANTIATE_TEST_SUITE_P(
    ReductionsAndInvalidInputs, CtcLossInferShape,
    testing::Values(CtcLossShapeCase{{8, 3, 5}, "none", true, 3}, CtcLossShapeCase{{8, 3, 5}, "mean", true, 1},
                    CtcLossShapeCase{{8, 3, 5}, "sum", true, 1}, CtcLossShapeCase{{8, 1, 5}, "none", true, 1},
                    CtcLossShapeCase{{8, -1, 5}, "none", true, -1}, CtcLossShapeCase{{8, 3}, "none", false, 0},
                    CtcLossShapeCase{{8, 3, 5, 1}, "none", false, 0},
                    CtcLossShapeCase{{8, 3, 5}, "invalid", false, 0}));
} // namespace
