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
#include <string>
#include <vector>
#include "infer_shape_context_faker.h"
#include "register/op_impl_registry.h"
#include "op_impl_registry.h"
#include "e9_error_capture.h"
#include "e9_context_fault.h"

namespace {
enum class Missing { None, Input, Output };
struct InferCase {
    const char* name;
    std::vector<int64_t> shape;
    int64_t dim;
    const char* code;
    const char* parameter;
    const char* actualKey;
    const char* actualValue;
    Missing missing;
};
class SituGluE9InferShape : public testing::TestWithParam<InferCase> {};

TEST_P(SituGluE9InferShape, ReportsRootCauseOnceThroughRegisteredEntry)
{
    const auto& test = GetParam();
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SituGlu");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::Shape inputShape;
    inputShape.SetDimNum(test.shape.size());
    for (size_t i = 0; i < test.shape.size(); ++i) {
        inputShape.SetDim(i, test.shape[i]);
    }
    gert::Shape auxiliaryShape = {4, 4};
    std::vector<gert::Shape*> inputs(1, &auxiliaryShape);
    inputs[0] = &inputShape;
    const size_t outputCount = 1;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("SituGlu")
                      .NodeIoNum(inputs.size(), outputCount)
                      .InputShapes(inputs)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(test.dim)}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    if (test.missing == Missing::Input) {
        ASSERT_TRUE(e9::test::ClearInput(context, 0));
        ASSERT_EQ(context->GetInputShape(0), nullptr);
    } else if (test.missing == Missing::Output) {
        ASSERT_TRUE(e9::test::ClearOutput(context, 0));
        ASSERT_EQ(context->GetOutputShape(0), nullptr);
    }

    e9::test::E9ErrorCapture capture;
    const auto status = impl->infer_shape(context);
    if (std::string(test.code).empty()) {
        ASSERT_EQ(status, ge::GRAPH_SUCCESS);
        EXPECT_TRUE(capture.Reports().empty());
        const auto* output = context->GetOutputShape(0);
        ASSERT_NE(output, nullptr);
        ASSERT_EQ(output->GetDimNum(), test.shape.size());
        for (size_t i = 0; i < test.shape.size(); ++i) {
            int64_t expected = test.shape[i];
            if (i + 1 == test.shape.size() && expected > 0) {
                expected /= 2;
            }
            EXPECT_EQ(output->GetDim(i), expected);
        }
    } else {
        EXPECT_EQ(status, ge::GRAPH_FAILED);
        ASSERT_EQ(capture.Reports().size(), 1U);
        const auto& report = capture.Reports().front();
        EXPECT_EQ(report.code, test.code);
        if (!std::string(test.parameter).empty()) {
            EXPECT_EQ(report.Value("param_name"), test.parameter);
        } else {
            EXPECT_FALSE(report.Value("reason").empty());
        }
        if (!std::string(test.actualKey).empty()) {
            EXPECT_EQ(report.Value(test.actualKey), test.actualValue);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    ErrorCodeContract, SituGluE9InferShape,
    testing::Values(InferCase{"ValidNegativeDim", {4, 8}, -1, "", "", "", "", Missing::None},
                    InferCase{"DimAtUpperBound", {4, 8}, 2, "EZ0026", "dim", "incorrect_value", "2", Missing::None},
                    InferCase{
                        "DimBelowLowerBound", {4, 8}, -3, "EZ0026", "dim", "incorrect_value", "-3", Missing::None},
                    InferCase{"OddSplitDimension", {4, 7}, -1, "EZ0009", "x", "", "", Missing::None},
                    InferCase{"DynamicSplitDimension", {4, -1}, -1, "", "", "", "", Missing::None},
                    InferCase{"UnknownRank", {-2}, -1, "", "", "", "", Missing::None},
                    InferCase{"MissingRequiredInput", {4, 8}, -1, "EZ0004", "x", "", "", Missing::Input},
                    InferCase{"MissingOutputContext", {4, 8}, -1, "EZ1014", "", "", "", Missing::Output}),
    [](const testing::TestParamInfo<InferCase>& info) { return info.param.name; });
} // namespace
