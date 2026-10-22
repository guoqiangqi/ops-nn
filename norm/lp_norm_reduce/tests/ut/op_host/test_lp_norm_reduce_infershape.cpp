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
#include <vector>

#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/lp_norm_reduce_proto.h"

namespace {
void CheckShape(const std::vector<int64_t>& input, int64_t p, const std::vector<int64_t>& axes, bool keepdim,
                ge::graphStatus expectedStatus, const std::vector<int64_t>& expectedShape = {})
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormReduce");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto xShape = CreateShape(input);
    gert::Shape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("LpNormReduce")
                      .NodeIoNum(1, 1)
                      .IrInputNum(1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"p", Ops::NN::AnyValue::CreateFrom<int64_t>(p)},
                                  {"axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(axes)},
                                  {"keepdim", Ops::NN::AnyValue::CreateFrom<bool>(keepdim)}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(*context->GetOutputShape(0), CreateShape(expectedShape));
    }
}

TEST(LpNormReduceInferShape, PreservesUnknownRankWithDeferredAxisCheck)
{
    CheckShape({-2}, 2, {1}, false, ge::GRAPH_SUCCESS, {-2});
}

TEST(LpNormReduceInferShape, RejectsInvalidPBeforeUnknownRankReturn)
{
    CheckShape({-2}, -1, {1}, false, ge::GRAPH_FAILED);
}

TEST(LpNormReduceInferShape, NormalizesDuplicateNegativeAxes)
{
    CheckShape({2, 3, 4}, 2, {-1, -1}, true, ge::GRAPH_SUCCESS, {2, 3, 1});
}

TEST(LpNormReduceInferShape, RejectsAxisOutsideKnownRank) { CheckShape({2, 3}, 2, {2}, false, ge::GRAPH_FAILED); }

TEST(LpNormReduceInferShape, DistinguishesEmptyReductionFromScalar)
{
    CheckShape({1, 0, 1}, 2, {1}, false, ge::GRAPH_SUCCESS, {1, 1});
    CheckShape({}, 2, {}, false, ge::GRAPH_SUCCESS, {});
}
} // namespace
