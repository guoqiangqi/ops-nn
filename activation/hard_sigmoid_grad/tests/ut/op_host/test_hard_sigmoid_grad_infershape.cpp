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
 * \file test_hard_sigmoid_grad_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_faker.h"
#include "../../../op_graph/hard_sigmoid_grad_proto.h"

namespace {
void RunHardSigmoidGradInferShapeCase(gert::StorageShape inputShape)
{
    gert::StorageShape outputShape = {{}, {}};
    std::vector<gert::StorageShape*> inputShapes = {&inputShape, &inputShape};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(inputShapes)
                      .OutputShapes({&outputShape})
                      .Build();

    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardSigmoidGrad");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
}
} // namespace

TEST(HardSigmoidGradInferShapeTest, DynamicDimension) { RunHardSigmoidGradInferShapeCase({{-1, 4}, {-1, 4}}); }

TEST(HardSigmoidGradInferShapeTest, UnknownRank) { RunHardSigmoidGradInferShapeCase({{-2}, {-2}}); }
