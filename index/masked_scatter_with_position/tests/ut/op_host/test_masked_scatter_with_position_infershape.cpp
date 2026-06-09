/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

class MaskedScatterWithPositionInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaskedScatterWithPositionInferShape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaskedScatterWithPositionInferShape TearDown" << std::endl; }
};

TEST_F(MaskedScatterWithPositionInferShape, infer_shape_success)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MaskedScatterWithPosition");
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape xShape = {3, 4};
    gert::Shape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    auto* outShape = context->GetOutputShape(0);
    ASSERT_NE(outShape, nullptr);
    EXPECT_EQ(outShape->GetDimNum(), xShape.GetShapeSize());
}