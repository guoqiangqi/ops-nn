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
#include <vector>
#include "infershape_test_util.h"
#include "ut_op_common.h"

namespace {
class InplaceUpdateInferShape : public testing::TestWithParam<std::vector<int64_t>> {};

TEST_P(InplaceUpdateInferShape, CopiesInputShape)
{
    auto x = CreateStorageShape(GetParam());
    auto indices = CreateStorageShape({1});
    auto updates = CreateStorageShape(GetParam());
    auto output = CreateStorageShape({99});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("InplaceUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x, &indices, &updates})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    const auto* implementation = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceUpdate");
    ASSERT_NE(context, nullptr);
    ASSERT_NE(implementation, nullptr);
    ASSERT_NE(implementation->infer_shape, nullptr);
    ASSERT_EQ(implementation->infer_shape(context), ge::GRAPH_SUCCESS);
    const auto* shape = context->GetOutputShape(0);
    ASSERT_NE(shape, nullptr);
    ASSERT_EQ(shape->GetDimNum(), GetParam().size());
    for (size_t i = 0; i < GetParam().size(); ++i) {
        EXPECT_EQ(shape->GetDim(i), GetParam()[i]);
    }
}

INSTANTIATE_TEST_SUITE_P(RanksAndBoundaries, InplaceUpdateInferShape,
                         testing::Values(std::vector<int64_t>{1}, std::vector<int64_t>{8, 16},
                                         std::vector<int64_t>{2, 3, 4}, std::vector<int64_t>{0, 16},
                                         std::vector<int64_t>{-1, 16}));
} // namespace
