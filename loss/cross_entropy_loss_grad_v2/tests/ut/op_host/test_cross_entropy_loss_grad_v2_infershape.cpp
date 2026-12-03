/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "kernel_run_context_facker.h"
#include "../../../../cross_entropy_loss_v2/op_host/cross_entropy_loss_v2_infer.h"
namespace {
void Check(std::initializer_list<int64_t> xd, std::initializer_list<int64_t> td, ge::graphStatus expected)
{
    gert::StorageShape x = {xd, xd}, target = {td, td}, vector = {{3}, {3}}, out = {{1}, {1}}, aux = {{1}, {1}};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("CrossEntropyLossGradV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x, &target, &vector, &vector})
                      .OutputShapes({&out})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .Build();
    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(ops::CeLseV2::InferShape<true>(ctx), expected);
}
} // namespace
TEST(CrossEntropyLossGradV2InferShape, ShapesAndErrors)
{
    Check({3, 7}, {3}, ge::GRAPH_SUCCESS);
    Check({3, 7}, {4}, ge::GRAPH_FAILED);
    Check({-1, 7}, {3}, ge::GRAPH_SUCCESS);
    Check({-2}, {3}, ge::GRAPH_SUCCESS);
    Check({3, 0}, {3}, ge::GRAPH_FAILED);
    Check({3, 7}, {3, 1}, ge::GRAPH_FAILED);
}

TEST(CrossEntropyLossGradV2InferType, OutputTypesAndRejectInvalidTypes)
{
    for (auto inputType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (bool valid : {true, false}) {
            ge::DataType targetType = valid ? ge::DT_INT64 : ge::DT_FLOAT, floatType = ge::DT_FLOAT;
            ge::DataType result = ge::DT_UNDEFINED, aux = ge::DT_UNDEFINED;
            auto holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(4)
                              .NodeIoNum(4, 1)
                              .NodeInputTd(0, inputType, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, targetType, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, floatType, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, floatType, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&inputType, &targetType, &floatType, &floatType})
                              .OutputDataTypes({&result})
                              .Build();
            auto* ctx = holder.GetContext<gert::InferDataTypeContext>();
            EXPECT_EQ(ops::CeLseV2::InferType<true>(ctx), valid ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
            if (valid) {
                EXPECT_EQ(ctx->GetOutputDataType(0), inputType);
            }
        }
    }
}
