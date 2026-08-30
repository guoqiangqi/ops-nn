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
 * \file test_lp_norm_update_infershape.cpp
 * \brief LpNormUpdate registered shape and dtype inference tests.
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "infershape_test_util.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "../../../op_graph/lp_norm_update_proto.h"

class LpNormUpdateProtoTest : public testing::Test {};

namespace {
ge::graphStatus RunInferShape(const std::vector<int64_t>& inputShape, std::vector<int64_t>* outputShape = nullptr)
{
    ge::TensorDesc xDesc;
    xDesc.SetShape(ge::Shape(inputShape));
    xDesc.SetOriginShape(ge::Shape(inputShape));
    xDesc.SetDataType(ge::DT_FLOAT);
    xDesc.SetFormat(ge::FORMAT_ND);
    xDesc.SetOriginFormat(ge::FORMAT_ND);

    ge::op::LpNormUpdate op;
    op.UpdateInputDesc("x", xDesc);
    op.SetAttr("p", static_cast<int64_t>(2));
    op.SetAttr("epsilon", 1.0e-12f);
    Runtime2TestParam param{{"p", "epsilon"}};
    const ge::graphStatus status = InferShapeTest(op, param);
    if (status == ge::GRAPH_SUCCESS && outputShape != nullptr) {
        *outputShape = op.GetOutputDescByName("y").GetShape().GetDims();
    }
    return status;
}
} // namespace

TEST_F(LpNormUpdateProtoTest, output_shape_equals_input_shape)
{
    for (const std::vector<int64_t>& inputShape :
         {std::vector<int64_t>{}, std::vector<int64_t>{128}, std::vector<int64_t>{2, 3, 4, 5}, std::vector<int64_t>{0},
          std::vector<int64_t>{0, 4, 8}, std::vector<int64_t>{4, 0, 8}, std::vector<int64_t>{4, 8, 0},
          std::vector<int64_t>{0, 4, 0}, std::vector<int64_t>{-1, 16}, std::vector<int64_t>{1, 1, 1, 1, 1, 1, 1, 1},
          std::vector<int64_t>{-2}}) {
        std::vector<int64_t> outputShape;
        ASSERT_EQ(RunInferShape(inputShape, &outputShape), ge::GRAPH_SUCCESS);
        EXPECT_EQ(outputShape, inputShape);
    }
}

TEST_F(LpNormUpdateProtoTest, rank_above_eight_is_rejected)
{
    EXPECT_EQ(RunInferShape({1, 1, 1, 1, 1, 1, 1, 1, 1}), ge::GRAPH_FAILED);
}

TEST_F(LpNormUpdateProtoTest, output_dtype_equals_input_dtype)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormUpdate");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    ge::DataType inputRef = ge::DT_BF16;
    ge::DataType outputRef = ge::DT_FLOAT;
    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(1)
                      .NodeIoNum(1, 1)
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputRef})
                      .OutputDataTypes({&outputRef})
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}
