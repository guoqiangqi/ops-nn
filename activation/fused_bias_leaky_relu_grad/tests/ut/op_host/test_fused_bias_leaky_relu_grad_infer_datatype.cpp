/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "../../../op_graph/fused_bias_leaky_relu_grad_proto.h"

class FusedBiasLeakyReluGradInferDataTypeTest : public testing::Test {
protected:
    using InferDataTypeFunc = ge::graphStatus (*)(gert::InferDataTypeContext*);

    static InferDataTypeFunc GetInferDataTypeFunc()
    {
        const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedBiasLeakyReluGrad");
        return opImpl == nullptr ? nullptr : opImpl->infer_datatype;
    }

    static gert::KernelRunContextHolder BuildContext(ge::DataType yGradDtype, ge::DataType featuresDtype,
                                                     ge::DataType& outputDtype)
    {
        return gert::InferDataTypeContextFaker()
            .SetOpType("FusedBiasLeakyReluGrad")
            .NodeIoNum(2, 1)
            .InputDataTypes({&yGradDtype, &featuresDtype})
            .OutputDataTypes({&outputDtype})
            .Build();
    }
};

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, SupportsFloatAndFloat16)
{
    const auto inferDataType = GetInferDataTypeFunc();
    ASSERT_NE(inferDataType, nullptr);

    for (const auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        auto yGradDtype = dtype;
        auto featuresDtype = dtype;
        auto outputDtype = ge::DT_UNDEFINED;
        auto holder = BuildContext(yGradDtype, featuresDtype, outputDtype);
        auto* context = holder.GetContext<gert::InferDataTypeContext>();

        ASSERT_NE(context, nullptr);
        EXPECT_EQ(inferDataType(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
    }
}

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, RejectsDouble)
{
    const auto inferDataType = GetInferDataTypeFunc();
    ASSERT_NE(inferDataType, nullptr);

    auto yGradDtype = ge::DT_DOUBLE;
    auto featuresDtype = ge::DT_DOUBLE;
    auto outputDtype = ge::DT_UNDEFINED;
    auto holder = BuildContext(yGradDtype, featuresDtype, outputDtype);
    auto* context = holder.GetContext<gert::InferDataTypeContext>();

    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataType(context), ge::GRAPH_FAILED);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UNDEFINED);
}

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, RejectsMismatchedInputTypes)
{
    const auto inferDataType = GetInferDataTypeFunc();
    ASSERT_NE(inferDataType, nullptr);

    auto yGradDtype = ge::DT_FLOAT;
    auto featuresDtype = ge::DT_FLOAT16;
    auto outputDtype = ge::DT_UNDEFINED;
    auto holder = BuildContext(yGradDtype, featuresDtype, outputDtype);
    auto* context = holder.GetContext<gert::InferDataTypeContext>();

    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataType(context), ge::GRAPH_FAILED);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UNDEFINED);
}
