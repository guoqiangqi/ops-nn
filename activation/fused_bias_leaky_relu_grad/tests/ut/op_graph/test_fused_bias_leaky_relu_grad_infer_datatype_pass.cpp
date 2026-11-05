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
#include <memory>
#include "base/registry/op_impl_space_registry_v2.h"
#include "kernel_run_context_facker.h"

class FusedBiasLeakyReluGradInferDataTypeTest : public testing::Test {
protected:
    using InferDataTypeFunc = ge::graphStatus (*)(gert::InferDataTypeContext*);

    void SetUp() override
    {
        registry_ = std::make_shared<gert::OpImplSpaceRegistryV2>();
        gert::OppSoDesc graphSo({ge::AscendString(FUSED_BIAS_LEAKY_RELU_GRAD_GRAPH_REGISTRY_SO)},
                                "fused_bias_leaky_relu_grad_graph_ut");
        ASSERT_EQ(registry_->AddSoToRegistry(graphSo), ge::GRAPH_SUCCESS);

        const auto* opImpl = registry_->GetOpImpl("FusedBiasLeakyReluGrad");
        ASSERT_NE(opImpl, nullptr);
        inferDataType_ = opImpl->infer_datatype;
        ASSERT_NE(inferDataType_, nullptr);
    }

    static gert::KernelRunContextHolder BuildContext(ge::DataType& yGradDtype, ge::DataType& featuresDtype,
                                                     ge::DataType& outputDtype)
    {
        return gert::InferDataTypeContextFaker()
            .SetOpType("FusedBiasLeakyReluGrad")
            .NodeIoNum(2, 1)
            .InputDataTypes({&yGradDtype, &featuresDtype})
            .OutputDataTypes({&outputDtype})
            .Build();
    }

    std::shared_ptr<gert::OpImplSpaceRegistryV2> registry_;
    InferDataTypeFunc inferDataType_ = nullptr;
};

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, SupportsFloatAndFloat16)
{
    for (const auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        auto yGradDtype = dtype;
        auto featuresDtype = dtype;
        auto outputDtype = ge::DT_UNDEFINED;
        auto holder = BuildContext(yGradDtype, featuresDtype, outputDtype);
        auto* context = holder.GetContext<gert::InferDataTypeContext>();

        ASSERT_NE(context, nullptr);
        EXPECT_EQ(inferDataType_(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
    }
}

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, RejectsDouble)
{
    auto yGradDtype = ge::DT_DOUBLE;
    auto featuresDtype = ge::DT_DOUBLE;
    auto outputDtype = ge::DT_UNDEFINED;
    auto holder = BuildContext(yGradDtype, featuresDtype, outputDtype);
    auto* context = holder.GetContext<gert::InferDataTypeContext>();

    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataType_(context), ge::GRAPH_FAILED);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UNDEFINED);
}

TEST_F(FusedBiasLeakyReluGradInferDataTypeTest, RejectsMismatchedInputTypes)
{
    auto yGradDtype = ge::DT_FLOAT;
    auto featuresDtype = ge::DT_FLOAT16;
    auto outputDtype = ge::DT_UNDEFINED;
    auto holder = BuildContext(yGradDtype, featuresDtype, outputDtype);
    auto* context = holder.GetContext<gert::InferDataTypeContext>();

    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataType_(context), ge::GRAPH_FAILED);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UNDEFINED);
}
