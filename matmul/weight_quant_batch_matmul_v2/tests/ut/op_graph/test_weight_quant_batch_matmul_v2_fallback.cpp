/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>

#include <gtest/gtest.h>

#include "base/context_builder/op_kernel_run_context_builder.h"
#include "exe_graph/runtime/op_execute_context.h"
#include "fallback_opapi_stub.h"
#include "../../../op_graph/weight_quant_batch_matmul_v2_fallback.cpp"

namespace {
gert::Tensor MakeTensor(const std::initializer_list<int64_t>& shape, ge::DataType dtype, void* data)
{
    return gert::Tensor(gert::StorageShape(shape, shape),
                        gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                        gert::TensorPlacement::kOnDeviceHbm, dtype, data);
}

gert::ContextHolder<gert::KernelContext> BuildContext(const std::vector<uint32_t>& inputInstances,
                                                       const std::vector<void*>& computeValues,
                                                       bool transposeX, bool transposeWeight,
                                                       int64_t antiquantGroupSize, int64_t innerPrecise)
{
    std::vector<void*> values = computeValues;
    values.resize(values.size() + static_cast<size_t>(gert::OpExecuteInputExtendIndex::kNum), nullptr);
    gert::OpKernelContextBuilder builder;
    builder.OpType("WeightQuantBatchMatmulV2")
        .OpName("weight_quant_batch_matmul_v2_fallback_ut")
        .IOInstanceNum(inputInstances, {1})
        .AppendAttr(transposeX)
        .AppendAttr(transposeWeight)
        .AppendAttr(antiquantGroupSize)
        .AppendAttr(static_cast<int64_t>(-1))
        .AppendAttr(innerPrecise);
    return builder.Inputs(values).Outputs({nullptr}).Build();
}

gert::OpImplRegisterV2::OpExecFunc GetExecuteFunc()
{
    return fallback::WeightQuantBmmV2ExecuteFunc;
}

ge::graphStatus Execute(gert::ContextHolder<gert::KernelContext>& holder)
{
    return GetExecuteFunc()(reinterpret_cast<gert::OpExecuteContext*>(holder.GetContext()));
}

class WeightQuantBatchMatmulV2FallbackTest : public testing::Test {
protected:
    void SetUp() override
    {
        fallback_opapi_stub::Reset();
    }
};

TEST_F(WeightQuantBatchMatmulV2FallbackTest, ExecuteFuncRejectsNullContext)
{
    auto executeFunc = GetExecuteFunc();
    ASSERT_NE(executeFunc, nullptr);
    EXPECT_EQ(executeFunc(nullptr), ge::GRAPH_FAILED);
}

TEST_F(WeightQuantBatchMatmulV2FallbackTest, AclTensorGuardDestroysUnreleasedTensor)
{
    int data = 0;
    auto tensor = MakeTensor({2, 3}, ge::DT_FLOAT16, &data);
    {
        fallback::AclTensorGuard guard(fallback::ConvertMmType(&tensor, false));
        ASSERT_NE(guard, nullptr);
        auto record = fallback_opapi_stub::GetCallRecord();
        EXPECT_EQ(record.createCount, 1);
        EXPECT_EQ(record.destroyCount, 0);
    }

    auto record = fallback_opapi_stub::GetCallRecord();
    EXPECT_EQ(record.createCount, 1);
    EXPECT_EQ(record.destroyCount, 1);
}

TEST_F(WeightQuantBatchMatmulV2FallbackTest, InnerPreciseZeroUsesV2AndKeepsOptionalInputsNull)
{
    int xData = 0;
    int weightData = 0;
    int antiquantScaleData = 0;
    int yData = 0;
    auto x = MakeTensor({2, 3}, ge::DT_FLOAT16, &xData);
    auto weight = MakeTensor({3, 4}, ge::DT_INT8, &weightData);
    auto antiquantScale = MakeTensor({4}, ge::DT_FLOAT16, &antiquantScaleData);
    auto y = MakeTensor({2, 4}, ge::DT_FLOAT16, &yData);
    auto holder = BuildContext({1, 1, 1, 0, 0, 0, 0}, {&x, &weight, &antiquantScale, &y}, false, false, 64, 0);

    ASSERT_EQ(Execute(holder), ge::GRAPH_SUCCESS);
    auto record = fallback_opapi_stub::GetCallRecord();
    EXPECT_EQ(record.api, "aclnnWeightQuantBatchMatmulV2");
    EXPECT_EQ(record.tensors.at("x").data, &xData);
    EXPECT_EQ(record.tensors.at("weight").data, &weightData);
    EXPECT_EQ(record.tensors.at("antiquantScale").data, &antiquantScaleData);
    EXPECT_EQ(record.tensors.at("antiquantOffset").data, nullptr);
    EXPECT_EQ(record.tensors.at("quantScale").data, nullptr);
    EXPECT_EQ(record.tensors.at("quantOffset").data, nullptr);
    EXPECT_EQ(record.tensors.at("bias").data, nullptr);
    EXPECT_EQ(record.tensors.at("y").data, &yData);
    EXPECT_EQ(record.intArgs.at("antiquantGroupSize"), 64);
    EXPECT_EQ(record.createCount, record.destroyCount);
}

TEST_F(WeightQuantBatchMatmulV2FallbackTest, InnerPreciseOneUsesV3AndForwardsTransposeAndOptionalInputs)
{
    std::array<int, 8> data = {};
    auto x = MakeTensor({2, 3}, ge::DT_FLOAT16, &data[0]);
    auto weight = MakeTensor({4, 3}, ge::DT_INT8, &data[1]);
    auto antiquantScale = MakeTensor({4, 3}, ge::DT_FLOAT16, &data[2]);
    auto antiquantOffset = MakeTensor({4, 3}, ge::DT_FLOAT16, &data[3]);
    auto quantScale = MakeTensor({1}, ge::DT_FLOAT, &data[4]);
    auto quantOffset = MakeTensor({1}, ge::DT_FLOAT, &data[5]);
    auto bias = MakeTensor({4}, ge::DT_FLOAT16, &data[6]);
    auto y = MakeTensor({3, 4}, ge::DT_FLOAT16, &data[7]);
    auto holder = BuildContext({1, 1, 1, 1, 1, 1, 1},
                               {&x, &weight, &antiquantScale, &antiquantOffset, &quantScale, &quantOffset, &bias, &y},
                               true, true, 32, 1);

    ASSERT_EQ(Execute(holder), ge::GRAPH_SUCCESS);
    auto record = fallback_opapi_stub::GetCallRecord();
    EXPECT_EQ(record.api, "aclnnWeightQuantBatchMatmulV3");
    const std::array<const char*, 8> tensorNames = {
        "x", "weight", "antiquantScale", "antiquantOffset", "quantScale", "quantOffset", "bias", "y"};
    for (size_t i = 0; i < tensorNames.size(); ++i) {
        EXPECT_EQ(record.tensors.at(tensorNames[i]).data, &data[i]);
    }
    EXPECT_EQ(record.tensors.at("x").viewDims, (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(record.tensors.at("x").strides, (std::vector<int64_t>{1, 3}));
    EXPECT_EQ(record.tensors.at("weight").viewDims, (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(record.tensors.at("weight").strides, (std::vector<int64_t>{1, 3}));
    EXPECT_EQ(record.tensors.at("antiquantScale").viewDims, (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(record.tensors.at("antiquantOffset").viewDims, (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(record.intArgs.at("antiquantGroupSize"), 32);
    EXPECT_EQ(record.intArgs.at("innerPrecise"), 1);
    EXPECT_EQ(record.createCount, record.destroyCount);
}

TEST_F(WeightQuantBatchMatmulV2FallbackTest, ExecuteFailureIsReturned)
{
    int data[4] = {};
    auto x = MakeTensor({2, 3}, ge::DT_FLOAT16, &data[0]);
    auto weight = MakeTensor({3, 4}, ge::DT_INT8, &data[1]);
    auto antiquantScale = MakeTensor({4}, ge::DT_FLOAT16, &data[2]);
    auto y = MakeTensor({2, 4}, ge::DT_FLOAT16, &data[3]);
    auto holder = BuildContext({1, 1, 1, 0, 0, 0, 0}, {&x, &weight, &antiquantScale, &y}, false, false, 0, 0);
    fallback_opapi_stub::SetExecuteStatus(1);

    EXPECT_EQ(Execute(holder), ge::GRAPH_FAILED);
    auto record = fallback_opapi_stub::GetCallRecord();
    EXPECT_EQ(record.api, "aclnnWeightQuantBatchMatmulV2");
    EXPECT_EQ(record.createCount, record.destroyCount);
}
} // namespace
