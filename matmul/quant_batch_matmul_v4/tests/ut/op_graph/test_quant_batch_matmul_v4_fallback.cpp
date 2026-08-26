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
#include "../../../op_graph/quant_batch_matmul_v4_fallback.cpp"

namespace {
gert::Tensor MakeTensor(const std::initializer_list<int64_t>& shape, ge::DataType dtype, void* data)
{
    return gert::Tensor(gert::StorageShape(shape, shape),
                        gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                        gert::TensorPlacement::kOnDeviceHbm, dtype, data);
}

gert::ContextHolder<gert::KernelContext> BuildContext(const std::vector<uint32_t>& inputInstances,
                                                       const std::vector<void*>& computeValues,
                                                       bool transposeX1, bool transposeX2,
                                                       const int64_t* groupSize)
{
    std::vector<void*> values = computeValues;
    values.resize(values.size() + static_cast<size_t>(gert::OpExecuteInputExtendIndex::kNum), nullptr);
    gert::OpKernelContextBuilder builder;
    builder.OpType("QuantBatchMatmulV4")
        .OpName("quant_batch_matmul_v4_fallback_ut")
        .IOInstanceNum(inputInstances, {1})
        .AppendAttr(static_cast<int64_t>(0))
        .AppendAttr(static_cast<int64_t>(-1))
        .AppendAttr(transposeX1)
        .AppendAttr(transposeX2);
    if (groupSize != nullptr) {
        builder.AppendAttr(*groupSize);
    }
    return builder.Inputs(values).Outputs({nullptr}).Build();
}

gert::OpImplRegisterV2::OpExecFunc GetExecuteFunc()
{
    return fallback::QuantBatchMatmulV4ExecuteFunc;
}

ge::graphStatus Execute(gert::ContextHolder<gert::KernelContext>& holder)
{
    return GetExecuteFunc()(reinterpret_cast<gert::OpExecuteContext*>(holder.GetContext()));
}

class QuantBatchMatmulV4FallbackTest : public testing::Test {
protected:
    void SetUp() override
    {
        fallback_opapi_stub::Reset();
    }
};

TEST_F(QuantBatchMatmulV4FallbackTest, ExecuteFuncRejectsNullContext)
{
    auto executeFunc = GetExecuteFunc();
    ASSERT_NE(executeFunc, nullptr);
    EXPECT_EQ(executeFunc(nullptr), ge::GRAPH_FAILED);
}

TEST_F(QuantBatchMatmulV4FallbackTest, MissingGroupSizeUsesProtoDefaultAndKeepsOptionalInputsNull)
{
    int x1Data = 0;
    int x2Data = 0;
    int yData = 0;
    auto x1 = MakeTensor({2, 3}, ge::DT_INT8, &x1Data);
    auto x2 = MakeTensor({3, 4}, ge::DT_INT8, &x2Data);
    auto y = MakeTensor({2, 4}, ge::DT_INT32, &yData);
    auto holder = BuildContext({1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {&x1, &x2, &y}, false, false, nullptr);

    ASSERT_EQ(Execute(holder), ge::GRAPH_SUCCESS);
    auto record = fallback_opapi_stub::GetCallRecord();
    EXPECT_EQ(record.api, "aclnnQuantMatmulV5");
    EXPECT_EQ(record.tensors.at("x1").data, &x1Data);
    EXPECT_EQ(record.tensors.at("x2").data, &x2Data);
    const std::array<const char*, 7> optionalTensorNames = {
        "x1Scale", "x2Scale", "yScale", "x1Offset", "x2Offset", "yOffset", "bias"};
    for (const auto* name : optionalTensorNames) {
        EXPECT_EQ(record.tensors.at(name).data, nullptr);
    }
    EXPECT_EQ(record.tensors.at("out").data, &yData);
    EXPECT_EQ(record.intArgs.at("groupSize"), -1);
    EXPECT_FALSE(record.boolArgs.at("transposeX1"));
    EXPECT_FALSE(record.boolArgs.at("transposeX2"));
    EXPECT_EQ(record.createCount, record.destroyCount);
}

TEST_F(QuantBatchMatmulV4FallbackTest, ForwardsSupportedX2OffsetAndIgnoresReservedOffsets)
{
    std::array<int, 10> data = {};
    auto x1 = MakeTensor({3, 2}, ge::DT_INT8, &data[0]);
    auto x2 = MakeTensor({4, 3}, ge::DT_INT8, &data[1]);
    auto bias = MakeTensor({4}, ge::DT_INT32, &data[2]);
    auto x1Scale = MakeTensor({2}, ge::DT_FLOAT, &data[3]);
    auto x2Scale = MakeTensor({4}, ge::DT_FLOAT, &data[4]);
    auto yScale = MakeTensor({1}, ge::DT_UINT64, &data[5]);
    auto x1Offset = MakeTensor({2}, ge::DT_FLOAT, &data[6]);
    auto x2Offset = MakeTensor({4}, ge::DT_FLOAT, &data[7]);
    auto yOffset = MakeTensor({1}, ge::DT_FLOAT, &data[8]);
    auto y = MakeTensor({2, 4}, ge::DT_INT8, &data[9]);
    int64_t groupSize = 64;
    auto holder = BuildContext({1, 1, 1, 1, 1, 1, 1, 1, 1, 0},
                               {&x1, &x2, &bias, &x1Scale, &x2Scale, &yScale, &x1Offset, &x2Offset, &yOffset, &y},
                               true, true, &groupSize);

    ASSERT_EQ(Execute(holder), ge::GRAPH_SUCCESS);
    auto record = fallback_opapi_stub::GetCallRecord();
    EXPECT_EQ(record.api, "aclnnQuantMatmulV5");
    EXPECT_EQ(record.tensors.at("x1").data, &data[0]);
    EXPECT_EQ(record.tensors.at("x2").data, &data[1]);
    EXPECT_EQ(record.tensors.at("x1Scale").data, &data[3]);
    EXPECT_EQ(record.tensors.at("x2Scale").data, &data[4]);
    EXPECT_EQ(record.tensors.at("yScale").data, &data[5]);
    EXPECT_EQ(record.tensors.at("x1Offset").data, nullptr);
    EXPECT_EQ(record.tensors.at("x2Offset").data, &data[7]);
    EXPECT_EQ(record.tensors.at("yOffset").data, nullptr);
    EXPECT_EQ(record.tensors.at("bias").data, &data[2]);
    EXPECT_EQ(record.tensors.at("out").data, &data[9]);
    EXPECT_TRUE(record.boolArgs.at("transposeX1"));
    EXPECT_TRUE(record.boolArgs.at("transposeX2"));
    EXPECT_EQ(record.intArgs.at("groupSize"), 64);
    EXPECT_EQ(record.createCount, record.destroyCount);
}

TEST_F(QuantBatchMatmulV4FallbackTest, ExecuteFailureIsReturned)
{
    int data[3] = {};
    auto x1 = MakeTensor({2, 3}, ge::DT_INT8, &data[0]);
    auto x2 = MakeTensor({3, 4}, ge::DT_INT8, &data[1]);
    auto y = MakeTensor({2, 4}, ge::DT_INT32, &data[2]);
    int64_t groupSize = -1;
    auto holder = BuildContext({1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {&x1, &x2, &y}, false, false, &groupSize);
    fallback_opapi_stub::SetExecuteStatus(1);

    EXPECT_EQ(Execute(holder), ge::GRAPH_FAILED);
    auto record = fallback_opapi_stub::GetCallRecord();
    EXPECT_EQ(record.api, "aclnnQuantMatmulV5");
    EXPECT_EQ(record.createCount, record.destroyCount);
}
} // namespace
