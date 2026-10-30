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
 * \file test_quant_batch_matmul_v3_graph_infer_pass.cpp
 * \brief QuantBatchMatmulV3 InferDataType UT (op_graph)
 */

#include <cstdint>

#include <gtest/gtest.h>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "op_impl_registry.h"

namespace {
constexpr const char* kOpType = "QuantBatchMatmulV3";
constexpr ge::DataType kInitialOutputDtype = ge::DT_INT16;

const auto* GetOpImpl() { return gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType); }

struct InferDataTypeResult {
    ge::graphStatus status;
    ge::DataType outputDtype;
};

InferDataTypeResult RunInferDataType(bool hasDtypeAttr, int64_t dtypeValue)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpType).OpName("qbmmv3_infer_dtype");
    builder.IONum(2, 1);
    builder.IOInstanceNum({1, 1}, {1});
    builder.InputTensorDesc(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    if (hasDtypeAttr) {
        builder.AppendAttr(dtypeValue);
    }

    auto holder = builder.Build();
    auto* context = holder.GetContext();
    EXPECT_NE(context, nullptr);
    if (context == nullptr) {
        return {ge::GRAPH_FAILED, kInitialOutputDtype};
    }
    EXPECT_EQ(context->SetOutputDataType(0, kInitialOutputDtype), ge::GRAPH_SUCCESS);
    const auto* opImpl = GetOpImpl();
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr || opImpl->infer_datatype == nullptr) {
        return {ge::GRAPH_FAILED, kInitialOutputDtype};
    }
    const auto status = static_cast<ge::graphStatus>(opImpl->infer_datatype(context));
    return {status, context->GetOutputDataType(0)};
}

TEST(QuantBatchMatmulV3GraphInfer, RegistersShapeAndDataTypeInference)
{
    const auto* opImpl = GetOpImpl();
    ASSERT_NE(opImpl, nullptr);
    EXPECT_NE(opImpl->infer_shape, nullptr);
    EXPECT_NE(opImpl->infer_datatype, nullptr);
}

TEST(QuantBatchMatmulV3GraphInfer, AcceptsEverySupportedOutputDtype)
{
    for (ge::DataType dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT32, ge::DT_BF16}) {
        SCOPED_TRACE(static_cast<int32_t>(dtype));
        const auto result = RunInferDataType(true, static_cast<int64_t>(dtype));
        EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.outputDtype, dtype);
    }
}

TEST(QuantBatchMatmulV3GraphInfer, RejectsMissingDtypeAttribute)
{
    const auto result = RunInferDataType(false, 0);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    EXPECT_EQ(result.outputDtype, kInitialOutputDtype);
}

TEST(QuantBatchMatmulV3GraphInfer, RejectsUnsupportedDtypeValues)
{
    for (int64_t dtype :
         {static_cast<int64_t>(ge::DT_UINT8), static_cast<int64_t>(ge::DT_DOUBLE), static_cast<int64_t>(999999)}) {
        SCOPED_TRACE(dtype);
        const auto result = RunInferDataType(true, dtype);
        EXPECT_EQ(result.status, ge::GRAPH_FAILED);
        EXPECT_EQ(result.outputDtype, kInitialOutputDtype);
    }
}

TEST(QuantBatchMatmulV3GraphInfer, RejectsValuesOutside32BitRange)
{
    for (int64_t dtype : {int64_t{4294967297}, int64_t{-4294967295}}) {
        SCOPED_TRACE(dtype);
        const auto result = RunInferDataType(true, dtype);
        EXPECT_EQ(result.status, ge::GRAPH_FAILED);
        EXPECT_EQ(result.outputDtype, kInitialOutputDtype);
    }
}
} // namespace
