/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "ut_op_common.h"

namespace {
ge::graphStatus RunInferDtypeAdd(ge::DataType x1, ge::DataType x2, ge::DataType gamma, ge::DataType scales1,
                                 ge::DataType scales2, ge::DataType zp1, ge::DataType zp2, ge::DataType beta)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormQuant");
    if (opImpl == nullptr || opImpl->infer_datatype == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int irNum = (beta == ge::DT_UNDEFINED) ? 7 : 8;
    auto contextFaker = gert::InferDataTypeContextFaker();
    contextFaker.IrInputNum(irNum)
        .NodeIoNum(irNum, 3)
        .NodeInputTd(0, x1, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, x2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, scales1, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, scales2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, zp1, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, zp2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, x1, ge::FORMAT_ND, ge::FORMAT_ND);
    if (irNum == 8) {
        contextFaker.NodeInputTd(7, beta, ge::FORMAT_ND, ge::FORMAT_ND);
        contextFaker.InputDataTypes({&x1, &x2, &gamma, &scales1, &scales2, &zp1, &zp2, &beta});
    } else {
        contextFaker.InputDataTypes({&x1, &x2, &gamma, &scales1, &scales2, &zp1, &zp2});
    }
    auto contextHolder = contextFaker.OutputDataTypes({&x1, &x1, &x1}).Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    return opImpl->infer_datatype(context);
}
} // namespace

TEST(AddRmsNormQuantGraphInfer, X1X2Mismatch)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, X1GammaMismatch)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Scales1Invalid)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Scales2Invalid)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, ScalesMismatch)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16,
                               ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, ZeroPointsMismatch)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32,
                               ge::DT_FLOAT, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, BetaMismatch)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_BF16),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, ZeroPoint2WithoutScales2)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED,
                               ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Fp32ZeroPointsWrong)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Fp16ScalesFp16ZeroPointsWrong)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                               ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Bf16ScalesBf16ZeroPointsWrong)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Fp32Happy)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                               ge::DT_FLOAT, ge::DT_UNDEFINED),
              ge::GRAPH_SUCCESS);
}

TEST(AddRmsNormQuantGraphInfer, Bf16ScalesFp32Happy)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32,
                               ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_SUCCESS);
}

TEST(AddRmsNormQuantGraphInfer, Bf16ScalesBf16Happy)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                               ge::DT_BF16, ge::DT_UNDEFINED),
              ge::GRAPH_SUCCESS);
}

TEST(AddRmsNormQuantGraphInfer, Fp16ScalesFp16ZeroPointsInt8Rejected)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                               ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Bf16ScalesFp32ZeroPointsInt8Rejected)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8,
                               ge::DT_INT8, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, Fp16ScalesFp16ZeroPointsFp32Rejected)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                               ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED),
              ge::GRAPH_FAILED);
}

TEST(AddRmsNormQuantGraphInfer, V2RegistrationAndOutputTypes)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormQuantV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    ge::DataType x = ge::DT_FLOAT16;
    ge::DataType scale = ge::DT_FLOAT;
    ge::DataType zeroPoint = ge::DT_INT32;
    ge::DataType y = ge::DT_INT8;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(8)
                             .NodeIoNum(8, 4)
                             .NodeInputTd(0, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, scale, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, scale, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(5, zeroPoint, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(6, zeroPoint, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(7, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, y, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, y, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(2, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(3, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                         {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                         {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}})
                             .InputDataTypes({&x, &x, &x, &scale, &scale, &zeroPoint, &zeroPoint, &x})
                             .OutputDataTypes({&y, &y, &x, &x})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT16);
    EXPECT_EQ(context->GetOutputDataType(3), ge::DT_FLOAT16);
}
