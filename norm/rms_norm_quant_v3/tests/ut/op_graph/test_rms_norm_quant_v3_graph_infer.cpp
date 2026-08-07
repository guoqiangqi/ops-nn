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
ge::graphStatus RunInferDtypeV3(ge::DataType x, ge::DataType gamma, ge::DataType scales1, ge::DataType scales2,
                                ge::DataType zp1, ge::DataType zp2, ge::DataType beta)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV3");
    if (opImpl == nullptr || opImpl->infer_datatype == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(7)
                             .NodeIoNum(7, 3)
                             .NodeInputTd(0, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, scales1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, scales2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, zp1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(5, zp2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(6, beta, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                             .InputDataTypes({&x, &gamma, &scales1, &scales2, &zp1, &zp2, &beta})
                             .OutputDataTypes({&x, &x, &x})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    return opImpl->infer_datatype(context);
}
} // namespace

TEST(RmsNormQuantV3GraphInfer, XGammaMismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, Scales1Invalid)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, Scales2Invalid)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, ScalesMismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_UNDEFINED,
                              ge::DT_UNDEFINED, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, ZeroPointsMismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, BetaMismatch)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_BF16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, ZeroPoint2WithoutScales2)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
                              ge::DT_INT32, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, Fp32ZeroPointsWrong)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, Fp16ScalesFp16ZeroPointsWrong)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32,
                              ge::DT_INT32, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, Bf16ScalesBf16ZeroPointsWrong)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16),
        ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, Fp32Happy)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                              ge::DT_FLOAT),
              ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV3GraphInfer, Bf16ScalesFp32Happy)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16),
        ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV3GraphInfer, Bf16ScalesBf16Happy)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16),
        ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV3GraphInfer, Fp16ScalesFp16ZeroPointsInt8Happy)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8,
                              ge::DT_FLOAT16),
              ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV3GraphInfer, Bf16ScalesFp32ZeroPointsInt8Rejected)
{
    EXPECT_EQ(
        RunInferDtypeV3(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16),
        ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV3GraphInfer, Fp16ScalesFp16ZeroPointsFp32Rejected)
{
    EXPECT_EQ(RunInferDtypeV3(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT,
                              ge::DT_FLOAT, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}
