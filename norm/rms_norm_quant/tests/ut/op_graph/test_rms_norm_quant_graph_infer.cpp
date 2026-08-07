/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../op_host/test_rms_norm_common_proto.h"
#include "infershape_test_util.h"
#include "log/log.h"

TEST_F(RmsNormAtb, RmsNormQuant_inferdtype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);
    ge::DataType bf16 = ge::DT_BF16;
    ge::DataType int8 = ge::DT_INT8;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(5)
                             .NodeIoNum(5, 1)
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                                         {"gemma_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"high_precision_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&bf16, &bf16, &bf16, &bf16, &int8})
                             .OutputDataTypes({&int8})
                             .Build();

    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), int8);
}

namespace {
ge::graphStatus RunInferDtypeV1(ge::DataType x, ge::DataType gamma, ge::DataType beta, ge::DataType scale,
                                ge::DataType offset)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant")->infer_datatype;
    if (dataTypeFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(5)
                             .NodeIoNum(5, 1)
                             .NodeInputTd(0, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, beta, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, scale, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, offset, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&x, &gamma, &beta, &scale, &offset})
                             .OutputDataTypes({&x})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    return dataTypeFunc(context);
}
} // namespace

TEST(RmsNormQuantGraphInfer, XGammaMismatch)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, BetaMismatch)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT8),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, ScaleInvalid)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Fp32OffsetWrong)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Fp16ScaleFp32OffsetWrong)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Bf16ScaleBf16OffsetWrong)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT32), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Fp32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Fp16ScaleFp32OffsetInt32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Fp16ScaleFp32OffsetFp32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Bf16ScaleFp32OffsetInt32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT32), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantGraphInfer, Fp16ScaleFp16OffsetInt8Happy)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8),
              ge::GRAPH_SUCCESS);
}
