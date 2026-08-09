/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <utility>
#include <vector>
#include "test_rms_norm_common_proto.h"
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
                             // 属性按追加顺序定槽位，必须与 OpDef 一致：
                             // epsilon(0) / high_precision_mode(1) / gemma_mode(2) / dst_type(3)
                             .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                                         {"high_precision_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"gemma_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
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
// 属性按追加顺序定槽位，生产代码读 slot 3，因此这里必须补齐前三个属性，
// 否则 GetInt(3) 恒为 nullptr，dst_type 分支永远走不到，用例会因为读不到属性而"假过"。
std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeV1Attrs(int64_t dstType)
{
    return {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
            {"high_precision_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"gemma_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstType)}};
}

struct V1InferResult {
    ge::graphStatus status{ge::GRAPH_FAILED};
    ge::DataType yDtype{ge::DT_UNDEFINED};
};

V1InferResult RunInferDtypeV1Ex(ge::DataType x, ge::DataType gamma, ge::DataType beta, ge::DataType scale,
                                ge::DataType offset, int64_t dstType)
{
    V1InferResult result;
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant")->infer_datatype;
    if (dataTypeFunc == nullptr) {
        return result;
    }
    ge::DataType yDtype = ge::DT_INT8;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(5)
                             .NodeIoNum(5, 1)
                             .NodeInputTd(0, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, beta, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, scale, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, offset, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs(MakeV1Attrs(dstType))
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&x, &gamma, &beta, &scale, &offset})
                             .OutputDataTypes({&yDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    result.status = dataTypeFunc(context);
    result.yDtype = context->GetOutputDataType(0);
    return result;
}

ge::graphStatus RunInferDtypeV1(ge::DataType x, ge::DataType gamma, ge::DataType beta, ge::DataType scale,
                                ge::DataType offset)
{
    return RunInferDtypeV1Ex(x, gamma, beta, scale, offset, static_cast<int64_t>(ge::DT_INT8)).status;
}

// beta 在 310P/310B/Kirin 配置中是 OPTIONAL。未实例化时物理输入压缩为 [x, gamma, scale, offset]，
// 只有按 IR 序号取值的接口才能取到正确的输入；用 IOInstanceNum 表达 instanceNum=0（与 IONum 互斥）。
V1InferResult RunInferDtypeV1NoBeta(ge::DataType x, ge::DataType gamma, ge::DataType scale, ge::DataType offset)
{
    V1InferResult result;
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant")->infer_datatype;
    if (dataTypeFunc == nullptr) {
        return result;
    }
    ge::DataType yDtype = ge::DT_INT8;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInstanceNum({1, 1, 0, 1, 1}, {1})
                             .NodeInputTd(0, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, scale, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, offset, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs(MakeV1Attrs(static_cast<int64_t>(ge::DT_INT8)))
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .OutputDataTypes({&yDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    result.status = dataTypeFunc(context);
    result.yDtype = context->GetOutputDataType(0);
    return result;
}
} // namespace

TEST(RmsNormQuantDataTypeInfer, XGammaMismatch)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, BetaMismatch)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT8),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, ScaleInvalid)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Fp32OffsetWrong)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Fp16ScaleFp32OffsetWrong)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Bf16ScaleBf16OffsetWrong)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT32), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Fp32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Fp16ScaleFp32OffsetInt32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Fp16ScaleFp32OffsetFp32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Bf16ScaleFp32OffsetInt32Rejected)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT32), ge::GRAPH_FAILED);
}

TEST(RmsNormQuantDataTypeInfer, Fp16ScaleFp16OffsetInt8Happy)
{
    EXPECT_EQ(RunInferDtypeV1(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8),
              ge::GRAPH_SUCCESS);
}

// 以下三条确认 dst_type 属性真的被读到（而不是因为读不到属性走默认值而"假过"）
TEST(RmsNormQuantDataTypeInfer, DstTypeInt8Inferred)
{
    auto ret = RunInferDtypeV1Ex(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8,
                                 static_cast<int64_t>(ge::DT_INT8));
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.yDtype, ge::DT_INT8);
}

TEST(RmsNormQuantDataTypeInfer, DstTypeInt4Inferred)
{
    auto ret = RunInferDtypeV1Ex(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8,
                                 static_cast<int64_t>(ge::DT_INT4));
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.yDtype, ge::DT_INT4);
}

TEST(RmsNormQuantDataTypeInfer, DstTypeUnsupportedRejected)
{
    auto ret = RunInferDtypeV1Ex(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8,
                                 static_cast<int64_t>(ge::DT_FLOAT16));
    EXPECT_EQ(ret.status, ge::GRAPH_FAILED);
}

// 回归：beta 未实例化时物理输入压缩，若用按实例位置取值的接口会把 offset 误当成 scale 而误拒合法图
TEST(RmsNormQuantDataTypeInfer, OptionalBetaAbsentAccepted)
{
    auto ret = RunInferDtypeV1NoBeta(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8);
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.yDtype, ge::DT_INT8);
}

TEST(RmsNormQuantDataTypeInfer, OptionalBetaAbsentStillChecksScale)
{
    // beta 缺省时 scale 非法仍必须被拒，确认取到的确实是 scale 而不是别的输入
    auto ret = RunInferDtypeV1NoBeta(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8);
    EXPECT_EQ(ret.status, ge::GRAPH_FAILED);
}
