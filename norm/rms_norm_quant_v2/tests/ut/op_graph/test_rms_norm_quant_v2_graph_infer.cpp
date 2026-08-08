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
struct V2InferResult {
    ge::graphStatus status{ge::GRAPH_FAILED};
    ge::DataType y1Dtype{ge::DT_UNDEFINED};
    ge::DataType y2Dtype{ge::DT_UNDEFINED};
};

// 属性按追加顺序定槽位，必须与 OpDef 一致：epsilon(0) / div_mode(1) / dst_type(2)。
// 缺了前两个属性，生产代码的 GetAttrPointer(2) 恒为 nullptr，dst_type 分支永远不会执行。
V2InferResult RunInferDtypeV2Ex(ge::DataType x, ge::DataType gamma, ge::DataType scales1, ge::DataType scales2,
                                ge::DataType zp1, ge::DataType zp2, ge::DataType beta, int64_t dstType)
{
    V2InferResult result;
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuantV2");
    if (opImpl == nullptr || opImpl->infer_datatype == nullptr) {
        return result;
    }
    ge::DataType yDtype = ge::DT_INT8;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(7)
                             .NodeIoNum(7, 2)
                             .NodeInputTd(0, x, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, scales1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, scales2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, zp1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(5, zp2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(6, beta, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                                         {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstType)}})
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&x, &gamma, &scales1, &scales2, &zp1, &zp2, &beta})
                             .OutputDataTypes({&yDtype, &yDtype})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    result.status = opImpl->infer_datatype(context);
    result.y1Dtype = context->GetOutputDataType(0);
    result.y2Dtype = context->GetOutputDataType(1);
    return result;
}

ge::graphStatus RunInferDtypeV2(ge::DataType x, ge::DataType gamma, ge::DataType scales1, ge::DataType scales2,
                                ge::DataType zp1, ge::DataType zp2, ge::DataType beta)
{
    return RunInferDtypeV2Ex(x, gamma, scales1, scales2, zp1, zp2, beta, static_cast<int64_t>(ge::DT_INT8)).status;
}
} // namespace

TEST(RmsNormQuantV2GraphInfer, XGammaMismatch)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, Scales1Invalid)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, Scales2Invalid)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, ScalesMismatch)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_UNDEFINED,
                              ge::DT_UNDEFINED, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, ZeroPointsMismatch)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                              ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, BetaMismatch)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_BF16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, ZeroPoint2WithoutScales2)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
                              ge::DT_INT32, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, Fp32ZeroPointsWrong)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                              ge::DT_FLOAT),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, Fp16ScalesFp16ZeroPointsWrong)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32,
                              ge::DT_INT32, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, Bf16ScalesBf16ZeroPointsWrong)
{
    EXPECT_EQ(
        RunInferDtypeV2(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16),
        ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, Fp32Happy)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                              ge::DT_FLOAT),
              ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV2GraphInfer, Bf16ScalesFp32Happy)
{
    EXPECT_EQ(
        RunInferDtypeV2(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16),
        ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV2GraphInfer, Bf16ScalesBf16Happy)
{
    EXPECT_EQ(
        RunInferDtypeV2(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16),
        ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV2GraphInfer, Fp16ScalesFp16ZeroPointsInt8Happy)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8,
                              ge::DT_FLOAT16),
              ge::GRAPH_SUCCESS);
}

TEST(RmsNormQuantV2GraphInfer, Bf16ScalesFp32ZeroPointsInt8Rejected)
{
    EXPECT_EQ(
        RunInferDtypeV2(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16),
        ge::GRAPH_FAILED);
}

TEST(RmsNormQuantV2GraphInfer, Fp16ScalesFp16ZeroPointsFp32Rejected)
{
    EXPECT_EQ(RunInferDtypeV2(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT,
                              ge::DT_FLOAT, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

// 以下确认 dst_type 属性真的被读到并写进了两路输出，而不是因为读不到属性走默认值而"假过"
TEST(RmsNormQuantV2GraphInfer, DstTypeInt8Inferred)
{
    auto ret = RunInferDtypeV2Ex(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                                 ge::DT_BF16, static_cast<int64_t>(ge::DT_INT8));
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.y1Dtype, ge::DT_INT8);
    EXPECT_EQ(ret.y2Dtype, ge::DT_INT8);
}

TEST(RmsNormQuantV2GraphInfer, DstTypeInt4Inferred)
{
    auto ret = RunInferDtypeV2Ex(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                                 ge::DT_BF16, static_cast<int64_t>(ge::DT_INT4));
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.y1Dtype, ge::DT_INT4);
    EXPECT_EQ(ret.y2Dtype, ge::DT_INT4);
}

TEST(RmsNormQuantV2GraphInfer, DstTypeHiFloat8Inferred)
{
    auto ret = RunInferDtypeV2Ex(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                                 ge::DT_BF16, static_cast<int64_t>(ge::DT_HIFLOAT8));
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.y1Dtype, ge::DT_HIFLOAT8);
    EXPECT_EQ(ret.y2Dtype, ge::DT_HIFLOAT8);
}

TEST(RmsNormQuantV2GraphInfer, DstTypeUnsupportedRejected)
{
    auto ret = RunInferDtypeV2Ex(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                                 ge::DT_BF16, static_cast<int64_t>(ge::DT_FLOAT16));
    EXPECT_EQ(ret.status, ge::GRAPH_FAILED);
}

// ============================================================================
// RmsNormQuantV2：950 已编译 binary 的全量 dtype/在场签名放行覆盖
//
// 下表由 op_host/config/ascend950/*_binary.json 机器生成，**不是人工判断的期望值**。
// 语义：凡 950 编译出了 binary 的签名，InferDataType 必须放行——否则该 binary
// 永远选不中，等于把已交付的能力拦死。生成脚本见 scratchpad/gen_binary_coverage.py。
// 列序：(x, scales1, scales2, zero_points1, zero_points2, beta, y)   共 460 条
// ============================================================================
namespace {
struct V2BinarySig {
    ge::DataType x;
    ge::DataType scales1;
    ge::DataType scales2;
    ge::DataType zp1;
    ge::DataType zp2;
    ge::DataType beta;
    ge::DataType y;
};

const V2BinarySig kV2BinarySigTable[] = {
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_INT4},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT4},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT4},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8},
};
} // namespace

TEST(RmsNormQuantV2GraphInfer, Ascend950CompiledBinaryCoverage)
{
    for (const auto& s : kV2BinarySigTable) {
        EXPECT_EQ(
            RunInferDtypeV2Ex(s.x, s.x, s.scales1, s.scales2, s.zp1, s.zp2, s.beta, static_cast<int64_t>(s.y)).status,
            ge::GRAPH_SUCCESS)
            << "已编译的 950 binary 被 InferDataType 拒绝: x=" << static_cast<int>(s.x)
            << " scales1=" << static_cast<int>(s.scales1) << " scales2=" << static_cast<int>(s.scales2)
            << " zp1=" << static_cast<int>(s.zp1) << " zp2=" << static_cast<int>(s.zp2)
            << " beta=" << static_cast<int>(s.beta) << " y=" << static_cast<int>(s.y);
    }
}
