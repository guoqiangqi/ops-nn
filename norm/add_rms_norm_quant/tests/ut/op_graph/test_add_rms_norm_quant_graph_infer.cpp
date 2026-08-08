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
#include <string>
#include <utility>
#include <vector>
#include "infershape_test_util.h"
#include "ut_op_common.h"

namespace {
struct AddInferResult {
    ge::graphStatus status{ge::GRAPH_FAILED};
    ge::DataType y1Dtype{ge::DT_UNDEFINED};
    ge::DataType y2Dtype{ge::DT_UNDEFINED};
    ge::DataType xDtype{ge::DT_UNDEFINED};
};

// 属性按追加顺序定槽位，必须与 OpDef 一致：axis(0) / epsilon(1) / div_mode(2) / dst_type(3)。
// 不追加前三个属性，生产代码的 GetAttrPointer(3) 恒为 nullptr，dst_type 分支永远不会执行。
std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAddAttrs(int64_t dstType)
{
    return {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
            {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstType)}};
}

AddInferResult RunInferDtypeAddEx(ge::DataType x1, ge::DataType x2, ge::DataType gamma, ge::DataType scales1,
                                  ge::DataType scales2, ge::DataType zp1, ge::DataType zp2, ge::DataType beta,
                                  int64_t dstType)
{
    AddInferResult result;
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormQuant");
    if (opImpl == nullptr || opImpl->infer_datatype == nullptr) {
        return result;
    }
    ge::DataType yDtype = ge::DT_INT8;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(8)
                             .NodeIoNum(8, 3)
                             .NodeInputTd(0, x1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, x2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, scales1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, scales2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(5, zp1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(6, zp2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(7, beta, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(2, x1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs(MakeAddAttrs(dstType))
                             .InputDataTypes({&x1, &x2, &gamma, &scales1, &scales2, &zp1, &zp2, &beta})
                             .OutputDataTypes({&yDtype, &yDtype, &x1})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    result.status = opImpl->infer_datatype(context);
    result.y1Dtype = context->GetOutputDataType(0);
    result.y2Dtype = context->GetOutputDataType(1);
    result.xDtype = context->GetOutputDataType(2);
    return result;
}

ge::graphStatus RunInferDtypeAdd(ge::DataType x1, ge::DataType x2, ge::DataType gamma, ge::DataType scales1,
                                 ge::DataType scales2, ge::DataType zp1, ge::DataType zp2, ge::DataType beta)
{
    return RunInferDtypeAddEx(x1, x2, gamma, scales1, scales2, zp1, zp2, beta, static_cast<int64_t>(ge::DT_INT8))
        .status;
}

// beta 是 OPTIONAL。真实图里未实例化时是 instanceNum=0 且物理输入压缩，
// 用 IOInstanceNum 表达（与 IONum 互斥），而不是把 IR 输入数从 8 改成 7。
AddInferResult RunInferDtypeAddNoBeta(ge::DataType x1, ge::DataType x2, ge::DataType gamma, ge::DataType scales1,
                                      ge::DataType scales2, ge::DataType zp1, ge::DataType zp2)
{
    AddInferResult result;
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormQuant");
    if (opImpl == nullptr || opImpl->infer_datatype == nullptr) {
        return result;
    }
    ge::DataType yDtype = ge::DT_INT8;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 0}, {1, 1, 1})
                             .NodeInputTd(0, x1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, x2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, scales1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(4, scales2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(5, zp1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(6, zp2, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(2, x1, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeAttrs(MakeAddAttrs(static_cast<int64_t>(ge::DT_INT8)))
                             .OutputDataTypes({&yDtype, &yDtype, &x1})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    result.status = opImpl->infer_datatype(context);
    result.y1Dtype = context->GetOutputDataType(0);
    result.y2Dtype = context->GetOutputDataType(1);
    result.xDtype = context->GetOutputDataType(2);
    return result;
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

// scales2 缺失、zero_points2 存在是合法组合：y2 按 scale=1 量化，只加 zero_points2。
// 依据 op_host/config/ascend950/add_rms_norm_quant_binary.json —— 该组合有 112 条已编译 binary。
// 910/310 上 tiling 直接忽略 zp2 并正常编译，同样不能拒。
TEST(AddRmsNormQuantGraphInfer, ZeroPoint2WithoutScales2Accepted)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED,
                               ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED),
              ge::GRAPH_SUCCESS);
}

// scales2 缺失时 zero_points2 的 dtype 仍受 (x, scales1, zp2) 元组约束：
// (fp16, fp32, fp16) 不在 binary.json 的 7 组元组里，必须拒。
TEST(AddRmsNormQuantGraphInfer, ZeroPoint2WithoutScales2StillDtypeChecked)
{
    EXPECT_EQ(RunInferDtypeAdd(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED,
                               ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED),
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

// 以下确认 dst_type 属性真的被读到，而不是因为读不到属性走默认值而"假过"
TEST(AddRmsNormQuantGraphInfer, DstTypeInt8Inferred)
{
    auto ret = RunInferDtypeAddEx(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
                                  ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, static_cast<int64_t>(ge::DT_INT8));
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.y1Dtype, ge::DT_INT8);
    EXPECT_EQ(ret.y2Dtype, ge::DT_INT8);
    EXPECT_EQ(ret.xDtype, ge::DT_FLOAT16);
}

TEST(AddRmsNormQuantGraphInfer, DstTypeHiFloat8Inferred)
{
    auto ret = RunInferDtypeAddEx(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
                                  ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, static_cast<int64_t>(ge::DT_HIFLOAT8));
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.y1Dtype, ge::DT_HIFLOAT8);
    EXPECT_EQ(ret.y2Dtype, ge::DT_HIFLOAT8);
}

// AddRmsNormQuant 不支持 INT4 输出，其 OUT_TYPE_LIST 中没有 DT_INT4
TEST(AddRmsNormQuantGraphInfer, DstTypeInt4Rejected)
{
    auto ret = RunInferDtypeAddEx(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
                                  ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, static_cast<int64_t>(ge::DT_INT4));
    EXPECT_EQ(ret.status, ge::GRAPH_FAILED);
}

// 回归：beta instanceNum=0 时物理输入压缩，按 IR 序号取值才不会读错输入
TEST(AddRmsNormQuantGraphInfer, OptionalBetaAbsentAccepted)
{
    auto ret = RunInferDtypeAddNoBeta(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
                                      ge::DT_INT32, ge::DT_INT32);
    EXPECT_EQ(ret.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(ret.y1Dtype, ge::DT_INT8);
    EXPECT_EQ(ret.xDtype, ge::DT_FLOAT16);
}

TEST(AddRmsNormQuantGraphInfer, OptionalBetaAbsentStillChecksScales1)
{
    // beta 缺省时 scales1 非法仍必须被拒，确认取到的确实是 scales1
    auto ret = RunInferDtypeAddNoBeta(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8,
                                      ge::DT_INT32, ge::DT_INT32);
    EXPECT_EQ(ret.status, ge::GRAPH_FAILED);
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

// ============================================================================
// AddRmsNormQuant：950 已编译 binary 的全量 dtype/在场签名放行覆盖
//
// 下表由 op_host/config/ascend950/*_binary.json 机器生成，**不是人工判断的期望值**。
// 语义：凡 950 编译出了 binary 的签名，InferDataType 必须放行——否则该 binary
// 永远选不中，等于把已交付的能力拦死。生成脚本见 scratchpad/gen_binary_coverage.py。
// 列序：(x, scales1, scales2, zero_points1, zero_points2, beta, y)   共 416 条
// ============================================================================
namespace {
struct AddBinarySig {
    ge::DataType x;
    ge::DataType scales1;
    ge::DataType scales2;
    ge::DataType zp1;
    ge::DataType zp2;
    ge::DataType beta;
    ge::DataType y;
};

const AddBinarySig kAddBinarySigTable[] = {
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT8_E5M2},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_HIFLOAT8},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
     ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_INT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_HIFLOAT8},
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8},
};
} // namespace

TEST(AddRmsNormQuantGraphInfer, Ascend950CompiledBinaryCoverage)
{
    for (const auto& s : kAddBinarySigTable) {
        EXPECT_EQ(
            RunInferDtypeAddEx(s.x, s.x, s.x, s.scales1, s.scales2, s.zp1, s.zp2, s.beta, static_cast<int64_t>(s.y))
                .status,
            ge::GRAPH_SUCCESS)
            << "已编译的 950 binary 被 InferDataType 拒绝: x=" << static_cast<int>(s.x)
            << " scales1=" << static_cast<int>(s.scales1) << " scales2=" << static_cast<int>(s.scales2)
            << " zp1=" << static_cast<int>(s.zp1) << " zp2=" << static_cast<int>(s.zp2)
            << " beta=" << static_cast<int>(s.beta) << " y=" << static_cast<int>(s.y);
    }
}
