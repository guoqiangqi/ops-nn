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
 * \file test_fused_mat_mul_graph_infer.cpp
 * \brief FusedMatMul InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForFusedMatMul(gert::InferDataTypeContext* context);
}

namespace {
constexpr size_t kRequiredInputNum = 2; // x1/x2
constexpr size_t kInputNum = 4;         // x1/x2/bias/x3(c)

// FusedMatMul的fused_op_type为第4个属性(下标3),builder按序追加4个属性模拟真实IR
gert::ContextHolder<gert::InferDataTypeContext> BuildFusedMatMulDtypeContext(
    ge::DataType x1Dtype, ge::DataType x2Dtype, const char* fusedOpType, bool withBias = false,
    ge::DataType biasDtype = ge::DT_UNDEFINED, bool withC = false, ge::DataType cDtype = ge::DT_UNDEFINED)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("FusedMatMul").OpName("FusedMatMul");
    builder.AppendAttr(false).AppendAttr(false).AppendAttr(false).AppendAttr(ge::AscendString(fusedOpType));
    // 可选输入未实例化时,仅分配已实例化的输入槽,与真实图语义一致(未实例化的可选输入推导为DT_UNDEFINED)
    size_t inputNum = kRequiredInputNum;
    if (withC) {
        inputNum = kInputNum;
    } else if (withBias) {
        inputNum = kRequiredInputNum + 1;
    }
    builder.IONum(inputNum, 1);
    builder.InputTensorDesc(0, x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, x2Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (withBias) {
        builder.InputTensorDesc(2, biasDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (withC) {
        builder.InputTensorDesc(3, cDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    // builder不提供输出dtype设置,输出槽残留DT_MAX;归一为DT_UNDEFINED模拟真实GE未声明输出的语义
    EXPECT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    return holder;
}
} // namespace

// builder的输入槽从0连续分配,无"空洞"语义,c(x3)存在时bias槽位也需实例化,此处取quant路径合法的fp16
TEST(FusedMatMulGraphInfer, QuantFp16InInt8Out)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "quant", true, ge::DT_FLOAT16, true,
                                               ge::DT_UINT64);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
}

TEST(FusedMatMulGraphInfer, ReluQuantFp16InInt8Out)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "relu_quant", true, ge::DT_FLOAT16, true,
                                               ge::DT_UINT64);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
}

TEST(FusedMatMulGraphInfer, QuantRejectBf16Input)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_BF16, ge::DT_BF16, "quant", true, ge::DT_FLOAT16, true,
                                               ge::DT_UINT64);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, QuantRejectFp32C)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "quant", true, ge::DT_FLOAT16, true,
                                               ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, QuantRejectBf16Bias)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "quant", true, ge::DT_BF16, true,
                                               ge::DT_UINT64);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, NonQuantFp16OutFp16)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(FusedMatMulGraphInfer, NonQuantBf16OutBf16)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_BF16, ge::DT_BF16, "");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

TEST(FusedMatMulGraphInfer, NonQuantFp32OutFp32)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT, ge::DT_FLOAT, "");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(FusedMatMulGraphInfer, NonQuantFp16InWithFp32Bias)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "", true, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(FusedMatMulGraphInfer, NonQuantRejectInt8Bias)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "", true, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, NonQuantRejectMixedFp16Bf16Input)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_BF16, "");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, NonQuantRejectInt8Input)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_INT8, ge::DT_INT8, "");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

// 按tiling dtype组合表: ""/relu/gelu模式不支持x3
TEST(FusedMatMulGraphInfer, RejectX3WithDefaultOpType)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "", true, ge::DT_FLOAT16, true,
                                               ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

// 按tiling dtype组合表: add/mul/scale_add要求x3且与x1同dtype, y跟随x1
// 注: builder输入槽从0连续分配,"bias缺省+x3存在"的组合无法构造,add用例显式实例化合法bias
TEST(FusedMatMulGraphInfer, AddMulX3RequiredOutFp16)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "add", true, ge::DT_FLOAT16, true,
                                               ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(FusedMatMulGraphInfer, RejectX3AbsentWithAdd)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "add");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, AddMulRejectBf16X3WithFp16Input)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "add", false, ge::DT_UNDEFINED, true,
                                               ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

// 按tiling dtype组合表: scale_add不支持bias
TEST(FusedMatMulGraphInfer, ScaleAddRejectBias)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "scale_add", true, ge::DT_FLOAT16, true,
                                               ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

// 按tiling dtype组合表: 16cast32不支持x3
TEST(FusedMatMulGraphInfer, Cast32RejectX3Present)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "16cast32", false, ge::DT_UNDEFINED,
                                               true, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, Cast32Fp16InFp32Out)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, "16cast32");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(FusedMatMulGraphInfer, Cast32Bf16InFp32Out)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_BF16, ge::DT_BF16, "16cast32");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(FusedMatMulGraphInfer, Cast32RejectFp32Input)
{
    auto holder = BuildFusedMatMulDtypeContext(ge::DT_FLOAT, ge::DT_FLOAT, "16cast32");
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulGraphInfer, RejectsNullContext)
{
    EXPECT_EQ(ops::InferDataTypeForFusedMatMul(nullptr), ge::GRAPH_FAILED);
}
