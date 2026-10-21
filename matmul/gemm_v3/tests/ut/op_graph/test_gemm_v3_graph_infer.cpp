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
 * \file test_gemm_v3_graph_infer.cpp
 * \brief GemmV3 InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForGemmV3(gert::InferDataTypeContext* context);
}

namespace {
constexpr size_t kRequiredInputNum = 2; // a/b
constexpr size_t kInputNum = 3;         // a/b/c

gert::ContextHolder<gert::InferDataTypeContext> BuildGemmV3DtypeContext(ge::DataType aDtype, ge::DataType bDtype,
                                                                        bool withC = false,
                                                                        ge::DataType cDtype = ge::DT_UNDEFINED)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("GemmV3").OpName("GemmV3");
    // 可选输入c未实例化时,仅分配已实例化的输入槽,与真实图语义一致(未实例化的可选输入推导为DT_UNDEFINED)
    builder.IONum(withC ? kInputNum : kRequiredInputNum, 1);
    builder.InputTensorDesc(0, aDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, bDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (withC) {
        builder.InputTensorDesc(2, cDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    // builder不提供输出dtype设置,输出槽残留DT_MAX;归一为DT_UNDEFINED模拟真实GE未声明输出的语义
    EXPECT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    return holder;
}
} // namespace

// c虽在IR中为OPTIONAL,但infershape约定"仅支持累加场景,c不支持为空",缺省c时InferDataType同样拒绝
// c未实例化时dtype推导放行(DT_UNDEFINED),由infershape给出"c必填"的准确报错,此时y退化为跟随a
TEST(GemmV3GraphInfer, InferDataTypeCAbsentFollowsA)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(GemmV3GraphInfer, InferDataTypeFp16InFp32COutFp32)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(GemmV3GraphInfer, InferDataTypeBf16InFp32COutFp32)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_BF16, ge::DT_BF16, true, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(GemmV3GraphInfer, InferDataTypeFp32InFp32COutFp32)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_FLOAT, ge::DT_FLOAT, true, ge::DT_FLOAT);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// c为fp16/bf16时y跟随c(16进16出),对应def中910b/910_93的合法组合
TEST(GemmV3GraphInfer, InferDataTypeFp16InFp16COutFp16)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_FLOAT16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(GemmV3GraphInfer, InferDataTypeBf16InBf16COutBf16)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_BF16, ge::DT_BF16, true, ge::DT_BF16);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

TEST(GemmV3GraphInfer, RejectInt8C)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_FLOAT16, ge::DT_FLOAT16, true, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_FAILED);
}

TEST(GemmV3GraphInfer, RejectInt8Input)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_INT8, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_FAILED);
}

TEST(GemmV3GraphInfer, RejectBIsInt8)
{
    auto holder = BuildGemmV3DtypeContext(ge::DT_FLOAT16, ge::DT_INT8);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForGemmV3(context), ge::GRAPH_FAILED);
}

TEST(GemmV3GraphInfer, RejectsNullContext) { EXPECT_EQ(ops::InferDataTypeForGemmV3(nullptr), ge::GRAPH_FAILED); }
