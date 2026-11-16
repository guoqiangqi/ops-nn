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
#include <iostream>
#include "infershape_test_util.h"
#include "../../../op_graph/rms_norm_dynamic_mx_quant_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

// CheckGammaBetaKnownShape 定义于 op_host/rms_norm_dynamic_mx_quant_infershape.cpp 的
// namespace ops 内（非 static），ophost UT 链接该编译单元，此处按命名空间声明后直接调用
namespace ops {
graphStatus CheckGammaBetaKnownShape(const char* nodeName, const gert::Shape* xShape, const gert::Shape* gammaShape,
                                     const gert::Shape* betaShape);
} // namespace ops
using ops::CheckGammaBetaKnownShape;

class RmsNormDynamicMxQuantInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormDynamicMxQuantInferShapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormDynamicMxQuantInferShapeTest TearDown" << std::endl; }
};

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_case1)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({8, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({64}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {8, 64};
    std::vector<int64_t> expected_mxscale_shape = {8, 1, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expected_mxscale_shape);
}

static void CheckInferShapeWithRstd(std::initializer_list<int64_t> xShape, std::initializer_list<int64_t> gammaShape,
                                    const std::vector<int64_t>& expectedYShape,
                                    const std::vector<int64_t>& expectedMxScaleShape,
                                    const std::vector<int64_t>& expectedRstdShape)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc(xShape, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc(gammaShape, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc(gammaShape, ge::DT_FLOAT16));

    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("scale_alg", 0);
    op.SetAttr("round_mode", "rint");
    op.SetAttr("dst_type", 40);
    op.SetAttr("output_rstd", true);
    Runtime2TestParam param{{"epsilon", "scale_alg", "round_mode", "dst_type", "output_rstd"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expectedMxScaleShape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expectedRstdShape);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_case2)
{
    CheckInferShapeWithRstd({8, 64}, {64}, {8, 64}, {8, 1, 2}, {8, 1});
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infer_dtype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType y_ref = ge::DT_FLOAT8_E5M2;
        ge::DataType mx_scale_ref = ge::DT_FLOAT8_E8M0;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)}})
                                  .NodeAttrs({{"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                                  .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")}})
                                  .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)}})
                                  .NodeAttrs({{"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&y_ref, &mx_scale_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), mx_scale_ref);
        EXPECT_EQ(context->GetOutputDataType(2), rstd_ref);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_3d_fp16)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({4, 3, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({4}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {4, 3, 4};
    std::vector<int64_t> expected_mxscale_shape = {4, 3, 1, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expected_mxscale_shape);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_4d_fp16)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({2, 3, 4, 5}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({5}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({5}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {2, 3, 4, 5};
    std::vector<int64_t> expected_mxscale_shape = {2, 3, 4, 1, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expected_mxscale_shape);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_single_element_fp16)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({1}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {1};
    std::vector<int64_t> expected_mxscale_shape = {1, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expected_mxscale_shape);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_aligned_boundary_fp16)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({256, 256}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({256}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({256}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {256, 256};
    std::vector<int64_t> expected_mxscale_shape = {256, 4, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expected_mxscale_shape);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_unaligned_fp16)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({33, 17}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({17}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({17}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {33, 17};
    std::vector<int64_t> expected_mxscale_shape = {33, 1, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expected_mxscale_shape);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_single_element_bf16)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({1024}, ge::DT_BF16));
    op.UpdateInputDesc("gamma", create_desc({1024}, ge::DT_BF16));
    op.UpdateInputDesc("beta", create_desc({1024}, ge::DT_BF16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mxscale_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {1024};
    std::vector<int64_t> expected_mxscale_shape = {16, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_mxscale_desc.GetShape().GetDims(), expected_mxscale_shape);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_m_not0_n_0_true)
{
    CheckInferShapeWithRstd({176, 0}, {0}, {176, 0}, {176, 0, 2}, {176, 1});
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_m_0_n_not0_true)
{
    CheckInferShapeWithRstd({0, 100}, {100}, {0, 100}, {0, 2, 2}, {0, 1});
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_m_0_n_0_true)
{
    CheckInferShapeWithRstd({0, 0}, {0}, {0, 0}, {0, 0, 2}, {0, 1});
}

// ====== gamma/beta 已知形状校验分支（GE 折叠全空输出前的拦截）======

// 通用校验失败检查器：直接调用独立的 CheckGammaBetaKnownShape 函数做确定性断言。
// 说明：走完整 InferShape 时，InferShapeContextFaker 桩不含 GE 编译目标平台信息，
// IsRegbaseForInfer() 按非 regbase 处理会跳过校验（门禁的正确行为），无法在桩上
// 穿透校验分支；直接调校验函数绕开平台门禁，保证负向分支被真实覆盖且断言确定。
static void CheckGammaBetaInvalid(std::initializer_list<int64_t> xShape, std::initializer_list<int64_t> gammaShape,
                                  std::initializer_list<int64_t> betaShape)
{
    gert::Shape xDims;
    for (auto d : xShape) {
        xDims.AppendDim(d);
    }
    gert::Shape gDims;
    for (auto d : gammaShape) {
        gDims.AppendDim(d);
    }
    gert::Shape bDims;
    for (auto d : betaShape) {
        bDims.AppendDim(d);
    }
    EXPECT_EQ(CheckGammaBetaKnownShape("RmsNormDynamicMxQuant", &xDims, &gDims, &bDims), ge::GRAPH_FAILED);
}

// 通用校验通过检查器：合法 gamma/beta 形状应返回 GRAPH_SUCCESS
static void CheckGammaBetaValid(std::initializer_list<int64_t> xShape, std::initializer_list<int64_t> gammaShape,
                                std::initializer_list<int64_t> betaShape)
{
    gert::Shape xDims;
    for (auto d : xShape) {
        xDims.AppendDim(d);
    }
    gert::Shape gDims;
    for (auto d : gammaShape) {
        gDims.AppendDim(d);
    }
    gert::Shape bDims;
    for (auto d : betaShape) {
        bDims.AppendDim(d);
    }
    EXPECT_EQ(CheckGammaBetaKnownShape("RmsNormDynamicMxQuant", &xDims, &gDims, &bDims), ge::GRAPH_SUCCESS);
}

// gamma rank 不为 1（2维）→ 校验失败
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_gamma_wrong_rank_failed)
{
    CheckGammaBetaInvalid({3, 0}, {1, 0}, {0});
}

// gamma 长度不等于 x 尾轴（x=(3,0)、gamma=(4,) 的全空输出场景应被拦截）→ 校验失败
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_gamma_len_mismatch_failed)
{
    CheckGammaBetaInvalid({3, 0}, {4}, {0});
}

// 非空场景 gamma 长度不匹配同样拦截：x=(8,64)、gamma=(63)
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_gamma_len_mismatch_nonempty_failed)
{
    CheckGammaBetaInvalid({8, 64}, {63}, {64});
}

// beta rank 不为 1 → 校验失败
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_beta_wrong_rank_failed)
{
    CheckGammaBetaInvalid({3, 0}, {0}, {2, 0});
}

// beta 长度不等于 x 尾轴 → 校验失败
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_beta_len_mismatch_failed)
{
    CheckGammaBetaInvalid({8, 64}, {64}, {65});
}

// 合法组合返回成功：x=(3,0)、gamma=(0,)、beta=(0,)（全空输出场景的合法输入）
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_gamma_beta_valid_success)
{
    CheckGammaBetaValid({3, 0}, {0}, {0});
}

// 合法组合返回成功：x=(8,64)、gamma=(64,)、beta=(64,)（非空场景）
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_gamma_beta_valid_nonempty_success)
{
    CheckGammaBetaValid({8, 64}, {64}, {64});
}

// 合法组合（beta为nullptr，可选输入不存在）：仅校验gamma
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_gamma_only_valid_success)
{
    gert::Shape xDims;
    xDims.AppendDim(8);
    xDims.AppendDim(64);
    gert::Shape gDims;
    gDims.AppendDim(64);
    EXPECT_EQ(CheckGammaBetaKnownShape("RmsNormDynamicMxQuant", &xDims, &gDims, nullptr), ge::GRAPH_SUCCESS);
}

// 合法 gamma/beta + x 尾轴为 0 + output_rstd=false：rstd 占位形状置空 (M,0)，推形成功
TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_last_dim_zero_no_rstd_rstd_emptied)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    std::vector<int64_t> xDims = {3, 0};
    std::vector<int64_t> gDims = {0};
    gert::StorageShape x_storage;
    for (auto d : xDims) {
        x_storage.MutableShape().AppendDim(d);
        x_storage.MutableStorageShape().AppendDim(d);
    }
    gert::StorageShape g_storage;
    for (auto d : gDims) {
        g_storage.MutableShape().AppendDim(d);
        g_storage.MutableStorageShape().AppendDim(d);
    }
    gert::StorageShape y_storage;
    gert::StorageShape m_storage;
    gert::StorageShape r_storage;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_storage, &g_storage, &g_storage})
                      .OutputShapes({&y_storage, &m_storage, &r_storage})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(36)},
                                  {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    // y=(3,0)、mxscale=(3,0,2)、rstd 占位置空为 (3,0)——GE 全空判定前提
    auto outY = context->GetOutputShape(0);
    auto outM = context->GetOutputShape(1);
    auto outR = context->GetOutputShape(2);
    EXPECT_EQ(outY->GetDim(0), 3);
    EXPECT_EQ(outY->GetDim(1), 0);
    EXPECT_EQ(outM->GetDim(0), 3);
    EXPECT_EQ(outM->GetDim(1), 0);
    EXPECT_EQ(outM->GetDim(2), 2);
    EXPECT_EQ(outR->GetDim(0), 3);
    EXPECT_EQ(outR->GetDim(1), 0);
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_unknown_rank)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;

    if (infer_shape_func != nullptr) {
        gert::StorageShape x_shape = {{-2}, {-2}};
        gert::StorageShape y_shape = {{-2}, {-2}};
        gert::StorageShape mxscale_shape = {{-2}, {-2}};
        gert::StorageShape rstd_shape = {{-2}, {-2}};

        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(3, 3)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&x_shape, &x_shape, &x_shape})
                          .OutputShapes({&y_shape, &mxscale_shape, &rstd_shape})
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                      {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                      {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                      {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                      {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();

        auto context = holder.GetContext<gert::InferShapeContext>();
        EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

        EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), -2);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(0), -2);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_unknown_rank_with_rstd)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;

    if (infer_shape_func != nullptr) {
        gert::StorageShape x_shape = {{-2}, {-2}};
        gert::StorageShape y_shape = {{-2}, {-2}};
        gert::StorageShape mxscale_shape = {{-2}, {-2}};
        gert::StorageShape rstd_shape = {{-2}, {-2}};

        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(3, 3)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&x_shape, &x_shape, &x_shape})
                          .OutputShapes({&y_shape, &mxscale_shape, &rstd_shape})
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                      {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                      {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                      {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                      {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();

        auto context = holder.GetContext<gert::InferShapeContext>();
        EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

        EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), -2);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(0), -2);
        EXPECT_EQ(context->GetOutputShape(2)->GetDim(0), -2);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_unknown_dim)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;

    if (infer_shape_func != nullptr) {
        gert::StorageShape x_shape = {{8, -1}, {8, -1}};
        gert::StorageShape gamma_shape = {{-1}, {-1}};
        gert::StorageShape y_shape = {{8, -1}, {8, -1}};
        gert::StorageShape mxscale_shape = {{8, -1, 2}, {8, -1, 2}};
        gert::StorageShape rstd_shape = {{8, 1}, {8, 1}};

        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(3, 3)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&x_shape, &gamma_shape, &gamma_shape})
                          .OutputShapes({&y_shape, &mxscale_shape, &rstd_shape})
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                      {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                      {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                      {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                      {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();

        auto context = holder.GetContext<gert::InferShapeContext>();
        EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

        EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), 8);
        EXPECT_EQ(context->GetOutputShape(0)->GetDim(1), -1);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(0), 8);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(1), -1);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(2), 2);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_unknown_dim_with_rstd)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;

    if (infer_shape_func != nullptr) {
        gert::StorageShape x_shape = {{8, -1}, {8, -1}};
        gert::StorageShape gamma_shape = {{-1}, {-1}};
        gert::StorageShape y_shape = {{8, -1}, {8, -1}};
        gert::StorageShape mxscale_shape = {{8, -1, 2}, {8, -1, 2}};
        gert::StorageShape rstd_shape = {{8, 1}, {8, 1}};

        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(3, 3)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&x_shape, &gamma_shape, &gamma_shape})
                          .OutputShapes({&y_shape, &mxscale_shape, &rstd_shape})
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                      {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                      {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                      {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                      {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();

        auto context = holder.GetContext<gert::InferShapeContext>();
        EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

        EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), 8);
        EXPECT_EQ(context->GetOutputShape(0)->GetDim(1), -1);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(0), 8);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(1), -1);
        EXPECT_EQ(context->GetOutputShape(1)->GetDim(2), 2);
        EXPECT_EQ(context->GetOutputShape(2)->GetDim(0), 8);
        EXPECT_EQ(context->GetOutputShape(2)->GetDim(1), 1);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infer_dtype_float4_e2m1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType y_ref = ge::DT_FLOAT4_E2M1;
        ge::DataType mx_scale_ref = ge::DT_FLOAT8_E8M0;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)}})
                                  .NodeAttrs({{"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                                  .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")}})
                                  .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)}})
                                  .NodeAttrs({{"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&y_ref, &mx_scale_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), mx_scale_ref);
        EXPECT_EQ(context->GetOutputDataType(2), rstd_ref);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infer_dtype_float4_e1m2)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType y_ref = ge::DT_FLOAT4_E1M2;
        ge::DataType mx_scale_ref = ge::DT_FLOAT8_E8M0;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT4_E1M2, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)}})
                                  .NodeAttrs({{"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                                  .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")}})
                                  .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(41)}})
                                  .NodeAttrs({{"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&y_ref, &mx_scale_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), mx_scale_ref);
        EXPECT_EQ(context->GetOutputDataType(2), rstd_ref);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infer_dtype_float8_e4m3fn)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType y_ref = ge::DT_FLOAT8_E4M3FN;
        ge::DataType mx_scale_ref = ge::DT_FLOAT8_E8M0;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)}})
                                  .NodeAttrs({{"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                                  .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")}})
                                  .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(36)}})
                                  .NodeAttrs({{"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&y_ref, &mx_scale_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), mx_scale_ref);
        EXPECT_EQ(context->GetOutputDataType(2), rstd_ref);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infer_dtype_invalid)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType y_ref = ge::DT_FLOAT16;
        ge::DataType mx_scale_ref = ge::DT_FLOAT8_E8M0;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)}})
                                  .NodeAttrs({{"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                                  .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")}})
                                  .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(999)}})
                                  .NodeAttrs({{"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&y_ref, &mx_scale_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
    }
}

TEST_F(RmsNormDynamicMxQuantInfershape, RmsNormDynamicMxQuant_infershape_debug_log)
{
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormDynamicMxQuant")->infer_shape;

    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape = {{8, 64}, {8, 64}};
    gert::StorageShape gamma_shape = {{64}, {64}};
    gert::StorageShape y_shape = {{8, 64}, {8, 64}};
    gert::StorageShape mxscale_shape = {{8, 1, 2}, {8, 1, 2}};
    gert::StorageShape rstd_shape = {{8, 1}, {8, 1}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &gamma_shape, &gamma_shape})
                      .OutputShapes({&y_shape, &mxscale_shape, &rstd_shape})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                  {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

    EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), 8);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(1), 64);
    EXPECT_EQ(context->GetOutputShape(1)->GetDim(0), 8);
    EXPECT_EQ(context->GetOutputShape(1)->GetDim(1), 1);
    EXPECT_EQ(context->GetOutputShape(1)->GetDim(2), 2);
    // 非空+output_rstd=false：rstd为无效输出，显式置空 (8,0)——形状契约直接锚点
    EXPECT_EQ(context->GetOutputShape(2)->GetDim(0), 8);
    EXPECT_EQ(context->GetOutputShape(2)->GetDim(1), 0);

    setenv("ASCEND_GLOBAL_LOG_LEVEL", "3", true);
}
