/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_in_training_update_grad_gamma_beta_infershape.cpp
 * \brief InferShape/InferDataType UT for INTrainingUpdateGradGammaBeta。
 *        严格对齐 canndev 行为：不限 rank；rank>=1 时双输出 dims[0]=1（以 res_gamma 为基准）；
 *        rank=0 标量直通；dtype 沿用输入（fp32 契约）；InferShape 不加任何校验。
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "../../../op_graph/in_training_update_grad_gamma_beta_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "platform/platform_info.h"

class INTrainingUpdateGradGammaBetaInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "INTrainingUpdateGradGammaBetaInferShape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "INTrainingUpdateGradGammaBetaInferShape TearDown" << std::endl; }
};

namespace {
void SetInputs(ge::op::INTrainingUpdateGradGammaBeta& op, std::initializer_list<int64_t> dims, ge::Format format)
{
    auto desc = create_desc_with_ori(dims, ge::DT_FLOAT, format, dims, format);
    op.UpdateInputDesc("res_gamma", desc);
    op.UpdateInputDesc("res_beta", desc);
}

std::vector<int64_t> GetOutputDims(ge::op::INTrainingUpdateGradGammaBeta& op, const char* name)
{
    auto desc = op.GetOutputDescByName(name);
    std::vector<int64_t> dims;
    for (size_t i = 0; i < desc.GetShape().GetDimNum(); ++i) {
        dims.push_back(desc.GetShape().GetDim(i));
    }
    return dims;
}
} // namespace

// NCHW [2,4,1,1]：双输出 [1,4,1,1]（rank>=1 时 dims[0]=1，其余维保持）。
TEST_F(INTrainingUpdateGradGammaBetaInferShape, infer_shape_nchw_dim0_set_to_one)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    SetInputs(op, {2, 4, 1, 1}, ge::FORMAT_NCHW);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    EXPECT_EQ(GetOutputDims(op, "pd_gamma"), (std::vector<int64_t>{1, 4, 1, 1}));
    EXPECT_EQ(GetOutputDims(op, "pd_beta"), (std::vector<int64_t>{1, 4, 1, 1}));
}

// NHWC [2,8,8,4]：双输出 [1,8,8,4]。
TEST_F(INTrainingUpdateGradGammaBetaInferShape, infer_shape_nhwc_dim0_set_to_one)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    SetInputs(op, {2, 8, 8, 4}, ge::FORMAT_NHWC);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    EXPECT_EQ(GetOutputDims(op, "pd_gamma"), (std::vector<int64_t>{1, 8, 8, 4}));
    EXPECT_EQ(GetOutputDims(op, "pd_beta"), (std::vector<int64_t>{1, 8, 8, 4}));
}

// rank=0 标量：直通（dims 保持为空，不设 dim0）——对齐 canndev reduce_ops.cc 行为。
TEST_F(INTrainingUpdateGradGammaBetaInferShape, infer_shape_rank_zero_passthrough)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    SetInputs(op, {}, ge::FORMAT_ND);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    EXPECT_EQ(GetOutputDims(op, "pd_gamma"), (std::vector<int64_t>{}));
    EXPECT_EQ(GetOutputDims(op, "pd_beta"), (std::vector<int64_t>{}));
    EXPECT_EQ(op.GetOutputDescByName("pd_gamma").GetShape().GetDimNum(), 0U);
    EXPECT_EQ(op.GetOutputDescByName("pd_beta").GetShape().GetDimNum(), 0U);
}

// rank=1 [N]：输出 [1]（M 退化为 1，与 tiling 侧 ND 展平口径一致）。
TEST_F(INTrainingUpdateGradGammaBetaInferShape, infer_shape_rank_one)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    SetInputs(op, {32}, ge::FORMAT_ND);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    EXPECT_EQ(GetOutputDims(op, "pd_gamma"), (std::vector<int64_t>{1}));
    EXPECT_EQ(GetOutputDims(op, "pd_beta"), (std::vector<int64_t>{1}));
}

// 多 rank 5D [2,3,4,5,6]：不加 rank 校验（对齐 canndev 不限 rank），输出 [1,3,4,5,6]。
TEST_F(INTrainingUpdateGradGammaBetaInferShape, infer_shape_rank5_no_rank_validation)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    SetInputs(op, {2, 3, 4, 5, 6}, ge::FORMAT_ND);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    EXPECT_EQ(GetOutputDims(op, "pd_gamma"), (std::vector<int64_t>{1, 3, 4, 5, 6}));
    EXPECT_EQ(GetOutputDims(op, "pd_beta"), (std::vector<int64_t>{1, 3, 4, 5, 6}));
}

// 双输入 shape 不一致时 InferShape 仍成功（以 res_gamma 为基准；
// 一致性防御校验落点在 tiling 入口，InferShape 不加校验以保证 canndev 图行为一致）。
TEST_F(INTrainingUpdateGradGammaBetaInferShape, infer_shape_no_dual_input_consistency_check)
{
    ge::op::INTrainingUpdateGradGammaBeta op;
    auto gammaDesc = create_desc_with_ori({4, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 8}, ge::FORMAT_ND);
    auto betaDesc = create_desc_with_ori({4, 16}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 16}, ge::FORMAT_ND);
    op.UpdateInputDesc("res_gamma", gammaDesc);
    op.UpdateInputDesc("res_beta", betaDesc);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    // 输出以 res_gamma 为基准
    EXPECT_EQ(GetOutputDims(op, "pd_gamma"), (std::vector<int64_t>{1, 8}));
    EXPECT_EQ(GetOutputDims(op, "pd_beta"), (std::vector<int64_t>{1, 8}));
}

// dtype 沿用：fp32 输入 -> 双输出 fp32（REG_OP 契约唯一 dtype）。
TEST_F(INTrainingUpdateGradGammaBetaInferShape, infer_data_type_inherit_fp32)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("INTrainingUpdateGradGammaBeta"), nullptr);
    auto
        data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("INTrainingUpdateGradGammaBeta")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);

    ge::DataType inDt = ge::DT_FLOAT;
    ge::DataType outDt = ge::DT_FLOAT;
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(2)
                              .NodeIoNum(2, 2)
                              .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&inDt, &inDt})
                              .OutputDataTypes({&outDt, &outDt})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}
