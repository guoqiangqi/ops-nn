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
 * \file test_grouped_dynamic_mx_quant_infershape.cpp
 * \brief
 */

#include "ut_op_util.h"
#include "infershape_test_util.h"
#include <iostream>
#include <string>
#include <vector>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "base/err_mgr.h"
#include "platform/platform_info.h"
#include "../../../op_graph/grouped_dynamic_mx_quant_proto.h"
#include "ut_op_common.h"

class GroupedDynamicMxQuant : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupedDynamicMxQuant SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GroupedDynamicMxQuant TearDown" << std::endl; }
};

// ErrorManager 捕获辅助（对齐本算子 tiling UT / dynamic_quant_v2 infershape UT 口径）：
// ErrMgr 置为 INTERNAL_MODE 后，GetErrMgrRawErrorMessages 读取即消费；
// 逐用例先清残留、失败后断言唯一首错，可校验"一次故障只有一个 ErrorManager 首错"且无重复上报。
static void InitErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
    (void)error_message::GetErrMgrRawErrorMessages();
}

// 断言失败路径的唯一首错：size()==1，且实际 error_id 等于内层正式码；二次读取为空证明无重复上报。
static void ExpectSingleFirstError(const char* expectedCode)
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U) << "a single failure must produce exactly one ErrorManager first error";
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), expectedCode);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty()) << "duplicate report detected";
}

TEST_F(GroupedDynamicMxQuant, GroupedDynamicMxQuant_infershape_case_1)
{
    constexpr int64_t BLOCK_SIZE = 32;
    constexpr int64_t SCALE_ALG = 0;
    constexpr float DST_TYPE_MAX = 0.0;
    ge::op::GroupedDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({32, 128}, ge::DT_BF16));
    op.UpdateInputDesc("group_index", create_desc({1}, ge::DT_INT32));
    op.SetAttr("round_mode", "rint");
    op.SetAttr("dst_type", (int64_t)ge::DT_FLOAT8_E4M3FN);
    op.SetAttr("blocksize", BLOCK_SIZE);
    op.SetAttr("scale_alg", SCALE_ALG);
    op.SetAttr("dst_type_max", DST_TYPE_MAX);
    Runtime2TestParam param{{"round_mode", "dst_type", "blocksize", "scale_alg", "dst_type_max"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputY = op.GetOutputDesc(0);
    std::vector<int64_t> expectedYShape = {32, 128};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

TEST_F(GroupedDynamicMxQuant, GroupedDynamicMxQuant_InferDtype_case_1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GroupedDynamicMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupedDynamicMxQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType inDtype = ge::DT_BF16;
        ge::DataType in2Dtype = ge::DT_INT32;
        ge::DataType outDtype = ge::DT_FLOAT8_E4M3FN;
        ge::DataType out2Dtype = ge::DT_FLOAT8_E8M0;
        int64_t blockSize = 32;
        int64_t scaleAlg = 0;
        float dstTypeMax = 0.0;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(2)
                                  .NodeIoNum(2, 2)
                                  .NodeInputTd(0, inDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, in2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, outDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, out2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                              {"dst_type", Ops::NN::AnyValue::CreateFrom((int64_t)outDtype)},
                                              {"blocksize", Ops::NN::AnyValue::CreateFrom(blockSize)},
                                              {"scale_alg", Ops::NN::AnyValue::CreateFrom(scaleAlg)},
                                              {"dst_type_max", Ops::NN::AnyValue::CreateFrom(dstTypeMax)}})

                                  .InputDataTypes({&inDtype, &in2Dtype})
                                  .OutputDataTypes({&outDtype, &out2Dtype})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), inDtype);
        EXPECT_EQ(context->GetInputDataType(1), in2Dtype);
        EXPECT_EQ(context->GetOutputDataType(0), outDtype);
        EXPECT_EQ(context->GetOutputDataType(1), out2Dtype);
    }
}
// 负向用例：x 为必选输入，其 shape 缺失时 infershape 必须失败并上报唯一正式首错 EZ0037。
// 构造说明：GetInputShape(index) 为扁平化下标，只有 input_size==0（两个输入的实例数都为 0）时
// 下标 0 才返回 nullptr；此时必然先命中 x 分支——正是"x 是必选输入且缺失"的语义。
TEST_F(GroupedDynamicMxQuant, GroupedDynamicMxQuant_infershape_x_shape_null)
{
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("GroupedDynamicMxQuant")
                      .IrInstanceNum({0, 0}, {1, 1})
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_EQ(ctx->GetInputShape(0), nullptr);
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupedDynamicMxQuant")->infer_shape;
    ASSERT_NE(func, nullptr);

    InitErrMgr(); // 清除上一用例残留捕获，保证首错唯一性断言只统计本次故障
    EXPECT_EQ(func(ctx), ge::GRAPH_FAILED);
    ExpectSingleFirstError("EZ0037");
}

// 负向用例：group_index 为必选输入，其 shape 缺失时 infershape 必须失败并上报唯一正式首错 EZ0037。
// 构造说明：x 实例数=1、group_index 实例数=0 且只提供 x 的 shape → GetInputShape(0) 有效、
// GetInputShape(1) 越界返回 nullptr，命中 group_index 分支。
TEST_F(GroupedDynamicMxQuant, GroupedDynamicMxQuant_infershape_group_index_shape_null)
{
    gert::StorageShape xShape = {{64, 128}, {64, 128}};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("GroupedDynamicMxQuant")
                      .IrInstanceNum({1, 0}, {1, 1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_NE(ctx->GetInputShape(0), nullptr);
    ASSERT_EQ(ctx->GetInputShape(1), nullptr);
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupedDynamicMxQuant")->infer_shape;
    ASSERT_NE(func, nullptr);

    InitErrMgr(); // 清除上一用例残留捕获，保证首错唯一性断言只统计本次故障
    EXPECT_EQ(func(ctx), ge::GRAPH_FAILED);
    ExpectSingleFirstError("EZ0037");
}
