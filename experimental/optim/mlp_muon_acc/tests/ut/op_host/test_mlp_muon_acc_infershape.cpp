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
 * \file test_mlp_muon_acc_infershape.cpp
 * \brief MlpMuonAcc infershape/dtype UT
 */
#include <gtest/gtest.h>
#include <iostream>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"

using namespace ge;

class MlpMuonAccInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MlpMuonAccInferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MlpMuonAccInferShape Test TearDown" << std::endl; }
};

// 输出 param_out 形状与 param 一致
TEST_F(MlpMuonAccInferShape, mlp_muon_acc_infer_shape_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMuonAcc"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMuonAcc")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape param = {{3, 8}, {3, 8}};
    gert::StorageShape update = {{3, 8}, {3, 8}};
    gert::StorageShape state = {{3, 8}, {3, 8}};
    gert::StorageShape paramOut = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&param, &update, &state})
                      .OutputShapes({&paramOut})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("beta_accel", 0.99f)
                      .Attr("alpha_accel", -20.0f)
                      .Attr("adjusted_lr", 0.001f)
                      .Attr("wd_factor", 0.9999f)
                      .Attr("adaptive_scale", 0.0f)
                      .Attr("use_lite_optimizer", static_cast<int64_t>(0))
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* paramOutShape = context->GetOutputShape(0);
    ASSERT_NE(paramOutShape, nullptr);
    EXPECT_EQ(paramOutShape->GetDimNum(), 2U);
    EXPECT_EQ(paramOutShape->GetDim(0), 3);
    EXPECT_EQ(paramOutShape->GetDim(1), 8);
}

// 输出 dtype 与 param 一致（fp32）
TEST_F(MlpMuonAccInferShape, mlp_muon_acc_infer_dtype_fp32_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMuonAcc"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMuonAcc")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType paramDtype = ge::DT_FLOAT;
    ge::DataType updateDtype = ge::DT_FLOAT;
    ge::DataType stateDtype = ge::DT_FLOAT;
    ge::DataType paramOutDtype = ge::DT_FLOAT;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(3, 1)
                             .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&paramDtype, &updateDtype, &stateDtype})
                             .OutputDataTypes({&paramOutDtype})
                             .Attr("beta_accel", 0.99f)
                             .Attr("alpha_accel", -20.0f)
                             .Attr("adjusted_lr", 0.001f)
                             .Attr("wd_factor", 0.9999f)
                             .Attr("adaptive_scale", 0.0f)
                             .Attr("use_lite_optimizer", static_cast<int64_t>(0))
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// 输出 dtype 与 param 一致（bf16）
TEST_F(MlpMuonAccInferShape, mlp_muon_acc_infer_dtype_bf16_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMuonAcc"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MlpMuonAcc")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType paramDtype = ge::DT_BF16;
    ge::DataType updateDtype = ge::DT_BF16;
    ge::DataType stateDtype = ge::DT_BF16;
    ge::DataType paramOutDtype = ge::DT_BF16;

    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(3, 1)
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&paramDtype, &updateDtype, &stateDtype})
                             .OutputDataTypes({&paramOutDtype})
                             .Attr("beta_accel", 0.99f)
                             .Attr("alpha_accel", -20.0f)
                             .Attr("adjusted_lr", 0.02f)
                             .Attr("wd_factor", 0.9999f)
                             .Attr("adaptive_scale", 1.5f)
                             .Attr("use_lite_optimizer", static_cast<int64_t>(1))
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}
