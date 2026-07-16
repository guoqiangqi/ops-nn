/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_faker.h"
#include "../../../op_graph/swiglu_group_grad_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class SwigluGroupGradInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SwigluGroupGrad InferShape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "SwigluGroupGrad InferShape TearDown" << std::endl; }
};

static void SwigluGroupGradInferShapeTestCase(
    std::initializer_list<int64_t> dyShape, std::initializer_list<int64_t> xShape, ge::DataType dtype, bool hasWeight,
    ge::graphStatus expectedStatus)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwigluGroupGrad")->infer_shape;

    gert::Shape input_shape_dy = dyShape;
    gert::Shape input_shape_x = xShape;
    gert::Shape output_shape_dx = {};
    gert::Shape output_shape_grad_weight = {};

    int64_t inputNum = hasWeight ? 3 : 2;
    int64_t outputNum = 2;

    auto holder_builder = gert::InferShapeContextFaker()
                              .NodeIoNum(inputNum, outputNum)
                              .IrInstanceNum({1, 1})
                              .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND);

    std::vector<gert::Shape*> inputShapes = {&input_shape_dy, &input_shape_x};
    std::vector<gert::Shape*> outputShapes = {&output_shape_dx, &output_shape_grad_weight};

    if (hasWeight) {
        gert::Shape weight_shape = {dyShape.begin()[0]};
        inputShapes.push_back(&weight_shape);
        holder_builder.NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }

    holder_builder.InputShapes(inputShapes).OutputShapes(outputShapes);

    auto holder = holder_builder.Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), expectedStatus);

    if (expectedStatus == ge::GRAPH_SUCCESS) {
        auto dxOutShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
        ASSERT_NE(dxOutShape, nullptr);
        EXPECT_EQ(dxOutShape->GetDimNum(), input_shape_x.GetDimNum());
        for (size_t i = 0; i < input_shape_x.GetDimNum(); i++) {
            EXPECT_EQ(dxOutShape->GetDim(i), input_shape_x.GetDim(i));
        }

        if (hasWeight) {
            auto gradWeightShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
            ASSERT_NE(gradWeightShape, nullptr);
            EXPECT_EQ(gradWeightShape->GetDimNum(), 2);
            EXPECT_EQ(gradWeightShape->GetDim(0), input_shape_dy.GetDim(0));
            EXPECT_EQ(gradWeightShape->GetDim(1), 1);
        } else {
            auto gradWeightShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
            if (gradWeightShape != nullptr) {
                EXPECT_EQ(gradWeightShape->GetDimNum(), 0);
            }
        }
    }
}

TEST_F(SwigluGroupGradInferShapeTest, infershape_fp32_basic_001)
{
    SwigluGroupGradInferShapeTestCase({4, 16}, {4, 32}, ge::DT_FLOAT, false, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluGroupGradInferShapeTest, infershape_fp16_basic_002)
{
    SwigluGroupGradInferShapeTestCase({4, 16}, {4, 32}, ge::DT_FLOAT16, false, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluGroupGradInferShapeTest, infershape_bf16_basic_003)
{
    SwigluGroupGradInferShapeTestCase({4, 16}, {4, 32}, ge::DT_BF16, false, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluGroupGradInferShapeTest, infershape_fp32_with_weight_004)
{
    SwigluGroupGradInferShapeTestCase({4, 16}, {4, 32}, ge::DT_FLOAT, true, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluGroupGradInferShapeTest, infershape_fp32_1d_005)
{
    SwigluGroupGradInferShapeTestCase({16}, {32}, ge::DT_FLOAT, false, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluGroupGradInferShapeTest, infershape_fp32_large_006)
{
    SwigluGroupGradInferShapeTestCase({256, 1024}, {256, 2048}, ge::DT_FLOAT, false, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluGroupGradInferShapeTest, infershape_fp32_empty_007)
{
    SwigluGroupGradInferShapeTestCase({0, 16}, {0, 32}, ge::DT_FLOAT, false, ge::GRAPH_SUCCESS);
}