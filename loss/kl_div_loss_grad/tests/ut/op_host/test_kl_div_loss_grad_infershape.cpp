/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

// ----------------KlDivLossGrad--------------
class KlDivLossGradInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "KlDivLossGradInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "KlDivLossGradInfershapeTest TearDown" << std::endl; }
};

TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_test1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 4, 5};
    gert::Shape inputShape = {3, 4, 5};
    gert::Shape targetShape = {3, 4, 5};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradShape, &inputShape, &targetShape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"ignore_index", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
// 错误码整改负向用例：必选输入 shape 缺失（EZ0004，Parameter input of KlDivLossGrad is required）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_null_input_shape_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 4, 5};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 0, 0})
                      .InputShapes({&gradShape})
                      .OutputShapes({&output_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetInputShape(1), nullptr);
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 错误码整改负向用例：输出 shape 缺失（EZ0004，Parameter y of KlDivLossGrad is required）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_null_output_shape_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 4, 5};
    gert::Shape inputShape = {3, 4, 5};
    gert::Shape targetShape = {3, 4, 5};

    auto holder = gert::InferShapeContextFaker()
                      .IrInstanceNum({1, 1, 1}, {0})
                      .InputShapes({&gradShape, &inputShape, &targetShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), nullptr);
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 错误码整改负向用例：InferShape 入口 context 为空（EZ1008）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_infer_shape_null_context_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(nullptr), ge::GRAPH_FAILED);
}

// 错误码整改负向用例：InferDataType 入口 context 为空（EZ1008）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_infer_dtype_null_context_failed)
{
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);
    EXPECT_EQ(inferDtypeFunc(nullptr), ge::GRAPH_FAILED);
}

// 错误码整改负向用例：target输入shape缺失（EZ0004，Parameter target of KlDivLossGrad is required）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_null_target_shape_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 4, 5};
    gert::Shape inputShape = {3, 4, 5};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .InputShapes({&gradShape, &inputShape})
                      .OutputShapes({&output_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetInputShape(2), nullptr);
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 正例：target [4]可广播到input的shape [3,4]，输出y为broadcast(input, target)=[3,4]
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_broadcast_target_success)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 4};
    gert::Shape inputShape = {3, 4};
    gert::Shape targetShape = {4};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradShape, &inputShape, &targetShape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"log_target", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), Ops::Base::ToString(inputShape));
}

// 负例：target的shape与input的shape不满足broadcast关系（[5,4] 与 [3,4]）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_target_exceeds_input_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 4};
    gert::Shape inputShape = {3, 4};
    gert::Shape targetShape = {5, 4};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradShape, &inputShape, &targetShape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"log_target", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 负例：grad的shape与input的shape不满足broadcast关系（[5,4] 与 [3,4]）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_grad_exceeds_input_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {5, 4};
    gert::Shape inputShape = {3, 4};
    gert::Shape targetShape = {3, 4};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradShape, &inputShape, &targetShape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"log_target", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 正例：target的shape超出input的shape（input [3,1]沿dim1广播放大），输出y为broadcast(input, target)=[3,5]
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_broadcast_target_exceeds_input_success)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 5};
    gert::Shape inputShape = {3, 1};
    gert::Shape targetShape = {3, 5};
    gert::Shape output_shape = {};
    gert::Shape expectedShape = {3, 5};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradShape, &inputShape, &targetShape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"log_target", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), Ops::Base::ToString(expectedShape));
}

// 负例：grad与input满足broadcast关系，但grad的shape不能广播到y（broadcast(input,target)）的shape
// （grad [3,2] 与 y [3,5]，dim1上2与5冲突）
TEST_F(KlDivLossGradInfershapeTest, kl_div_loss_grad_grad_not_broadcast_to_y_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("KlDivLossGrad")->infer_shape;
    gert::Shape gradShape = {3, 2};
    gert::Shape inputShape = {3, 1};
    gert::Shape targetShape = {3, 5};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradShape, &inputShape, &targetShape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"log_target", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
