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
#include <vector>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

class L2LossInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L2LossInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "L2LossInfershapeTest TearDown" << std::endl; }
};

namespace {
void InitPlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

// L2Loss 为 1 入 1 出，输出 y 恒为 0 维标量（见 op_host/l2_loss_infershape.cpp 的 SetDimNum(0)）
void DoInferShapeAndExpectScalarOutput(const gert::Shape& inputShape, ge::DataType dtype)
{
    InitPlatform();

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("L2Loss");
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape xShape = inputShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);

    // 输出 shape 由 InferShape 写入 context，先置为非 0 维，
    // 以确认断言检查的是 InferShape 的实际改写结果而非初值
    auto outShape = context->GetOutputShape(0);
    ASSERT_NE(outShape, nullptr);
    outShape->SetDimNum(1);
    outShape->SetDim(0, -1);

    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);

    // 输出必须为 0 维标量，与输入 shape 无关
    ASSERT_EQ(outShape->GetDimNum(), 0U);
    ASSERT_TRUE(outShape->IsScalar());
    ASSERT_EQ(outShape->GetShapeSize(), 1);
    // 输入 shape 不应被 InferShape 修改
    ASSERT_EQ(xShape.GetDimNum(), inputShape.GetDimNum());
}
} // namespace

TEST_F(L2LossInfershapeTest, InferShapeRank3InputFloatToScalarOutput)
{
    DoInferShapeAndExpectScalarOutput(gert::Shape({3, 4, 5}), ge::DT_FLOAT);
}

TEST_F(L2LossInfershapeTest, InferShapeRank3InputFloat16ToScalarOutput)
{
    DoInferShapeAndExpectScalarOutput(gert::Shape({3, 4, 5}), ge::DT_FLOAT16);
}

TEST_F(L2LossInfershapeTest, InferShapeRank3InputBfloat16ToScalarOutput)
{
    DoInferShapeAndExpectScalarOutput(gert::Shape({3, 4, 5}), ge::DT_BF16);
}

TEST_F(L2LossInfershapeTest, InferShapeRank1InputToScalarOutput)
{
    DoInferShapeAndExpectScalarOutput(gert::Shape({128}), ge::DT_FLOAT);
}

TEST_F(L2LossInfershapeTest, InferShapeRank5InputToScalarOutput)
{
    DoInferShapeAndExpectScalarOutput(gert::Shape({2, 2, 3, 3, 7}), ge::DT_FLOAT);
}

TEST_F(L2LossInfershapeTest, InferShapeEmptyTensorInputToScalarOutput)
{
    // shape 为 (0,) 的空 Tensor，输出仍为 0 维标量
    DoInferShapeAndExpectScalarOutput(gert::Shape({0}), ge::DT_FLOAT);
}

TEST_F(L2LossInfershapeTest, InferShapeDynamicShapeInputToScalarOutput)
{
    // 动态 shape（-1）输入，输出仍为确定的 0 维标量
    DoInferShapeAndExpectScalarOutput(gert::Shape({-1, 8}), ge::DT_FLOAT);
}
