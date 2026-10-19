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
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

class binary_cross_entropy_grad : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "binary_cross_entropy_grad InferShape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "binary_cross_entropy_grad InferShape Test TearDown" << std::endl; }

    void SetUp() override
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend950";
        optiCompilationInfo.soc_version = "Ascend950";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

// 测试用例1: 基本形状推导 - 输入相同 shape，输出与 x 相同
TEST_F(binary_cross_entropy_grad, infer_shape_same_shape_reduction_none)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape yShape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape gradOutShape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("none")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {4, 8, 16};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 测试用例2: reduction=mean，输出 shape 仍与 x 相同（非标量）
TEST_F(binary_cross_entropy_grad, infer_shape_reduction_mean)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape yShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape gradOutShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {16, 8, 375};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 测试用例3: reduction=sum，输出 shape 仍与 x 相同（非标量）
TEST_F(binary_cross_entropy_grad, infer_shape_reduction_sum)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{8, 16}, {8, 16}};
    gert::StorageShape yShape = {{8, 16}, {8, 16}};
    gert::StorageShape gradOutShape = {{8, 16}, {8, 16}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("sum")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {8, 16};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 测试用例4: 广播场景 - y 可广播到 x，输出与 x 相同
TEST_F(binary_cross_entropy_grad, infer_shape_broadcast_y)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape yShape = {{8, 16}, {8, 16}}; // 可广播到 x
    gert::StorageShape gradOutShape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("none")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {4, 8, 16};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 测试用例5: 广播场景 - grad_output 可广播到 x，输出与 x 相同
TEST_F(binary_cross_entropy_grad, infer_shape_broadcast_grad_output)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{2, 4, 8}, {2, 4, 8}};
    gert::StorageShape yShape = {{2, 4, 8}, {2, 4, 8}};
    gert::StorageShape gradOutShape = {{1}, {1}}; // 可广播到 x
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {2, 4, 8};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 测试用例6: 多种 dtype - FLOAT16
TEST_F(binary_cross_entropy_grad, infer_shape_float16)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{8, 8}, {8, 8}};
    gert::StorageShape yShape = {{8, 8}, {8, 8}};
    gert::StorageShape gradOutShape = {{8, 8}, {8, 8}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("none")}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {8, 8};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 测试用例7: 多种 dtype - BFLOAT16
TEST_F(binary_cross_entropy_grad, infer_shape_bfloat16)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{16, 32}, {16, 32}};
    gert::StorageShape yShape = {{16, 32}, {16, 32}};
    gert::StorageShape gradOutShape = {{16, 32}, {16, 32}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("sum")}})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {16, 32};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 测试用例8: 带可选 weight 输入 (4 个输入)
TEST_F(binary_cross_entropy_grad, infer_shape_with_weight)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGrad")->infer_shape;
    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape yShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape gradOutShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape weightShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &gradOutShape, &weightShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("none")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {2, 3, 4};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}
