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
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_info.h"

namespace {
constexpr const char* kOpName = "FusedCrossEntropyLossWithMaxSum";

// vocab 存在：6 输入全连接；vocab 缺省：仅 3 个必选输入（可选输入缺席不出现在 inputs 中）
// 返回 holder（持有 context 生命周期），调用方须持住 holder 再取 context
gert::KernelRunContextHolder BuildContext(gert::InferShapeContextFaker& faker,
                                          const std::vector<gert::StorageShape*>& inputs, gert::StorageShape& lossOut,
                                          gert::StorageShape& softmaxOut)
{
    (void)faker.NodeIoNum(inputs.size(), 2).IrInstanceNum(std::vector<uint32_t>(inputs.size(), 1));
    for (size_t i = 0; i < inputs.size(); ++i) {
        ge::DataType dt = (i == 5UL) ? ge::DT_FLOAT16 : ge::DT_FLOAT;
        faker.NodeInputTd(static_cast<int32_t>(i), dt, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND);
    }
    (void)faker.NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
        .NodeAttrs({{"label_smoothing", Ops::NN::AnyValue::CreateFrom<float>(0.0f)}})
        .InputShapes(inputs)
        .OutputShapes({&lossOut, &softmaxOut});
    return faker.Build();
}
} // namespace

class FceInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FceInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FceInfershapeTest TearDown" << std::endl; }
};

// 完整路径：vocab 提供时 loss=logits_max shape, softmax=vocab shape
TEST_F(FceInfershapeTest, full_path_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape logitsMax = {{8}, {}};
    gert::StorageShape sumExp = {{8}, {}};
    gert::StorageShape predicted = {{8}, {}};
    gert::StorageShape input = {{8}, {}};
    gert::StorageShape weight = {{8}, {}};
    gert::StorageShape vocab = {{8, 64}, {}};
    gert::StorageShape lossOut = {{}, {}};
    gert::StorageShape softmaxOut = {{}, {}};

    gert::InferShapeContextFaker faker;
    auto holder = BuildContext(faker, {&logitsMax, &sumExp, &predicted, &input, &weight, &vocab}, lossOut, softmaxOut);
    auto* context = holder.GetContext<gert::InferShapeContext>();

    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[8]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[8, 64]");
}

// 省显存路径：vocab 缺省时 loss=logits_max shape, softmax=0维
TEST_F(FceInfershapeTest, memory_path_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape logitsMax = {{1024}, {}};
    gert::StorageShape sumExp = {{1024}, {}};
    gert::StorageShape predicted = {{1024}, {}};
    gert::StorageShape lossOut = {{}, {}};
    gert::StorageShape softmaxOut = {{}, {}};

    gert::InferShapeContextFaker faker;
    auto holder = BuildContext(faker, {&logitsMax, &sumExp, &predicted}, lossOut, softmaxOut);
    auto* context = holder.GetContext<gert::InferShapeContext>();

    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[1024]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[]");
}

// 大 shape：bt=2048, V=1035
TEST_F(FceInfershapeTest, large_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape logitsMax = {{2048}, {}};
    gert::StorageShape sumExp = {{2048}, {}};
    gert::StorageShape predicted = {{2048}, {}};
    gert::StorageShape input = {{2048}, {}};
    gert::StorageShape weight = {{2048}, {}};
    gert::StorageShape vocab = {{2048, 1035}, {}};
    gert::StorageShape lossOut = {{}, {}};
    gert::StorageShape softmaxOut = {{}, {}};

    gert::InferShapeContextFaker faker;
    auto holder = BuildContext(faker, {&logitsMax, &sumExp, &predicted, &input, &weight, &vocab}, lossOut, softmaxOut);
    auto* context = holder.GetContext<gert::InferShapeContext>();

    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[2048]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[2048, 1035]");
}

// rank0 输入：logits_max 为标量
TEST_F(FceInfershapeTest, rank0_input)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape logitsMax = {{}, {}};
    gert::StorageShape sumExp = {{}, {}};
    gert::StorageShape predicted = {{}, {}};
    gert::StorageShape lossOut = {{}, {}};
    gert::StorageShape softmaxOut = {{}, {}};

    gert::InferShapeContextFaker faker;
    auto holder = BuildContext(faker, {&logitsMax, &sumExp, &predicted}, lossOut, softmaxOut);
    auto* context = holder.GetContext<gert::InferShapeContext>();

    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[]");
}
