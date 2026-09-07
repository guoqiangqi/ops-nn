// clang-format off
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// clang-format on

#include <gtest/gtest.h>

#include <vector>

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "platform/platform_info.h"

namespace {
using AnyValue = Ops::NN::AnyValue;

void SetUpPlatformInfo()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

auto BuildContext(gert::Shape* inputShape, gert::Shape* outputShape, int64_t outputDtype,
                  ge::DataType inputDtype = ge::DT_FLOAT)
{
    return gert::InferShapeContextFaker()
        .NodeIoNum(1, 1)
        .IrInputNum({1})
        .InputShapes({inputShape})
        .OutputShapes({outputShape})
        .NodeAttrs({{"boundaries", AnyValue::CreateFrom<std::vector<float>>({1.0F, 3.0F, 5.0F})},
                    {"dtype", AnyValue::CreateFrom<int64_t>(outputDtype)},
                    {"right", AnyValue::CreateFrom<bool>(false)}})
        .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
        .Build();
}

auto BuildDataTypeContext(int64_t outputDtype)
{
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType outputDataType = ge::DT_UNDEFINED;
    return gert::InferDataTypeContextFaker()
        .NodeIoNum(1, 1)
        .IrInputNum({1})
        .InputDataTypes({&inputDtype})
        .OutputDataTypes({&outputDataType})
        .NodeAttrs({{"boundaries", AnyValue::CreateFrom<std::vector<float>>({1.0F, 3.0F, 5.0F})},
                    {"dtype", AnyValue::CreateFrom<int64_t>(outputDtype)},
                    {"right", AnyValue::CreateFrom<bool>(false)}})
        .Build();
}

} // namespace

class BucketizeInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetUpPlatformInfo(); }
};

TEST_F(BucketizeInfershapeTest, InfersShapePreservesStaticAndDynamicDimensions)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Bucketize");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::Shape inputShape = {2, -1, 4};
    gert::Shape outputShape = {};
    auto holder = BuildContext(&inputShape, &outputShape, ge::DT_INT32);

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->infer_shape(context), ge::GRAPH_SUCCESS);

    const auto* inferredOutputShape = context->GetOutputShape(0);
    ASSERT_NE(inferredOutputShape, nullptr);
    EXPECT_EQ(*inferredOutputShape, inputShape);
}

TEST_F(BucketizeInfershapeTest, InferDataTypeReturnsInt32)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Bucketize");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    auto holder = BuildDataTypeContext(ge::DT_INT32);

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

TEST_F(BucketizeInfershapeTest, InferDataTypeReturnsInt64)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Bucketize");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    auto holder = BuildDataTypeContext(ge::DT_INT64);

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT64);
}

TEST_F(BucketizeInfershapeTest, InferDataTypeRejectsNullContext)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Bucketize");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);
    EXPECT_EQ(opImpl->infer_datatype(nullptr), ge::GRAPH_FAILED);
}
