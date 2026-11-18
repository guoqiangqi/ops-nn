/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_info.h"

namespace {
struct InferCase {
    std::array<gert::Shape, 6> shapes = {gert::Shape{0, 64}, gert::Shape{0, 64}, gert::Shape{0},
                                         gert::Shape{64},    gert::Shape{1},     gert::Shape{1}};
    std::array<ge::DataType, 6> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT,
                                          ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_INT32};
    const char* quantMode = "static";
    bool hasOffset = true;
    ge::DataType dstType = ge::DT_INT8;
};

class RmsNormGradQuantGraphEmptyInferTest : public testing::Test {
protected:
    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        savedOptions_ = manager.opti_compilation_infos_;
        const auto found = manager.platform_infos_map_.find(TARGET);
        hadPlatform_ = found != manager.platform_infos_map_.end();
        if (hadPlatform_) {
            savedPlatform_ = found->second;
        }
        fe::PlatFormInfos platform;
        ASSERT_TRUE(platform.Init());
        std::map<std::string, std::string> version{{"NpuArch", "3510"}};
        platform.SetPlatformRes("version", version);
        manager.platform_infos_map_[TARGET] = platform;
        fe::OptionalInfos options;
        ASSERT_TRUE(options.Init());
        options.SetSocVersion(TARGET);
        manager.SetOptionalCompilationInfo(options);
    }

    void TearDown() override
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        manager.opti_compilation_infos_ = savedOptions_;
        if (hadPlatform_) {
            manager.platform_infos_map_[TARGET] = savedPlatform_;
        } else {
            manager.platform_infos_map_.erase(TARGET);
        }
    }

    void Check(const InferCase& param, ge::graphStatus expected = ge::GRAPH_SUCCESS)
    {
        // The graph runner loads the current source-built Host library into this registry.
        auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
        ASSERT_NE(registry, nullptr);
        const auto* impl = registry->GetOpImpl("RmsNormGradQuant");
        ASSERT_NE(impl, nullptr);
        ASSERT_NE(impl->infer_shape, nullptr);

        // Input tensors outlive the context, which borrows these pointers.
        std::array<gert::Tensor, 6> inputs;
        std::vector<gert::Tensor*> inputPointers;
        const size_t inputCount = param.hasOffset ? inputs.size() : inputs.size() - 1;
        for (size_t i = 0; i < inputCount; ++i) {
            inputs[i].MutableOriginShape() = param.shapes[i];
            inputs[i].MutableStorageShape() = param.shapes[i];
            inputs[i].SetDataType(param.dtypes[i]);
            inputs[i].SetOriginFormat(ge::FORMAT_ND);
            inputs[i].SetStorageFormat(ge::FORMAT_ND);
            inputPointers.push_back(&inputs[i]);
        }
        gert::OpInferShapeContextBuilder builder;
        builder.OpType("RmsNormGradQuant").OpName(TARGET);
        builder.IOInstanceNum({1, 1, 1, 1, 1, param.hasOffset ? 1U : 0U}, {1, 1});
        builder.InputTensors(inputPointers);
        builder.OutputTensorDesc(0, param.dstType, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.AppendAttr(ge::AscendString(param.quantMode))
            .AppendAttr(true)
            .AppendAttr(static_cast<int64_t>(param.dstType));
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_NE(context->GetOutputShape(0), nullptr);
        ASSERT_NE(context->GetOutputShape(1), nullptr);
        if (!param.hasOffset) {
            ASSERT_EQ(context->GetOptionalInputShape(5), nullptr);
        }
        const gert::Shape dxSentinel{91, 92};
        const gert::Shape dgammaSentinel{93};
        *context->GetOutputShape(0) = dxSentinel;
        *context->GetOutputShape(1) = dgammaSentinel;
        ASSERT_EQ(impl->infer_shape(context), expected);
        EXPECT_EQ(*context->GetOutputShape(0), expected == ge::GRAPH_SUCCESS ? param.shapes[0] : dxSentinel);
        EXPECT_EQ(*context->GetOutputShape(1), expected == ge::GRAPH_SUCCESS ? param.shapes[3] : dgammaSentinel);
        for (size_t i = 0; i < inputCount; ++i) {
            ASSERT_NE(context->GetInputShape(i), nullptr);
            EXPECT_EQ(*context->GetInputShape(i), param.shapes[i]);
        }
    }

private:
    static constexpr const char* TARGET = "RmsNormGradQuantGraphEmptyInferTest";
    fe::OptionalInfos savedOptions_;
    fe::PlatFormInfos savedPlatform_;
    bool hadPlatform_ = false;
};

TEST_F(RmsNormGradQuantGraphEmptyInferTest, AllEmptyOutputsWithoutOffset)
{
    InferCase param;
    param.shapes[0] = param.shapes[1] = gert::Shape{2, 0};
    param.shapes[2] = gert::Shape{2};
    param.shapes[3] = gert::Shape{0};
    param.hasOffset = false;
    param.dstType = ge::DT_HIFLOAT8;
    Check(param);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, EmptyBatchWithNonemptyGamma)
{
    InferCase param;
    param.shapes[0] = param.shapes[1] = gert::Shape{0, 2, 3};
    param.shapes[3] = gert::Shape{2, 3};
    Check(param);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, RejectsMismatchedXShape)
{
    InferCase param;
    param.shapes[1] = gert::Shape{0, 32};
    Check(param, ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, RejectsInvalidScaleShape)
{
    for (int64_t scaleSize : {0, 2}) {
        SCOPED_TRACE(scaleSize);
        InferCase param;
        param.shapes[4] = gert::Shape{scaleSize};
        Check(param, ge::GRAPH_FAILED);
    }
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, RejectsScalarGamma)
{
    InferCase param;
    param.shapes[0] = param.shapes[1] = gert::Shape{0, 1};
    param.shapes[3] = gert::Shape{};
    Check(param, ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, RejectsInvalidDtype)
{
    InferCase param;
    param.dtypes[0] = param.dtypes[1] = ge::DT_UINT8;
    Check(param, ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, RejectsInvalidQuantMode)
{
    InferCase param;
    param.quantMode = "dynamic";
    Check(param, ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, RejectsConflictingKnownDynamicDimensions)
{
    InferCase param;
    param.shapes[0] = gert::Shape{0, -1, 0};
    param.shapes[1] = gert::Shape{0, 32, 0};
    param.shapes[3] = gert::Shape{64, 0};
    Check(param, ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, AcceptsCompatibleDynamicDimensions)
{
    InferCase param;
    param.shapes[0] = gert::Shape{0, -1, 0};
    param.shapes[1] = gert::Shape{0, 32, 0};
    param.shapes[3] = gert::Shape{32, 0};
    Check(param);
    param.shapes[1] = gert::Shape{0, -1, 0};
    param.shapes[3] = gert::Shape{64, 0};
    Check(param);
}

TEST_F(RmsNormGradQuantGraphEmptyInferTest, ValidatesKnownXWhenDyRankIsUnknown)
{
    InferCase param;
    param.shapes[0] = gert::Shape{-2};
    param.shapes[1] = gert::Shape{0, 32, 0};
    param.shapes[3] = gert::Shape{32, 0};
    Check(param);
    param.shapes[3] = gert::Shape{64, 0};
    Check(param, ge::GRAPH_FAILED);
}
} // namespace
