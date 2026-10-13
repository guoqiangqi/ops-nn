/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>
#include <limits>

#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "../../../op_host/rms_norm_quant_v2_tiling.h"

namespace {
constexpr size_t TILING_DATA_CAPACITY = 4096U;
constexpr size_t WORKSPACE_ELEMENT_CAPACITY = 4096U;

class RmsNormQuantV2RegbaseTilingForTest : public optiling::RmsNormQuantV2RegbaseTilingFullLoad {
public:
    explicit RmsNormQuantV2RegbaseTilingForTest(gert::TilingContext* context)
        : optiling::RmsNormQuantV2RegbaseTilingFullLoad(context)
    {}

    ge::graphStatus GetShapeAttrsInfoForTest()
    {
        return optiling::RmsNormQuantV2RegbaseTilingBase::GetShapeAttrsInfo();
    }
};

bool ValidateShapeAttrs(const std::vector<gert::StorageShape*>& inputShapes,
                        const std::vector<gert::StorageShape*>& outputShapes, bool isV3, bool outputRstd,
                        bool runEmptyTiling = false, RmsNormQuantV2RegbaseEmptyTilingData* result = nullptr)
{
    const std::string opType = isV3 ? "RmsNormQuantV3" : "RmsNormQuantV2";
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}};
    if (isV3) {
        attrs.emplace_back("output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(outputRstd));
    }
    auto tilingData = gert::TilingData::CreateCap(TILING_DATA_CAPACITY);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_ELEMENT_CAPACITY);
    optiling::RmsNormQuantV2CompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.maxUbSize = 245760;
    char platformInfo = 0;
    if (tilingData == nullptr || workspaceHolder == nullptr) {
        return false;
    }
    auto* workspace = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspaceHolder.get()));
    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(inputShapes.size(), outputShapes.size())
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platformInfo);
    if (isV3) {
        faker.NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.NodeAttrs(attrs).TilingData(tilingData.get()).Workspace(workspace).Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        return false;
    }
    if (runEmptyTiling) {
        optiling::RmsNormQuantV2RegbaseTilingEmpty tiling(context);
        const auto status = tiling.DoTiling();
        if (status == ge::GRAPH_SUCCESS) {
            EXPECT_EQ(context->GetTilingKey(),
                      optiling::rms_norm_quant_v2::RmsNormQuantV2TilingKey()
                          .SetComputeMode(optiling::rms_norm_quant_v2::ComputeMode::REDUCE_EMPTY)
                          .GetTilingKey());
            EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0U);
            if (result != nullptr) {
                *result = *static_cast<const RmsNormQuantV2RegbaseEmptyTilingData*>(
                    context->GetRawTilingData()->GetData());
            }
        }
        return status == ge::GRAPH_SUCCESS;
    }
    RmsNormQuantV2RegbaseTilingForTest tiling(context);
    return tiling.GetShapeAttrsInfoForTest() == ge::GRAPH_SUCCESS;
}
} // namespace

TEST(RmsNormQuantV2EmptyTensorTiling, rejects_empty_input_and_output_shapes)
{
    gert::StorageShape xShape = {{8, 64}, {8, 64}};
    gert::StorageShape gammaShape = {{64}, {64}};
    gert::StorageShape scaleShape = {{1}, {1}};
    gert::StorageShape betaShape = {{64}, {64}};
    gert::StorageShape yShape = {{8, 64}, {8, 64}};
    gert::StorageShape emptyShape = {{0}, {0}};
    std::vector<gert::StorageShape*> inputShapes = {&xShape,     &gammaShape, &scaleShape, &scaleShape,
                                                    &scaleShape, &scaleShape, &betaShape};
    std::vector<gert::StorageShape*> outputShapes = {&yShape, &yShape};

    for (size_t index = 0; index < inputShapes.size(); ++index) {
        SCOPED_TRACE("empty input index: " + std::to_string(index));
        auto* originalShape = inputShapes[index];
        inputShapes[index] = &emptyShape;
        EXPECT_FALSE(ValidateShapeAttrs(inputShapes, outputShapes, false, false));
        inputShapes[index] = originalShape;
    }
    for (size_t index = 0; index < outputShapes.size(); ++index) {
        SCOPED_TRACE("empty output index: " + std::to_string(index));
        auto* originalShape = outputShapes[index];
        outputShapes[index] = &emptyShape;
        EXPECT_FALSE(ValidateShapeAttrs(inputShapes, outputShapes, false, false));
        outputShapes[index] = originalShape;
    }
    EXPECT_TRUE(ValidateShapeAttrs(inputShapes, outputShapes, false, false));
}

TEST(RmsNormQuantV2EmptyTensorTiling, validates_rstd_only_when_requested)
{
    gert::StorageShape xShape = {{8, 64}, {8, 64}};
    gert::StorageShape gammaShape = {{64}, {64}};
    gert::StorageShape scaleShape = {{1}, {1}};
    gert::StorageShape betaShape = {{64}, {64}};
    gert::StorageShape yShape = {{8, 64}, {8, 64}};
    gert::StorageShape emptyRstdShape = {{8, 0}, {8, 0}};
    std::vector<gert::StorageShape*> inputShapes = {&xShape,     &gammaShape, &scaleShape, &scaleShape,
                                                    &scaleShape, &scaleShape, &betaShape};
    std::vector<gert::StorageShape*> outputShapes = {&yShape, &yShape, &emptyRstdShape};

    EXPECT_FALSE(ValidateShapeAttrs(inputShapes, outputShapes, true, true));
    EXPECT_TRUE(ValidateShapeAttrs(inputShapes, outputShapes, true, false));
}

TEST(RmsNormQuantV2EmptyTensorTiling, empty_batch_and_empty_reduction_use_empty_template)
{
    for (bool isV3 : {false, true}) {
        for (bool dual : {false, true}) {
            for (int64_t rows : {0, 1, 7, 8, 9, 33, 8193, 65537}) {
                gert::StorageShape x = {{rows, 0}, {rows, 0}};
                gert::StorageShape gamma = {{0}, {0}};
                gert::StorageShape scale = {{1}, {1}};
                gert::StorageShape y = x;
                gert::StorageShape dummy = {{0}, {0}};
                gert::StorageShape rstd = {{rows, 1}, {rows, 1}};
                std::vector<gert::StorageShape*> inputs = {&x,      &gamma,  &scale, dual ? &scale : nullptr,
                                                           nullptr, nullptr, &gamma};
                std::vector<gert::StorageShape*> outputs = {&y, dual ? &y : &dummy};
                if (isV3) {
                    outputs.push_back(&rstd);
                }
                RmsNormQuantV2RegbaseEmptyTilingData result{};
                ASSERT_TRUE(ValidateShapeAttrs(inputs, outputs, isV3, isV3, true, &result));
                EXPECT_EQ(result.rstdElements, isV3 ? rows : 0);
                if (isV3 && rows != 0) {
                    EXPECT_EQ(result.perCoreElements % 8, 0U);
                }
            }
        }
    }
}

TEST(RmsNormQuantV2EmptyTensorTiling, empty_multi_axis_reduction_keeps_batch_dimensions)
{
    gert::StorageShape x = {{3, 0, 64}, {3, 0, 64}};
    gert::StorageShape gamma = {{0, 64}, {0, 64}};
    gert::StorageShape scale = {{1}, {1}};
    gert::StorageShape dummy = {{0}, {0}};
    gert::StorageShape rstd = {{3, 1, 1}, {3, 1, 1}};
    std::vector<gert::StorageShape*> inputs = {&x, &gamma, &scale, nullptr, nullptr, nullptr, nullptr};
    std::vector<gert::StorageShape*> outputs = {&x, &dummy, &rstd};
    RmsNormQuantV2RegbaseEmptyTilingData result{};
    ASSERT_TRUE(ValidateShapeAttrs(inputs, outputs, true, true, true, &result));
    EXPECT_EQ(result.rstdElements, 3U);
    EXPECT_EQ(result.rstdRank, 3U);
    EXPECT_EQ(result.rstdShape[0], 3U);
    rstd = {{3, 0, 1}, {3, 0, 1}};
    EXPECT_FALSE(ValidateShapeAttrs(inputs, outputs, true, true, true));
}

TEST(RmsNormQuantV2EmptyTensorTiling, empty_reduction_uses_logical_rstd_shape)
{
    gert::StorageShape x = {{3, 0}, {3, 0}};
    gert::StorageShape gamma = {{0}, {0}};
    gert::StorageShape scale = {{1}, {1}};
    gert::StorageShape dummy = {{0}, {0}};
    // An ACLNN output view can have a different backing allocation shape.
    gert::StorageShape rstd = {{3, 1}, {11}};
    std::vector<gert::StorageShape*> inputs = {&x, &gamma, &scale, nullptr, nullptr, nullptr, nullptr};
    std::vector<gert::StorageShape*> outputs = {&x, &dummy, &rstd};
    RmsNormQuantV2RegbaseEmptyTilingData result{};
    ASSERT_TRUE(ValidateShapeAttrs(inputs, outputs, true, true, true, &result));
    EXPECT_EQ(result.rstdElements, 3U);
    EXPECT_EQ(result.rstdRank, 2U);
    EXPECT_EQ(result.rstdShape[0], 3U);
    EXPECT_EQ(result.rstdShape[1], 1U);
}

TEST(RmsNormQuantV2EmptyTensorTiling, empty_input_does_not_overflow_dimension_products)
{
    const auto huge = std::numeric_limits<int64_t>::max();
    gert::StorageShape x = {{huge, 2, 0}, {huge, 2, 0}};
    gert::StorageShape gamma = {{0}, {0}};
    gert::StorageShape scale = {{1}, {1}};
    gert::StorageShape dummy = {{0}, {0}};
    gert::StorageShape rstd = {{huge, 2, 1}, {huge, 2, 1}};
    std::vector<gert::StorageShape*> inputs = {&x, &gamma, &scale, nullptr, nullptr, nullptr, nullptr};
    std::vector<gert::StorageShape*> outputs = {&x, &dummy, &rstd};
    EXPECT_FALSE(ValidateShapeAttrs(inputs, outputs, true, true, true));

    // The mathematical product is zero even though the zero is after two huge axes.
    x = {{huge, 2, 0}, {huge, 2, 0}};
    gamma = {{huge, 2, 0}, {huge, 2, 0}};
    rstd = {{1, 1, 1}, {1, 1, 1}};
    RmsNormQuantV2RegbaseEmptyTilingData result{};
    ASSERT_TRUE(ValidateShapeAttrs(inputs, outputs, true, true, true, &result));
    EXPECT_EQ(result.rstdElements, 1U);
}
