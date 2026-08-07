/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "../../../op_kernel/huber_loss_tiling_data.h"
#include "../../../op_kernel/huber_loss_tiling_key.h"

namespace {
constexpr uint64_t kUbBlockBytes = 32;
constexpr uint64_t kSystemWorkspaceBytes = 16UL * 1024UL * 1024UL;
constexpr uint64_t kVectorElements = 64;
constexpr uint64_t kMaxVectorRepeats = 255;
constexpr uint64_t kSelectReservedUbBytes = 8UL * 1024UL;

struct HuberLossCompileInfo {
} g_compileInfo;

struct ShapeSpec {
    std::vector<int64_t> origin;
    std::vector<int64_t> storage;
};

struct HuberLossTestParam {
    const char* caseName;
    ShapeSpec predictionShape;
    ShapeSpec targetShape;
    ShapeSpec outputShape;
    ge::DataType predictionDtype;
    ge::DataType targetDtype;
    ge::DataType outputDtype;
    int64_t reduction;
    float delta;
    uint64_t coreNum;
    uint64_t ubSize;
    bool success;
    uint64_t expectedBlockNum;
};

const HuberLossTestParam kTestCases[] = {
    {"none_fp32_multicore",
     {{1024}, {1024}},
     {{1024}, {1024}},
     {{1024}, {1024}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     1.0f,
     4,
     262144,
     true,
     4},
    {"mean_fp16_single_core_true_0d",
     {{64}, {64}},
     {{64}, {64}},
     {{}, {}},
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     1,
     0.5f,
     8,
     262144,
     true,
     1},
    {"sum_bfloat16_multicore_scalar_storage",
     {{100000}, {100000}},
     {{100000}, {100000}},
     {{}, {1}},
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     2,
     2.0f,
     8,
     262144,
     true,
     8},
    {"mean_fp32_multicore_scalar_storage",
     {{100000}, {100000}},
     {{100000}, {100000}},
     {{}, {1}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     1,
     1.0f,
     8,
     262144,
     true,
     8},
    {"none_scalar_one_element_storage",
     {{}, {1}},
     {{}, {1}},
     {{}, {1}},
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     0,
     1.0f,
     64,
     262144,
     true,
     1},
    {"sum_scalar_true_0d_storage",
     {{}, {}},
     {{}, {}},
     {{}, {}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     2,
     1.0f,
     64,
     262144,
     true,
     1},
    {"empty_none",
     {{0, 3}, {0, 3}},
     {{0, 3}, {0, 3}},
     {{0, 3}, {0, 3}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     1.0f,
     64,
     262144,
     true,
     1},
    {"empty_sum_true_0d",
     {{0}, {0}},
     {{0}, {0}},
     {{}, {}},
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     2,
     1.0f,
     64,
     262144,
     true,
     1},
    {"empty_mean_scalar_storage",
     {{0, 3}, {0, 3}},
     {{0, 3}, {0, 3}},
     {{}, {1}},
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     1,
     1.0f,
     64,
     262144,
     true,
     1},
    {"input_shape_mismatch",
     {{2, 3}, {2, 3}},
     {{2, 4}, {2, 4}},
     {{2, 3}, {2, 3}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     1.0f,
     64,
     262144,
     false,
     0},
    {"none_output_shape_mismatch",
     {{2, 3}, {2, 3}},
     {{2, 3}, {2, 3}},
     {{6}, {6}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     1.0f,
     64,
     262144,
     false,
     0},
    {"reduced_output_not_scalar",
     {{2, 3}, {2, 3}},
     {{2, 3}, {2, 3}},
     {{2}, {2}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     1,
     1.0f,
     64,
     262144,
     false,
     0},
    {"reduced_output_rank_two_single_element",
     {{2, 3}, {2, 3}},
     {{2, 3}, {2, 3}},
     {{1, 1}, {1, 1}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     2,
     1.0f,
     64,
     262144,
     false,
     0},
    {"input_dtype_mismatch",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_FLOAT,
     ge::DT_FLOAT16,
     ge::DT_FLOAT,
     0,
     1.0f,
     64,
     262144,
     false,
     0},
    {"output_dtype_mismatch",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT16,
     0,
     1.0f,
     64,
     262144,
     false,
     0},
    {"unsupported_dtype",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT32,
     0,
     1.0f,
     64,
     262144,
     false,
     0},
    {"negative_reduction",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     -1,
     1.0f,
     64,
     262144,
     false,
     0},
    {"oversized_reduction",
     {{8}, {8}},
     {{8}, {8}},
     {{}, {1}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     3,
     1.0f,
     64,
     262144,
     false,
     0},
    {"zero_delta",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     0.0f,
     64,
     262144,
     false,
     0},
    {"negative_delta",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     -1.0f,
     64,
     262144,
     false,
     0},
    {"nan_delta",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     std::numeric_limits<float>::quiet_NaN(),
     64,
     262144,
     false,
     0},
    {"positive_infinite_delta",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     std::numeric_limits<float>::infinity(),
     64,
     262144,
     true,
     1},
    {"unknown_storage_shape",
     {{-1}, {-1}},
     {{-1}, {-1}},
     {{-1}, {-1}},
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     0,
     1.0f,
     64,
     262144,
     false,
     0},
    {"insufficient_ub_none",
     {{8}, {8}},
     {{8}, {8}},
     {{8}, {8}},
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     0,
     1.0f,
     64,
     1024,
     false,
     0},
    {"insufficient_ub_reduction",
     {{100000}, {100000}},
     {{100000}, {100000}},
     {{}, {1}},
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     1,
     1.0f,
     64,
     1024,
     false,
     0},
};

gert::StorageShape MakeStorageShape(const ShapeSpec& spec)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(0);
    shape.MutableStorageShape().SetDimNum(0);
    for (const int64_t dimension : spec.origin) {
        shape.MutableOriginShape().AppendDim(dimension);
    }
    for (const int64_t dimension : spec.storage) {
        shape.MutableStorageShape().AppendDim(dimension);
    }
    return shape;
}

gert::TilingContextPara BuildContext(const HuberLossTestParam& param, bool includeAttrs = true)
{
    gert::StorageShape predictionShape = MakeStorageShape(param.predictionShape);
    gert::StorageShape targetShape = MakeStorageShape(param.targetShape);
    gert::StorageShape outputShape = MakeStorageShape(param.outputShape);
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {predictionShape, param.predictionDtype, ge::FORMAT_ND}, {targetShape, param.targetDtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {{outputShape, param.outputDtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    if (includeAttrs) {
        attrs = {{"reduction", Ops::NN::AnyValue::CreateFrom<int64_t>(param.reduction)},
                 {"delta", Ops::NN::AnyValue::CreateFrom<float>(param.delta)}};
    }
    return gert::TilingContextPara("HuberLoss", inputs, outputs, attrs, &g_compileInfo, param.coreNum, param.ubSize,
                                   4096);
}

uint64_t ShapeSize(const std::vector<int64_t>& shape)
{
    uint64_t size = 1;
    for (const int64_t dim : shape) {
        size *= static_cast<uint64_t>(dim);
    }
    return size;
}

uint64_t ExpectedTilingKey(int64_t reduction)
{
    if (reduction == HUBER_LOSS_REDUCTION_MEAN) {
        return GET_TPL_TILING_KEY(HUBER_LOSS_REDUCTION_MEAN);
    }
    if (reduction == HUBER_LOSS_REDUCTION_SUM) {
        return GET_TPL_TILING_KEY(HUBER_LOSS_REDUCTION_SUM);
    }
    return GET_TPL_TILING_KEY(HUBER_LOSS_REDUCTION_NONE);
}

uint64_t ExpectedTileDataNum(const HuberLossTestParam& param)
{
    const bool needsReduction = param.reduction != HUBER_LOSS_REDUCTION_NONE;
    const uint64_t elemBytes = param.predictionDtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    const uint64_t fixedReductionBytes =
        needsReduction ? (2 * param.coreNum + 1) * kUbBlockBytes : 0;
    const uint64_t floatBuffers = 4 + (param.predictionDtype == ge::DT_FLOAT ? 0 : 2) +
                                  (needsReduction ? 1 : 0);
    const uint64_t bytesPerElement = 6 * elemBytes + floatBuffers * sizeof(float) + 1;
    const uint64_t rawTile = (param.ubSize - kSelectReservedUbBytes - fixedReductionBytes) / bytesPerElement;
    const uint64_t alignedTile = rawTile / kVectorElements * kVectorElements;
    return std::min(alignedTile, kVectorElements * kMaxVectorRepeats);
}

class HuberLossTilingTest : public testing::TestWithParam<HuberLossTestParam> {};

TEST_P(HuberLossTilingTest, ProducesLogicalTiling)
{
    const HuberLossTestParam& param = GetParam();
    auto context = BuildContext(param);
    TilingInfo info;
    const bool ok = ExecuteTiling(context, info);
    if (!param.success) {
        EXPECT_FALSE(ok);
        return;
    }

    ASSERT_TRUE(ok);
    EXPECT_EQ(static_cast<uint64_t>(info.tilingKey), ExpectedTilingKey(param.reduction));
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    const uint64_t total = ShapeSize(param.predictionShape.storage);

    EXPECT_EQ(info.blockNum, param.expectedBlockNum);
    EXPECT_EQ(data->blockNum, param.expectedBlockNum);
    EXPECT_EQ(data->tileDataNum, ExpectedTileDataNum(param));
    EXPECT_GT(data->tileDataNum, 0U);
    EXPECT_EQ(data->tileDataNum % 64U, 0U);
    EXPECT_EQ(data->workspaceFloatsPerCore * sizeof(float), kUbBlockBytes);
    EXPECT_EQ(data->reduction, param.reduction);
    EXPECT_FLOAT_EQ(data->delta, param.delta);
    ASSERT_LE(data->tailBlockNum, param.expectedBlockNum);
    EXPECT_EQ(static_cast<uint64_t>(data->tailBlockNum) * data->bigCoreDataNum +
                  (param.expectedBlockNum - data->tailBlockNum) * data->smallCoreDataNum,
              total);
    EXPECT_EQ(data->finalSmallTileNum,
              data->smallCoreDataNum == 0 ? 0U : (data->smallCoreDataNum + data->tileDataNum - 1) / data->tileDataNum);
    EXPECT_EQ(data->finalBigTileNum,
              data->bigCoreDataNum == 0 ? 0U : (data->bigCoreDataNum + data->tileDataNum - 1) / data->tileDataNum);
    EXPECT_EQ(data->smallTailDataNum, data->smallCoreDataNum == 0 ?
                                          0U :
                                          data->smallCoreDataNum - (data->finalSmallTileNum - 1) * data->tileDataNum);
    EXPECT_EQ(data->bigTailDataNum,
              data->bigCoreDataNum == 0 ? 0U : data->bigCoreDataNum - (data->finalBigTileNum - 1) * data->tileDataNum);

    if (param.reduction == HUBER_LOSS_REDUCTION_MEAN && total == 0) {
        EXPECT_TRUE(std::isnan(data->meanScale));
    } else if (param.reduction == HUBER_LOSS_REDUCTION_MEAN) {
        EXPECT_FLOAT_EQ(data->meanScale, 1.0f / static_cast<float>(total));
    }

    if (param.reduction == HUBER_LOSS_REDUCTION_NONE || param.expectedBlockNum == 1) {
        EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
    } else {
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        const uint64_t userWorkspaceBytes =
            param.expectedBlockNum * data->workspaceFloatsPerCore * sizeof(float);
        EXPECT_EQ(static_cast<uint64_t>(info.workspaceSizes[0]), kSystemWorkspaceBytes + userWorkspaceBytes);
    }
}

TEST(HuberLossTilingTest, AlignsTileToVectorWidth)
{
    constexpr uint64_t kFloatBytesPerElement = 41;
    constexpr uint64_t kRawTileElements = 96;
    const HuberLossTestParam param = {"vector_width_alignment",
                                      {{128}, {128}},
                                      {{128}, {128}},
                                      {{128}, {128}},
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      0,
                                      1.0f,
                                      1,
                                      kSelectReservedUbBytes + kFloatBytesPerElement * kRawTileElements,
                                      true,
                                      1};
    auto context = BuildContext(param);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->tileDataNum, 64U);
}

TEST(HuberLossTilingTest, ReservesAscend910BTemporaryUbForSelectModeTwo)
{
    constexpr uint64_t kAscend910BUbBytes = 192UL * 1024UL;
    constexpr uint64_t kFloatBytesPerElement = 41;
    const HuberLossTestParam param = {"select_temporary_ub",
                                      {{65536}, {65536}},
                                      {{65536}, {65536}},
                                      {{65536}, {65536}},
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      HUBER_LOSS_REDUCTION_NONE,
                                      1.0f,
                                      1,
                                      kAscend910BUbBytes,
                                      true,
                                      1};
    auto context = BuildContext(param);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->tileDataNum, 4544U);
    EXPECT_LE(static_cast<uint64_t>(data->tileDataNum) * kFloatBytesPerElement,
              kAscend910BUbBytes - kSelectReservedUbBytes);
}

TEST(HuberLossTilingTest, CapsTileAtVectorRepeatLimit)
{
    constexpr uint64_t kLargeUbBytes = 2UL * 1024UL * 1024UL;
    const HuberLossTestParam param = {"vector_repeat_cap",
                                      {{65536}, {65536}},
                                      {{65536}, {65536}},
                                      {{65536}, {65536}},
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      HUBER_LOSS_REDUCTION_NONE,
                                      1.0f,
                                      1,
                                      kLargeUbBytes,
                                      true,
                                      1};
    auto context = BuildContext(param);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->tileDataNum, kVectorElements * kMaxVectorRepeats);
}

TEST(HuberLossTilingTest, ReductionBudgetsIndependentSharedTemporaryBuffers)
{
    const HuberLossTestParam param = {"reduction_ub_budget",
                                      {{4096}, {4096}},
                                      {{4096}, {4096}},
                                      {{}, {1}},
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      HUBER_LOSS_REDUCTION_SUM,
                                      1.0f,
                                      4,
                                      32768,
                                      true,
                                      4};
    auto context = BuildContext(param);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->tileDataNum, ExpectedTileDataNum(param));
}

TEST(HuberLossTilingTest, MissingAttributesUseRegisteredDefaults)
{
    const HuberLossTestParam param = {"default_attributes",
                                      {{64}, {64}},
                                      {{64}, {64}},
                                      {{}, {1}},
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      ge::DT_FLOAT,
                                      HUBER_LOSS_REDUCTION_MEAN,
                                      1.0f,
                                      8,
                                      262144,
                                      true,
                                      1};
    auto context = BuildContext(param, false);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    EXPECT_EQ(static_cast<uint64_t>(info.tilingKey), GET_TPL_TILING_KEY(HUBER_LOSS_REDUCTION_MEAN));
    EXPECT_EQ(data->reduction, HUBER_LOSS_REDUCTION_MEAN);
    EXPECT_FLOAT_EQ(data->delta, 1.0f);
    EXPECT_EQ(info.blockNum, 1);
    EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
}

INSTANTIATE_TEST_SUITE_P(HuberLossCases, HuberLossTilingTest, testing::ValuesIn(kTestCases),
                         [](const testing::TestParamInfo<HuberLossTestParam>& info) { return info.param.caseName; });
} // namespace
