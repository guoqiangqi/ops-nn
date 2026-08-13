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
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "../../../op_kernel/huber_loss_tiling_data.h"

namespace {
constexpr uint64_t kDefaultCoreNum = 64;
constexpr uint64_t kDefaultUbSize = 262144;
// 每核用户区：sync region（2×32B=64B，SyncAll 软同步）+ 归约槽（8 float=32B）= 96B。
// 910B3 上无参/软 SyncAll 均需要 workspace sync region（与 smooth_l1_loss_v2 一致）。
constexpr uint64_t kSyncRegionBytesPerCore = 2U * 32U;
constexpr uint64_t kUsrBytesPerCore = kSyncRegionBytesPerCore + 8U * sizeof(float);
// GM 访存对齐粒度，与 huber_loss_tiling_plan.h 的 kGmAlignBytes 保持一致。
constexpr uint32_t kGmAlignBytes = 512;

struct HuberLossCompileInfo {
} g_compileInfo;

struct HuberLossTestParam {
    const char* caseName;
    std::vector<int64_t> inputShape;
    std::vector<int64_t> targetShape;
    std::vector<int64_t> outputShape;
    ge::DataType dtype;
    ge::DataType targetDtype; // 默认应等于 dtype；单独设置以覆盖 input/target dtype 不一致的拒绝路径
    float delta;
    int64_t reduction;
    uint64_t coreNum;
    uint64_t ubSize;
    bool success;
};

const HuberLossTestParam kTestCases[] = {
    {"float32_single_none", {1}, {1}, {1}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, 0, 64, 262144, true},
    {"float16_uneven_sum", {10}, {10}, {}, ge::DT_FLOAT16, ge::DT_FLOAT16, 0.5f, 2, 4, 262144, true},
    {"bfloat16_large_mean", {100000}, {100000}, {}, ge::DT_BF16, ge::DT_BF16, 2.0f, 1, 8, 262144, true},
    {"float32_empty_none", {0}, {0}, {0}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, 0, 64, 262144, true},
    {"shape_mismatch", {2, 3}, {2, 4}, {2, 3}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, 0, 64, 262144, false},
    {"input_dtype_mismatch", {8}, {8}, {8}, ge::DT_FLOAT16, ge::DT_FLOAT, 1.0f, 0, 64, 262144, false},
    {"unsupported_dtype", {8}, {8}, {8}, ge::DT_INT32, ge::DT_INT32, 1.0f, 0, 64, 262144, false},
    {"zero_delta", {8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, 0.0f, 0, 64, 262144, false},
    {"negative_delta", {8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, -1.0f, 0, 64, 262144, false},
    {"invalid_reduction_neg", {8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, -1, 64, 262144, false},
    {"invalid_reduction_big", {8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, 3, 64, 262144, false},
    {"insufficient_ub", {8}, {8}, {8}, ge::DT_BF16, ge::DT_BF16, 1.0f, 0, 64, 512, false},
};

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dimensions)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(0);
    shape.MutableStorageShape().SetDimNum(0);
    for (const int64_t dimension : dimensions) {
        shape.MutableOriginShape().AppendDim(dimension);
        shape.MutableStorageShape().AppendDim(dimension);
    }
    return shape;
}

gert::TilingContextPara BuildContext(const HuberLossTestParam& param)
{
    gert::StorageShape inputShape = MakeStorageShape(param.inputShape);
    gert::StorageShape targetShape = MakeStorageShape(param.targetShape);
    gert::StorageShape outputShape = MakeStorageShape(param.outputShape);
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {{inputShape, param.dtype, ge::FORMAT_ND},
                                                                      {targetShape, param.targetDtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {{outputShape, param.dtype, ge::FORMAT_ND}};
    // attr 顺序与 op_def 声明一致：delta(0), reduction(1)
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"delta", Ops::NN::AnyValue::CreateFrom<float>(param.delta)},
        {"reduction", Ops::NN::AnyValue::CreateFrom<int64_t>(param.reduction)}};
    return gert::TilingContextPara("HuberLoss", inputs, outputs, attrs, &g_compileInfo, param.coreNum, param.ubSize,
                                   4096);
}

// reduction=none 时 tiling 只申请系统预留区，用它反推测试框架的系统 workspace 大小，
// 避免把 GetLibApiWorkSpaceSize 的具体取值写死在断言里。
int64_t QuerySysWorkspaceBaseline()
{
    const HuberLossTestParam probe = {
        "probe", {8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, 0, kDefaultCoreNum, kDefaultUbSize, true};
    auto context = BuildContext(probe);
    TilingInfo info;
    if (!ExecuteTiling(context, info) || info.workspaceSizes.size() != 1U) {
        return -1;
    }
    return info.workspaceSizes[0];
}

uint64_t ShapeSize(const std::vector<int64_t>& shape)
{
    uint64_t size = 1;
    for (const int64_t dim : shape) {
        size *= static_cast<uint64_t>(dim);
    }
    return size;
}

uint32_t ElementBytes(ge::DataType dtype) { return dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t); }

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
    EXPECT_EQ(info.tilingKey, 0);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    const int64_t workspaceSize = info.workspaceSizes[0];
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    const uint64_t total = ShapeSize(param.inputShape);
    const uint64_t alignedBlocks = total == 0 ? 1 :
                                                (total + kGmAlignBytes / ElementBytes(param.dtype) - 1) /
                                                    (kGmAlignBytes / ElementBytes(param.dtype));
    const uint64_t maxBlocks = std::min(alignedBlocks, param.coreNum);
    const uint64_t blockNum = static_cast<uint64_t>(info.blockNum);

    // 系统预留区始终申请；reduction 路径在其之上追加每核 sync region 与归约槽位。
    const int64_t sysBaseline = QuerySysWorkspaceBaseline();
    ASSERT_GE(sysBaseline, 0);
    const int64_t expectedUsrSize = param.reduction == 0 ?
                                        0 :
                                        static_cast<int64_t>(blockNum) * static_cast<int64_t>(kUsrBytesPerCore);
    EXPECT_EQ(workspaceSize, sysBaseline + expectedUsrSize);

    // 核数为启发式结果：不超过平台核数与元素数，且至少 1。
    EXPECT_GE(blockNum, 1U);
    EXPECT_LE(blockNum, maxBlocks);
    EXPECT_GT(data->tileDataNum, 0U);
    // tile 与核切分粒度均按 512B 对齐，保证每次 GM 搬运起始地址 512B 对齐（带宽效率要求）。
    const uint32_t alignElements = kGmAlignBytes / ElementBytes(param.dtype);
    EXPECT_EQ(data->tileDataNum % alignElements, 0U);
    EXPECT_EQ(data->coreAlignElements, alignElements);
    EXPECT_EQ(data->smallCoreDataNum % alignElements, 0U);
    EXPECT_FLOAT_EQ(data->delta, param.delta);
    EXPECT_EQ(data->reduction, param.reduction);
    EXPECT_EQ(data->totalDataNum, total);
    EXPECT_EQ(data->blockBytes, 32U);
    // 覆盖性：各核跨度之和必须覆盖全部元素，且多出不超过一个对齐块
    // （只有最后一个有数据的核会被 kernel 侧夹取到实际元素数）。
    const uint64_t spanSum = static_cast<uint64_t>(data->tailBlockNum) * data->bigCoreDataNum +
                             (blockNum - data->tailBlockNum) * data->smallCoreDataNum;
    EXPECT_GE(spanSum, total);
    EXPECT_LT(spanSum - total, static_cast<uint64_t>(alignElements));
    EXPECT_EQ(data->finalSmallTileNum,
              data->smallCoreDataNum == 0 ? 0U : (data->smallCoreDataNum + data->tileDataNum - 1) / data->tileDataNum);
    EXPECT_EQ(data->finalBigTileNum,
              data->bigCoreDataNum == 0 ? 0U : (data->bigCoreDataNum + data->tileDataNum - 1) / data->tileDataNum);
    EXPECT_EQ(data->smallTailDataNum, data->smallCoreDataNum == 0 ?
                                          0U :
                                          data->smallCoreDataNum - (data->finalSmallTileNum - 1) * data->tileDataNum);
    EXPECT_EQ(data->bigTailDataNum,
              data->bigCoreDataNum == 0 ? 0U : data->bigCoreDataNum - (data->finalBigTileNum - 1) * data->tileDataNum);
}

TEST(HuberLossTilingTest, AlignsTileTo512Bytes)
{
    // bytesPerElement(float, none) = 6*4 + 1*4 = 28（float 逐元素直接算到输出缓冲，仅 1 个 float 临时）。
    // 取 ubSize 使 rawTile 恰为 300：usableUb = ubSize - 512 = 8400 -> rawTile = 300。
    // 对齐粒度 = 512B / 4B = 128 元素 -> tile = (300/128)*128 = 256。
    constexpr uint64_t kUbSize = 8400 + 512;
    const HuberLossTestParam param = {
        "tile_512b_alignment", {1024}, {1024}, {1024}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, 0, 1, kUbSize, true};
    auto context = BuildContext(param);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(HuberLossTilingData));
    const auto* data = reinterpret_cast<const HuberLossTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->tileDataNum, 256U);
    EXPECT_EQ(data->coreAlignElements, 128U);
}

// UB 只够放下不足一个 512B 对齐块的数据时，tiling 必须失败而不是产出非法 tile。
TEST(HuberLossTilingTest, RejectsUbSmallerThanOneAlignedTile)
{
    constexpr uint64_t kUbSize = 28 * 100 + 512; // rawTile = 100 < 128
    const HuberLossTestParam param = {
        "ub_below_one_aligned_tile", {1024}, {1024}, {1024}, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f, 0, 1, kUbSize, false};
    auto context = BuildContext(param);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(context, info));
}

INSTANTIATE_TEST_SUITE_P(HuberLossCases, HuberLossTilingTest, testing::ValuesIn(kTestCases),
                         [](const testing::TestParamInfo<HuberLossTestParam>& info) { return info.param.caseName; });
} // namespace
