/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_index_check_tiling.cpp
 * \brief IndexCheck tiling UT: 覆盖核切分(usedCoreNum=min(coreNum,maxTensorLen))、maxBatchSize
 *        计算、tensorLens 透传、indices dtype 校验、tensor list 为空、rank 超限、UB 过小失败路径。
 */
#include <cstdint>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "tiling_case_executor.h"

namespace optiling {
namespace {
constexpr uint64_t kCoreNum = 40;
constexpr uint64_t kUbSizePlatform = 196608;
constexpr size_t kMaxTensorNum = 8;

struct IndexCheckCompileInfoUt {
    uint64_t totalCoreNum = kCoreNum;
    uint64_t workspaceSize = 512;
    uint64_t ubSizePlatform = kUbSizePlatform;
};

// tiling 数据布局对齐 op_host/index_check_experimental_tiling.h:
// IndexCheckTilingParam { usedCoreNum, tensorId, maxBatchSize, tensorLens[8] }
struct IndexCheckTilingDataUt {
    uint64_t usedCoreNum;
    uint64_t tensorId;
    uint64_t maxBatchSize;
    uint64_t tensorLens[kMaxTensorNum];
};

const IndexCheckTilingDataUt* GetTilingData(const TilingInfo& tilingInfo)
{
    if (tilingInfo.tilingData == nullptr || tilingInfo.tilingDataSize != sizeof(IndexCheckTilingDataUt)) {
        return nullptr;
    }
    return reinterpret_cast<const IndexCheckTilingDataUt*>(tilingInfo.tilingData.get());
}

gert::TilingContextPara MakeTilingPara(const gert::StorageShape& boundsShape,
                                       const std::vector<gert::StorageShape>& idxShapes, ge::DataType idxDtype,
                                       void* compileInfo)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {{boundsShape, ge::DT_INT64, ge::FORMAT_ND}};
    for (const auto& s : idxShapes) {
        inputs.emplace_back(gert::TilingContextPara::TensorDescription(s, idxDtype, ge::FORMAT_ND));
    }
    std::vector<uint32_t> inputInstanceNum = {1, static_cast<uint32_t>(idxShapes.size())};
    // IndexCheck 无输出; TilingContextFaker 需要至少 1 个输出张量才能构建 context, tiling 不读取输出, 故给占位输出。
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}};
    std::vector<uint32_t> outputInstanceNum = {1};
    return gert::TilingContextPara("IndexCheck", inputs, outputs, {}, inputInstanceNum, outputInstanceNum, compileInfo,
                                   kCoreNum, kUbSizePlatform, 4096);
}
} // namespace

TEST(IndexCheckTiling, TwoIdxInt32_CoreSplitByMaxLen)
{
    // bounds [2], idx lens {8, 4} -> maxTensorLen=8 -> usedCoreNum=min(40,8)=8
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{2}, {2}};
    std::vector<gert::StorageShape> idxShapes = {gert::StorageShape{{8}, {8}}, gert::StorageShape{{4}, {4}}};
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_INT32, &compileInfo), tilingInfo));
    auto td = GetTilingData(tilingInfo);
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(tilingInfo.blockNum, 8U);
    EXPECT_EQ(tilingInfo.tilingKey, 0U);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 512U);
    EXPECT_EQ(td->usedCoreNum, 8U);
    EXPECT_EQ(td->tensorId, 2U);
    EXPECT_EQ(td->tensorLens[0], 8U);
    EXPECT_EQ(td->tensorLens[1], 4U);
    // ubSize = 196608 - 20480 = 176128; bytesPerElement(int32) = 4*5 + 4 = 24;
    // maxBatch = floor(176128/24)=7338; alignUnit = 32/4 = 8; maxBatchSize = floor(7338/8)*8 = 7336
    EXPECT_EQ(td->maxBatchSize, 7336U);
}

TEST(IndexCheckTiling, Int64Indices_LargerBytesPerElement)
{
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{1}, {1}};
    std::vector<gert::StorageShape> idxShapes = {gert::StorageShape{{64}, {64}}};
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_INT64, &compileInfo), tilingInfo));
    auto td = GetTilingData(tilingInfo);
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(tilingInfo.blockNum, 40U);
    EXPECT_EQ(td->usedCoreNum, 40U);
    EXPECT_EQ(td->tensorId, 1U);
    EXPECT_EQ(td->tensorLens[0], 64U);
    // bytesPerElement(int64) = 4*5 + 8 = 28; maxBatch = floor(176128/28)=6290; floor(6290/8)*8 = 6288
    EXPECT_EQ(td->maxBatchSize, 6288U);
}

TEST(IndexCheckTiling, ZeroLenIdx_UsedCoreFallbackToOne)
{
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{1}, {1}};
    std::vector<gert::StorageShape> idxShapes = {gert::StorageShape{{0}, {0}}};
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_INT32, &compileInfo), tilingInfo));
    auto td = GetTilingData(tilingInfo);
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->usedCoreNum, 1U);
    EXPECT_EQ(tilingInfo.blockNum, 1U);
    EXPECT_EQ(td->tensorLens[0], 0U);
}

TEST(IndexCheckTiling, MultiDimIdx_TensorLenIsProduct)
{
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{1}, {1}};
    std::vector<gert::StorageShape> idxShapes = {gert::StorageShape{{2, 3, 4}, {2, 3, 4}}};
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_INT32, &compileInfo), tilingInfo));
    auto td = GetTilingData(tilingInfo);
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->tensorLens[0], 24U);
    EXPECT_EQ(td->usedCoreNum, 24U);
}

TEST(IndexCheckTiling, MaxTensorNumTensorListSucceeds)
{
    // 8 个 indices 张量(len=1) -> 取到 tensorLens 上界
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{1}, {1}};
    std::vector<gert::StorageShape> idxShapes(8, gert::StorageShape{{16}, {16}});
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_INT32, &compileInfo), tilingInfo));
    auto td = GetTilingData(tilingInfo);
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->tensorId, 8U);
    EXPECT_EQ(td->tensorLens[7], 16U);
    EXPECT_EQ(td->usedCoreNum, 16U);
}

TEST(IndexCheckTiling, EmptyIndicesListFails)
{
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{1}, {1}};
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(MakeTilingPara(boundsShape, {}, ge::DT_INT32, &compileInfo), tilingInfo));
}

TEST(IndexCheckTiling, UnsupportedDtypeFails)
{
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{1}, {1}};
    std::vector<gert::StorageShape> idxShapes = {gert::StorageShape{{8}, {8}}};
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_FLOAT, &compileInfo), tilingInfo));
}

TEST(IndexCheckTiling, TooManyIdxDimFails)
{
    IndexCheckCompileInfoUt compileInfo;
    gert::StorageShape boundsShape = {{1}, {1}};
    std::vector<gert::StorageShape> idxShapes = {
        gert::StorageShape{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}};
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_INT32, &compileInfo), tilingInfo));
}

TEST(IndexCheckTiling, UbTooSmallFails)
{
    // ubSizePlatform - SCALE_SPACE(20480) = 0 < MIN_UB_SIZE(1024) -> GRAPH_FAILED
    IndexCheckCompileInfoUt compileInfo;
    compileInfo.ubSizePlatform = 20480;
    gert::StorageShape boundsShape = {{1}, {1}};
    std::vector<gert::StorageShape> idxShapes = {gert::StorageShape{{8}, {8}}};
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(MakeTilingPara(boundsShape, idxShapes, ge::DT_INT32, &compileInfo), tilingInfo));
}

} // namespace optiling
