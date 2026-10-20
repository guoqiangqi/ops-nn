/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "index/unsorted_segment_common/op_kernel/arch35/unsorted_segment_prod_tiling_key.h"

namespace {
// 与 optiling::UnsortedSegmentCompileInfo 布局一致（tiling 侧按 reinterpret_cast 读取）。
// 本地定义而非引入 common 的 tiling 头，是因为该头内部使用 "../op_kernel/..." 相对包含，
// UT 构建环境没有对应 include 路径（参照 scatter_max UT 的做法）。
struct UnsortedSegmentCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    uint64_t maxThread = 0;
};

// 模拟 TilingPrepare4UnsortedSegmentProd 填充的编译信息：
// coreNum=64、ubSizePlatForm=253952、maxThread 与 GetSimtMaxThreadNum 一致为 2048。
UnsortedSegmentCompileInfo g_compileInfo = {64, 253952, 2048};

gert::TilingContextPara MakeTilingContext(const gert::StorageShape& xShape, const gert::StorageShape& idsShape,
                                          const gert::StorageShape& outShape, ge::DataType xDtype,
                                          ge::DataType idsDtype, int32_t& numSegments)
{
    return gert::TilingContextPara("UnsortedSegmentProd",
                                   {
                                       {xShape, xDtype, ge::FORMAT_ND},
                                       {idsShape, idsDtype, ge::FORMAT_ND},
                                       {gert::StorageShape({1}, {1}), ge::DT_INT32, ge::FORMAT_ND, true, &numSegments},
                                   },
                                   {
                                       {outShape, xDtype, ge::FORMAT_ND},
                                   },
                                   &g_compileInfo);
}

// 断言给定 shape/dtype 组合能 tiling 成功且命中期望的模板模式（tiling key）。
void ExpectTilingKey(const gert::StorageShape& xShape, const gert::StorageShape& idsShape,
                     const gert::StorageShape& outShape, ge::DataType xDtype, ge::DataType idsDtype,
                     int32_t numSegments, uint64_t expectedKey)
{
    auto context = MakeTilingContext(xShape, idsShape, outShape, xDtype, idsDtype, numSegments);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(context, tilingInfo));
    EXPECT_EQ(static_cast<uint64_t>(tilingInfo.tilingKey), expectedKey);
}
} // namespace

// OUT_FL_WS_MERGE：小 innerDim 使输出可整驻留 UB，且 inputOuterDim 远大于 outputSize*coreNum*2，走 workspace 合并。
TEST(UnsortedSegmentProdTilingTest, out_full_load_ws_merge)
{
    int32_t numSegments = 8;
    ExpectTilingKey({{20000, 16}, {20000, 16}}, {{20000}, {20000}}, {{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::DT_INT32,
                    numSegments, USS_TEMPLATE_OUT_FL_WS_MERGE);
}

// OUT_FL：outputSize < OFW_MIN_OUT_SIZE 使 ws_merge 拒绝，但 inputOuterDim 仍满足
// inputOuterDim > outputSize*coreNum*2 的经济性条件，走纯 OUT_FL。
TEST(UnsortedSegmentProdTilingTest, out_full_load_small_float32)
{
    int32_t numSegments = 8;
    ExpectTilingKey({{10000, 8}, {10000, 8}}, {{10000}, {10000}}, {{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::DT_INT32,
                    numSegments, USS_TEMPLATE_OUT_FL);
}

// INPUT_PARTITION：中等 innerDim + 大量 input 行，输入按行分区后逐分片归并。
TEST(UnsortedSegmentProdTilingTest, input_partition_mid_inner)
{
    int32_t numSegments = 128;
    ExpectTilingKey({{4096, 64}, {4096, 64}}, {{4096}, {4096}}, {{128, 64}, {128, 64}}, ge::DT_FLOAT, ge::DT_INT32,
                    numSegments, USS_TEMPLATE_INPUT_PART);
}

// SEGMENT_SORT：float32、innerDim 落在 [128,512) 且 input 行数足够，走段内排序归并。
TEST(UnsortedSegmentProdTilingTest, segment_sort_mid_inner)
{
    int32_t numSegments = 128;
    ExpectTilingKey({{2048, 256}, {2048, 256}}, {{2048}, {2048}}, {{128, 256}, {128, 256}}, ge::DT_FLOAT, ge::DT_INT32,
                    numSegments, USS_TEMPLATE_SEGMENT_SORT);
}

// SIMD_SPLIT_COL：innerDim 较大（> coreNum）且 ratio < 500；INPUT_PART/SEGMENT_SORT 因 colUsedCore/innerDim
// 拒绝，按列切分。
TEST(UnsortedSegmentProdTilingTest, simd_split_col_large_inner)
{
    int32_t numSegments = 8;
    ExpectTilingKey({{8, 8192}, {8, 8192}}, {{8}, {8}}, {{8, 8192}, {8, 8192}}, ge::DT_FLOAT, ge::DT_INT32, numSegments,
                    USS_TEMPLATE_SIMD_SPLIT_COL);
}

// SORT_SIMT：ratio >= 5 且 innerDim < 512；int64 使 OUT_FL/INPUT_PART/SEGMENT_SORT 全部拒绝，
// 且 ratio(128) > 100 使 SPLIT_COL 的 usedCoreNum < 4 分支拒绝，最终落到 SORT_SIMT。
TEST(UnsortedSegmentProdTilingTest, sort_simt_int64_ratio_ge_5)
{
    int32_t numSegments = 16;
    ExpectTilingKey({{2048, 8}, {2048, 8}}, {{2048}, {2048}}, {{16, 8}, {16, 8}}, ge::DT_INT64, ge::DT_INT32,
                    numSegments, USS_TEMPLATE_SORT_SIMT);
}

// 兜底 SIMT：ratio >= 500 使 SPLIT_COL 拒绝，innerDim >= 512 使 SORT_SIMT 拒绝，其余模板均不满足。
TEST(UnsortedSegmentProdTilingTest, simt_large_ratio_large_inner)
{
    int32_t numSegments = 60;
    ExpectTilingKey({{30000, 512}, {30000, 512}}, {{30000}, {30000}}, {{60, 512}, {60, 512}}, ge::DT_FLOAT,
                    ge::DT_INT32, numSegments, USS_TEMPLATE_SIMT);
}
