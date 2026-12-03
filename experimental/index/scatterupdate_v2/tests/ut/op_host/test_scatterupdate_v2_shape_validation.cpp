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
#include <limits>

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "../../../op_kernel/scatterupdate_v2_tiling_data.h"

static bool RunScatterupdateV2Tiling(int64_t indicesCount, int64_t updatesDim0, int64_t updatesDim1,
                                     TilingInfo& tilingInfo)
{
    struct ScatterupdateV2CompileInfo {
    } compileInfo;
    const gert::StorageShape indicesShape = {{indicesCount}, {indicesCount}};
    const gert::StorageShape updatesShape = {{updatesDim0, updatesDim1}, {updatesDim0, updatesDim1}};
    const gert::TilingContextPara tilingContextPara("ScatterupdateV2",
                                                    {
                                                        {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND}, // input
                                                        {indicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                        {updatesShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                    },
                                                    {
                                                        {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output
                                                    },
                                                    {}, &compileInfo);
    return ExecuteTiling(tilingContextPara, tilingInfo);
}

TEST(ScatterupdateV2ShapeValidation, rejects_more_indices_than_updates_rows)
{
    TilingInfo tilingInfo;
    EXPECT_FALSE(RunScatterupdateV2Tiling(2, 1, 4, tilingInfo));
}

TEST(ScatterupdateV2ShapeValidation, accepts_equal_indices_and_update_rows)
{
    TilingInfo tilingInfo;
    EXPECT_TRUE(RunScatterupdateV2Tiling(2, 2, 4, tilingInfo));
}

TEST(ScatterupdateV2ShapeValidation, accepts_fewer_indices_than_updates_rows)
{
    TilingInfo tilingInfo;
    EXPECT_TRUE(RunScatterupdateV2Tiling(1, 2, 4, tilingInfo));
}

TEST(ScatterupdateV2ShapeValidation, rejects_unresolved_indices_count)
{
    TilingInfo tilingInfo;
    EXPECT_FALSE(RunScatterupdateV2Tiling(-1, 1, 4, tilingInfo));
}

TEST(ScatterupdateV2ShapeValidation, preserves_wide_update_stride)
{
    const int64_t wideStride = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
    TilingInfo tilingInfo;
    ASSERT_TRUE(RunScatterupdateV2Tiling(1, 1, wideStride, tilingInfo));
    ASSERT_NE(tilingInfo.tilingData.get(), nullptr);

    const auto* tilingData = reinterpret_cast<const ScatterupdateV2TilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->totalUpdatesNum, wideStride);
    EXPECT_EQ(tilingData->stride, wideStride);
}

TEST(ScatterupdateV2ShapeValidation, preserves_wide_updates_dimension_zero)
{
    const int64_t wideUpdatesDim0 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
    TilingInfo tilingInfo;
    ASSERT_TRUE(RunScatterupdateV2Tiling(1, wideUpdatesDim0, 1, tilingInfo));
    ASSERT_NE(tilingInfo.tilingData.get(), nullptr);

    const auto* tilingData = reinterpret_cast<const ScatterupdateV2TilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->totalUpdatesNum, wideUpdatesDim0);
    EXPECT_EQ(tilingData->stride, 1);
}

TEST(ScatterupdateV2ShapeValidation, rejects_indices_count_above_kernel_loop_limit)
{
    const int64_t tooManyIndices = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
    TilingInfo tilingInfo;
    EXPECT_FALSE(RunScatterupdateV2Tiling(tooManyIndices, tooManyIndices, 1, tilingInfo));
}
