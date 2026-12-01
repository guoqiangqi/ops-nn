/**
 * Copyright (c) 2026 dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/inplace_update_tiling_data.h"
#include "../../../op_kernel/inplace_update_tiling_key.h"

namespace {
struct UpdateScheduleCase {
    std::vector<int64_t> shape;
    int64_t indexCount;
    ge::DataType dtype;
    int64_t elementBytes;
    uint64_t key;
};

gert::TilingContextPara MakeUpdateContext(const UpdateScheduleCase& c, uint64_t cores, uint64_t ubBytes)
{
    auto x = CreateStorageShape(c.shape);
    auto indices = CreateStorageShape({c.indexCount});
    auto updateShape = c.shape;
    updateShape[0] = c.indexCount;
    auto updates = CreateStorageShape(updateShape);
    return gert::TilingContextPara(
        "InplaceUpdate",
        {{x, c.dtype, ge::FORMAT_ND}, {indices, ge::DT_INT32, ge::FORMAT_ND}, {updates, c.dtype, ge::FORMAT_ND}},
        {{x, c.dtype, ge::FORMAT_ND}}, std::vector<gert::TilingContextPara::OpAttr>{}, nullptr, cores, ubBytes);
}

TEST(InplaceUpdateTiling, SchedulesAndResourceBoundaries)
{
    const std::vector<UpdateScheduleCase> cases = {
        {{0, 16}, 0, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_1)},
        {{1, 16}, 2, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_5)},
        {{4, 4}, 1, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_18)},
        {{2, 8}, 2, ge::DT_FLOAT16, 2, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_16)},
        {{16, 64}, 4, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_1)},
        {{2, 1024}, 1, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_1)},
        {{1024, 256}, 1, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_7)},
        {{1024, 256}, 10, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_1)},
        {{1000, 1024}, 300, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_12)},
        {{1000, 512}, 300, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_20)},
        {{1000, 769}, 300, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_4)},
        {{80, 2048}, 4, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_6)},
        {{16, 16384}, 4, ge::DT_FLOAT, 4, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_13)},
        {{1024, 256}, 1, ge::DT_UINT8, 1, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_7)},
        {{1024, 256}, 1, ge::DT_DOUBLE, 8, GET_TPL_TILING_KEY(INPLACEUPDATE_TPL_SCH_MODE_7)},
    };
    for (const auto& c : cases) {
        for (const uint64_t cores : {1U, 32U}) {
            for (const uint64_t ubBytes : {32768U, 262144U}) {
                SCOPED_TRACE(testing::Message() << c.shape[0] << "x" << c.shape[1] << " indices=" << c.indexCount
                                                << " cores=" << cores << " ubBytes=" << ubBytes);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(MakeUpdateContext(c, cores, ubBytes), info));
                ASSERT_EQ(info.tilingDataSize, sizeof(InplaceUpdateTilingData));
                InplaceUpdateTilingData data;
                std::memcpy(&data, info.tilingData.get(), sizeof(data));
                EXPECT_EQ(info.tilingKey, c.key);
                EXPECT_GT(info.blockNum, 0U);
                EXPECT_LE(info.blockNum, 32U);
                EXPECT_EQ(data.totalNum, c.shape[0] * c.shape[1]);
                EXPECT_EQ(data.typeSize, c.elementBytes);
                EXPECT_EQ(data.indexNum, c.indexCount);
                EXPECT_EQ(data.indexUbCount % 8, 0);
                EXPECT_EQ((data.ubFactor * data.typeSize) % 32, 0);
                EXPECT_LE(data.ubFactor * data.typeSize + data.indexUbCount * 4 + 16 * 1024,
                          static_cast<int64_t>(ubBytes));
                EXPECT_GE(data.blockFactor * static_cast<int64_t>(info.blockNum), data.totalNum);
                ASSERT_EQ(info.workspaceSizes.size(), 1U);
                EXPECT_EQ(info.workspaceSizes[0], 0);
            }
        }
    }
}

TEST(InplaceUpdateTiling, RejectsNegativeDimensionsAndRankOverflow)
{
    for (const auto& shape : {std::vector<int64_t>{-1, 16}, std::vector<int64_t>(9, 2)}) {
        UpdateScheduleCase c{shape, 1, ge::DT_FLOAT, 4, 0};
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(MakeUpdateContext(c, 32, 262144), info));
    }
}
} // namespace
