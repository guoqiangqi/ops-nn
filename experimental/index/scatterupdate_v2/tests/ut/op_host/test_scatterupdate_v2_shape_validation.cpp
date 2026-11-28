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
#include <gtest/gtest.h>

#include "tiling_case_executor.h"

static bool RunScatterupdateV2Tiling(int64_t indicesCount, int64_t updatesCount)
{
    struct ScatterupdateV2CompileInfo {
    } compileInfo;
    const gert::StorageShape indicesShape = {{indicesCount}, {indicesCount}};
    const gert::StorageShape updatesShape = {{updatesCount, 4}, {updatesCount, 4}};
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
    TilingInfo tilingInfo;
    return ExecuteTiling(tilingContextPara, tilingInfo);
}

TEST(ScatterupdateV2ShapeValidation, rejects_more_indices_than_updates_rows)
{
    EXPECT_FALSE(RunScatterupdateV2Tiling(2, 1));
}

TEST(ScatterupdateV2ShapeValidation, accepts_equal_indices_and_update_rows)
{
    EXPECT_TRUE(RunScatterupdateV2Tiling(2, 2));
}

TEST(ScatterupdateV2ShapeValidation, accepts_fewer_indices_than_updates_rows)
{
    EXPECT_TRUE(RunScatterupdateV2Tiling(1, 2));
}

TEST(ScatterupdateV2ShapeValidation, rejects_unresolved_indices_count)
{
    EXPECT_FALSE(RunScatterupdateV2Tiling(-1, 1));
}
