/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../arch35_92/index_put_v2_tiling_test_helper.h"
#include "../../../../op_host/arch92/index_put_v2_simd_dma_tiling.h"

using DmaTiling = optiling::IndexPutV2SimdDmaTiling;

TEST_F(IndexPutV2Tiling, Arch92DmaHandlesBothIndexDtypesAndAccumulateModes)
{
    for (auto indicesDtype : {ge::DT_INT32, ge::DT_INT64}) {
        for (bool accumulate : {false, true}) {
            auto result = RunSimdTiling<DmaTiling>({2048, 128}, {1024, 128}, {1, 0}, 1024, ge::DT_FLOAT16, accumulate,
                                                   true, false, true, 9201, indicesDtype);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_TRUE(result.hasTilingData);
            EXPECT_EQ(result.tilingKey, (accumulate ? SIMD_ACCUMULATE_TILING_KEY : SIMD_TILING_KEY) | 65536UL);
            EXPECT_GT(result.blockDim, 0U);
            EXPECT_GT(result.tilingData.rowsFactor, 0);
            EXPECT_LE(result.tilingData.rowsFactor, 4095);
            EXPECT_GT(result.tilingData.colsFactor, 0);
            EXPECT_EQ(result.workspaceSize, EXPECTED_WORKSPACE_SIZE);
        }
    }
}

TEST_F(IndexPutV2Tiling, Arch92RegistrySelectsDmaAndPrFallsBackToSimd)
{
    auto dt = RunSimdTiling({2048, 128}, {1024, 128}, {1, 0}, 1024, ge::DT_FLOAT16, true, true, true, true, 9201);
    auto pr = RunSimdTiling({2048, 128}, {1024, 128}, {1, 0}, 1024, ge::DT_FLOAT16, true, true, true, true, 9202);
    ASSERT_EQ(dt.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(pr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(dt.tilingKey, SIMD_ACCUMULATE_TILING_KEY | 65536UL);
    EXPECT_EQ(pr.tilingKey, SIMD_ACCUMULATE_TILING_KEY);
}

TEST_F(IndexPutV2Tiling, Arch92DmaRejectsUnsupportedArchitecturesAndInputs)
{
    for (uint32_t arch : {3510U, 9202U}) {
        auto result = RunSimdTiling<DmaTiling>({2048, 128}, {1024, 128}, {1, 0}, 1024, ge::DT_FLOAT16, false, true,
                                               false, true, arch);
        EXPECT_NE(result.status, ge::GRAPH_SUCCESS);
    }
    auto smallTail = RunSimdTiling<DmaTiling>({2048, 16}, {1024, 16}, {1, 0}, 1024, ge::DT_FLOAT16, false, true, false,
                                              true, 9201);
    auto unsupportedAtomic = RunSimdTiling<DmaTiling>({2048, 128}, {1024, 128}, {1, 0}, 1024, ge::DT_INT64, true, true,
                                                      false, true, 9201);
    EXPECT_NE(smallTail.status, ge::GRAPH_SUCCESS);
    EXPECT_NE(unsupportedAtomic.status, ge::GRAPH_SUCCESS);
}

TEST_F(IndexPutV2Tiling, Arch92DmaSplitsWideRowsWithinUb)
{
    auto result = RunSimdTiling<DmaTiling>({2048, 65536}, {1024, 65536}, {1, 0}, 1024, ge::DT_FLOAT, false, true, false,
                                           true, 9201);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.rowsFactor, 0);
    EXPECT_GT(result.tilingData.colsFactor, 0);
    EXPECT_LE(result.tilingData.colsFactor, result.tilingData.normalCoreColsNum);
    EXPECT_EQ(result.tilingData.colsFactor % 32, 0);
}
