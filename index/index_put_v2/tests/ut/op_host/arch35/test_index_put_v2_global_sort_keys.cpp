/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../../../../op_kernel/arch35/index_put_v2_tiling_key.h"
using namespace IndexPutV2;
TEST(IndexPutV2GlobalSortKeys, LegacyStructureSizesStayUnchanged)
{
    EXPECT_EQ(sizeof(Index::IndexSimtTilingData), 104);
    EXPECT_EQ(sizeof(Index::IndexNonContinuousTilingData), 432);
    EXPECT_EQ(sizeof(IndexPutV2SimdTilingData), 272);
}
TEST(IndexPutV2GlobalSortKeys, LegacyEncodingsStayUnchanged)
{
    EXPECT_EQ(GET_TPL_TILING_KEY(2, 0, 0, 0, 0, 1, 0, 0), UINT64_C(524290));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 1, 0, 0, 0), UINT64_C(262144));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 1, 0, 0, 0, 0), UINT64_C(131072));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 1, 1, 0, 0, 0, 0), UINT64_C(196608));
    EXPECT_EQ(GET_TPL_TILING_KEY(4, 0, 0, 0, 0, 1, 1, 0), UINT64_C(1572868));
}
TEST(IndexPutV2GlobalSortKeys, NewKeysHaveDedicatedHighBit)
{
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 0, 0, 0, 1), UINT64_C(2097152));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 0, 1, 0, 1), UINT64_C(2621440));
}
