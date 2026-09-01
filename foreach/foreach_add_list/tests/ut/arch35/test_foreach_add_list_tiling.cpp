/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software under CANN Open Software License Agreement Version 2.0.
 * ----------------------------------------------------------------------------
 * UT for foreach_add_list arch35 tiling: verify tilingKey mapping for all 7 dtypes.
 */
#include <gtest/gtest.h>
#include "tiling/tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../op_host/arch35/foreach_add_list_tiling_arch35.h"

using namespace optiling;

class ForeachAddListArch35TilingTest : public testing::Test {
protected:
    static void SetUpTestSuite() {}
    static void TearDownTestSuite() {}
};

// Verify tilingKey mapping: FP16->0, FP32->1, INT32->2, BF16->3, INT16->4, INT8->5, UINT8->6
TEST_F(ForeachAddListArch35TilingTest, TilingKeyMapping_AllDtypes) {
    // Test data: single tensor, small shape, each dtype
    struct DTypeCase { ge::DataType dtype; uint64_t expectedKey; const char* name; };
    DTypeCase cases[] = {
        {ge::DT_FLOAT16, 0, "FP16"},
        {ge::DT_FLOAT,   1, "FP32"},
        {ge::DT_INT32,   2, "INT32"},
        {ge::DT_BF16,    3, "BF16"},
        {ge::DT_INT16,   4, "INT16"},
        {ge::DT_INT8,    5, "INT8"},
        {ge::DT_UINT8,   6, "UINT8"},
    };

    for (const auto& tc : cases) {
        uint64_t tilingKey = 999;
        gert::TilingContext dummyContext;
        ge::graphStatus ret = GetTilingKeyByDtype(&dummyContext, tc.dtype, tilingKey);
        EXPECT_EQ(ret, ge::GRAPH_SUCCESS) << "GetTilingKeyByDtype failed for " << tc.name;
        EXPECT_EQ(tilingKey, tc.expectedKey)
            << "tilingKey mismatch for " << tc.name << ": expected=" << tc.expectedKey << " got=" << tilingKey;
    }
}

// Verify unsupported dtype returns GRAPH_FAILED
TEST_F(ForeachAddListArch35TilingTest, TilingKeyMapping_UnsupportedDtype) {
    uint64_t tilingKey = 999;
    gert::TilingContext dummyContext;
    ge::graphStatus ret = GetTilingKeyByDtype(&dummyContext, ge::DT_DOUBLE, tilingKey);
    EXPECT_NE(ret, ge::GRAPH_SUCCESS) << "Double should not be supported";
}

// Verify TilingData struct has required fields
TEST_F(ForeachAddListArch35TilingTest, TilingDataStructFields) {
    ForeachAddListTilingDataHost tilingData;
    tilingData.needCoreNum = 4;
    tilingData.tensorCount = 3;
    tilingData.totalElements = 10000;
    tilingData.tensorDataCountList[0] = 1000;
    tilingData.tensorDataCountList[1] = 2000;
    tilingData.tensorDataCountList[2] = 7000;
    tilingData.tensorStartList[0] = 0;
    tilingData.tensorEndList[0] = 0;
    tilingData.tensorStartOffsetList[0] = 0;
    tilingData.tensorEndOffsetList[0] = 999;

    EXPECT_EQ(tilingData.needCoreNum, 4);
    EXPECT_EQ(tilingData.tensorCount, 3);
    EXPECT_EQ(tilingData.totalElements, 10000);
    EXPECT_EQ(tilingData.tensorDataCountList[0], 1000);
    EXPECT_EQ(tilingData.tensorDataCountList[2], 7000);
}

// Verify max tensor num constant
TEST_F(ForeachAddListArch35TilingTest, MaxTensorNum) {
    EXPECT_EQ(MAX_TENSOR_NUM_FOREACH_ADD_LIST, 256)
        << "MAX_TENSOR_NUM should be 256";
}

// Verify compile info struct
TEST_F(ForeachAddListArch35TilingTest, CompileInfoStruct) {
    ForeachAddListCompileInfo compileInfo;
    compileInfo.coreNum = 80;
    compileInfo.ubSize = 248 * 1024;
    EXPECT_EQ(compileInfo.coreNum, 80);
    EXPECT_EQ(compileInfo.ubSize, 253952);
}
