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

#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/apply_came_part3_tiling.h"
#include "../../../../op_kernel/arch35/apply_came_part3_tiling_data.h"

namespace {
using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

constexpr uint64_t CORE_NUM = 64;
constexpr uint64_t UB_SIZE = 262144;
constexpr uint64_t TILING_CAPACITY = 4096;
constexpr size_t SYSTEM_WORKSPACE = 16UL * 1024UL * 1024UL;
optiling::ApplyCamePart3CompileInfo gCompileInfo;

std::vector<TensorDesc> MakeInputs(std::initializer_list<int64_t> matrixShape, ge::DataType momentDtype,
                                   bool hasGlobalShape)
{
    gert::StorageShape matrix = {matrixShape, matrixShape};
    gert::StorageShape scalar = {{1}, {1}};
    gert::StorageShape global = {{2}, {2}};
    std::vector<TensorDesc> inputs = {
        {matrix, ge::DT_FLOAT, ge::FORMAT_ND}, {matrix, momentDtype, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND}, {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND}, {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    if (hasGlobalShape) {
        inputs.push_back({global, ge::DT_INT64, ge::FORMAT_ND});
    }
    return inputs;
}

std::vector<TensorDesc> MakeOutputs(int64_t n, int64_t m, ge::DataType momentDtype)
{
    gert::StorageShape matrix = {{n, m}, {n, m}};
    gert::StorageShape row = {{n}, {n}};
    gert::StorageShape col = {{m}, {m}};
    gert::StorageShape total = {{1}, {1}};
    return {{matrix, momentDtype, ge::FORMAT_ND},
            {row, ge::DT_FLOAT, ge::FORMAT_ND},
            {col, ge::DT_FLOAT, ge::FORMAT_ND},
            {total, ge::DT_FLOAT, ge::FORMAT_ND}};
}

std::vector<OpAttr> MakeAttrs(bool useFirstMoment)
{
    return {{"use_first_moment", Ops::NN::AnyValue::CreateFrom<bool>(useFirstMoment)}};
}

bool RunTiling(int64_t n, int64_t m, ge::DataType momentDtype, bool hasGlobalShape, bool useFirstMoment,
               TilingInfo& info)
{
    gert::TilingContextPara para("ApplyCamePart3", MakeInputs({n, m}, momentDtype, hasGlobalShape),
                                 MakeOutputs(n, m, momentDtype), MakeAttrs(useFirstMoment), &gCompileInfo, CORE_NUM,
                                 UB_SIZE, TILING_CAPACITY);
    return ExecuteTiling(para, info);
}

class ApplyCamePart3TilingTest : public testing::Test {};

TEST_F(ApplyCamePart3TilingTest, RowSplitFp16WithoutGlobalShape)
{
    TilingInfo info;
    ASSERT_TRUE(RunTiling(1024, 32, ge::DT_FLOAT16, false, false, info));
    ASSERT_GE(info.tilingDataSize, sizeof(ApplyCamePart3TilingData));
    const auto* tiling = reinterpret_cast<const ApplyCamePart3TilingData*>(info.tilingData.get());
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 64);
    EXPECT_EQ(tiling->splitMode, APPLY_CAME_PART3_SPLIT_ROW);
    EXPECT_EQ(tiling->usedCoreNum, 64);
    EXPECT_EQ(tiling->splitFactor, 16);
    EXPECT_EQ(tiling->mergeFactor, 8);
    EXPECT_EQ(tiling->partialStride, 32);
    EXPECT_EQ(tiling->ubFactor, 16128);
    EXPECT_EQ(tiling->hasGlobalShape, 0);
    EXPECT_EQ(tiling->useFirstMoment, 0);
    ASSERT_EQ(info.workspaceSizes.size(), 1);
    EXPECT_EQ(info.workspaceSizes[0], SYSTEM_WORKSPACE + (64 * 32 + 64 * 8) * sizeof(float));
}

TEST_F(ApplyCamePart3TilingTest, ColumnSplitBf16WithGlobalShapeAndMomentUpdate)
{
    TilingInfo info;
    ASSERT_TRUE(RunTiling(29, 3907, ge::DT_BF16, true, true, info));
    const auto* tiling = reinterpret_cast<const ApplyCamePart3TilingData*>(info.tilingData.get());
    EXPECT_EQ(info.blockNum, 62);
    EXPECT_EQ(tiling->splitMode, APPLY_CAME_PART3_SPLIT_COL);
    EXPECT_EQ(tiling->usedCoreNum, 62);
    EXPECT_EQ(tiling->splitFactor, 64);
    EXPECT_EQ(tiling->mergeFactor, 8);
    EXPECT_EQ(tiling->partialStride, 32);
    EXPECT_EQ(tiling->hasGlobalShape, 1);
    EXPECT_EQ(tiling->useFirstMoment, 1);
}

TEST_F(ApplyCamePart3TilingTest, SupportsAllMomentDtypes)
{
    for (ge::DataType dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        TilingInfo info;
        ASSERT_TRUE(RunTiling(80, 1607, dtype, true, true, info));
        const auto* tiling = reinterpret_cast<const ApplyCamePart3TilingData*>(info.tilingData.get());
        EXPECT_EQ(tiling->splitMode, APPLY_CAME_PART3_SPLIT_COL);
        EXPECT_EQ(tiling->ubFactor, dtype == ge::DT_FLOAT ? 12864 : 16128);
    }
}

TEST_F(ApplyCamePart3TilingTest, RejectsInvalidShapeAndDtype)
{
    gert::StorageShape vector = {{64}, {64}};
    gert::StorageShape matrix = {{64, 32}, {64, 32}};
    gert::StorageShape scalar = {{1}, {1}};
    std::vector<TensorDesc> badRankInputs = {
        {vector, ge::DT_FLOAT, ge::FORMAT_ND}, {matrix, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND}, {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND}, {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    gert::TilingContextPara badRank("ApplyCamePart3", badRankInputs, MakeOutputs(64, 32, ge::DT_FLOAT),
                                    MakeAttrs(false), &gCompileInfo, CORE_NUM, UB_SIZE, TILING_CAPACITY);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(badRank, info));

    gert::TilingContextPara badDtype("ApplyCamePart3", MakeInputs({64, 32}, ge::DT_INT32, false),
                                     MakeOutputs(64, 32, ge::DT_INT32), MakeAttrs(false), &gCompileInfo, CORE_NUM,
                                     UB_SIZE, TILING_CAPACITY);
    EXPECT_FALSE(ExecuteTiling(badDtype, info));
}

TEST_F(ApplyCamePart3TilingTest, RejectsEmptyMatrix)
{
    TilingInfo info;
    EXPECT_FALSE(RunTiling(0, 32, ge::DT_FLOAT, false, false, info));
    EXPECT_FALSE(RunTiling(32, 0, ge::DT_FLOAT16, true, true, info));
}
} // namespace
