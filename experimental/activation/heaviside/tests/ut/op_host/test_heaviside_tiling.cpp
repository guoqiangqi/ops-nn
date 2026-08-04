/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "../../../op_kernel/heaviside_tiling_data.h"

namespace {

constexpr uint64_t UB_SIZE = 196608;
constexpr uint64_t CORE_NUM = 4;

struct HeavisideCompileInfo {
} compileInfo;

struct HeavisideTilingParam {
    std::string caseName;
    std::vector<int64_t> xShape;
    std::vector<int64_t> valuesShape;
    std::vector<int64_t> yShape;
    ge::DataType xDtype;
    ge::DataType valuesDtype;
    ge::DataType yDtype;
    bool success;
    int64_t expectedTileLength;
    int64_t expectedAlignElements;
    bool expectMultiCore;
};

int64_t GetElementCount(const std::vector<int64_t>& shape)
{
    int64_t count = 1;
    for (int64_t dim : shape) {
        count *= dim;
    }
    return count;
}

int64_t GetBufferCoefficient(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT:
        case ge::DT_BF16:
            return 26;
        case ge::DT_FLOAT16:
        case ge::DT_INT8:
            return 14;
        case ge::DT_INT32:
            return 24;
        case ge::DT_INT64:
            return 48;
        default:
            return 0;
    }
}

gert::StorageShape BuildStorageShape(const std::vector<int64_t>& dimensions)
{
    gert::StorageShape storageShape;
    for (int64_t dimension : dimensions) {
        storageShape.MutableOriginShape().AppendDim(dimension);
        storageShape.MutableStorageShape().AppendDim(dimension);
    }
    return storageShape;
}

gert::TilingContextPara BuildContextParam(const HeavisideTilingParam& param, uint64_t ubSize = UB_SIZE)
{
    gert::StorageShape xStorageShape = BuildStorageShape(param.xShape);
    gert::StorageShape valuesStorageShape = BuildStorageShape(param.valuesShape);
    gert::StorageShape yStorageShape = BuildStorageShape(param.yShape);
    std::vector<gert::TilingContextPara::TensorDescription> inputs(
        {{xStorageShape, param.xDtype, ge::FORMAT_ND}, {valuesStorageShape, param.valuesDtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputs({{yStorageShape, param.yDtype, ge::FORMAT_ND}});
    return gert::TilingContextPara("Heaviside", inputs, outputs, {}, &compileInfo, CORE_NUM, ubSize, 4096);
}

bool RunTiling(const HeavisideTilingParam& param, TilingInfo& tilingInfo)
{
    auto tilingContext = BuildContextParam(param);
    return ExecuteTiling(tilingContext, tilingInfo);
}

class HeavisideTilingTest : public testing::TestWithParam<HeavisideTilingParam> {};

TEST_P(HeavisideTilingTest, ValidatesInputsAndCompareAlignment)
{
    const HeavisideTilingParam& param = GetParam();
    TilingInfo tilingInfo;
    const bool ok = RunTiling(param, tilingInfo);
    if (!param.success) {
        EXPECT_FALSE(ok) << param.caseName;
        return;
    }

    ASSERT_TRUE(ok) << param.caseName;
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(HeavisideTilingData));
    auto* tilingData = reinterpret_cast<HeavisideTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->tileLength, param.expectedTileLength);

    const int64_t totalLength = GetElementCount(param.xShape);
    if (totalLength == 0) {
        EXPECT_EQ(tilingInfo.blockNum, 1U);
        EXPECT_EQ(tilingData->formerNum, 0);
        EXPECT_EQ(tilingData->formerLength, 0);
        EXPECT_EQ(tilingData->tailLength, 0);
        EXPECT_EQ(tilingData->tileLength, 1);
        return;
    }

    EXPECT_EQ(tilingData->tileLength % param.expectedAlignElements, 0);
    EXPECT_EQ((tilingData->tileLength + param.expectedAlignElements - 1) / param.expectedAlignElements *
                  param.expectedAlignElements,
              tilingData->tileLength);
    EXPECT_LE(tilingData->tileLength * GetBufferCoefficient(param.xDtype), static_cast<int64_t>(UB_SIZE));
    EXPECT_EQ(tilingData->formerNum * tilingData->formerLength + tilingData->tailLength, totalLength);
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(tilingData->formerNum + 1));
    if (param.expectMultiCore) {
        EXPECT_GT(tilingData->formerNum, 0);
        EXPECT_GT(tilingData->tailLength, 0);
    }
}

INSTANTIATE_TEST_SUITE_P(
    HeavisideTilingCases, HeavisideTilingTest,
    testing::Values(
        HeavisideTilingParam{"float_compare_alignment",
                             {1024},
                             {1024},
                             {1024},
                             ge::DT_FLOAT,
                             ge::DT_FLOAT,
                             ge::DT_FLOAT,
                             true,
                             7552,
                             64,
                             false},
        HeavisideTilingParam{"float16_compare_alignment",
                             {1024},
                             {1024},
                             {1024},
                             ge::DT_FLOAT16,
                             ge::DT_FLOAT16,
                             ge::DT_FLOAT16,
                             true,
                             13952,
                             128,
                             false},
        HeavisideTilingParam{"bfloat16_compare_alignment",
                             {1024},
                             {1024},
                             {1024},
                             ge::DT_BF16,
                             ge::DT_BF16,
                             ge::DT_BF16,
                             true,
                             7552,
                             64,
                             false},
        HeavisideTilingParam{"int8_compare_alignment",
                             {1024},
                             {1024},
                             {1024},
                             ge::DT_INT8,
                             ge::DT_INT8,
                             ge::DT_INT8,
                             true,
                             13952,
                             128,
                             false},
        HeavisideTilingParam{"int32_scalar_alignment",
                             {1024},
                             {1024},
                             {1024},
                             ge::DT_INT32,
                             ge::DT_INT32,
                             ge::DT_INT32,
                             true,
                             8176,
                             8,
                             false},
        HeavisideTilingParam{"int64_scalar_alignment",
                             {1024},
                             {1024},
                             {1024},
                             ge::DT_INT64,
                             ge::DT_INT64,
                             ge::DT_INT64,
                             true,
                             4088,
                             4,
                             false},
        HeavisideTilingParam{"scalar", {}, {}, {}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, true, 7552, 64, false},
        HeavisideTilingParam{
            "empty", {2, 0}, {2, 0}, {2, 0}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, true, 1, 1, false},
        HeavisideTilingParam{
            "multi_core", {65537}, {65537}, {65537}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, true, 7552, 64, true},
        HeavisideTilingParam{
            "shape_mismatch", {2, 4}, {4, 2}, {2, 4}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, false, 0, 0, false},
        HeavisideTilingParam{"output_shape_mismatch",
                             {2, 4},
                             {2, 4},
                             {2, 3},
                             ge::DT_FLOAT,
                             ge::DT_FLOAT,
                             ge::DT_FLOAT,
                             false,
                             0,
                             0,
                             false},
        HeavisideTilingParam{
            "dtype_mismatch", {2, 4}, {2, 4}, {2, 4}, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, false, 0, 0, false},
        HeavisideTilingParam{
            "unsupported_dtype", {2, 4}, {2, 4}, {2, 4}, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, false, 0, 0, false}));

TEST(HeavisideTilingValidationTest, RejectsUbTooSmallForCompareAlignedTile)
{
    const HeavisideTilingParam param{"small_ub",   {1024}, {1024}, {1024}, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, true,   0,      0,      false};
    auto tilingContext = BuildContextParam(param, 1600);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContext, tilingInfo));
}

} // namespace
