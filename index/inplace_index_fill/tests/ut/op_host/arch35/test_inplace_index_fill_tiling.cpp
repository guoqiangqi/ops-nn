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
 * \file test_inplace_index_fill_tiling.cpp
 * \brief the ut of inplace_index_fill tiling
 */

#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/inplace_index_fill_tiling_base.h"
#include "../../../../op_kernel/arch35/inplace_index_fill_struct.h"

using namespace ge;
using namespace std;

namespace {
constexpr const char* OP_TYPE = "InplaceIndexFill";
constexpr uint64_t UB_SIZE = 253952UL;
constexpr int64_t CORE_NUM = 64;

// tilingKey = TEMPLATE_MODE(2bit) | DTYPE_MODE(8bit) << 2，
// TEMPLATE_MODE 取值下标 SIMD=0/SIMT=1/DENSE=2，DTYPE_MODE 取值 B32=4/B64=8
constexpr int64_t TILING_KEY_SIMD_B32 = 16;
constexpr int64_t TILING_KEY_SIMD_B64 = 32;
constexpr int64_t TILING_KEY_SIMT_B32 = 17;
constexpr int64_t TILING_KEY_SIMT_B64 = 33;
constexpr int64_t TILING_KEY_DENSE_B32 = 18;
constexpr int64_t TILING_KEY_DENSE_B64 = 34;

optiling::InplaceIndexFillCompileInfo g_compileInfo{CORE_NUM, UB_SIZE};

gert::TilingContextPara MakeTilingPara(const gert::StorageShape& xShape, const gert::StorageShape& indicesShape,
                                       const gert::StorageShape& valueShape, ge::DataType xDtype,
                                       ge::DataType indicesDtype, int64_t dim)
{
    return gert::TilingContextPara(
        OP_TYPE,
        {
            {xShape, xDtype, ge::FORMAT_ND},
            {indicesShape, indicesDtype, ge::FORMAT_ND},
            {valueShape, xDtype, ge::FORMAT_ND},
        },
        {
            {xShape, xDtype, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("dim", Ops::NN::AnyValue::CreateFrom<int64_t>(dim))}, &g_compileInfo, CORE_NUM,
        UB_SIZE);
}

template <typename T>
T ReadTilingData(const TilingInfo& tilingInfo)
{
    T data;
    std::memset(&data, 0, sizeof(T));
    std::memcpy(&data, tilingInfo.tilingData.get(), std::min(sizeof(T), tilingInfo.tilingDataSize));
    return data;
}

} // namespace

class InplaceIndexFillTilingTest : public testing::Test {};

// ---------------------------------------------------------------------------
// SIMD 模板：postDimProduct * dtypeSize > 128
// ---------------------------------------------------------------------------
TEST_F(InplaceIndexFillTilingTest, simdFloat32Dim0)
{
    // p=1, n=4, q=64，q*4=256 > 128
    auto para = MakeTilingPara({{4, 64}, {4, 64}}, {{2}, {2}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_INT32, 0);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_SIMD_B32);

    auto data = ReadTilingData<InplaceIndexFill::InplaceIndexFillSimdTilingData>(tilingInfo);
    EXPECT_EQ(data.preDimProduct, 1);
    EXPECT_EQ(data.dimSize, 4);
    EXPECT_EQ(data.postDimProduct, 64);
    EXPECT_EQ(data.indicesNum, 2);
    EXPECT_EQ(data.tilingKey, TILING_KEY_SIMD_B32);
    EXPECT_GE(data.usedCoreNum, 1);
    EXPECT_LE(data.usedCoreNum, CORE_NUM);
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(data.usedCoreNum));

    // workspace = mask 位图(N 字节) + 系统 workspace
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_GE(tilingInfo.workspaceSizes[0], static_cast<size_t>(data.dimSize));
}

TEST_F(InplaceIndexFillTilingTest, simdInt64B64Dim1)
{
    // dim=1：p=3, n=4, q=64，q*8=512 > 128，走 B64 tiling key
    auto para = MakeTilingPara({{3, 4, 64}, {3, 4, 64}}, {{2}, {2}}, {{1}, {1}}, ge::DT_INT64, ge::DT_INT64, 1);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_SIMD_B64);

    auto data = ReadTilingData<InplaceIndexFill::InplaceIndexFillSimdTilingData>(tilingInfo);
    EXPECT_EQ(data.preDimProduct, 3);
    EXPECT_EQ(data.dimSize, 4);
    EXPECT_EQ(data.postDimProduct, 64);
    EXPECT_EQ(data.usedCoreNum, static_cast<int64_t>(tilingInfo.blockNum));
}

// ---------------------------------------------------------------------------
// SIMT 模板（稀疏兜底）：postDimProduct * dtypeSize <= 128 且不满足稠密条件
// ---------------------------------------------------------------------------
TEST_F(InplaceIndexFillTilingTest, simtSparseFloat32)
{
    // p=1, n=64, q=4，q*4=16 <= 128；P*Q*indicesNum=8 不足稠密阈值
    auto para = MakeTilingPara({{64, 4}, {64, 4}}, {{2}, {2}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_INT32, 0);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_SIMT_B32);

    auto data = ReadTilingData<InplaceIndexFill::InplaceIndexFillSimtTilingData>(tilingInfo);
    EXPECT_EQ(data.p, 1);
    EXPECT_EQ(data.n, 64);
    EXPECT_EQ(data.q, 4);
    EXPECT_EQ(data.indicesNum, 2);
    EXPECT_EQ(data.coreNum, CORE_NUM);
    EXPECT_EQ(data.tilingKeySimt, TILING_KEY_SIMT_B32);
    EXPECT_GE(data.usedCoreNum, 1);
    EXPECT_LE(data.simtUsedCoreNum, data.coreNum);
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(data.usedCoreNum));

    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_GE(tilingInfo.workspaceSizes[0], static_cast<size_t>(data.n));
}

TEST_F(InplaceIndexFillTilingTest, simtSparseNegativeDim)
{
    // dim=-1 归一化到最后一维：p=12, n=4, q=1
    auto para = MakeTilingPara({{6, 2, 4}, {6, 2, 4}}, {{2}, {2}}, {{1}, {1}}, ge::DT_BF16, ge::DT_INT32, -1);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_SIMT_B32);

    auto data = ReadTilingData<InplaceIndexFill::InplaceIndexFillSimtTilingData>(tilingInfo);
    EXPECT_EQ(data.p, 12);
    EXPECT_EQ(data.n, 4);
    EXPECT_EQ(data.q, 1);
}

TEST_F(InplaceIndexFillTilingTest, simtLargeNumelUsesMultiCores)
{
    // p=4, n=64, q=64，q*2=128 不满足 SIMD 的严格大于阈值；numel=16384 -> 8192 线程盒需多核
    auto para = MakeTilingPara({{4, 64, 64}, {4, 64, 64}}, {{2}, {2}}, {{1}, {1}}, ge::DT_FLOAT16, ge::DT_INT32, 1);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_SIMT_B32);

    auto data = ReadTilingData<InplaceIndexFill::InplaceIndexFillSimtTilingData>(tilingInfo);
    EXPECT_EQ(data.p, 4);
    EXPECT_EQ(data.n, 64);
    EXPECT_EQ(data.q, 64);
    EXPECT_GT(data.usedCoreNum, 1);
    EXPECT_LE(data.usedCoreNum, CORE_NUM);
}

// ---------------------------------------------------------------------------
// DenseIndices 模板：Q*dtypeSize <= 128 且 P*Q*indicesNum > 2048 且 indicesNum >= N*5
// ---------------------------------------------------------------------------
TEST_F(InplaceIndexFillTilingTest, denseIndicesFloat32)
{
    // q*4=32 <= 128；P*Q*indicesNum=1*8*320=2560 > 2048；320 >= 64*5
    auto para = MakeTilingPara({{64, 8}, {64, 8}}, {{320}, {320}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_INT32, 0);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_DENSE_B32);

    auto data = ReadTilingData<InplaceIndexFill::InplaceIndexFillSimtDenseIndicesTilingData>(tilingInfo);
    EXPECT_EQ(data.p, 1);
    EXPECT_EQ(data.n, 64);
    EXPECT_EQ(data.q, 8);
    EXPECT_EQ(data.indicesNum, 320);
    EXPECT_GT(data.indicesUbFactor, 0);
    EXPECT_EQ(data.tilingKeySimt, TILING_KEY_DENSE_B32);
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(data.usedCoreNum));

    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_GE(tilingInfo.workspaceSizes[0], static_cast<size_t>(data.n));
}

TEST_F(InplaceIndexFillTilingTest, denseIndicesInt64)
{
    auto para = MakeTilingPara({{64, 8}, {64, 8}}, {{320}, {320}}, {{1}, {1}}, ge::DT_INT64, ge::DT_INT64, 0);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_DENSE_B64);

    auto data = ReadTilingData<InplaceIndexFill::InplaceIndexFillSimtDenseIndicesTilingData>(tilingInfo);
    EXPECT_EQ(data.indicesNum, 320);
    EXPECT_GT(data.indicesUbFactor, 0);
}

TEST_F(InplaceIndexFillTilingTest, sparseIndicesFallsBackToSimt)
{
    // indices 只有 64 个，不满足 indicesNum >= N*5，应回落到 SIMT 模板
    auto para = MakeTilingPara({{64, 8}, {64, 8}}, {{64}, {64}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_INT32, 0);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_SIMT_B32);
}

// ---------------------------------------------------------------------------
// 异常场景：tiling 返回失败
// ---------------------------------------------------------------------------
TEST_F(InplaceIndexFillTilingTest, rejectDimOutOfRange)
{
    auto para = MakeTilingPara({{4, 64}, {4, 64}}, {{2}, {2}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_INT32, 2);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(InplaceIndexFillTilingTest, rejectEmptyX)
{
    // CheckDataType 要求 x 的元素数 > 0，空 tensor 在 GetShapeAttrsInfo 阶段即返回失败，
    // 不会进入各模板 DoOpTiling 的空 tensor 兜底分支
    auto para = MakeTilingPara({{0, 4}, {0, 4}}, {{2}, {2}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_INT32, 0);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(InplaceIndexFillTilingTest, rejectEmptyTailDimX)
{
    // 尾部维度为 0 同样使 x 元素数为 0，tiling 失败
    auto para = MakeTilingPara({{4, 0}, {4, 0}}, {{2}, {2}}, {{1}, {1}}, ge::DT_FLOAT16, ge::DT_INT32, 0);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(InplaceIndexFillTilingTest, rejectEmptyIndices)
{
    auto para = MakeTilingPara({{4, 64}, {4, 64}}, {{0}, {0}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_INT32, 0);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(InplaceIndexFillTilingTest, rejectMismatchedValueDtype)
{
    // value 的 dtype 必须与 x 一致
    auto para = gert::TilingContextPara(
        OP_TYPE,
        {
            {{{4, 64}, {4, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 64}, {4, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0))}, &g_compileInfo, CORE_NUM,
        UB_SIZE);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(InplaceIndexFillTilingTest, rejectUnsupportedIndicesDtype)
{
    auto para = MakeTilingPara({{4, 64}, {4, 64}}, {{2}, {2}}, {{1}, {1}}, ge::DT_FLOAT, ge::DT_FLOAT, 0);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}
