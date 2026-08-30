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
 * \file test_lp_norm_update_tiling.cpp
 * \brief LpNormUpdate arch35 tiling registration and contract tests.
 */

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "norm/lp_norm_update/op_kernel/arch35/lp_norm_update_tiling_data.h"

using namespace ge;
using namespace std;
using namespace ut_util;

class LpNormUpdateTilingTest : public testing::Test {};

namespace {
constexpr int64_t P_POS_INF = 2147483647LL;
constexpr int64_t P_NEG_INF = -2147483648LL;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

struct LpNormUpdateCompileInfoForTest {};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    LpNormUpdateTilingData tilingData{};
};

TilingResult RunTiling(const gert::StorageShape& x, const gert::StorageShape& y, ge::DataType xDtype,
                       ge::DataType yDtype, int64_t p, float epsilon, ge::Format xFormat = ge::FORMAT_ND,
                       ge::Format yFormat = ge::FORMAT_ND)
{
    TilingResult result;
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormUpdate");
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return result;
    }

    string platformConfig = R"({
        "hardware_info": {
            "UB_SIZE": 253952,
            "CORE_NUM": 64,
            "socVersion": "Ascend950"
        }
    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(platformConfig.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    LpNormUpdateCompileInfoForTest compileInfo;
    auto tilingDataHolder = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(16 * 4096);
    if (tilingDataHolder == nullptr || workspaceHolder == nullptr) {
        return result;
    }
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    gert::StorageShape xShape = x;
    gert::StorageShape yShape = y;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("LpNormUpdate")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, xDtype, xFormat, xFormat)
                      .NodeOutputTd(0, yDtype, yFormat, yFormat)
                      .NodeAttrs({{"p", Ops::NN::AnyValue::CreateFrom<int64_t>(p)},
                                  {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilon)}})
                      .TilingData(tilingDataHolder.get())
                      .Workspace(workspace)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return result;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    result.status = opImpl->tiling(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.tilingKey = context->GetTilingKey();
        result.blockDim = context->GetBlockDim();
        auto* data = context->GetTilingData<LpNormUpdateTilingData>();
        if (data == nullptr) {
            result.status = ge::GRAPH_FAILED;
        } else {
            result.tilingData = *data;
        }
    }
    return result;
}

TilingResult RunBasic(int64_t p, float epsilon = 1.0e-12f, ge::DataType dtype = ge::DT_FLOAT)
{
    gert::StorageShape shape = {{64, 128}, {64, 128}};
    return RunTiling(shape, shape, dtype, dtype, p, epsilon);
}
} // namespace

TEST_F(LpNormUpdateTilingTest, registered)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormUpdate");
    ASSERT_NE(opImpl, nullptr);
    EXPECT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    EXPECT_EQ(opImpl->tiling_parse(nullptr), ge::GRAPH_SUCCESS);
}

TEST_F(LpNormUpdateTilingTest, p_branches_and_full_int64_are_preserved)
{
    const auto p0 = RunBasic(0);
    const auto p1 = RunBasic(1);
    const auto p2 = RunBasic(2);
    const auto p3 = RunBasic(3);
    const auto posInf = RunBasic(P_POS_INF);
    const auto negInf = RunBasic(P_NEG_INF);
    const auto aboveInt32 = RunBasic(static_cast<int64_t>(P_POS_INF) + 1);
    const auto int64Max = RunBasic(std::numeric_limits<int64_t>::max());

    for (const auto* result : {&p0, &p1, &p2, &p3, &posInf, &negInf, &aboveInt32, &int64Max}) {
        ASSERT_EQ(result->status, ge::GRAPH_SUCCESS);
    }
    EXPECT_EQ(p0.tilingKey, p1.tilingKey);
    EXPECT_EQ(p1.tilingKey, posInf.tilingKey);
    EXPECT_EQ(posInf.tilingKey, negInf.tilingKey);
    EXPECT_NE(p1.tilingKey, p2.tilingKey);
    EXPECT_NE(p2.tilingKey, p3.tilingKey);
    EXPECT_EQ(p3.tilingKey, aboveInt32.tilingKey);
    EXPECT_EQ(aboveInt32.tilingKey, int64Max.tilingKey);
    EXPECT_FLOAT_EQ(p2.tilingData.invP, 0.5f);
    EXPECT_FLOAT_EQ(p3.tilingData.invP, 1.0f / 3.0f);
    EXPECT_FLOAT_EQ(aboveInt32.tilingData.invP, 1.0f / static_cast<float>(static_cast<int64_t>(P_POS_INF) + 1));

    // GetPowerTmpBufferFactorSize may legitimately return a zero live-node count.
    // Check the portable safety invariant instead: all Power-path buffers fit in UB.
    constexpr uint64_t testUbSize = 253952U;
    constexpr uint64_t testUbHeadroom = 8U * 1024U;
    constexpr uint64_t fp32PowerPathBufferCount = 3U;
    const uint64_t powerPathBufferSize = static_cast<uint64_t>(p3.tilingData.ubFactor) * sizeof(float) *
                                             fp32PowerPathBufferCount +
                                         p3.tilingData.powerTmpBufferSize;
    EXPECT_LE(powerPathBufferSize + testUbHeadroom, testUbSize);
}

TEST_F(LpNormUpdateTilingTest, finite_negative_p_is_rejected)
{
    EXPECT_EQ(RunBasic(-1).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunBasic(-2).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunBasic(P_NEG_INF + 1).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunBasic(std::numeric_limits<int64_t>::min()).status, ge::GRAPH_FAILED);
}

TEST_F(LpNormUpdateTilingTest, epsilon_contract_by_dtype)
{
    const auto fp16Tiny = RunBasic(2, 1.0e-12f, ge::DT_FLOAT16);
    const auto fp16Zero = RunBasic(2, 0.0f, ge::DT_FLOAT16);
    const auto fp32Tiny = RunBasic(2, 1.0e-12f, ge::DT_FLOAT);
    const auto bf16Tiny = RunBasic(2, 1.0e-12f, ge::DT_BF16);
    ASSERT_EQ(fp16Tiny.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(fp16Zero.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(fp32Tiny.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(bf16Tiny.status, ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(fp16Tiny.tilingData.epsEff, 1.0e-7f);
    EXPECT_FLOAT_EQ(fp16Zero.tilingData.epsEff, 0.0f);
    EXPECT_FLOAT_EQ(fp32Tiny.tilingData.epsEff, 1.0e-12f);
    EXPECT_FLOAT_EQ(bf16Tiny.tilingData.epsEff, 1.0e-12f);
    EXPECT_EQ(RunBasic(2, -1.0f).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunBasic(2, std::numeric_limits<float>::quiet_NaN()).status, ge::GRAPH_FAILED);
}

TEST_F(LpNormUpdateTilingTest, scalar_and_empty_tensor_are_supported)
{
    gert::StorageShape scalar = {{}, {}};
    const auto scalarResult = RunTiling(scalar, scalar, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f);
    ASSERT_EQ(scalarResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(scalarResult.tilingData.totalNum, 1);

    gert::StorageShape empty = {{4, 0, 8}, {4, 0, 8}};
    const auto emptyResult = RunTiling(empty, empty, ge::DT_FLOAT16, ge::DT_FLOAT16, 3, 1.0e-12f);
    ASSERT_EQ(emptyResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(emptyResult.tilingData.totalNum, 0);
    EXPECT_EQ(emptyResult.blockDim, 1U);
    EXPECT_EQ(emptyResult.tilingData.powerTmpBufferSize, 0U);
}

TEST_F(LpNormUpdateTilingTest, empty_tensor_positions_are_supported)
{
    std::vector<std::vector<int64_t>> emptyShapes = {
        {0}, {0, 4, 8}, {4, 0, 8}, {4, 8, 0}, {0, 0}, {0, 4, 0},
    };
    for (int64_t axis = 0; axis < 8; ++axis) {
        std::vector<int64_t> dims(8, 2);
        dims[axis] = 0;
        emptyShapes.push_back(dims);
    }

    for (const auto& dims : emptyShapes) {
        gert::StorageShape empty = MakeStorageShape(dims);
        const auto result = RunTiling(empty, empty, ge::DT_FLOAT, ge::DT_FLOAT, 2, 1.0e-12f);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.tilingData.totalNum, 0);
        EXPECT_EQ(result.blockDim, 1U);
        EXPECT_EQ(result.tilingData.powerTmpBufferSize, 0U);
    }
}

TEST_F(LpNormUpdateTilingTest, split_is_aligned_and_uses_multiple_cores_for_large_input)
{
    gert::StorageShape shape = {{1024, 1024}, {1024, 1024}};
    const auto result = RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 1U);
    EXPECT_LE(result.blockDim, 64U);
    EXPECT_EQ(result.tilingData.blockFactor % 64, 0);
    EXPECT_EQ(result.tilingData.ubFactor % 64, 0);
    EXPECT_GT(result.tilingData.ubFactor, 0);
}

TEST_F(LpNormUpdateTilingTest, shape_dtype_and_format_mismatch_are_rejected)
{
    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape badY = {{8, 1}, {8, 1}};
    EXPECT_EQ(RunTiling(x, badY, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(x, x, ge::DT_FLOAT16, ge::DT_FLOAT, 2, 0.0f).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(x, x, ge::DT_INT32, ge::DT_INT32, 2, 0.0f).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(x, x, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f, ge::FORMAT_NCHW, ge::FORMAT_NCHW).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(x, x, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f, ge::FORMAT_ND, ge::FORMAT_NCHW).status,
              ge::GRAPH_FAILED);
}

TEST_F(LpNormUpdateTilingTest, invalid_or_overflowing_concrete_shape_is_rejected)
{
    gert::StorageShape rankNine = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    EXPECT_EQ(RunTiling(rankNine, rankNine, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status, ge::GRAPH_FAILED);

    gert::StorageShape negative = {{2, -1}, {2, -1}};
    EXPECT_EQ(RunTiling(negative, negative, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status, ge::GRAPH_FAILED);

    const int64_t huge = std::numeric_limits<int64_t>::max() / 2 + 1;
    gert::StorageShape overflow = {{huge, 3}, {huge, 3}};
    EXPECT_EQ(RunTiling(overflow, overflow, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status, ge::GRAPH_FAILED);
}

TEST_F(LpNormUpdateTilingTest, logical_and_storage_shape_mismatch_is_rejected)
{
    gert::StorageShape inconsistentRank = {{8, 16}, {128}};
    EXPECT_EQ(RunTiling(inconsistentRank, inconsistentRank, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status,
              ge::GRAPH_FAILED);

    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape mismatchedLogicalY = {{4, 32}, {8, 16}};
    EXPECT_EQ(RunTiling(x, mismatchedLogicalY, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status, ge::GRAPH_FAILED);

    gert::StorageShape missingTensorStorage = {{128}, {}};
    EXPECT_EQ(RunTiling(missingTensorStorage, missingTensorStorage, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status,
              ge::GRAPH_FAILED);

    gert::StorageShape invalidScalarStorage = {{}, {2}};
    EXPECT_EQ(RunTiling(invalidScalarStorage, invalidScalarStorage, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status,
              ge::GRAPH_FAILED);

    gert::StorageShape validMaterializedScalar = {{}, {1}};
    EXPECT_EQ(RunTiling(validMaterializedScalar, validMaterializedScalar, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status,
              ge::GRAPH_SUCCESS);

    gert::StorageShape mismatchedStorageY = {{8, 16}, {4, 32}};
    EXPECT_EQ(RunTiling(x, mismatchedStorageY, ge::DT_FLOAT, ge::DT_FLOAT, 2, 0.0f).status, ge::GRAPH_FAILED);
}
