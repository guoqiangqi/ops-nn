/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include <gtest/gtest.h>

#include "../../../op_host/op_tiling/arch31/matmul_v3_tiling.h"
#include "../../../op_host/op_tiling/matmul_v3_compile_info.h"
#include "../../../op_kernel/mat_mul_v3_tiling_data.h"
#include "platform/platform_infos_def.h"
#include "securec.h"
#include "tiling_context_faker.h"

namespace {

struct MatmulShape {
    int64_t m;
    int64_t k;
    int64_t n;
    bool transB = false;
    bool hasBias = false;
};

class MatMulV3Arch31HostTiling : public testing::Test {
protected:
    void SetUp() override { ASSERT_TRUE(platformInfo_.Init()); }

    gert::KernelRunContextHolder MakeContext(const MatmulShape& shape, const void* tilingData,
                                             gert::ContinuousVector* workspace);
    void ExpectTiling(const MatmulShape& shape, MatmulTilingData& plan);

private:
    fe::PlatFormInfos platformInfo_;
    optiling::MatmulV3CompileInfo compileInfo_{};
};

gert::KernelRunContextHolder MatMulV3Arch31HostTiling::MakeContext(const MatmulShape& shape, const void* tilingData,
                                                                   gert::ContinuousVector* workspace)
{
    gert::Shape a{shape.m, shape.k};
    gert::Shape b = shape.transB ? gert::Shape{shape.n, shape.k} : gert::Shape{shape.k, shape.n};
    gert::Shape bias{shape.n};
    gert::Shape y{shape.m, shape.n};
    std::vector<gert::Shape*> inputs{&a, &b};
    if (shape.hasBias) {
        inputs.push_back(&bias);
    }

    gert::TilingContextFaker faker;
    faker.SetOpType("MatMulV3")
        .NodeIoNum(3, 1)
        .IrInstanceNum({1U, 1U, shape.hasBias ? 1U : 0U})
        .InputShapes(inputs)
        .OutputShapes({&y})
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(shape.transB)},
                    {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compileInfo_)
        .PlatformInfo(&platformInfo_)
        .DeterministicInfo(int32_t{0})
        .TilingData(tilingData)
        .Workspace(workspace);
    if (shape.hasBias) {
        faker.NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    return faker.Build();
}

void MatMulV3Arch31HostTiling::ExpectTiling(const MatmulShape& shape, MatmulTilingData& plan)
{
    auto tiling = gert::TilingData::CreateCap(sizeof(plan));
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(tiling, nullptr);
    ASSERT_NE(workspace, nullptr);
    auto holder = MakeContext(shape, tiling.get(), reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(optiling::MatmulV3Arch31Tiling(context), ge::GRAPH_SUCCESS);
    const auto* raw = context->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    ASSERT_EQ(raw->GetDataSize(), sizeof(plan));
    ASSERT_EQ(memcpy_s(&plan, sizeof(plan), raw->GetData(), raw->GetDataSize()), EOK);
    EXPECT_EQ(plan.matmulTiling.M, shape.m);
    EXPECT_EQ(plan.matmulTiling.N, shape.n);
    EXPECT_EQ(plan.matmulTiling.Ka, shape.k);
    EXPECT_EQ(plan.matmulTiling.Kb, shape.k);
    EXPECT_EQ(plan.matmulTiling.isBias, shape.hasBias ? 1 : 0);
    EXPECT_EQ(plan.matmulRunInfo.transB, shape.transB ? 1U : 0U);
    EXPECT_EQ(context->GetBlockDim(), 1U);
    EXPECT_EQ(context->GetTilingKey(), 0U);
    const auto* sizes = context->GetWorkspaceSizes(1);
    ASSERT_NE(sizes, nullptr);
    EXPECT_EQ(sizes[0], 32U);
}

TEST_F(MatMulV3Arch31HostTiling, UsesSmallAndMediumBaseTiles)
{
    MatmulTilingData plan{};
    ASSERT_NO_FATAL_FAILURE(ExpectTiling({32, 32, 64}, plan));
    EXPECT_EQ(plan.matmulTiling.baseM, 32);
    EXPECT_EQ(plan.matmulTiling.baseN, 64);
    EXPECT_EQ(plan.matmulTiling.baseK, 32);
    EXPECT_EQ(plan.matmulTiling.depthA1, 2);
    EXPECT_EQ(plan.matmulTiling.depthB1, 2);
    EXPECT_EQ(plan.matmulTiling.dbL0A, 2);
    EXPECT_EQ(plan.matmulTiling.dbL0B, 2);
}

TEST_F(MatMulV3Arch31HostTiling, ChangesBaseNAtWideRowThreshold)
{
    constexpr int64_t kWideRowThreshold = 65535;
    MatmulTilingData plan{};
    ASSERT_NO_FATAL_FAILURE(ExpectTiling({32, 64, kWideRowThreshold - 1}, plan));
    EXPECT_EQ(plan.matmulTiling.baseN, 64);
    ASSERT_NO_FATAL_FAILURE(ExpectTiling({32, 64, kWideRowThreshold}, plan));
    EXPECT_EQ(plan.matmulTiling.baseM, 32);
    EXPECT_EQ(plan.matmulTiling.baseN, 128);
    EXPECT_EQ(plan.matmulTiling.baseK, 64);
    EXPECT_EQ(plan.matmulTiling.singleCoreN, 32768);
}

TEST_F(MatMulV3Arch31HostTiling, LoadsFullKForSupportedLargeTiles)
{
    for (const int32_t k : {256, 512}) {
        SCOPED_TRACE(k);
        MatmulTilingData plan{};
        ASSERT_NO_FATAL_FAILURE(ExpectTiling({128, k, 128}, plan));
        EXPECT_EQ(plan.matmulTiling.baseM, 128);
        EXPECT_EQ(plan.matmulTiling.baseN, 128);
        ASSERT_EQ(plan.matmulTiling.baseK, 64);
        const int32_t fullKSteps = k / plan.matmulTiling.baseK;
        EXPECT_EQ(plan.matmulTiling.stepKa, fullKSteps);
        EXPECT_EQ(plan.matmulTiling.stepKb, fullKSteps);
        EXPECT_EQ(plan.matmulTiling.depthA1, 2 * fullKSteps);
        EXPECT_EQ(plan.matmulTiling.depthB1, 2 * fullKSteps);
    }
}

TEST_F(MatMulV3Arch31HostTiling, UsesBiasColumnTilesWithTransposedB)
{
    MatmulTilingData plan{};
    ASSERT_NO_FATAL_FAILURE(ExpectTiling({128, 256, 192, true, true}, plan));
    EXPECT_EQ(plan.matmulTiling.singleCoreN, 16);
    EXPECT_EQ(plan.matmulTiling.stepKa, 1);
    EXPECT_EQ(plan.matmulTiling.stepKb, 1);
}

TEST_F(MatMulV3Arch31HostTiling, RejectsInsufficientRawTilingCapacity)
{
    auto tiling = gert::TilingData::CreateCap(sizeof(MatmulTilingData) - 1);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(tiling, nullptr);
    ASSERT_NE(workspace, nullptr);
    auto holder = MakeContext({32, 32, 64}, tiling.get(), reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(optiling::MatmulV3Arch31Tiling(context), ge::GRAPH_FAILED);
    const auto* raw = context->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    EXPECT_EQ(raw->GetDataSize(), 0U);
}

} // namespace
