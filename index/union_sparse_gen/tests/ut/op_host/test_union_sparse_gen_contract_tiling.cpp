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
#include <limits>
#include <vector>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/union_sparse_gen_contract.h"
#include "../../../op_host/union_sparse_gen_tiling_validation.h"
#include "../../../op_kernel/arch22/union_sparse_gen_membership_plan.h"
#include "../../../op_kernel/union_sparse_gen_tiling_data.h"

namespace {
using namespace UnionSparseGenContract;

ge::graphStatus ReadSpecWithGeometry(int64_t groupAttr, int64_t logicalAttr, int64_t outputGroups,
                                     UnionSparseGenTilingValidation::TilingSpec& spec)
{
    gert::StorageShape idx = {{1, 8, 1}, {1, 8, 1}};
    gert::StorageShape count = {{1, 8}, {1, 8}};
    gert::StorageShape prefix = {{2}, {2}};
    gert::StorageShape used = {{1}, {1}};
    gert::StorageShape unionIdx = {{1, outputGroups, 8}, {1, outputGroups, 8}};
    gert::StorageShape unionCount = {{1, outputGroups}, {1, outputGroups}};
    gert::StorageShape mask = {{1, outputGroups, 32}, {1, outputGroups, 32}};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    fe::PlatFormInfos platform;
    platform.Init();
    int64_t compileInfo = 0;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("UnionSparseGen")
                      .NodeIoNum(6, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&idx, &count, &prefix, &prefix, &used, &used})
                      .OutputShapes({&unionIdx, &unionCount, &mask})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .NodeAttrs({{"block_shape", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 4})},
                                  {"union_size", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                  {"mask_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"totalq_union_num", Ops::NN::AnyValue::CreateFrom<int64_t>(groupAttr)},
                                  {"max_logical_blocks", Ops::NN::AnyValue::CreateFrom<int64_t>(logicalAttr)},
                                  {"max_q_seqlen", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"max_kv_seqlen", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"layout_sparse_pattern", Ops::NN::AnyValue::CreateFrom<int64_t>(4)},
                                  {"is_input_idx_sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"residual_block_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(context, nullptr);
    return UnionSparseGenTilingValidation::ReadTilingSpec(context, spec);
}

TEST(UnionSparseGenContract, TilingUsesLogicalBoundIndependentlyOfOutputCapacity)
{
    for (int64_t logical : {int64_t(1), int64_t(17), int64_t(std::numeric_limits<int32_t>::max())}) {
        UnionSparseGenTilingValidation::TilingSpec spec;
        ASSERT_EQ(ReadSpecWithGeometry(2, logical, 2, spec), ge::GRAPH_SUCCESS);
        EXPECT_EQ(spec.logicalBlocks, logical);
        EXPECT_EQ(spec.capacity, 8);
    }
}

TEST(UnionSparseGenContract, TilingRejectsInvalidLogicalBounds)
{
    for (int64_t logical : {int64_t(-2), int64_t(-1), int64_t(0), int64_t(std::numeric_limits<int32_t>::max()) + 1}) {
        UnionSparseGenTilingValidation::TilingSpec spec;
        EXPECT_NE(ReadSpecWithGeometry(-1, logical, 2, spec), ge::GRAPH_SUCCESS);
    }
}

TEST(UnionSparseGenContract, TilingOnlyIgnoresUnspecifiedGroupCount)
{
    for (int64_t groups : {int64_t(-1), int64_t(2)}) {
        UnionSparseGenTilingValidation::TilingSpec spec;
        ASSERT_EQ(ReadSpecWithGeometry(groups, 17, 2, spec), ge::GRAPH_SUCCESS);
        EXPECT_EQ(spec.groups, 2);
    }
    for (int64_t groups : {int64_t(-2), int64_t(0), int64_t(1), int64_t(3)}) {
        UnionSparseGenTilingValidation::TilingSpec spec;
        EXPECT_NE(ReadSpecWithGeometry(groups, 17, 2, spec), ge::GRAPH_SUCCESS);
    }
}

TEST(UnionSparseGenContract, PrefixAndFixedBatchGeometry)
{
    int64_t batch = -1;
    EXPECT_TRUE(LengthGeometry(32, 3, -1, -1, -1, -1, 5, batch));
    EXPECT_EQ(batch, 2);
    EXPECT_TRUE(LengthGeometry(32, -1, 2, -1, -1, -1, 5, batch));
    EXPECT_EQ(batch, 2);
    EXPECT_TRUE(LengthGeometry(0, -1, 0, -1, -1, -1, 5, batch));
    EXPECT_FALSE(LengthGeometry(32, -1, 0, -1, -1, -1, 5, batch));
    EXPECT_FALSE(LengthGeometry(31, -1, 2, -1, -1, -1, 5, batch));
    EXPECT_FALSE(LengthGeometry(32, -1, -1, -1, -1, -1, 5, batch));
    EXPECT_TRUE(SupportsMask(1));
    EXPECT_TRUE(SupportsMask(0));
    const int64_t shape[] = {1, 128};
    EXPECT_TRUE(SupportsBlockShape(shape, 2));
    EXPECT_FALSE(SupportsBlockShape(nullptr, 2));
    EXPECT_FALSE(SupportsBlockShape(shape, 1));
    EXPECT_FALSE(SupportsBlockShape(shape, 3));
    EXPECT_FALSE(SupportsMask(2));
    EXPECT_TRUE(SupportsSpec(1, 128, 8, 1, 4, true, 0));
    EXPECT_TRUE(SupportsSpec(1, 8, 8, 1, 4, true, 0));
    EXPECT_TRUE(SupportsSpec(1, 128, 8, 1, 4, false, 0));
    EXPECT_TRUE(Attributes(4));
    EXPECT_FALSE(Attributes(0));
}

TEST(UnionSparseGenContract, MetadataBudgetIncludesOnlyConsumedWindows)
{
    EXPECT_EQ(UnionSparseGenMetadataBytes(true, false, false), 2112);
    EXPECT_EQ(UnionSparseGenMetadataBytes(true, true, true), 2080);
    EXPECT_EQ(UnionSparseGenMetadataBytes(true, true, false), 2624);
    EXPECT_EQ(UnionSparseGenMetadataBytes(true, false, true), 1568);
    EXPECT_EQ(UnionSparseGenMetadataBytes(false, true, true), 1024);
    EXPECT_EQ(UnionSparseGenMetadataBytes(false, true, false), 1568);
    EXPECT_EQ(UnionSparseGenMetadataBudgetBytes(true, false, false), 2176);
    EXPECT_EQ(UnionSparseGenMetadataBudgetBytes(true, true, false), 2624);
    EXPECT_EQ(UnionSparseGenMetadataBudgetBytes(false, true, true), 2176);
    // Measured device reports 196352B, not the rounded 192KiB illustration.
    // The largest aligned resident K must still fit with only usedQ present.
    constexpr int64_t fixed = 16384 + 128 + 8192 + 65536 + 1024;
    const int64_t algorithm = (196352 - fixed - UnionSparseGenMetadataBudgetBytes(true, true, false)) / 32 * 32;
    EXPECT_EQ(algorithm, 102464);
    EXPECT_GE(algorithm, 8 * 664 * 16 + UnionSparseGenA2Plan::VectorScratchBytes(256));
}

TEST(UnionSparseGenContract, LengthModesAndMaxima)
{
    int64_t batch = -1;
    EXPECT_TRUE(LengthGeometry(32, 3, 2, -1, 2, -1, -1, batch));
    EXPECT_EQ(batch, 2);
    EXPECT_TRUE(LengthGeometry(32, -1, 2, -1, 2, 16, -1, batch));
    EXPECT_TRUE(LengthGeometry(32, -1, 2, -1, 2, -1, -1, batch));
    EXPECT_TRUE(LengthGeometry(32, -1, 2, -1, 2, 0, -1, batch));
    EXPECT_TRUE(LengthGeometry(32, -1, 2, -1, 2, 8, -1, batch));
    EXPECT_TRUE(LengthGeometry(32, 3, 2, -1, 2, -2, -1, batch));
    EXPECT_TRUE(LengthGeometry(32, 3, 2, -1, 2, -1, -2, batch));
    EXPECT_TRUE(LengthGeometry(0, -1, 0, -1, 0, 1, -1, batch));
}

TEST(UnionSparseGenContract, CapacityIncludesVirtualTail)
{
    int64_t capacity = 0;
    ASSERT_TRUE(Capacity(16, 8, 1024, 0, capacity));
    EXPECT_EQ(capacity, 128);
    EXPECT_TRUE(Capacity(16, 8, 1024, 1, capacity));
    ASSERT_TRUE(Capacity(512, 8, 33, 0, capacity));
    EXPECT_EQ(capacity, 33);
}

TEST(UnionSparseGenContract, CapacityRejectsInvalidAndOverflowingBounds)
{
    int64_t capacity = 0;
    const int64_t maximum = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(Capacity(maximum, 8, 128, 1, capacity));
    EXPECT_FALSE(Capacity(maximum / 8, 8, 128, 1, capacity));
    EXPECT_TRUE(Capacity(maximum / 8, 8, 128, 0, capacity));
    EXPECT_FALSE(Capacity(maximum / 8 + 1, 8, 128, 0, capacity));
    EXPECT_FALSE(Capacity(16, 8, int64_t(std::numeric_limits<int32_t>::max()) + 1, 0, capacity));
    EXPECT_FALSE(Capacity(0, 8, 128, 0, capacity));
    EXPECT_FALSE(Capacity(16, 4, 128, 0, capacity));
    EXPECT_FALSE(Capacity(16, 8, 128, 2, capacity));
}

TEST(UnionSparseGenContract, ByteExtentsAreCheckedBeforeMultiplication)
{
    const int64_t maximum = std::numeric_limits<int64_t>::max();
    EXPECT_TRUE(OutputFits(2, 0, 128, 128));
    EXPECT_TRUE(InputFits(2, 45, 513));
    EXPECT_FALSE(InputFits(2, maximum / 4, 2));
    EXPECT_TRUE(OutputFits(1, maximum / 4, 1, 1));
    EXPECT_FALSE(OutputFits(1, maximum / 4 + 1, 1, 1));
    EXPECT_FALSE(OutputFits(1, 1, maximum / 4, 128));
    EXPECT_FALSE(OutputFits(1, -1, 128, 4));
}
TEST(UnionSparseGenA2Plan, FullSortBudgetIncludesRoundedRowsAndScratch)
{
    using namespace UnionSparseGenA2Plan;
    // Tail changes K512 from 512 to544 padded records per query.
    EXPECT_EQ(MembershipSortStride(512, 0), 512);
    EXPECT_EQ(MembershipSortStride(512, 1), 544);
    constexpr int64_t exact = 8 * 544 * 16 + kMembershipSortScratchBytes;
    EXPECT_TRUE(MembershipSortFits(512, 8, 1, exact));
    EXPECT_FALSE(MembershipSortFits(512, 8, 1, exact - 1));
    EXPECT_TRUE(MembershipSortFits(513, 8, 0, exact));
}

TEST(UnionSparseGenA2Plan, SortRepeatLimitIsCheckedBeforeExtremeStrideArithmetic)
{
    using namespace UnionSparseGenA2Plan;
    const int64_t maximum = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(MembershipSortFits(maximum, 8, 1, maximum));
    EXPECT_FALSE(MembershipSortFits(maximum / 8, 8, 0, maximum));
    EXPECT_FALSE(MembershipSortFits(1024, 8, 1, maximum));
    EXPECT_FALSE(MembershipSortFits(224, 32, 1, maximum));
    EXPECT_TRUE(MembershipSortFits(224, 32, 0, maximum));
    EXPECT_TRUE(MembershipSortFits(480, 16, 0, maximum));
    EXPECT_FALSE(MembershipSortFits(480, 16, 1, maximum));
    EXPECT_FALSE(MembershipSortFits(512, 0, 0, maximum));
}
} // namespace
