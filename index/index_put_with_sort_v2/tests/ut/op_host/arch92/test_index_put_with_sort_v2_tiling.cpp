/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "any_value.h"
#include "../../../../op_kernel/arch35/index_put_with_sort_v2_struct.h"

namespace {
struct SortTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t key = 0;
    uint32_t blockDim = 0;
    IndexPutWithSortV2SimdTilingData simdData{};
};

SortTilingResult RunSortTiling(uint32_t arch, bool leadingUnitDim, int64_t tailSize, int64_t indexCount)
{
    std::vector<int64_t> mask = leadingUnitDim ? std::vector<int64_t>{0, 1, 0} : std::vector<int64_t>{1, 0};
    gert::StorageShape self = leadingUnitDim ? gert::StorageShape{{1, 2048, tailSize}, {1, 2048, tailSize}} :
                                               gert::StorageShape{{2048, tailSize}, {2048, tailSize}};
    gert::StorageShape index{{indexCount}, {indexCount}};
    gert::StorageShape values = leadingUnitDim ?
                                    gert::StorageShape{{1, indexCount, tailSize}, {1, indexCount, tailSize}} :
                                    gert::StorageShape{{indexCount, tailSize}, {indexCount, tailSize}};
    fe::PlatFormInfos platform;
    platform.Init();
    std::map<std::string, std::string> soc = {
        {"ai_core_cnt", "64"}, {"vector_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> spec = {{"ub_size", "245760"}};
    std::map<std::string, std::string> version = {{"NpuArch", std::to_string(arch)}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    auto tiling = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(8);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    struct CompileInfo {
    } compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("IndexPutWithSortV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&self, &index, &index, &values})
                      .OutputShapes({&self})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"indexed_sizes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(mask)},
                                  {"accumulate", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .TilingData(tiling.get())
                      .Workspace(workspace)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexPutWithSortV2");
    if (context == nullptr || impl == nullptr || impl->tiling == nullptr) {
        return {};
    }
    SortTilingResult result;
    result.status = impl->tiling(context);
    result.key = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    if (result.status == ge::GRAPH_SUCCESS && (result.key & 16UL) != 0) {
        result.simdData = *reinterpret_cast<const IndexPutWithSortV2SimdTilingData*>(
            context->GetRawTilingData()->GetData());
    }
    return result;
}
} // namespace

TEST(IndexPutWithSortV2Arch92, ContiguousWideRowsUseSimdOnBothA6Variants)
{
    for (uint32_t arch : {9201U, 9202U}) {
        auto result = RunSortTiling(arch, false, 4096, 1024);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_NE(result.key & 16UL, 0U);
        EXPECT_GT(result.blockDim, 0U);
    }
}

TEST(IndexPutWithSortV2Arch92, LeadingUnitDimensionUsesMainlineSimdRoute)
{
    for (uint32_t arch : {3510U, 9201U, 9202U}) {
        auto result = RunSortTiling(arch, true, 4096, 1024);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_NE(result.key & 16UL, 0U);
    }
}

TEST(IndexPutWithSortV2Arch92, SingleIndexUsesMainlineSimtRoute)
{
    for (uint32_t arch : {3510U, 9201U, 9202U}) {
        auto result = RunSortTiling(arch, false, 4096, 1);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key & 16UL, 0U);
    }
}

TEST(IndexPutWithSortV2Arch92, SmallTailUsesSimtOnBothA6Variants)
{
    for (uint32_t arch : {9201U, 9202U}) {
        auto result = RunSortTiling(arch, false, 32, 1024);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key & 16UL, 0U);
    }
}

TEST(IndexPutWithSortV2Arch92, SingleColumnCoreUsesActualTailLength)
{
    for (uint32_t arch : {3510U, 9201U, 9202U}) {
        auto result = RunSortTiling(arch, false, 65, 1024);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_NE(result.key & 16UL, 0U);
        EXPECT_EQ(result.simdData.colUseCoreNum, 1);
        EXPECT_EQ(result.simdData.colTailBlockFactor, 65);
    }
}
