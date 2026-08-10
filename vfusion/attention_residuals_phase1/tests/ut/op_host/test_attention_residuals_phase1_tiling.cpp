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
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "../../../op_kernel/arch35/attention_residuals_phase1_tiling_data.h"

namespace {
constexpr size_t TILING_CAPACITY = 4096;

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    AttentionResidualsPhase1TilingData data{};
    uint64_t blockDim = 0;
};

struct CompileInfoStub {
    uint32_t aivCoreNum = 64;
    uint64_t ubSize = 245760;
};

TilingResult RunTiling(gert::StorageShape blockResidual, gert::StorageShape effectiveQuery,
                       ge::DataType blockResidualDtype = ge::DT_FLOAT)
{
    TilingResult result;
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AttentionResidualsPhase1");
    if (impl == nullptr || impl->tiling == nullptr) {
        return result;
    }

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    CompileInfoStub compileInfo;

    gert::StorageShape validBlocks = {{1}, {1}};
    gert::StorageShape m = {{24, 2}, {24, 2}};
    gert::StorageShape o = {{24, 2, 7168}, {24, 2, 7168}};
    gert::StorageShape l = {{24, 2}, {24, 2}};
    auto tilingData = gert::TilingData::CreateCap(TILING_CAPACITY);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(TILING_CAPACITY);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    float epsilon = 1.0e-6F;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AttentionResidualsPhase1")
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&blockResidual, &effectiveQuery, &validBlocks})
                      .OutputShapes({&m, &o, &l})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, blockResidualDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilon)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    result.status = impl->tiling(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.data = *reinterpret_cast<const AttentionResidualsPhase1TilingData*>(
            context->GetRawTilingData()->GetData());
        result.blockDim = context->GetBlockDim();
    }
    return result;
}
} // namespace

TEST(AttentionResidualsPhase1Tiling, SplitsByTokenSlotWorkUnit)
{
    gert::StorageShape blockResidual = {{2, 8, 7168}, {2, 8, 7168}};
    gert::StorageShape effectiveQuery = {{24, 7168}, {24, 7168}};
    auto result = RunTiling(blockResidual, effectiveQuery);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.usedCoreNum, 6U);
    EXPECT_EQ(result.data.workUnitsPerCore, 8U);
    EXPECT_EQ(result.data.lastCoreWorkUnits, 8U);
    EXPECT_EQ(result.blockDim, 6U);
    EXPECT_GT(result.data.baseD, 0U);
}

TEST(AttentionResidualsPhase1Tiling, RejectsMismatchedHiddenDimension)
{
    gert::StorageShape blockResidual = {{2, 8, 7168}, {2, 8, 7168}};
    gert::StorageShape effectiveQuery = {{24, 4096}, {24, 4096}};
    EXPECT_EQ(RunTiling(blockResidual, effectiveQuery).status, ge::GRAPH_FAILED);
}

TEST(AttentionResidualsPhase1Tiling, RejectsUnsupportedInputType)
{
    gert::StorageShape blockResidual = {{2, 8, 7168}, {2, 8, 7168}};
    gert::StorageShape effectiveQuery = {{24, 7168}, {24, 7168}};
    EXPECT_EQ(RunTiling(blockResidual, effectiveQuery, ge::DT_FLOAT16).status, ge::GRAPH_FAILED);
}

TEST(AttentionResidualsPhase1Tiling, RejectsOverflowingTensorSize)
{
    gert::StorageShape blockResidual = {
        {std::numeric_limits<int64_t>::max(), 8, 2}, {std::numeric_limits<int64_t>::max(), 8, 2}};
    gert::StorageShape effectiveQuery = {{2, 2}, {2, 2}};
    EXPECT_EQ(RunTiling(blockResidual, effectiveQuery).status, ge::GRAPH_FAILED);
}
