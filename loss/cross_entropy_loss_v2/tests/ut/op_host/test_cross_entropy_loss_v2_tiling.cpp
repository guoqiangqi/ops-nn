/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../../cross_entropy_loss/op_kernel/arch35/cross_entropy_loss_tiling_data.h"

namespace {
void CheckTiling(int64_t rows, int64_t columns, uint64_t expectedSchedule, ge::DataType lossType = ge::DT_BF16,
                 ge::graphStatus expected = ge::GRAPH_SUCCESS)
{
    fe::PlatFormInfos platform;
    std::map<std::string, std::string> soc, core, instructions;
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64,"socVersion":"Ascend950"}})", soc, core,
                     instructions, version);
    platform.Init();
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", core);
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", instructions);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    gert::StorageShape input = {{rows, columns}, {rows, columns}}, target = {{rows}, {rows}};

    auto rawData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    struct CompileInfo {};
    CompileInfo compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("CrossEntropyLossV2")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input, &target})
                      .OutputShapes({&target, &target})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, lossType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .TilingData(rawData.get())
                      .Workspace(ws)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* implementation = gert::OpImplRegistry::GetInstance().GetOpImpl("CrossEntropyLossV2");
    ASSERT_NE(implementation, nullptr);
    ASSERT_EQ(implementation->tiling(context), expected);
    if (expected != ge::GRAPH_SUCCESS)
        return;
    const auto* data = context->GetTilingData<CrossEntropyLossRegBaseTilingData>();
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->realCoreNum * data->frontCoreNSize + data->frontCoreNum, rows);
    EXPECT_EQ(data->C, columns);
    if (rows > 0) {
        EXPECT_GT(data->cOnceNum, 0);
        EXPECT_EQ(data->cOnceNum % 16, 0);
        EXPECT_EQ(context->GetTilingKey(), expectedSchedule);
    } else {
        EXPECT_EQ(context->GetTilingKey(), 1U);
    }
    EXPECT_EQ(data->ignoreIndex, -100);
}
} // namespace
TEST(CrossEntropyLossV2Tiling, PackedShapeAndTails)
{
    CheckTiling(512, 155648, 0);
    CheckTiling(3, 7, 2);
    CheckTiling(65, 16385, 0);
    CheckTiling(0, 7, 1);
}

TEST(CrossEntropyLossV2Tiling, RejectsLossDtypeMismatch) { CheckTiling(3, 7, 2, ge::DT_FLOAT, ge::GRAPH_FAILED); }
