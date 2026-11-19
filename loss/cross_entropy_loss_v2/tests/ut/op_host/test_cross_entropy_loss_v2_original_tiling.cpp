/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../../cross_entropy_loss/op_kernel/arch35/cross_entropy_loss_tiling_data.h"
namespace {
void Compare(int64_t rows, int64_t columns)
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

    auto newHolder = gert::TilingContextFaker()
                         .SetOpType("CrossEntropyLossV2")
                         .NodeIoNum(2, 2)
                         .IrInstanceNum({1, 1})
                         .InputShapes({&input, &target})
                         .OutputShapes({&target, &target})
                         .CompileInfo(&compileInfo)
                         .PlatformInfo(reinterpret_cast<char*>(&platform))
                         .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeAttrs({{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                         .TilingData(rawData.get())
                         .Workspace(ws)
                         .Build();
    auto* ctx = newHolder.GetContext<gert::TilingContext>();
    auto* current = gert::OpImplRegistry::GetInstance().GetOpImpl("CrossEntropyLossV2");
    ASSERT_NE(current, nullptr);
    ASSERT_EQ(current->tiling(ctx), ge::GRAPH_SUCCESS);
    const auto actual = *ctx->GetTilingData<CrossEntropyLossRegBaseTilingData>();
    const auto schedule = ctx->GetTilingKey();
    auto oldRaw = gert::TilingData::CreateCap(4096);
    auto oldHolder = gert::TilingContextFaker()
                         .SetOpType("CrossEntropyLoss")
                         .NodeIoNum(2, 4)
                         .IrInstanceNum({1, 1, 0})
                         .InputShapes({&input, &target})
                         .OutputShapes({&target, &input, &target, &target})
                         .CompileInfo(&compileInfo)
                         .PlatformInfo(reinterpret_cast<char*>(&platform))
                         .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")},
                                     {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)},
                                     {"label_smoothing", Ops::NN::AnyValue::CreateFrom<float>(0.0f)},
                                     {"lse_square_scale_for_zloss", Ops::NN::AnyValue::CreateFrom<float>(0.0f)},
                                     {"return_zloss", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                         .TilingData(oldRaw.get())
                         .Workspace(ws)
                         .Build();
    auto* oldCtx = oldHolder.GetContext<gert::TilingContext>();
    auto* legacy = gert::OpImplRegistry::GetInstance().GetOpImpl("CrossEntropyLoss");
    ASSERT_NE(legacy, nullptr);
    ASSERT_EQ(legacy->tiling(oldCtx), ge::GRAPH_SUCCESS);
    const auto& expected = *oldCtx->GetTilingData<CrossEntropyLossRegBaseTilingData>();
    EXPECT_EQ(schedule, oldCtx->GetTilingKey());
    EXPECT_EQ(actual.realCoreNum, expected.realCoreNum);
    EXPECT_EQ(actual.frontCoreNum, expected.frontCoreNum);
    EXPECT_EQ(actual.frontCoreNSize, expected.frontCoreNSize);
    EXPECT_EQ(actual.onceNSize, expected.onceNSize);
    EXPECT_EQ(actual.nLoopTimesB, expected.nLoopTimesB);
    EXPECT_EQ(actual.nLoopTimesT, expected.nLoopTimesT);
    EXPECT_EQ(actual.nTailNumB, expected.nTailNumB);
    EXPECT_EQ(actual.nTailNumT, expected.nTailNumT);
    EXPECT_EQ(actual.cOnceNum, expected.cOnceNum);
    EXPECT_EQ(actual.C, expected.C);
    // Big-C does not consume db; the original tiler leaves that field uninitialized.
    if (schedule == 2)
        EXPECT_EQ(actual.db, expected.db);
    if (schedule == 0) {
        EXPECT_EQ(actual.onceNSizeT, expected.onceNSizeT);
        EXPECT_EQ(actual.cLoopTimes, expected.cLoopTimes);
        EXPECT_EQ(actual.cOnceNumTail, expected.cOnceNumTail);
        EXPECT_EQ(actual.kTimes, expected.kTimes);
        EXPECT_EQ(actual.kTimesTail, expected.kTimesTail);
        EXPECT_EQ(actual.cacheStart, expected.cacheStart);
    }
}
} // namespace
TEST(CrossEntropyLossV2Tiling, MatchesOriginalActiveParameters)
{
    if (gert::OpImplRegistry::GetInstance().GetOpImpl("CrossEntropyLoss") == nullptr)
        GTEST_SKIP() << "include cross_entropy_loss in --ops for the original tiling comparison";
    Compare(65, 1024);
    Compare(65, 32769);
    Compare(512, 155648);
}
