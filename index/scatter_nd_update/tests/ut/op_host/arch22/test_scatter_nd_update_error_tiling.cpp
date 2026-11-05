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
#include <map>
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch22/scatter_nd_update_tiling.h"

namespace {
void ExpectTilingFailure()
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_NE(errors[0].error_message.find("tiling execution failed"), std::string::npos);
    EXPECT_NE(errors[0].error_message.find("Preserve the execution logs"), std::string::npos);
    for (const auto* internal : {"compileInfo", "platformInfo", "vectorCoreNum", "ubSize"}) {
        EXPECT_EQ(errors[0].error_message.find(internal), std::string::npos);
    }
}
} // namespace

TEST(ScatterNdUpdateArch22Error, ParseInternalFailures)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    // Missing compile info, missing platform, zero cores, and zero UB are internal execution failures.
    for (int scenario = 0; scenario < 4; ++scenario) {
        SCOPED_TRACE(scenario);
        optiling::ScatterNdUpdateArch22CompileInfo compileInfo;
        fe::PlatFormInfos platform;
        platform.Init();
        std::map<std::string, std::string> socInfo = {
            {"ai_core_cnt", scenario == 2 ? "0" : "32"},
            {"vector_core_cnt", scenario == 2 ? "0" : "64"}};
        std::map<std::string, std::string> spec = {{"ub_size", scenario == 3 ? "0" : "196608"}};
        platform.SetPlatformRes("SoCInfo", socInfo);
        platform.SetPlatformRes("AICoreSpec", spec);
        platform.SetCoreNumByCoreType("AICore");
        auto holder = gert::KernelRunContextFaker()
                          .KernelIONum(3, 1)
                          .SetOpType("ScatterNdUpdate")
                          .Inputs({const_cast<char*>("{}"), &platform})
                          .Outputs({&compileInfo})
                          .Build();
        auto* context = holder.GetContext<gert::KernelContext>();
        ASSERT_NE(context, nullptr);
        if (scenario == 0) {
            context->GetOutput(0)->Set(nullptr, nullptr);
        } else if (scenario == 1) {
            const_cast<gert::Chain*>(context->GetInput(1))->Set(nullptr, nullptr);
        }
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
        EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_FAILED);
        if (scenario == 2) {
            EXPECT_EQ(compileInfo.vectorCoreNum, 0U);
        } else if (scenario == 3) {
            EXPECT_GT(compileInfo.vectorCoreNum, 0U);
            EXPECT_EQ(compileInfo.ubSize, 0U);
        }
        ExpectTilingFailure();
    }
}

TEST(ScatterNdUpdateArch22Error, InitPreservesSingleRootError)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    gert::StorageShape var({4, 2}, {4, 2});
    gert::StorageShape indices({1, 1}, {1, 1});
    gert::StorageShape updates({1, 2}, {1, 2});
    optiling::ScatterNdUpdateArch22CompileInfo compileInfo;
    fe::PlatFormInfos platform;
    platform.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterNdUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&var, &indices, &updates})
                      .OutputShapes({&var})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* kernel = reinterpret_cast<gert::KernelContext*>(context);
    const_cast<gert::Chain*>(kernel->GetInput(4))->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetCompileInfo(), nullptr);
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    ExpectTilingFailure();
}
