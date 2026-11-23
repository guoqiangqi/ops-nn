/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"

// experimental 树 tiling 错误码整改回归：合法场景成功且无上报；各失败分支唯一正式首报。
TEST(ApplyProximalGradientDescentExperimentalErrorCodes, TilingReportsSpecificErrorOnce)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyProximalGradientDescent");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    // scenario: 0=合法 1=平台信息空 2=coreNum为0 3=ubSize为0 4=var/delta/varOut尺寸不一致 5=dtype不支持
    // 6=tiling容量不足(GetTilingData为空)
    const char* codes[] = {"", "EZ1008", "EZ0026", "EZ0026", "EZ0010", "EZ0020", "EZ1008"};
    for (int scenario = 0; scenario < 7; ++scenario) {
        SCOPED_TRACE(scenario);
        gert::StorageShape state = {{16}, {16}};
        gert::StorageShape different = {{8}, {8}};
        gert::TilingContextFaker builder;
        builder.SetOpType("ApplyProximalGradientDescent")
            .NodeIoNum(5, 1)
            .IrInstanceNum({1, 1, 1, 1, 1})
            .InputShapes({&state, &state, &state, &state, scenario == 4 ? &different : &state})
            .OutputShapes({&state});
        const auto dtype = scenario == 5 ? ge::DT_INT32 : ge::DT_FLOAT;
        for (size_t i = 0; i < 5; ++i) {
            builder.NodeInputTd(i, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        builder.NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        fe::PlatFormInfos platform;
        ASSERT_TRUE(platform.Init());
        std::map<std::string, std::string> soc{{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
        std::map<std::string, std::string> spec{{"ub_size", scenario == 3 ? "0" : "245760"}};
        if (scenario == 2) {
            soc["ai_core_cnt"] = "0";
        }
        platform.SetPlatformRes("SoCInfo", soc);
        platform.SetPlatformRes("AICoreSpec", spec);
        platform.SetCoreNumByCoreType("AICore");
        auto data = gert::TilingData::CreateCap(scenario == 6 ? 1 : 4096);
        auto workspace = gert::ContinuousVector::Create<size_t>(1);
        uint64_t compileInfo = 0;
        auto holder = builder.CompileInfo(&compileInfo)
                          .PlatformInfo(scenario == 1 ? nullptr : reinterpret_cast<char*>(&platform))
                          .TilingData(data.get())
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                          .Build();
        auto* context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        manager.GetRawErrorMessages();
        const auto status = impl->tiling(context);
        const auto errors = manager.GetRawErrorMessages();
        if (scenario == 0) {
            EXPECT_EQ(status, ge::GRAPH_SUCCESS);
            EXPECT_TRUE(errors.empty());
        } else {
            EXPECT_EQ(status, ge::GRAPH_FAILED);
            ASSERT_EQ(errors.size(), 1U);
            EXPECT_EQ(errors[0].error_id, codes[scenario]);
        }
    }
}
