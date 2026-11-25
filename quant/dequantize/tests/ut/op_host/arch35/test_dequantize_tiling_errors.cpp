/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../../op_host/arch35/dequantize_tiling_arch35.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"

// dequantize tiling 错误码整改回归：合法场景成功且无上报；各失败分支唯一正式首报。
TEST(DequantizeErrorCodes, TilingReportsSpecificErrorOnce)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Dequantize");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    // scenario: 0=合法 1=mode不支持 2=tiling容量不足(GetTilingData为空) 3=compileInfo为空
    const char* codes[] = {"", "EZ0026", "EZ1008", "EZ1008"};
    for (int scenario = 0; scenario < 4; ++scenario) {
        SCOPED_TRACE(scenario);
        gert::StorageShape xShape = {{128}, {128}};
        gert::StorageShape rangeShape = {{1}, {1}};
        gert::StorageShape outShape = {{128}, {128}};
        gert::TilingContextFaker builder;
        builder.SetOpType("Dequantize")
            .NodeIoNum(3, 1)
            .IrInstanceNum({1, 1, 1}, {1})
            .InputShapes({&xShape, &rangeShape, &rangeShape})
            .OutputShapes({&outShape});
        builder.NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.Attr("mode", scenario == 1 ? ge::AscendString("BAD") : ge::AscendString("MIN_COMBINED"));
        fe::PlatFormInfos platform;
        ASSERT_TRUE(platform.Init());
        std::map<std::string, std::string> soc{{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
        std::map<std::string, std::string> spec{{"ub_size", "262144"}};
        platform.SetPlatformRes("SoCInfo", soc);
        platform.SetPlatformRes("AICoreSpec", spec);
        platform.SetCoreNumByCoreType("AICore");
        auto data = gert::TilingData::CreateCap(scenario == 2 ? 1 : 4096);
        auto workspace = gert::ContinuousVector::Create<size_t>(1);
        optiling::DequantizeCompileInfo compileInfo = {64, 262144};
        auto holder = builder.CompileInfo(scenario == 3 ? nullptr : &compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platform))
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
