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
#include "base/err_mgr.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/index_check_tiling.h"

class IndexCheckTiling : public testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
        (void)error_message::GetErrMgrErrorMessage();
    }

    void ExpectSingleError(const std::string& code, const std::vector<std::string>& fields)
    {
        auto errors = error_message::GetErrMgrRawErrorMessages();
        auto formatted = error_message::GetErrMgrErrorMessage();
        ASSERT_EQ(errors.size(), 1U) << (formatted ? formatted.get() : "");
        ASSERT_NE(errors[0].error_id, nullptr);
        EXPECT_EQ(std::string(errors[0].error_id.get()), code);
        ASSERT_NE(errors[0].error_message, nullptr);
        const std::string message(errors[0].error_message.get());
        for (const auto& field : fields) {
            EXPECT_NE(message.find(field), std::string::npos) << message;
        }
    }
};

TEST_F(IndexCheckTiling, reports_parameter_and_platform_errors)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexCheck");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    struct Scenario {
        uint32_t count;
        ge::DataType dtype;
        int64_t boundsSize;
        gert::Shape indexShape;
        uint64_t ubSize;
        std::string code;
        std::vector<std::string> fields;
    };
    const std::vector<Scenario> scenarios = {
        {0, ge::DT_INT32, 0, {4}, 196608, "EZ0037", {"indices_list", "count=0", "[1, 8]"}},
        {9, ge::DT_INT32, 9, {4}, 196608, "EZ0037", {"indices_list", "count=9", "[1, 8]"}},
        {1, ge::DT_FLOAT16, 1, {4}, 196608, "EZ0019", {"indices_list", "DT_FLOAT16", "DT_INT32", "DT_INT64"}},
        {1, ge::DT_INT32, 2, {4}, 196608, "EZ0008", {"bounds", "[2]", "[1]"}},
        {1, ge::DT_INT32, 1, {1, 1, 1, 1, 1, 1, 1, 1, 1}, 196608, "EZ0012", {"indices_list[0]", "9", "8"}},
        {1, ge::DT_INT32, 1, {4}, 0, "EZ1008", {"IndexCheck", "UB bytes", "actual=0"}},
    };
    for (const auto& scenario : scenarios) {
        SCOPED_TRACE(scenario.code);
        optiling::IndexCheckCompileInfo compileInfo;
        compileInfo.totalCoreNum = 48;
        compileInfo.ubSizePlatform = scenario.ubSize;
        gert::StorageShape boundsShape({scenario.boundsSize}, {scenario.boundsSize});
        gert::StorageShape indexShape;
        indexShape.MutableOriginShape() = scenario.indexShape;
        indexShape.MutableStorageShape() = scenario.indexShape;
        std::vector<gert::StorageShape*> shapes = {&boundsShape};
        shapes.insert(shapes.end(), scenario.count, &indexShape);
        auto tilingData = gert::TilingData::CreateCap(4096);
        auto workspace = gert::ContinuousVector::Create<size_t>(1);
        fe::PlatFormInfos platform;
        ASSERT_TRUE(platform.Init());
        auto faker = gert::TilingContextFaker();
        faker
            .SetOpType("IndexCheck")
            // The context builder requires an output; IndexCheck does not consume it.
            .NodeIoNum(2, 1)
            .IrInstanceNum({1, scenario.count})
            .InputShapes(shapes)
            .OutputShapes({&indexShape})
            .CompileInfo(&compileInfo)
            .PlatformInfo(&platform)
            .TilingData(tilingData.get())
            .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
            .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
        if (scenario.count != 0) {
            faker.NodeInputTd(1, scenario.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        auto holder = faker.Build();
        ASSERT_NE(holder.GetContext<gert::TilingContext>(), nullptr);
        (void)error_message::GetErrMgrErrorMessage();
        EXPECT_EQ(impl->tiling(holder.GetContext<gert::TilingContext>()), ge::GRAPH_FAILED);
        ExpectSingleError(scenario.code, scenario.fields);
    }
}

TEST_F(IndexCheckTiling, reports_missing_context)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexCheck");
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->tiling(nullptr), ge::GRAPH_FAILED);
    ExpectSingleError("EZ0004", {"IndexCheck", "context"});
}
