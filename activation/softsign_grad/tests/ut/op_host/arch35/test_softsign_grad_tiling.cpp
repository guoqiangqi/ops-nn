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
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"

namespace {
struct InvalidInput {
    gert::StorageShape gradients;
    gert::StorageShape features;
    ge::DataType gradientsType;
    ge::DataType featuresType;
    ge::Format outputFormat;
    const char* code;
    const char* detail;
    ge::DataType outputType = gradientsType;
};

class SoftsignGradTilingErrors : public testing::TestWithParam<InvalidInput> {};

TEST_P(SoftsignGradTilingErrors, reports_the_invalid_parameter_once)
{
    auto inputs = GetParam();
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftsignGrad");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    int compileInfo = 0;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("SoftsignGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&inputs.gradients, &inputs.features})
                      .OutputShapes({&inputs.gradients})
                      .NodeInputTd(0, inputs.gradientsType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputs.featuresType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputs.outputType, inputs.outputFormat, inputs.outputFormat)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    auto* info = ctx->GetPlatformInfo();
    ASSERT_NE(info, nullptr);
    std::map<std::string, std::string> soc = {
        {"ai_core_cnt", "48"}, {"vector_core_cnt", "48"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> spec = {{"ub_size", "245760"}};
    info->SetPlatformRes("SoCInfo", soc);
    info->SetPlatformRes("AICoreSpec", spec);
    info->SetCoreNumByCoreType("AICore");

    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(impl->tiling(ctx), ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, inputs.code) << errors[0].error_message;
    EXPECT_NE(errors[0].error_message.find(inputs.detail), std::string::npos) << errors[0].error_message;
}

const gert::StorageShape normal{{2}, {2}};
const gert::StorageShape rankNine{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
const gert::StorageShape unresolved{{-1, 3}, {-1, 3}};
const gert::StorageShape overflowing{{4294967296LL, 4294967296LL}, {4294967296LL, 4294967296LL}};
const gert::StorageShape negative{{2, -3}, {2, -3}};
INSTANTIATE_TEST_SUITE_P(
    InputValidation, SoftsignGradTilingErrors,
    testing::Values(
        InvalidInput{
            normal, {{3}, {3}}, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, "EZ0010", "gradients, features, output"},
        InvalidInput{rankNine, rankNine, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, "EZ0012", "9"},
        InvalidInput{unresolved, unresolved, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, "EZ0009", "[-1, 3]"},
        InvalidInput{normal, normal, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, "EZ0020", "INT32", ge::DT_INT32},
        InvalidInput{normal, normal, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, "EZ0021", "FLOAT16", ge::DT_FLOAT16},
        InvalidInput{overflowing, overflowing, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, "EZ0009",
                     "[4294967296, 4294967296]"},
        InvalidInput{negative, negative, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND, "EZ0009", "Dimension 1"},
        InvalidInput{normal, normal, ge::DT_INT32, ge::DT_INT32, ge::FORMAT_ND, "EZ0020", "INT32"},
        InvalidInput{normal, normal, ge::DT_FLOAT, ge::DT_FLOAT16, ge::FORMAT_ND, "EZ0021", "FLOAT16"},
        InvalidInput{normal, normal, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_NCHW, "EZ0035", "output"}));
} // namespace
