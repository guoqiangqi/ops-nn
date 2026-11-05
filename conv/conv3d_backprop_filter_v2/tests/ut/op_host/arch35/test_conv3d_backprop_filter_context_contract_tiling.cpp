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
#include "base/err_mgr.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#define SetConv3dBpFilterV2RunInfo TestOwnerA5SetConv3dBpFilterV2RunInfo
#include "../../../../op_host/op_tiling/common/conv_backprop_filter_context_utils.cpp"
#undef SetConv3dBpFilterV2RunInfo

static void AssertOwnerSingleError(const char* code, const std::vector<std::string>& fields)
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), code);
    ASSERT_NE(errors[0].error_message, nullptr);
    const std::string message(errors[0].error_message.get());
    for (const auto& field : fields) {
        EXPECT_NE(message.find(field), std::string::npos) << message;
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

TEST(OwnerA5ErrorCodeCoverage, FilterOutputPaddingRangeFirstReport)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compileInfo{};
    compileInfo.npuArch = NpuArch::DAV_3510;
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo ownerCompileInfo{};
    fe::PlatFormInfos ownerPlatform;
    ASSERT_TRUE(ownerPlatform.Init());
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tilingData = gert::TilingData::CreateCap(2048);
    gert::StorageShape ownerShape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&ownerShape, &ownerShape, &ownerShape})
                      .OutputShapes({&ownerShape})
                      .Workspace(workspace)
                      .TilingData(tilingData.get())
                      .CompileInfo(&ownerCompileInfo)
                      .PlatformInfo(&ownerPlatform)
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs(
                          {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                           {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                           {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                           {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                           {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")},
                           {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                           {"output_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, -1, 0, 0})}})
                      .CompileInfo(&compileInfo)
                      .Build();
    Ops::NN::Conv::Conv3dBpFilterV2RunInfo info{};
    EXPECT_FALSE(Ops::NN::Conv::SetOutputPaddingAttr(holder.GetContext<gert::TilingContext>(), info));
    AssertOwnerSingleError("EZ0026", {"output_padding[2]", "-1", "[0,"});
}
