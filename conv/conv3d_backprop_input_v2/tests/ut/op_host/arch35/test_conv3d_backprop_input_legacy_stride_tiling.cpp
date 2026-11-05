/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include <limits>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "../../../../op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.h"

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

TEST(OwnerA5ErrorCodeCoverage, InvalidLoad3dStrideFirstReport)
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
                      .CompileInfo(&compileInfo)
                      .Build();
    Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(holder.GetContext<gert::TilingContext>());
    tiling.opName_ = "OwnerA5Load3d";
    tiling.blockSize_ = 16;
    tiling.tilingData_.set_baseM(std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_FAILED);
    AssertOwnerSingleError("EZ1008", {"dstStride=", "baseM=4294967295", "blockSize=16", "maximum="});
}
