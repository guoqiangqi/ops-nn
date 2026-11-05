/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "../../../../op_host/op_tiling/arch22/conv3d_backprop_filter_v2_base_tiling.h"
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_shape.h"
// Exercise the private helpers in an isolated translation unit: the helpers and PAD_UPPER have internal linkage.
// Rename the implementation's only external entry point to keep it distinct from the production object.
#define SetConv3dBpFilterV2RunInfo TestContractSetConv3dBpFilterV2RunInfo
#include "../../../../op_host/op_tiling/common/conv_backprop_filter_context_utils.cpp"
#undef SetConv3dBpFilterV2RunInfo

TEST(FrameworkAttrsContract, FilterSetStridesAttr)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    // A real framework context with no ComputeNodeInfo models the broken framework contract.
    gert::TilingContext contextStorage{};
    auto context = &contextStorage;
    ASSERT_EQ(context->GetAttrs(), nullptr);
    Ops::NN::Conv::Conv3dBpFilterV2RunInfo info{};

    EXPECT_FALSE(Ops::NN::Conv::SetStridesAttr(context, info));
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ9999");
    ASSERT_NE(errors[0].error_message, nullptr);
    const std::string message(errors[0].error_message.get());
    EXPECT_NE(message.find("SetStridesAttr"), std::string::npos) << message;
    EXPECT_NE(message.find("ComputeNodeInfo"), std::string::npos) << message;
    EXPECT_NE(message.find("RuntimeAttrs"), std::string::npos) << message;
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

TEST(FrameworkAttrsContract, FilterValidateDilationsBasicInfo)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    // A real framework context with no ComputeNodeInfo models the broken framework contract.
    gert::TilingContext contextStorage{};
    auto context = &contextStorage;
    ASSERT_EQ(context->GetAttrs(), nullptr);

    const gert::ContinuousVector* values = nullptr;
    EXPECT_FALSE(Ops::NN::Conv::ValidateDilationsBasicInfo("Conv3DBackpropFilterV2", context, values));
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ9999");
    ASSERT_NE(errors[0].error_message, nullptr);
    const std::string message(errors[0].error_message.get());
    EXPECT_NE(message.find("ValidateDilationsBasicInfo"), std::string::npos) << message;
    EXPECT_NE(message.find("ComputeNodeInfo"), std::string::npos) << message;
    EXPECT_NE(message.find("RuntimeAttrs"), std::string::npos) << message;
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

TEST(FrameworkAttrsContract, FilterValidateGroupsAttr)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    // A real framework context with no ComputeNodeInfo models the broken framework contract.
    gert::TilingContext contextStorage{};
    auto context = &contextStorage;
    ASSERT_EQ(context->GetAttrs(), nullptr);

    int32_t groups = 0;
    EXPECT_FALSE(Ops::NN::Conv::ValidateGroupsAttr("Conv3DBackpropFilterV2", context->GetAttrs(), groups));
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ9999");
    ASSERT_NE(errors[0].error_message, nullptr);
    const std::string message(errors[0].error_message.get());
    EXPECT_NE(message.find("ValidateGroupsAttr"), std::string::npos) << message;
    EXPECT_NE(message.find("ComputeNodeInfo"), std::string::npos) << message;
    EXPECT_NE(message.find("RuntimeAttrs"), std::string::npos) << message;
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

TEST(FrameworkAttrsContract, FilterValidatePadsAttr)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    // A real framework context with no ComputeNodeInfo models the broken framework contract.
    gert::TilingContext contextStorage{};
    auto context = &contextStorage;
    ASSERT_EQ(context->GetAttrs(), nullptr);

    const gert::ContinuousVector* values = nullptr;
    EXPECT_FALSE(Ops::NN::Conv::ValidatePadsAttr("Conv3DBackpropFilterV2", context->GetAttrs(), values));
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ9999");
    ASSERT_NE(errors[0].error_message, nullptr);
    const std::string message(errors[0].error_message.get());
    EXPECT_NE(message.find("ValidatePadsAttr"), std::string::npos) << message;
    EXPECT_NE(message.find("ComputeNodeInfo"), std::string::npos) << message;
    EXPECT_NE(message.find("RuntimeAttrs"), std::string::npos) << message;
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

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

TEST(OwnerErrorCodeCoverage, FilterOutputRankFirstReport)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    gert::StorageShape invalidOutput = {{1, 2, 3, 4}, {1, 2, 3, 4}};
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
                      .OutputShapes({&invalidOutput})
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    ASSERT_NE(holder.GetContext<gert::TilingContext>(), nullptr);
    const gert::CompileTimeTensorDesc* desc = nullptr;
    const gert::StorageShape* shape = nullptr;
    ge::Format format = ge::FORMAT_RESERVED;
    EXPECT_FALSE(Ops::NN::Conv::ValidateOutputDescBasic("Conv3DBackpropFilterV2",
                                                        holder.GetContext<gert::TilingContext>(), desc, shape, format));
    AssertOwnerSingleError("EZ0011", {"filter", "4", "5"});
}

namespace {
class OwnerLegacyFilterTiling : public Ops::NN::Conv::Conv3DBackpropFilterV2Tiling {
public:
    using Conv3DBackpropFilterV2Tiling::Conv3DBackpropFilterV2Tiling;
    ge::graphStatus Check(int variant)
    {
        opName_ = "OwnerLegacyFilter";
        runInfo_.k0 = 16;
        runInfo_.wo = 1;
        tbeTiling_.k_l0 = 16;
        tbeTiling_.k_al1 = 16;
        tbeTiling_.k_bl1 = 16;
        if (variant == 0) {
            tbeTiling_.k_l0 = 0;
        }
        if (variant == 1) {
            tbeTiling_.k_bl1 = 8;
        }
        if (variant == 2) {
            tbeTiling_.k_al1 = 8;
        }
        if (variant == 3) {
            tbeTiling_.k_l0 = std::numeric_limits<int32_t>::max();
            tbeTiling_.k_al1 = tbeTiling_.k_l0;
            tbeTiling_.k_bl1 = tbeTiling_.k_l0;
        }
        if (variant == 4) {
            runInfo_.wo = 0;
        }
        if (variant == 5) {
            runInfo_.k0 = 0;
        }
        return ValidateLegacyBlockMetadata();
    }
};
} // namespace

TEST(OwnerErrorCodeCoverage, InvalidLegacyBlockMetadataSingleFirstReport)
{
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compileInfo{};
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto data = gert::TilingData::CreateCap(2048);
    auto workspaceData = gert::ContinuousVector::Create<size_t>(1);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceData.get());
    gert::StorageShape shape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&shape, &shape})
                      .OutputShapes({&shape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(data.get())
                      .Workspace(workspace)
                      .Build();
    ASSERT_NE(holder.GetContext<gert::TilingContext>(), nullptr);
    OwnerLegacyFilterTiling tiling(holder.GetContext<gert::TilingContext>());
    for (int variant = 0; variant <= 6; ++variant) {
        SCOPED_TRACE(variant);
        (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
        (void)error_message::GetErrMgrRawErrorMessages();
        EXPECT_EQ(tiling.Check(variant), variant == 6 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
        const auto errors = error_message::GetErrMgrRawErrorMessages();
        if (variant == 6) {
            EXPECT_TRUE(errors.empty());
            continue;
        }
        ASSERT_EQ(errors.size(), 1U);
        ASSERT_NE(errors[0].error_id, nullptr);
        EXPECT_STREQ(errors[0].error_id.get(), "EZ1008");
        ASSERT_NE(errors[0].error_message, nullptr);
        const std::string message(errors[0].error_message.get());
        EXPECT_NE(message.find("k_l0="), std::string::npos);
        EXPECT_NE(message.find("k_bl1="), std::string::npos);
        EXPECT_NE(message.find("required positive"), std::string::npos);
        EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    }
}
