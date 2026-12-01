/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <vector>

#include <gtest/gtest.h>

#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"

using namespace ge;

namespace {
struct BinaryCrossEntropyGradV2TilingCompileInfo {};

std::string GetCompileInfo()
{
    return R"({
        "hardware_info": {
            "UB_SIZE": 196608,
            "L2_SIZE": 33554432,
            "L1_SIZE": 524288,
            "L0A_SIZE": 65536,
            "L0B_SIZE": 65536,
            "L0C_SIZE": 131072,
            "CORE_NUM": 48
        }
    })";
}

ge::graphStatus RunTiling(const std::vector<ge::DataType>& inputTypes)
{
    gert::StorageShape inputShape({4}, {4});
    gert::StorageShape outputShape({4}, {4});
    const std::string compileInfoString = GetCompileInfo();
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    BinaryCrossEntropyGradV2TilingCompileInfo compileInfo;
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropyGradV2");
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    EXPECT_NE(tilingData, nullptr);
    EXPECT_NE(workspaceSize, nullptr);
    if (tilingData == nullptr || workspaceSize == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType("BinaryCrossEntropyGradV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &inputShape, &inputShape, &inputShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputTypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputTypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputTypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputTypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputTypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspaceSize)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(context, nullptr);
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    return opImpl->tiling(context);
}
} // namespace

TEST(BinaryCrossEntropyGradV2TilingTest, accepts_matching_input_dtypes)
{
    EXPECT_EQ(RunTiling({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT}), ge::GRAPH_SUCCESS);
}

TEST(BinaryCrossEntropyGradV2TilingTest, rejects_mismatched_logits_dtype)
{
    EXPECT_EQ(RunTiling({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT}), ge::GRAPH_FAILED);
}

TEST(BinaryCrossEntropyGradV2TilingTest, rejects_mismatched_labels_dtype)
{
    EXPECT_EQ(RunTiling({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT}), ge::GRAPH_FAILED);
}

TEST(BinaryCrossEntropyGradV2TilingTest, rejects_mismatched_weight_dtype)
{
    EXPECT_EQ(RunTiling({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16}), ge::GRAPH_FAILED);
}
