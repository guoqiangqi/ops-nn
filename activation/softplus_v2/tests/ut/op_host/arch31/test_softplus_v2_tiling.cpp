/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <map>
#include <string>

#include <gtest/gtest.h>

#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch31/softplus_v2_tiling_data.h"

namespace SoftplusV2Arch31UT {
namespace {
constexpr size_t kTilingBytes = 40U;
constexpr size_t kWorkspaceBytes = 32U;
constexpr uint32_t kFlagOverflowGuard = 1U;
constexpr uint32_t kFlagUnitBeta = 2U;

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0U;
    uint64_t tilingKey = 0U;
    size_t workspaceBytes = 0U;
    size_t tilingBytes = 0U;
    softplus_v2_tiling::SoftplusV2TilingDataPod plan{};
};

TilingResult RunTiling(const gert::StorageShape& inputShape, ge::DataType dtype, float beta, float threshold)
{
    const std::string platformJson = R"({
        "hardware_info": {
            "BT_SIZE": 0,
            "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false,
            "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true,
            "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 196608,
            "L2_SIZE": 33554432,
            "L1_SIZE": 524288,
            "L0A_SIZE": 65536,
            "L0B_SIZE": 65536,
            "L0C_SIZE": 131072,
            "CORE_NUM": 1
        }
    })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aiCoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(platformJson.c_str(), socInfos, aiCoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    uint8_t compileInfo = 0U;
    auto tilingData = gert::TilingData::CreateCap(4096U);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096U);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    gert::StorageShape outputShape = inputShape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SoftplusV2")
                      .NodeIoNum(1U, 1U)
                      .IrInstanceNum({1U})
                      .InputShapes({const_cast<gert::StorageShape*>(&inputShape)})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0U, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0U, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(threshold)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aiCoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    TilingResult result;
    auto* implementation = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftplusV2");
    if (implementation == nullptr || implementation->tiling == nullptr) {
        return result;
    }
    result.status = implementation->tiling(context);
    result.blockDim = context->GetBlockDim();
    result.tilingKey = context->GetTilingKey();
    const size_t* workspaceSizes = context->GetWorkspaceSizes(1U);
    result.workspaceBytes = workspaceSizes == nullptr ? 0U : workspaceSizes[0];
    auto* raw = context->GetRawTilingData();
    if (raw != nullptr) {
        result.tilingBytes = raw->GetDataSize();
        if (result.tilingBytes >= sizeof(result.plan)) {
            std::memcpy(&result.plan, raw->GetData(), sizeof(result.plan));
        }
    }
    return result;
}
}  // namespace

TEST(SoftplusV2Arch31Tiling, Fp16UnitBeta)
{
    gert::StorageShape shape = {{257}, {257}};
    const TilingResult result = RunTiling(shape, ge::DT_FLOAT16, 1.0f, 20.0f);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.tilingKey, 0U);
    EXPECT_EQ(result.workspaceBytes, kWorkspaceBytes);
    EXPECT_EQ(result.tilingBytes, kTilingBytes);
    EXPECT_EQ(result.plan.version, 1U);
    EXPECT_EQ(result.plan.dtype, 0U);
    EXPECT_EQ(result.plan.totalLength, 257U);
    EXPECT_EQ(result.plan.flags, kFlagUnitBeta);
    EXPECT_EQ(result.plan.beta, 1.0f);
    EXPECT_EQ(result.plan.threshold, 20.0f);
}

TEST(SoftplusV2Arch31Tiling, Fp32OverflowGuard)
{
    gert::StorageShape shape = {{65}, {65}};
    const TilingResult result = RunTiling(shape, ge::DT_FLOAT, 2.0f, 81.0f);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.tilingBytes, kTilingBytes);
    EXPECT_EQ(result.plan.dtype, 1U);
    EXPECT_EQ(result.plan.totalLength, 65U);
    EXPECT_EQ(result.plan.flags, kFlagOverflowGuard);
    EXPECT_EQ(result.plan.beta, 2.0f);
    EXPECT_EQ(result.plan.threshold, 81.0f);
}

TEST(SoftplusV2Arch31Tiling, EmptyTensor)
{
    gert::StorageShape shape = {{2, 0, 4}, {2, 0, 4}};
    const TilingResult result = RunTiling(shape, ge::DT_FLOAT16, 1.0f, 20.0f);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.plan.totalLength, 0U);
    EXPECT_EQ(result.plan.tileLength, 0U);
}

TEST(SoftplusV2Arch31Tiling, RejectsRankNine)
{
    gert::StorageShape rankNine = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    EXPECT_EQ(RunTiling(rankNine, ge::DT_FLOAT16, 1.0f, 20.0f).status, ge::GRAPH_FAILED);
}

}  // namespace SoftplusV2Arch31UT
