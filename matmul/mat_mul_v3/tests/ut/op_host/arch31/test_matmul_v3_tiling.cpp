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
#include <vector>

#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "../../../../op_host/op_tiling/matmul_v3_compile_info.h"
#include "../../../../op_host/op_tiling/arch31/matmul_v3_tiling.h"
#include "../../../../op_kernel/arch31/mat_mul_v3_l1_policy.h"
#include "../../../../op_kernel/mat_mul_v3_tiling_data.h"

namespace {
struct Arch31PlanResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    size_t tilingSize = 0;
    size_t workspaceSize = 0;
    MatmulTilingData plan{};
};

Arch31PlanResult RunArch31Plan(
    int64_t m, int64_t n, int64_t k, bool transA = false, bool transB = false,
    bool hasBias = false, int64_t biasLength = 0,
    ge::DataType inputType = ge::DT_FLOAT16,
    ge::Format inputFormat = ge::FORMAT_ND, int64_t offsetX = 0,
    int64_t opImplMode = 1)
{
    gert::StorageShape x1Shape = {{m, k}, {m, k}};
    gert::StorageShape x2Shape = transB ? gert::StorageShape{{n, k}, {n, k}}
                                       : gert::StorageShape{{k, n}, {k, n}};
    gert::StorageShape biasShape = {{biasLength}, {biasLength}};
    std::vector<gert::StorageShape> outputShapes(1, {{m, n}, {m, n}});
    std::vector<void*> outputShapeRefs = {&outputShapes[0]};
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(16);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socVersion = {
        {"NpuArch", ""}, {"Short_SoC_version", "Kirin9030"}};
    platformInfo.SetPlatformRes("version", socVersion);
    optiling::MatmulV3CompileInfo compileInfo;

    gert::KernelRunContextHolder holder;
    if (hasBias) {
        holder = gert::TilingContextFaker()
                     .SetOpType("MatMulV3")
                     .NodeIoNum(3, 1)
                     .IrInstanceNum({1, 1, 1})
                     .InputShapes({&x1Shape, &x2Shape, &biasShape})
                     .OutputShapes(outputShapeRefs)
                     .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(transA)},
                                 {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transB)},
                                 {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(offsetX)},
                                 {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(opImplMode)}})
                     .NodeInputTd(0, inputType, inputFormat, inputFormat)
                     .NodeInputTd(1, inputType, inputFormat, inputFormat)
                     .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(0, inputType, inputFormat, inputFormat)
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                     .TilingData(tilingData.get())
                     .Workspace(workspace)
                     .Build();
    } else {
        holder = gert::TilingContextFaker()
                     .SetOpType("MatMulV3")
                     .NodeIoNum(2, 1)
                     .IrInstanceNum({1, 1})
                     .InputShapes({&x1Shape, &x2Shape})
                     .OutputShapes(outputShapeRefs)
                     .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(transA)},
                                 {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transB)},
                                 {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(offsetX)},
                                 {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(opImplMode)}})
                     .NodeInputTd(0, inputType, inputFormat, inputFormat)
                     .NodeInputTd(1, inputType, inputFormat, inputFormat)
                     .NodeOutputTd(0, inputType, inputFormat, inputFormat)
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                     .TilingData(tilingData.get())
                     .Workspace(workspace)
                     .Build();
    }

    auto* context = holder.GetContext<gert::TilingContext>();
    Arch31PlanResult result;
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3");
    if (opImpl == nullptr || opImpl->tiling == nullptr || !optiling::IsMatmulV3Arch31(context)) {
        return result;
    }
    result.status = opImpl->tiling(context);
    if (result.status != ge::GRAPH_SUCCESS) {
        return result;
    }
    result.blockDim = context->GetBlockDim();
    result.tilingKey = context->GetTilingKey();
    result.tilingSize = context->GetRawTilingData()->GetDataSize();
    result.workspaceSize = context->GetWorkspaceSizes(1)[0];
    std::memcpy(&result.plan, context->GetRawTilingData()->GetData(), sizeof(result.plan));
    return result;
}

TEST(MatMulV3Arch31Tiling, SelectsFullKPolicyForK256AndK512)
{
    for (const int64_t k : {256, 512}) {
        const auto result = RunArch31Plan(256, 256, k);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.blockDim, 1U);
        EXPECT_EQ(result.tilingKey, 0U);
        EXPECT_EQ(result.tilingSize, 280U);
        EXPECT_EQ(result.workspaceSize, 32U);
        EXPECT_EQ(result.plan.matmulTiling.baseM, 128);
        EXPECT_EQ(result.plan.matmulTiling.baseN, 128);
        EXPECT_EQ(result.plan.matmulTiling.baseK, 64);
        EXPECT_EQ(result.plan.matmulTiling.stepKa, k / 64);
        EXPECT_EQ(result.plan.matmulTiling.stepKb, k / 64);
        EXPECT_EQ(result.plan.matmulTiling.depthA1, k / 32);
        EXPECT_EQ(result.plan.matmulTiling.depthB1, k / 32);
    }
}

TEST(MatMulV3Arch31Tiling, SelectsCompleteAl1StripForSmallMWideN)
{
    const auto result = RunArch31Plan(32, 512, 4096, false, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.plan.matmulTiling.baseM, 32);
    EXPECT_EQ(result.plan.matmulTiling.baseN, 128);
    EXPECT_EQ(result.plan.matmulTiling.baseK, 64);
    EXPECT_EQ(result.plan.matmulTiling.mxTypePara, matmul_v3_arch31::kAl1StripMarker);
    EXPECT_EQ(result.workspaceSize, 32U);
}

TEST(MatMulV3Arch31Tiling, SelectsSplitKAl1AndWorkspaceForM128)
{
    const auto result = RunArch31Plan(128, 512, 4096, false, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.plan.matmulTiling.baseM, 128);
    EXPECT_EQ(result.plan.matmulTiling.baseN, 128);
    EXPECT_EQ(result.plan.matmulTiling.baseK, 64);
    EXPECT_EQ(result.plan.matmulTiling.stepKa, 24);
    EXPECT_EQ(result.plan.matmulTiling.mxTypePara, matmul_v3_arch31::kSplitKAl1Marker);
    EXPECT_EQ(result.workspaceSize, 128U * 512U * sizeof(uint16_t));
}

TEST(MatMulV3Arch31Tiling, AcceptsOptionalLengthNBias)
{
    const auto result = RunArch31Plan(64, 96, 128, false, false, true, 96);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.plan.matmulTiling.isBias, 1);
    EXPECT_EQ(result.plan.matmulTiling.singleCoreN, 16);

    const auto tailResult = RunArch31Plan(33, 65, 47, false, true, true, 65);
    ASSERT_EQ(tailResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(tailResult.plan.matmulTiling.baseN, 64);
    EXPECT_EQ(tailResult.plan.matmulTiling.singleCoreN, 16);
}

TEST(MatMulV3Arch31Tiling, RejectsUnsupportedContractVariants)
{
    EXPECT_NE(RunArch31Plan(64, 64, 64, true).status, ge::GRAPH_SUCCESS);
    EXPECT_NE(RunArch31Plan(64, 64, 64, false, false, false, 0,
                              ge::DT_FLOAT).status,
              ge::GRAPH_SUCCESS);
    EXPECT_NE(RunArch31Plan(64, 64, 64, false, false, false, 0,
                              ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ).status,
              ge::GRAPH_SUCCESS);
    EXPECT_NE(RunArch31Plan(64, 64, 64, false, false, true, 63).status,
              ge::GRAPH_SUCCESS);
    EXPECT_NE(RunArch31Plan(64, 64, 64, false, false, false, 0,
                              ge::DT_FLOAT16, ge::FORMAT_ND, 1).status,
              ge::GRAPH_SUCCESS);
    EXPECT_NE(RunArch31Plan(64, 64, 64, false, false, false, 0,
                              ge::DT_FLOAT16, ge::FORMAT_ND, 0, 0).status,
              ge::GRAPH_SUCCESS);
    EXPECT_NE(RunArch31Plan(0, 64, 64).status, ge::GRAPH_SUCCESS);
}
}  // namespace
