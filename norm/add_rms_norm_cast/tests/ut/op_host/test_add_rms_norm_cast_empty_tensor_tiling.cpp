/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/add_rms_norm_cast_tiling.h"

namespace {
constexpr size_t TILING_DATA_CAPACITY = 4096U;
constexpr size_t WORKSPACE_ELEMENT_CAPACITY = 4096U;

struct TilingCheckResult {
    ge::graphStatus setInputParamsStatus{ge::GRAPH_PARAM_INVALID};
    ge::graphStatus registeredTilingStatus{ge::GRAPH_PARAM_INVALID};
    uint64_t numM{0};
    uint64_t numN{0};
};

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    auto& originShape = shape.MutableOriginShape();
    auto& storageShape = shape.MutableStorageShape();
    originShape.SetDimNum(dims.size());
    storageShape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        originShape.SetDim(i, dims[i]);
        storageShape.SetDim(i, dims[i]);
    }
    return shape;
}

TilingCheckResult RunTilingCheck(const std::vector<int64_t>& x1Dims, const std::vector<int64_t>& gammaDims,
                                 const std::vector<int64_t>& rstdDims, const std::string& shortSocVersion,
                                 const std::string& npuArch)
{
    gert::StorageShape x1Shape = MakeStorageShape(x1Dims);
    gert::StorageShape x2Shape = MakeStorageShape(x1Dims);
    gert::StorageShape gammaShape = MakeStorageShape(gammaDims);
    gert::StorageShape yShape = MakeStorageShape(x1Dims);
    gert::StorageShape rstdShape = MakeStorageShape(rstdDims);

    fe::PlatFormInfos platformInfo;
    auto tilingData = gert::TilingData::CreateCap(TILING_DATA_CAPACITY);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_ELEMENT_CAPACITY);
    if (!platformInfo.Init() || tilingData == nullptr || workspaceHolder == nullptr) {
        return {};
    }
    optiling::AddRmsNormCastCompileInfo compileInfo{64, 245760, platform_ascendc::SocVersion::ASCEND910B};
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormCast")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, &gammaShape})
                      .OutputShapes({&yShape, &yShape, &rstdShape, &yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return {};
    }
    std::map<std::string, std::string> versionInfos = {{"Short_SoC_version", shortSocVersion}, {"NpuArch", npuArch}};
    context->GetPlatformInfo()->SetPlatformRes("version", versionInfos);

    TilingCheckResult result;
    if (npuArch == "3510") {
        optiling::AddRmsNormCastRegbaseTiling regbaseTiling(context);
        result.setInputParamsStatus = regbaseTiling.SetInputParams();
        result.numM = regbaseTiling.tilingParams.numM;
        result.numN = regbaseTiling.tilingParams.numN;
    }

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast");
    if (opImpl != nullptr && opImpl->tiling != nullptr) {
        result.registeredTilingStatus = opImpl->tiling(context);
    }
    return result;
}
} // namespace

TEST(AddRmsNormCastEmptyTensorTiling, rejects_a5_empty_reduction_as_unsupported)
{
    struct A5Case {
        const char* name;
        std::vector<int64_t> x1Shape;
        std::vector<int64_t> gammaShape;
        std::vector<int64_t> rstdShape;
        uint64_t expectedM;
    };
    const std::vector<A5Case> cases = {
        {"basic_empty_reduction", {4, 0}, {0}, {4, 1}, 4},
        {"rank_one_empty_reduction", {0}, {0}, {1}, 1},
        {"multi_dim_empty_reduction", {2, 3, 0, 5}, {0, 5}, {2, 3, 1, 1}, 6},
    };

    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.name);
        const auto result = RunTilingCheck(testCase.x1Shape, testCase.gammaShape, testCase.rstdShape, "Ascend950",
                                           "3510");
        EXPECT_EQ(result.setInputParamsStatus, ge::GRAPH_FAILED);
        EXPECT_EQ(result.registeredTilingStatus, ge::GRAPH_FAILED);
        EXPECT_EQ(result.numM, testCase.expectedM);
        EXPECT_EQ(result.numN, 0U);
    }
}

TEST(AddRmsNormCastEmptyTensorTiling, preserves_a2_a3_empty_tensor_rejection)
{
    EXPECT_EQ(RunTilingCheck({4, 0}, {0}, {4, 1}, "Ascend910B", "2201").registeredTilingStatus, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTilingCheck({4, 0}, {0}, {4, 1}, "Ascend910_93", "2201").registeredTilingStatus, ge::GRAPH_FAILED);
}
