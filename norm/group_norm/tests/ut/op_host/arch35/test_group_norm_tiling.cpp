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
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/group_norm_tiling_arch35.h"

namespace {
struct TilingCase {
    const char* name;
    std::vector<int64_t> xShape;
    int64_t numGroups;
    ge::DataType xDtype;
    ge::DataType affineDtype;
    uint64_t expectedKey;
    int64_t expectedParallelN{-1};
    bool hasGamma{true};
    bool hasBeta{true};
};

struct GroupNormTilingDataForTest {
    int64_t numGroups;
    int64_t hwNum;
    int64_t elemNum;
    int64_t shapeC;
    int64_t shapeD;
    int64_t realCoreNum;
    int64_t numPerCore;
    int64_t numLastCore;
    int64_t processSize;
    int64_t loopNum;
    int64_t loopTail;
    int64_t innerLoopNum;
    int64_t innerLoopTail;
    int64_t tilingKey;
    float epsilon;
    int64_t parallelN;
    int64_t ubSize;
    int64_t dichotomyAddPower;
    int64_t dichotomyAddK;
    int64_t dichotomyAddLastNum;
};

static_assert(sizeof(GroupNormTilingDataForTest) == 160U);

gert::Shape MakeShape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.SetDim(i, dims[i]);
    }
    return shape;
}

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape() = MakeShape(dims);
    shape.MutableStorageShape() = MakeShape(dims);
    return shape;
}

void InitPlatform(fe::PlatFormInfos& platformInfo, std::map<std::string, std::string>& socInfos,
                  std::map<std::string, std::string>& aicoreSpec, std::map<std::string, std::string>& intrinsics,
                  std::map<std::string, std::string>& socVersion)
{
    const std::string compileInfo = R"({
        "hardware_info": {
            "UB_SIZE": 253952,
            "CORE_NUM": 64,
            "socVersion": "Ascend950"
        }
    })";
    GetPlatFormInfos(compileInfo.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platformInfo.Init();
}
} // namespace

class GroupNormTilingTest : public testing::TestWithParam<TilingCase> {};

TEST_P(GroupNormTilingTest, SelectsExpectedKey)
{
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupNorm");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);

    fe::PlatFormInfos platformInfo;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::GroupNormCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;
    compileInfo.blockSize = 32;
    compileInfo.vectorLength = 256;

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    const int64_t n = testCase.xShape[0];
    const int64_t c = testCase.xShape[1];
    auto x = MakeStorageShape(testCase.xShape);
    auto gamma = MakeStorageShape({c});
    auto beta = MakeStorageShape({c});
    auto y = MakeStorageShape(testCase.xShape);
    auto mean = MakeStorageShape({n, testCase.numGroups});
    auto rstd = MakeStorageShape({n, testCase.numGroups});

    // Absent optional inputs must be compacted out of InputShapes / NodeInputTd;
    // IrInstanceNum carries the IR-slot -> instance mapping. Leaving a nullptr
    // placeholder in InputShapes corrupts the faker's internal input arrays and
    // crashes later (e.g. in SetPlatformRes).
    std::vector<gert::StorageShape*> inputShapes;
    inputShapes.push_back(&x);
    if (testCase.hasGamma) {
        inputShapes.push_back(&gamma);
    }
    if (testCase.hasBeta) {
        inputShapes.push_back(&beta);
    }

    gert::TilingContextFaker faker;
    faker.NodeIoNum(inputShapes.size(), 3)
        .IrInstanceNum({1U, testCase.hasGamma ? 1U : 0U, testCase.hasBeta ? 1U : 0U})
        .InputShapes(inputShapes)
        .OutputShapes({&y, &mean, &rstd})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo));
    int32_t inputTdIndex = 0;
    faker.NodeInputTd(inputTdIndex++, testCase.xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (testCase.hasGamma) {
        faker.NodeInputTd(inputTdIndex++, testCase.affineDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (testCase.hasBeta) {
        faker.NodeInputTd(inputTdIndex++, testCase.affineDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.NodeOutputTd(0, testCase.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, testCase.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, testCase.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(testCase.numGroups)},
                    {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-5F)}})
        .TilingData(tilingData.get())
        .Workspace(workspace);
    auto holder = faker.Build();

    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    ASSERT_EQ(opImpl->tiling(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), testCase.expectedKey);
    EXPECT_GT(context->GetBlockDim(), 0U);
    ASSERT_NE(context->GetWorkspaceSizes(1), nullptr);
    EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 16U * 1024U * 1024U);
    if (testCase.expectedParallelN >= 0) {
        auto rawTilingData = context->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        ASSERT_GE(rawTilingData->GetDataSize(), sizeof(GroupNormTilingDataForTest));
        GroupNormTilingDataForTest actualTiling{};
        std::memcpy(&actualTiling, rawTilingData->GetData(), sizeof(actualTiling));
        EXPECT_EQ(actualTiling.parallelN, testCase.expectedParallelN);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Arch35Keys, GroupNormTilingTest,
    testing::Values(
        TilingCase{"welford_perf", {2, 16, 32, 32}, 1, ge::DT_FLOAT, ge::DT_FLOAT, 1100},
        TilingCase{"welford_perf_bf16", {2, 16, 64, 32}, 1, ge::DT_BF16, ge::DT_BF16, 1100},
        TilingCase{"welford_perf_mix", {2, 16, 64, 32}, 1, ge::DT_FLOAT16, ge::DT_FLOAT, 1101},
        TilingCase{"welford_perf_mix_bf16", {2, 16, 64, 32}, 1, ge::DT_BF16, ge::DT_FLOAT, 1101},
        TilingCase{"twopass_perf", {2, 32, 8, 8}, 4, ge::DT_FLOAT, ge::DT_FLOAT, 1110},
        TilingCase{"twopass_perf_bf16", {2, 32, 8, 8}, 4, ge::DT_BF16, ge::DT_BF16, 1110},
        TilingCase{"twopass_perf_mix", {2, 64, 8, 8}, 4, ge::DT_FLOAT16, ge::DT_FLOAT, 1111},
        TilingCase{"twopass_perf_mix_bf16", {2, 64, 8, 8}, 4, ge::DT_BF16, ge::DT_FLOAT, 1111},
        TilingCase{"welford_generalized", {1, 5120, 32, 32}, 32, ge::DT_FLOAT, ge::DT_FLOAT, 1120},
        TilingCase{"welford_generalized_bf16", {1, 5120, 32, 32}, 32, ge::DT_BF16, ge::DT_BF16, 1120},
        TilingCase{"welford_generalized_mix", {1, 5120, 32, 32}, 32, ge::DT_FLOAT16, ge::DT_FLOAT, 1121},
        TilingCase{"welford_generalized_mix_bf16", {1, 5120, 32, 32}, 32, ge::DT_BF16, ge::DT_FLOAT, 1121},
        TilingCase{
            "welford_generalized_ub_recalculation", {1, 32768, 1, 1}, 1, ge::DT_FLOAT, ge::DT_FLOAT, 1120, 14896},
        TilingCase{"twopass_generalized", {1, 5120, 1, 88}, 32, ge::DT_FLOAT, ge::DT_FLOAT, 1130},
        TilingCase{"twopass_generalized_bf16", {1, 5120, 1, 192}, 32, ge::DT_BF16, ge::DT_BF16, 1130},
        TilingCase{"twopass_generalized_mix", {1, 5120, 1, 176}, 32, ge::DT_FLOAT16, ge::DT_FLOAT, 1131},
        TilingCase{"twopass_generalized_mix_bf16", {1, 5120, 1, 176}, 32, ge::DT_BF16, ge::DT_FLOAT, 1131},
        TilingCase{"twopass_no_gamma", {2, 32, 8, 8}, 4, ge::DT_FLOAT, ge::DT_FLOAT, 1110, -1, false, true},
        TilingCase{"twopass_no_beta", {2, 32, 8, 8}, 4, ge::DT_FLOAT, ge::DT_FLOAT, 1110, -1, true, false},
        TilingCase{"twopass_no_affine", {2, 32, 8, 8}, 4, ge::DT_FLOAT, ge::DT_FLOAT, 1110, -1, false, false},
        TilingCase{"empty_batch", {0, 32, 8, 8}, 4, ge::DT_FLOAT, ge::DT_FLOAT, 1110, 0}));

class GroupNormInvalidShapeTilingTest : public testing::TestWithParam<std::vector<int64_t>> {};

TEST_P(GroupNormInvalidShapeTilingTest, RejectsInvalidShape)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupNorm");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);

    fe::PlatFormInfos platformInfo;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::GroupNormCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;
    compileInfo.blockSize = 32;
    compileInfo.vectorLength = 256;

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto x = MakeStorageShape(GetParam());
    auto gamma = MakeStorageShape({32});
    auto beta = MakeStorageShape({32});
    auto y = MakeStorageShape(GetParam());
    auto mean = MakeStorageShape({2, 4});
    auto rstd = MakeStorageShape({2, 4});

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x, &gamma, &beta})
                      .OutputShapes({&y, &mean, &rstd})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(4)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-5F)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

INSTANTIATE_TEST_SUITE_P(Arch35InvalidShapes, GroupNormInvalidShapeTilingTest,
                         testing::Values(std::vector<int64_t>{2, 0, 8, 8}, std::vector<int64_t>{2, 32, 0, 8},
                                         std::vector<int64_t>{2, 32, 8, 0}));
