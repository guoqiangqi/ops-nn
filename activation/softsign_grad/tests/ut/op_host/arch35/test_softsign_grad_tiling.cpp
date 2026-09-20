/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/softsign_grad_tiling_data.h"

namespace optiling {
struct SoftsignGradCompileInfo {};
}

namespace {

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0;
    uint64_t key = 0;
    size_t workspace = 0;
    SoftsignGradTilingData data{};
};

TilingResult RunTiling(const std::vector<int64_t>& gradientsDims, const std::vector<int64_t>& featuresDims,
                       const std::vector<int64_t>& outputDims, ge::DataType gradientsType = ge::DT_FLOAT,
                       ge::DataType featuresType = ge::DT_FLOAT, ge::DataType outputType = ge::DT_FLOAT,
                       int64_t coreNum = 64, uint64_t ubSize = 245760)
{
    const std::string compileInfoString = "{\"hardware_info\":{\"UB_SIZE\":" + std::to_string(ubSize) +
                                          ",\"CORE_NUM\":" + std::to_string(coreNum) + "}}";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::SoftsignGradCompileInfo compileInfo;
    auto tiling = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto gradients = MakeStorageShape(gradientsDims);
    auto features = MakeStorageShape(featuresDims);
    auto output = MakeStorageShape(outputDims);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("SoftsignGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradients, &features})
                      .OutputShapes({&output})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, gradientsType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, featuresType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tiling.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftsignGrad");
    TilingResult result;
    if (impl == nullptr || impl->tiling == nullptr) {
        return result;
    }
    result.status = impl->tiling(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.blockDim = context->GetBlockDim();
        result.key = context->GetTilingKey();
        result.workspace = reinterpret_cast<const size_t*>(workspace->GetData())[0];
        const auto* raw = context->GetRawTilingData();
        if (raw != nullptr && raw->GetDataSize() >= sizeof(result.data)) {
            std::memcpy(&result.data, raw->GetData(), sizeof(result.data));
        }
    }
    return result;
}

TEST(SoftsignGradTilingTest, SetsDataKeyBlockDimAndWorkspace)
{
    const auto single = RunTiling({2, 3, 5}, {2, 3, 5}, {2, 3, 5}, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                  ge::DT_FLOAT16);
    ASSERT_EQ(single.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(single.data.totalNum, 30);
    EXPECT_GT(single.data.blockFactor, 0);
    EXPECT_GT(single.data.ubFactor, 0);
    EXPECT_EQ(single.key, 0U);
    EXPECT_EQ(single.blockDim, 30U);
    EXPECT_GT(single.workspace, 0U);
    const auto dual = RunTiling({1025}, {1025}, {1025}, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16);
    ASSERT_EQ(dual.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(dual.key, 1U);
    EXPECT_GT(dual.workspace, 0U);
}

TEST(SoftsignGradTilingTest, RankEightSucceedsAndRankNineFails)
{
    EXPECT_EQ(RunTiling({1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 2},
                        {1, 1, 1, 1, 1, 1, 1, 2}).status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunTiling({1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2},
                        {1, 1, 1, 1, 1, 1, 1, 1, 2}).status, ge::GRAPH_FAILED);
}

TEST(SoftsignGradTilingTest, RejectsShapeDtypeNegativeDimensionAndOverflow)
{
    EXPECT_EQ(RunTiling({2, 3}, {2, 4}, {2, 3}).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({2, 3}, {2, 3}, {2, 4}).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({8}, {8}, {8}, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({8}, {8}, {8}, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({8}, {8}, {8}, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({2, -1}, {2, -1}, {2, -1}).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({std::numeric_limits<int64_t>::max(), 2},
                        {std::numeric_limits<int64_t>::max(), 2},
                        {std::numeric_limits<int64_t>::max(), 2}).status, ge::GRAPH_FAILED);
}

TEST(SoftsignGradTilingTest, EmptyTensorIsSafe)
{
    const auto result = RunTiling({0, 4}, {0, 4}, {0, 4});
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.totalNum, 0);
    EXPECT_EQ(result.data.blockFactor, 0);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.key, 0U);
}

TEST(SoftsignGradTilingTest, RejectsInvalidCoreAndUb)
{
    EXPECT_EQ(RunTiling({8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, 0).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, 64, 0).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({8}, {8}, {8}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, 64, 64).status,
              ge::GRAPH_FAILED);
}

} // namespace
