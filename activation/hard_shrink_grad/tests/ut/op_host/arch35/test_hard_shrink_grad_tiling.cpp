/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/hard_shrink_grad_tiling_data.h"

namespace optiling {
struct HardShrinkGradCompileInfo {};
}

namespace {

ge::graphStatus RunTiling(gert::StorageShape& gradShape, gert::StorageShape& selfShape,
                          gert::StorageShape& outputShape, ge::DataType gradDtype, ge::DataType selfDtype,
                          ge::DataType outputDtype, HardShrinkGradTilingData& result, uint32_t& blockDim)
{
    const std::string compileInfoString = R"({"hardware_info":{"UB_SIZE":245760,"CORE_NUM":64}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::HardShrinkGradCompileInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("HardShrinkGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradShape, &selfShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, gradDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, selfDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"lambd", Ops::NN::AnyValue::CreateFrom<float>(0.5f)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardShrinkGrad");
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto status = opImpl->tiling(context);
    if (status == ge::GRAPH_SUCCESS) {
        std::memcpy(&result, context->GetRawTilingData()->GetData(), sizeof(result));
        blockDim = context->GetBlockDim();
    }
    return status;
}

TEST(HardShrinkGradTilingTest, EmptyTensorUsesOneCore)
{
    gert::StorageShape shape = {{0, 3}, {0, 3}};
    HardShrinkGradTilingData tiling{};
    uint32_t blockDim = 0;
    ASSERT_EQ(RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, tiling, blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(tiling.totalNum, 0);
    EXPECT_EQ(tiling.ubFactor, 0);
}

TEST(HardShrinkGradTilingTest, QuotientRemainderSplitIsBalanced)
{
    gert::StorageShape shape = {{65}, {65}};
    HardShrinkGradTilingData tiling{};
    uint32_t blockDim = 0;
    ASSERT_EQ(RunTiling(shape, shape, shape, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, tiling, blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 64U);
    EXPECT_EQ(tiling.blockFactor, 1);
    EXPECT_EQ(tiling.blockRemainder, 1);
    EXPECT_GT(tiling.ubFactor, 0);
}

TEST(HardShrinkGradTilingTest, RejectsDifferentShapesWithEqualElementCounts)
{
    gert::StorageShape grad = {{2, 6}, {2, 6}};
    gert::StorageShape self = {{3, 4}, {3, 4}};
    gert::StorageShape out = {{2, 6}, {2, 6}};
    HardShrinkGradTilingData tiling{};
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTiling(grad, self, out, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, tiling, blockDim),
              ge::GRAPH_FAILED);
}

TEST(HardShrinkGradTilingTest, RejectsMixedDtypes)
{
    gert::StorageShape shape = {{64}, {64}};
    HardShrinkGradTilingData tiling{};
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, tiling, blockDim),
              ge::GRAPH_FAILED);
}

TEST(HardShrinkGradTilingTest, RejectsRankOverEightAndOverflow)
{
    gert::StorageShape rankNine = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    HardShrinkGradTilingData tiling{};
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTiling(rankNine, rankNine, rankNine, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, tiling, blockDim),
              ge::GRAPH_FAILED);
    gert::StorageShape overflow = {{std::numeric_limits<int64_t>::max(), 2},
                                   {std::numeric_limits<int64_t>::max(), 2}};
    EXPECT_EQ(RunTiling(overflow, overflow, overflow, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, tiling, blockDim),
              ge::GRAPH_FAILED);
}

} // namespace
