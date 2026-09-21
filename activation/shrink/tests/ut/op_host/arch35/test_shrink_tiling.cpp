/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/shrink_tiling_data.h"

namespace optiling {
struct ShrinkCompileInfo {};
}

namespace {

constexpr int64_t TILING_UT_UB_SIZE = 245760; // 240KB
constexpr int64_t TILING_UT_CORE_NUM = 64;
constexpr int64_t UB_RESERVED_BYTES = 48 * 1024;
constexpr int64_t COMPUTE_ALIGN_ELEMENTS = 64; // 256B / sizeof(float)

int64_t CalcMaskBytes(int64_t elementNum)
{
    int64_t bytes = (elementNum / 8 + 31) / 32 * 32;
    return (bytes < 32) ? 32 : bytes;
}

int64_t DataBytesPerElem(ge::DataType dtype, uint64_t doubleBuffer)
{
    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t numTQueBuffers = doubleBuffer ? 2 : 1;
    const int64_t queueBytes = 2 * numTQueBuffers * typeSize;
    const int64_t computeBytes = (dtype == ge::DT_FLOAT16) ? 3 * 4 : 4;
    return queueBytes + computeBytes;
}

ge::graphStatus RunTiling(gert::StorageShape& inputShape, gert::StorageShape& outputShape, ge::DataType inputDtype,
                          ge::DataType outputDtype, float lambd, float bias, ShrinkTilingData& result,
                          uint32_t& blockDim, uint64_t& tilingKey)
{
    const std::string compileInfoString = R"({"hardware_info":{"UB_SIZE":245760,"CORE_NUM":64}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::ShrinkCompileInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Shrink")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"lambd", Ops::NN::AnyValue::CreateFrom<float>(lambd)},
                                  {"bias", Ops::NN::AnyValue::CreateFrom<float>(bias)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Shrink");
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto status = opImpl->tiling(context);
    if (status == ge::GRAPH_SUCCESS) {
        std::memcpy(&result, context->GetRawTilingData()->GetData(), sizeof(result));
        blockDim = context->GetBlockDim();
        tilingKey = context->GetTilingKey();
    }
    return status;
}

TEST(ShrinkTilingTest, EmptyTensorUsesOneCoreWithPositiveUbFactor)
{
    gert::StorageShape shape = {{0, 3}, {0, 3}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = std::numeric_limits<uint64_t>::max();
    ASSERT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(tiling.totalNum, 0);
    EXPECT_EQ(tiling.blockFactor, 0);
    EXPECT_EQ(tiling.blockRemainder, 0);
    EXPECT_GT(tiling.ubFactor, 0);
}

TEST(ShrinkTilingTest, ScalarRankZeroTreatedAsOneElement)
{
    gert::StorageShape shape = {{}, {}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = std::numeric_limits<uint64_t>::max();
    ASSERT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(tiling.totalNum, 1);
    EXPECT_EQ(tiling.blockFactor, 1);
}

TEST(ShrinkTilingTest, BalancedSplitQuotientRemainder)
{
    gert::StorageShape shape = {{65}, {65}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = std::numeric_limits<uint64_t>::max();
    ASSERT_EQ(RunTiling(shape, shape, ge::DT_FLOAT16, ge::DT_FLOAT16, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 64U);
    EXPECT_EQ(tiling.blockFactor, 1);
    EXPECT_EQ(tiling.blockRemainder, 1);
    EXPECT_GT(tiling.ubFactor, 0);
    EXPECT_FLOAT_EQ(tiling.lambd, 0.5f);
    EXPECT_FLOAT_EQ(tiling.bias, 0.0f);
}

TEST(ShrinkTilingTest, BufferModeSwitchesAtThreshold)
{
    // <= 1024 elements: single buffer (tiling key encodes bufferMode index 0)
    gert::StorageShape small = {{1024}, {1024}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = std::numeric_limits<uint64_t>::max();
    ASSERT_EQ(RunTiling(small, small, ge::DT_FLOAT16, ge::DT_FLOAT16, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingKey, 0U);

    // > 1024 elements: double buffer (tiling key encodes bufferMode index 1)
    gert::StorageShape large = {{1025}, {1025}};
    ASSERT_EQ(RunTiling(large, large, ge::DT_FLOAT16, ge::DT_FLOAT16, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingKey, 1U);
}

TEST(ShrinkTilingTest, UbBudgetIncludesBothMaskBuffers)
{
    // Per-core block is large enough that ubFactor is budget-capped, not block-capped.
    gert::StorageShape shape = {{64 * 20000}, {64 * 20000}};
    const int64_t availableUb = TILING_UT_UB_SIZE - UB_RESERVED_BYTES;
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        for (uint64_t doubleBuffer = 0; doubleBuffer <= 1; ++doubleBuffer) {
            ShrinkTilingData tiling{};
            uint32_t blockDim = 0;
            uint64_t tilingKey = std::numeric_limits<uint64_t>::max();
            ASSERT_EQ(RunTiling(shape, shape, dtype, dtype, 0.5f, 1.0f, tiling, blockDim, tilingKey),
                      ge::GRAPH_SUCCESS);
            ASSERT_GT(tiling.ubFactor, 0);
            EXPECT_EQ(tiling.ubFactor % COMPUTE_ALIGN_ELEMENTS, 0);
            const int64_t totalBytes = DataBytesPerElem(dtype, doubleBuffer) * tiling.ubFactor +
                                       2 * CalcMaskBytes(tiling.ubFactor);
            EXPECT_LE(totalBytes, availableUb);
        }
    }
}

TEST(ShrinkTilingTest, RejectsDifferentShapesWithEqualElementCounts)
{
    gert::StorageShape input = {{2, 6}, {2, 6}};
    gert::StorageShape output = {{3, 4}, {3, 4}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    EXPECT_EQ(RunTiling(input, output, ge::DT_FLOAT, ge::DT_FLOAT, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
}

TEST(ShrinkTilingTest, RejectsMixedDtypes)
{
    gert::StorageShape shape = {{64}, {64}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT16, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_BF16, ge::DT_BF16, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
}

TEST(ShrinkTilingTest, RejectsRankOverEightAndOverflow)
{
    gert::StorageShape rankNine = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    EXPECT_EQ(RunTiling(rankNine, rankNine, ge::DT_FLOAT, ge::DT_FLOAT, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
    gert::StorageShape overflow = {{std::numeric_limits<int64_t>::max(), 2},
                                   {std::numeric_limits<int64_t>::max(), 2}};
    EXPECT_EQ(RunTiling(overflow, overflow, ge::DT_FLOAT, ge::DT_FLOAT, 0.5f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
}

TEST(ShrinkTilingTest, RejectsInvalidLambdAndBias)
{
    gert::StorageShape shape = {{64}, {64}};
    ShrinkTilingData tiling{};
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    const float nanValue = std::numeric_limits<float>::quiet_NaN();
    const float infValue = std::numeric_limits<float>::infinity();
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, -1.0f, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, nanValue, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, infValue, 0.0f, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, 0.5f, nanValue, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, 0.5f, infValue, tiling, blockDim, tilingKey),
              ge::GRAPH_FAILED);
}

} // namespace
