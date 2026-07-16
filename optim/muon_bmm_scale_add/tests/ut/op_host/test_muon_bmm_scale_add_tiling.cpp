/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <utility>

#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "optim/muon_bmm_scale_add/op_host/op_tiling/arch35/muon_bmm_scale_add_tiling.h"
#include "platform/platform_infos_def.h"

using optiling::muon_bmm_scale_add::DecodeAsw;
using optiling::muon_bmm_scale_add::GetAswWindowLen;
using optiling::muon_bmm_scale_add::MuonBmmScaleAddAswCoord;
using optiling::muon_bmm_scale_add::MuonBmmScaleAddCompileInfo;
using optiling::muon_bmm_scale_add::TilingForMuonBmmScaleAdd;

namespace {

constexpr uint64_t NO_BETA_TILING_KEY = 0;
constexpr uint64_t HAS_BETA_TILING_KEY = 1;
constexpr size_t TILING_BUFFER_CAPACITY = 4096;

struct MuonTilingCase {
    const char* name;
    uint64_t batch;
    uint64_t m;
    uint64_t n;
    uint64_t k;
    float alpha;
    float beta;
    uint32_t aicNum;
    uint64_t tilingKey;
    uint64_t taskNum;
    uint32_t activeCoreNum;
    uint32_t roundNum;
    uint32_t mBlockNum;
    uint32_t nBlockNum;
    uint32_t mTile;
    uint32_t aswWindowLen;
};

constexpr MuonTilingCase BASELINE_CASE = {
    "baseline_no_beta", 2, 128, 256, 64, 0.5F, 1.0F, 8, NO_BETA_TILING_KEY, 8, 8, 1, 4, 1, 32, 2};

constexpr std::array<MuonTilingCase, 11> OUTPUT_CASES = {{
    BASELINE_CASE,
    {"baseline_scaled_beta", 2, 128, 256, 64, 0.5F, 0.25F, 8, HAS_BETA_TILING_KEY, 8, 8, 1, 4, 1,
     32, 2},
    {"mn_tail_two_rounds", 1, 300, 513, 128, 1.25F, -0.5F, 8, HAS_BETA_TILING_KEY, 9, 8, 2, 3, 3,
     100, 2},
    {"single_task_m1", 1, 1, 1, 32, 2.0F, 1.0F, 8, NO_BETA_TILING_KEY, 1, 1, 1, 1, 1, 2, 2},
    {"full_32_cores", 1, 1024, 512, 128, 1.0F, 1.0F, 32, NO_BETA_TILING_KEY, 32, 32, 1, 16, 2, 64,
     4},
    {"task_52_tail_round", 13, 256, 1024, 128, 0.75F, 2.0F, 32, HAS_BETA_TILING_KEY, 52, 32, 2, 1, 4,
     256, 4},
    {"asw_doc_case1_single_row", 1, 1, 128, 64, 1.0F, 1.0F, 8, NO_BETA_TILING_KEY, 1, 1, 1, 1, 1, 2, 2},
    {"asw_doc_case2_nk_tail", 1, 300, 600, 130, 1.0F, 1.0F, 4, NO_BETA_TILING_KEY, 6, 4, 2, 2, 3, 150,
     2},
    {"asw_doc_case3_snake_tail_window", 1, 1100, 600, 64, 1.0F, 1.0F, 32, NO_BETA_TILING_KEY, 33, 32, 2, 11,
     3, 100, 4},
    {"asw_doc_case4_batch_stride", 2, 300, 512, 64, 1.0F, 1.0F, 4, NO_BETA_TILING_KEY, 8, 4, 2, 2, 2, 150,
     2},
    {"asw_doc_case5_large_5012", 1, 5012, 5012, 64, 1.0F, 1.0F, 32, NO_BETA_TILING_KEY, 400, 32, 13, 20,
     20, 252, 4},
}};

struct MuonTilingResult {
    ge::graphStatus status{ge::GRAPH_FAILED};
    uint64_t tilingKey{0};
    uint32_t blockDim{0};
    size_t workspaceSize{0};
    size_t tilingDataSize{0};
    MuonBmmScaleAddTilingData tilingData{};
};

MuonBmmScaleAddCompileInfo MakeValidCompileInfo(uint32_t aicNum)
{
    MuonBmmScaleAddCompileInfo info;
    info.npuArch = NpuArch::DAV_3510;
    info.aicNum = aicNum;
    info.aivNum = 2 * aicNum;
    info.ubSize = 256 * 1024;
    info.l1Size = 512 * 1024;
    info.l0ASize = 128 * 1024;
    info.l0BSize = 128 * 1024;
    info.l0CSize = 512 * 1024;
    info.aivLocalSize = 256 * 1024;
    info.supportBf16Mmad = true;
    info.supportL0cToAiv = true;
    info.supportMixAic1To2 = true;
    return info;
}

MuonTilingResult RunMuonTiling(const MuonTilingCase& testCase, ge::DataType dtype = ge::DT_BF16,
                               NpuArch npuArch = NpuArch::DAV_3510,
                               size_t tilingCapacity = TILING_BUFFER_CAPACITY)
{
    const int64_t batch = static_cast<int64_t>(testCase.batch);
    const int64_t m = static_cast<int64_t>(testCase.m);
    const int64_t n = static_cast<int64_t>(testCase.n);
    const int64_t k = static_cast<int64_t>(testCase.k);
    gert::StorageShape x1Shape{{batch, m, k}, {batch, m, k}};
    gert::StorageShape x2Shape{{batch, k, n}, {batch, k, n}};
    gert::StorageShape biasShape{{batch, m, n}, {batch, m, n}};
    gert::StorageShape yShape{{batch, m, n}, {batch, m, n}};
    auto compileInfo = MakeValidCompileInfo(testCase.aicNum);
    compileInfo.npuArch = npuArch;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto tilingBuffer = gert::TilingData::CreateCap(tilingCapacity);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("MuonBmmScaleAdd")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, &biasShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("alpha", testCase.alpha)
                      .Attr("beta", testCase.beta)
                      .TilingData(tilingBuffer.get())
                      .Workspace(workspace)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    MuonTilingResult result;
    result.status = TilingForMuonBmmScaleAdd(context);
    if (result.status != ge::GRAPH_SUCCESS) {
        return result;
    }

    result.tilingKey = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    result.workspaceSize = context->GetWorkspaceSizes(1)[0];
    const auto* raw = context->GetRawTilingData();
    result.tilingDataSize = raw->GetDataSize();
    if (result.tilingDataSize >= sizeof(MuonBmmScaleAddTilingData)) {
        result.tilingData = *reinterpret_cast<const MuonBmmScaleAddTilingData*>(raw->GetData());
    }
    return result;
}

void ExpectTilingOutput(const MuonTilingCase& testCase, const MuonTilingResult& result)
{
    SCOPED_TRACE(testCase.name);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, testCase.tilingKey);
    EXPECT_EQ(result.blockDim, testCase.activeCoreNum);
    EXPECT_EQ(result.workspaceSize, 0U);
    EXPECT_EQ(result.tilingDataSize, sizeof(MuonBmmScaleAddTilingData));

    const auto& data = result.tilingData;
    EXPECT_EQ(data.batch, testCase.batch);
    EXPECT_EQ(data.m, testCase.m);
    EXPECT_EQ(data.n, testCase.n);
    EXPECT_EQ(data.k, testCase.k);
    EXPECT_EQ(data.taskNum, testCase.taskNum);
    EXPECT_EQ(data.coreNum, testCase.aicNum);
    EXPECT_EQ(data.activeCoreNum, testCase.activeCoreNum);
    EXPECT_EQ(data.roundNum, testCase.roundNum);
    EXPECT_EQ(data.batchSplit, 1U);
    EXPECT_EQ(data.mBlockNum, testCase.mBlockNum);
    EXPECT_EQ(data.nBlockNum, testCase.nBlockNum);
    EXPECT_EQ(data.mTile, testCase.mTile);
    EXPECT_EQ(data.nTile, 256U);
    EXPECT_EQ(data.kL1Tile, 128U);
    EXPECT_EQ(data.kL0Tile, 64U);
    EXPECT_EQ(data.cubeMAlign, 16U);
    EXPECT_EQ(data.cubeNAlign, 16U);
    EXPECT_EQ(data.cubeKAlign, 32U);
    EXPECT_EQ(data.fixpipeMAlign, 16U);
    EXPECT_EQ(data.fixpipeNAlign, 16U);
    EXPECT_EQ(data.l0ABufNum, 2U);
    EXPECT_EQ(data.l0BBufNum, 2U);
    EXPECT_EQ(data.epilogueBufNum, 1U);
    EXPECT_EQ(data.aswWindowLen, testCase.aswWindowLen);
    EXPECT_EQ(data.scheduleReserved, 0U);
    EXPECT_FLOAT_EQ(data.alpha, testCase.alpha);
    EXPECT_FLOAT_EQ(data.beta, testCase.beta);
}

} // namespace

TEST(MuonBmmScaleAddTiling, AswWindowUsesLargestFactorBelowRoot)
{
    EXPECT_EQ(GetAswWindowLen(1), 1U);
    EXPECT_EQ(GetAswWindowLen(8), 2U);
    EXPECT_EQ(GetAswWindowLen(32), 4U);
    EXPECT_EQ(GetAswWindowLen(36), 6U);
}

TEST(MuonBmmScaleAddTiling, AswDecodeCoversEachMatrixBlockOnce)
{
    constexpr uint32_t mBlocks = 5;
    constexpr uint32_t nBlocks = 3;
    constexpr uint32_t window = 4;
    bool seen[mBlocks][nBlocks] = {};
    for (uint64_t index = 0; index < static_cast<uint64_t>(mBlocks) * nBlocks; ++index) {
        MuonBmmScaleAddAswCoord coord{};
        ASSERT_TRUE(DecodeAsw(index, mBlocks, nBlocks, window, coord));
        ASSERT_LT(coord.mIndex, mBlocks);
        ASSERT_LT(coord.nIndex, nBlocks);
        EXPECT_FALSE(seen[coord.mIndex][coord.nIndex]);
        seen[coord.mIndex][coord.nIndex] = true;
    }
    for (uint32_t m = 0; m < mBlocks; ++m) {
        for (uint32_t n = 0; n < nBlocks; ++n) {
            EXPECT_TRUE(seen[m][n]);
        }
    }
}

TEST(MuonBmmScaleAddTiling, DocumentExamplesMatchAswCoordinateOrder)
{
    const auto expect = [](uint64_t index, uint32_t mBlocks, uint32_t nBlocks, uint32_t window, uint32_t m,
                            uint32_t n) {
        MuonBmmScaleAddAswCoord coord{};
        ASSERT_TRUE(DecodeAsw(index, mBlocks, nBlocks, window, coord));
        EXPECT_EQ(coord.mIndex, m);
        EXPECT_EQ(coord.nIndex, n);
    };

    expect(0, 1, 1, 2, 0, 0);

    constexpr std::array<std::pair<uint32_t, uint32_t>, 6> case2 = {{{0, 0}, {1, 0}, {0, 1},
                                                                        {1, 1}, {0, 2}, {1, 2}}};
    for (uint64_t index = 0; index < case2.size(); ++index) {
        expect(index, 2, 3, 2, case2[index].first, case2[index].second);
    }

    expect(0, 11, 3, 4, 0, 0);
    expect(11, 11, 3, 4, 3, 2);
    expect(12, 11, 3, 4, 4, 2);
    expect(18, 11, 3, 4, 10, 2);
    expect(19, 11, 3, 4, 4, 1);
    expect(25, 11, 3, 4, 10, 1);
    expect(26, 11, 3, 4, 4, 0);
    expect(31, 11, 3, 4, 9, 0);
    expect(32, 11, 3, 4, 10, 0);

    constexpr std::array<std::pair<uint32_t, uint32_t>, 4> case4 = {{{0, 0}, {1, 0}, {0, 1}, {1, 1}}};
    for (uint64_t index = 0; index < case4.size(); ++index) {
        expect(index, 2, 2, 2, case4[index].first, case4[index].second);
    }

    expect(0, 20, 20, 4, 0, 0);
    expect(19, 20, 20, 4, 3, 4);
    expect(20, 20, 20, 4, 0, 5);
    expect(79, 20, 20, 4, 3, 19);
    expect(80, 20, 20, 4, 4, 19);
    expect(99, 20, 20, 4, 7, 15);
    expect(159, 20, 20, 4, 7, 0);
    expect(160, 20, 20, 4, 8, 0);
    expect(239, 20, 20, 4, 11, 19);
    expect(240, 20, 20, 4, 12, 19);
    expect(319, 20, 20, 4, 15, 0);
    expect(320, 20, 20, 4, 16, 0);
    expect(399, 20, 20, 4, 19, 19);
}

TEST(MuonBmmScaleAddTiling, OutputsMatchExpectedForRepresentativeShapes)
{
    for (const auto& testCase : OUTPUT_CASES) {
        ExpectTilingOutput(testCase, RunMuonTiling(testCase));
    }
}

TEST(MuonBmmScaleAddTiling, RejectsUnsupportedTensorDtype)
{
    EXPECT_EQ(RunMuonTiling(BASELINE_CASE, ge::DT_FLOAT16).status, ge::GRAPH_FAILED);
}

TEST(MuonBmmScaleAddTiling, ReportsUnsupportedPlatformAsNotCapable)
{
    EXPECT_EQ(RunMuonTiling(BASELINE_CASE, ge::DT_BF16, NpuArch::DAV_2201).status, ge::GRAPH_PARAM_INVALID);
}

TEST(MuonBmmScaleAddTiling, RejectsInsufficientTilingBuffer)
{
    EXPECT_EQ(RunMuonTiling(BASELINE_CASE, ge::DT_BF16, NpuArch::DAV_3510,
                            sizeof(MuonBmmScaleAddTilingData) - 1)
                  .status,
              ge::GRAPH_FAILED);
}

TEST(MuonBmmScaleAddTiling, AcceptsKernelUint32DimensionBoundary)
{
    auto nBoundaryCase = BASELINE_CASE;
    nBoundaryCase.n = std::numeric_limits<uint32_t>::max();
    const auto nResult = RunMuonTiling(nBoundaryCase);
    ASSERT_EQ(nResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(nResult.tilingData.n, std::numeric_limits<uint32_t>::max());

    auto kBoundaryCase = BASELINE_CASE;
    kBoundaryCase.k = std::numeric_limits<uint32_t>::max();
    const auto kResult = RunMuonTiling(kBoundaryCase);
    ASSERT_EQ(kResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(kResult.tilingData.k, std::numeric_limits<uint32_t>::max());
}

TEST(MuonBmmScaleAddTiling, RejectsDimensionsBeyondKernelUint32Range)
{
    constexpr uint64_t beyondUint32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1U;

    auto nOverflowCase = BASELINE_CASE;
    nOverflowCase.n = beyondUint32;
    EXPECT_EQ(RunMuonTiling(nOverflowCase).status, ge::GRAPH_FAILED);

    auto kOverflowCase = BASELINE_CASE;
    kOverflowCase.k = beyondUint32;
    EXPECT_EQ(RunMuonTiling(kOverflowCase).status, ge::GRAPH_FAILED);
}
