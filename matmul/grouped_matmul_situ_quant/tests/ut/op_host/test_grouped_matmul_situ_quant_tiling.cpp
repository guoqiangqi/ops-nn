/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MX-only host tiling tests for GroupedMatmulSituQuant.
 */
#include <gtest/gtest.h>
#include <map>
#include <string>

#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "ut_string_utils.h"
#include "matmul/grouped_matmul_situ_quant/op_host/op_tiling/grouped_matmul_situ_quant_tiling.h"
#include "matmul/grouped_matmul_situ_quant/op_kernel/arch35/grouped_matmul_situ_quant_tiling_data.h"

using namespace ge;
using namespace optiling;
using namespace std;
using namespace ut_str;
using GMSQ::GroupedMatmulSituQuantTilingData;

static const string kAscend950CompileInfo = R"({
    "hardware_info": {
        "BT_SIZE": 4096, "load3d_constraints": "0",
        "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_l12bt": true,
        "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
        "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"
    }
})";

static void ConfigurePlatform(fe::PlatFormInfos& platformInfo)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> version = {{"SoC_version", "Ascend950"},
                                   {"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", version);
}

static void SetupTilingParse(fe::PlatFormInfos& platformInfo, GMSQ_HOST::GmsqCompileInfo& compileInfo)
{
    platformInfo.Init();
    auto holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(kAscend950CompileInfo.c_str()),
                               reinterpret_cast<void*>(&platformInfo)})
                      .Outputs({&compileInfo})
                      .Build();
    auto* context = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    ASSERT_TRUE(context->GetPlatformInfo()->Init());
    ConfigurePlatform(*context->GetPlatformInfo());
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupedMatmulSituQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    ASSERT_EQ(impl->tiling_parse(holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

static void CheckMxTiling(int64_t totalM, int64_t experts, int64_t kDim, int64_t nDim,
                          float linearBeta = 25.0f)
{
    gert::StorageShape xShape = {{totalM, kDim}, {totalM, kDim}};
    // Logical view is [E,K,N]; the storage shape matches the A5 FRACTAL_NZ
    // business input, e.g. [28,112,384,16,32] for K=3584,N=6144.
    gert::StorageShape wShape = {{experts, kDim, nDim},
                                 {experts, kDim / 32, nDim / 16, 16, 32}};
    gert::StorageShape sbShape = {{experts, nDim, kDim / 64, 2}, {experts, nDim, kDim / 64, 2}};
    gert::StorageShape saShape = {{totalM, kDim / 64, 2}, {totalM, kDim / 64, 2}};
    gert::StorageShape glShape = {{experts}, {experts}};
    gert::StorageShape yShape = {{totalM, nDim / 2}, {totalM, nDim / 2}};
    gert::StorageShape ysShape = {{totalM, (nDim / 2 + 63) / 64, 2},
                                  {totalM, (nDim / 2 + 63) / 64, 2}};

    fe::PlatFormInfos platformInfo;
    GMSQ_HOST::GmsqCompileInfo compileInfo;
    SetupTilingParse(platformInfo, compileInfo);
    ASSERT_EQ(compileInfo.aicNum, 32U);
    ASSERT_EQ(compileInfo.aivNum, 64U);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("GroupedMatmulSituQuant")
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &wShape, &sbShape, &saShape, &glShape})
                      .OutputShapes({&yShape, &ysShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"linear_beta", Ops::NN::AnyValue::CreateFrom<float>(linearBeta)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ConfigurePlatform(*context->GetPlatformInfo());
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupedMatmulSituQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetBlockDim(), 32U);

    auto* data = reinterpret_cast<const GroupedMatmulSituQuantTilingData*>(
        context->GetRawTilingData()->GetData());
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->mxGmm.groupNum, static_cast<uint32_t>(experts));
    EXPECT_EQ(data->mxGmm.kSize, static_cast<uint64_t>(kDim));
    EXPECT_EQ(data->mxGmm.nSize, static_cast<uint64_t>(nDim));
    const bool compactSmallM = nDim == 6144 && totalM >= experts && totalM <= experts * 128;
    EXPECT_EQ(data->mxGmm.baseM, compactSmallM ? 128U : 256U);
    if (compactSmallM) {
        // Same actual N192 MMAD width as FULL-N A5 GMM; 16 gate/up pairs.
        EXPECT_EQ(data->mxGmm.mainBlockSize, 192U);
        EXPECT_EQ(data->mxGmm.mainBlockCount, 16U);
        EXPECT_EQ(data->mxGmm.firstTailBlockCount, 0U);
        EXPECT_EQ(data->mxGmm.secondTailBlockCount, 0U);
    } else if (nDim == 6144) {
        // The scheduler works on H=N/2: 3072 / 32 = 96 columns per cube core.
        EXPECT_EQ(data->mxGmm.mainBlockCount, 0U);
        EXPECT_EQ(data->mxGmm.firstTailBlockSize, 96U);
        EXPECT_EQ(data->mxGmm.firstTailBlockCount, 32U);
        EXPECT_EQ(data->mxGmm.secondTailBlockCount, 0U);
    } else if (nDim == 256) {
        EXPECT_EQ(data->mxGmm.mainBlockCount, 0U);
        if (experts >= 32) {
            // Enough expert groups already fill all cube cores. Keep H=128 as
            // one aligned block; this is the AlignUp N-resplit branch.
            EXPECT_EQ(data->mxGmm.firstTailBlockSize, 128U);
            EXPECT_EQ(data->mxGmm.firstTailBlockCount, 1U);
        } else {
            // H=128 is split into two paired N64 tasks to improve occupancy.
            EXPECT_EQ(data->mxGmm.firstTailBlockSize, 64U);
            EXPECT_EQ(data->mxGmm.firstTailBlockCount, 2U);
        }
        EXPECT_EQ(data->mxGmm.secondTailBlockCount, 0U);
    } else if (nDim == 64) {
        EXPECT_EQ(data->mxGmm.mainBlockCount, 0U);
        EXPECT_EQ(data->mxGmm.firstTailBlockSize, 32U);
        EXPECT_EQ(data->mxGmm.firstTailBlockCount, 1U);
        EXPECT_EQ(data->mxGmm.secondTailBlockCount, 0U);
    }
    EXPECT_EQ(data->situ.beta, 4.0f);
    EXPECT_EQ(data->situ.linearBeta, linearBeta);
    EXPECT_EQ(data->situ.activateLeft, 1);
    EXPECT_EQ(data->situ.hasLinearBeta, linearBeta > 0.0f ? 1 : 0);
    ASSERT_EQ(context->GetWorkspaceNum(), 1U);
    const auto* workspaceSizes = context->GetWorkspaceSizes(1);
    ASSERT_NE(workspaceSizes, nullptr);
    EXPECT_EQ(workspaceSizes[0], 16U * 1024U * 1024U);
}

TEST(GroupedMatmulSituQuantTiling, HistoricalSmallBusinessAlignsActualA5N)
{
    CheckMxTiling(1024, 14, 3584, 6144);
}

TEST(GroupedMatmulSituQuantTiling, LargeBusinessRetainsEstablishedM256N96)
{
    CheckMxTiling(21504, 14, 3584, 6144);
}

TEST(GroupedMatmulSituQuantTiling, SingleRowRetainsEstablishedOccupancyPolicy)
{
    CheckMxTiling(1, 14, 3584, 6144);
}

TEST(GroupedMatmulSituQuantTiling, MTailUsesA5BaseM)
{
    CheckMxTiling(300, 2, 512, 256);
}

TEST(GroupedMatmulSituQuantTiling, SmallNWithEnoughExpertsUsesAlignedSingleBlock)
{
    CheckMxTiling(32, 32, 256, 256);
}

TEST(GroupedMatmulSituQuantTiling, A5BusinessShape)
{
    CheckMxTiling(1539, 28, 3584, 6144);
}

TEST(GroupedMatmulSituQuantTiling, EmptyExpertShapeUsesA5SmallNResplit)
{
    CheckMxTiling(16, 4, 256, 64);
}

TEST(GroupedMatmulSituQuantTiling, LinearBetaOffSelectsNoLinearBranch)
{
    CheckMxTiling(32, 2, 256, 64, 0.0f);
}
