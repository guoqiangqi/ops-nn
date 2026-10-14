/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file test_grouped_matmul_situ_quant_tiling.cpp
 * \brief Host tiling UT of GroupedMatmulSituQuant (TilingContextFaker pattern, single
 *        inline case with the business shape; extend via GetParams/ValuesIn when needed).
 */
#include <cstddef>
#include <gtest/gtest.h>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "log/log.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "matmul/grouped_matmul_situ_quant/op_host/op_tiling/grouped_matmul_situ_quant_tiling.h"
#include "matmul/grouped_matmul_situ_quant/op_kernel/arch35/grouped_matmul_situ_quant_tiling_data.h"
#include "ut_string_utils.h"

using namespace ut_str;
using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling;
using GMSQ::GroupedMatmulSituQuantTilingData;

static const string kAscend950CompileInfo = R"({
    "hardware_info": {
        "BT_SIZE": 4096, "load3d_constraints": "0",
        "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_l12bt": true,
        "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
        "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"
    }
})";

static void SetupTilingParse(const string& opType, const string& compileInfoStr, fe::PlatFormInfos& platformInfo,
                             GMSQ_HOST::GmsqCompileInfo& compileInfo)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";

    platformInfo.Init();

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_NE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo(), nullptr);
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> socVersionInfos = {
        {"SoC_version", "Ascend950"}, {"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

static uint64_t CeilAlignTo(uint64_t value, uint64_t align)
{
    return (value + align - 1UL) / align * align;
}

class TestGroupedMatmulSituQuantTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(TestGroupedMatmulSituQuantTiling, businessShapeTiling)
{
    const string opType = "GroupedMatmulSituQuant";
    // Business shape: x (21504, 3584), weight (14, 3584, 6144), E=14, N/2=3072.
    const int64_t totalM = 21504;
    const int64_t kDim = 3584;
    const int64_t nDim = 6144;
    const int64_t experts = 14;

    gert::StorageShape xShape = {{totalM, kDim}, {totalM, kDim}};
    gert::StorageShape wShape = {{experts, kDim, nDim}, {experts, kDim, nDim}};
    gert::StorageShape sShape = {{experts, 1, nDim}, {experts, 1, nDim}};
    gert::StorageShape pShape = {{totalM}, {totalM}};
    gert::StorageShape glShape = {{experts}, {experts}};
    gert::StorageShape yShape = {{totalM, nDim / 2}, {totalM, nDim / 2}};
    gert::StorageShape ysShape = {{totalM}, {totalM}};

    fe::PlatFormInfos platformInfo;
    GMSQ_HOST::GmsqCompileInfo compileInfo;
    SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo);
    ASSERT_EQ(compileInfo.aicNum, 32U);
    ASSERT_EQ(compileInfo.aivNum, 64U);

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &wShape, &sShape, &pShape, &glShape})
                      .OutputShapes({&yShape, &ysShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT4, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(2, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"linear_beta", Ops::NN::AnyValue::CreateFrom<float>(25.0f)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    // Verify the serialized tiling content.
    auto* raw = tilingContext->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    ASSERT_GE(raw->GetCapacity(), sizeof(GroupedMatmulSituQuantTilingData));
    auto* data = reinterpret_cast<const GroupedMatmulSituQuantTilingData*>(raw->GetData());
    EXPECT_EQ(data->gmm.groupNum, 14U);
    EXPECT_EQ(data->gmm.m, totalM);
    EXPECT_EQ(data->gmm.n, nDim);
    EXPECT_EQ(data->gmm.k, kDim);
    EXPECT_EQ(data->gmm.baseM, 256U);
    EXPECT_EQ(data->gmm.baseN, 256U);
    EXPECT_EQ(data->gmm.baseK, 128U);
    EXPECT_EQ(data->gmm.quantGroupSize, static_cast<uint32_t>(kDim)); // KGroupCount = 1
    EXPECT_EQ(data->gmm.quantMode, 0x2U);                             // PERCHANNEL_MODE
    EXPECT_EQ(data->gmm.groupListType, 1U);
    EXPECT_EQ(data->dsq.rowLen, static_cast<uint32_t>(totalM));
    EXPECT_EQ(data->dsq.inputWidth, static_cast<uint32_t>(nDim));
    EXPECT_EQ(data->dsq.outputWidth, static_cast<uint32_t>(nDim / 2));
    EXPECT_EQ(data->dsq.usedCoreNum, 64U); // min(totalM, aivNum)
    EXPECT_EQ(data->pre.weightPreExpanded, 0U);
    EXPECT_FLOAT_EQ(data->dsq.beta, 4.0f);
    EXPECT_FLOAT_EQ(data->dsq.linearBeta, 25.0f);

    // Workspace layout: expandedWeight(0) | tileWorkspace | gmmOut, plus the 16MB system area.
    const uint64_t expandedSize = data->pre.tileWorkspaceOffsetBytes;
    const uint64_t tileSize = data->pre.gmmOutOffsetBytes - data->pre.tileWorkspaceOffsetBytes;
    const uint64_t gmmOutSize = data->pre.userWorkspaceSizeBytes - data->pre.gmmOutOffsetBytes;
    EXPECT_EQ(expandedSize, 14UL * 3584UL * 6144UL);                 // already 512B-aligned
    EXPECT_EQ(tileSize, 32UL * CeilAlignTo(256UL * 256UL * 2UL, 512UL));
    EXPECT_EQ(gmmOutSize, CeilAlignTo(21504UL * 6144UL * 2UL, 512UL));
    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    ASSERT_NE(workspaces, nullptr);
    EXPECT_EQ(workspaces[0], 16UL * 1024UL * 1024UL + data->pre.userWorkspaceSizeBytes);
}

TEST_F(TestGroupedMatmulSituQuantTiling, preExpandedInt8SkipsExpandedWeightWorkspace)
{
    const string opType = "GroupedMatmulSituQuant";
    const int64_t totalM = 1024;
    const int64_t kDim = 3584;
    const int64_t nDim = 6144;
    const int64_t experts = 14;

    gert::StorageShape xShape = {{totalM, kDim}, {totalM, kDim}};
    gert::StorageShape wShape = {{experts, kDim, nDim}, {experts, kDim, nDim}};
    gert::StorageShape sShape = {{experts, 1, nDim}, {experts, 1, nDim}};
    gert::StorageShape pShape = {{totalM}, {totalM}};
    gert::StorageShape glShape = {{experts}, {experts}};
    gert::StorageShape yShape = {{totalM, nDim / 2}, {totalM, nDim / 2}};
    gert::StorageShape ysShape = {{totalM}, {totalM}};

    fe::PlatFormInfos platformInfo;
    GMSQ_HOST::GmsqCompileInfo compileInfo;
    SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &wShape, &sShape, &pShape, &glShape})
                      .OutputShapes({&yShape, &ysShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(2, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"linear_beta", Ops::NN::AnyValue::CreateFrom<float>(25.0f)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    auto* raw = tilingContext->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    auto* data = reinterpret_cast<const GroupedMatmulSituQuantTilingData*>(raw->GetData());
    EXPECT_EQ(data->pre.weightPreExpanded, 1U);
    EXPECT_EQ(data->pre.tileWorkspaceOffsetBytes, 0UL);
    EXPECT_EQ(data->gmm.baseM, 64U);
    const uint64_t tileSize = 32UL * CeilAlignTo(64UL * 256UL * 2UL, 512UL);
    const uint64_t gmmOutSize = CeilAlignTo(1024UL * 6144UL * 2UL, 512UL);
    EXPECT_EQ(data->pre.gmmOutOffsetBytes, tileSize);
    EXPECT_EQ(data->pre.userWorkspaceSizeBytes, tileSize + gmmOutSize);
    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    ASSERT_NE(workspaces, nullptr);
    EXPECT_EQ(workspaces[0], 16UL * 1024UL * 1024UL + tileSize + gmmOutSize);
}

TEST_F(TestGroupedMatmulSituQuantTiling, mxFp8Fp4UsesComponentTilingAndOutputOnlyWorkspace)
{
    const string opType = "GroupedMatmulSituQuant";
    constexpr int64_t totalM = 1024;
    constexpr int64_t kDim = 3584;
    constexpr int64_t nDim = 6144;
    constexpr int64_t experts = 14;
    constexpr int64_t scaleK = kDim / 32;

    gert::StorageShape xShape = {{totalM, kDim}, {totalM, kDim}};
    gert::StorageShape wShape = {{experts, kDim, nDim}, {experts, kDim, nDim}};
    gert::StorageShape sbShape = {{experts, nDim, scaleK}, {experts, nDim, scaleK}};
    gert::StorageShape saShape = {{totalM, kDim / 64, 2}, {totalM, kDim / 64, 2}};
    gert::StorageShape glShape = {{experts}, {experts}};
    gert::StorageShape yShape = {{totalM, nDim / 2}, {totalM, nDim / 2}};
    gert::StorageShape ysShape = {{totalM}, {totalM}};

    fe::PlatFormInfos platformInfo;
    GMSQ_HOST::GmsqCompileInfo compileInfo;
    SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo);
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &wShape, &sbShape, &saShape, &glShape})
                      .OutputShapes({&yShape, &ysShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"linear_beta", Ops::NN::AnyValue::CreateFrom<float>(25.0f)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    auto* data = reinterpret_cast<const GroupedMatmulSituQuantTilingData*>(
        tilingContext->GetRawTilingData()->GetData());
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->pre.gmmMode, 1U);
    EXPECT_EQ(data->mxGmm.groupNum, experts);
    EXPECT_EQ(data->mxGmm.kSize, kDim);
    EXPECT_EQ(data->mxGmm.nSize, nDim);
    EXPECT_EQ(data->mxGmm.mainBlockSize, 256U);
    EXPECT_EQ(data->mxGmm.mainBlockCount, 24U);
    EXPECT_EQ(data->mxGmm.cubeNumBlocksN, 24U);
    EXPECT_EQ(data->pre.gmmOutOffsetBytes, 0UL);
    EXPECT_EQ(data->pre.userWorkspaceSizeBytes, CeilAlignTo(totalM * nDim * 2UL, 512UL));
}

TEST_F(TestGroupedMatmulSituQuantTiling, oddWeightNRejected)
{
    const string opType = "GroupedMatmulSituQuant";
    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape wShape = {{2, 64, 33}, {2, 64, 33}}; // odd N must be rejected
    gert::StorageShape sShape = {{2, 1, 33}, {2, 1, 33}};
    gert::StorageShape pShape = {{4}, {4}};
    gert::StorageShape glShape = {{2}, {2}};
    gert::StorageShape yShape = {{4, 16}, {4, 16}};
    gert::StorageShape ysShape = {{4}, {4}};

    fe::PlatFormInfos platformInfo;
    GMSQ_HOST::GmsqCompileInfo compileInfo;
    SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &wShape, &sShape, &pShape, &glShape})
                      .OutputShapes({&yShape, &ysShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT4, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(2, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"linear_beta", Ops::NN::AnyValue::CreateFrom<float>(25.0f)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}
