/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_fused_cross_entropy_loss_with_max_sum_arch3510_tiling.cpp
 * \brief FusedCrossEntropyLossWithMaxSum regbase(ascend950) tiling ut
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

#include "../../../op_kernel/arch35/fused_cross_entropy_loss_with_max_sum_tiling_data.h"

using namespace std;
using namespace ge;

class FusedCrossEntropyLossWithMaxSumArch3510Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedCrossEntropyLossWithMaxSumArch3510Tiling SetUp" << std::endl; }

    static void TearDownTestCase()
    {
        std::cout << "FusedCrossEntropyLossWithMaxSumArch3510Tiling TearDown" << std::endl;
    }
};

static void InitRegbasePlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                                map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                                map<string, string>& socVersion)
{
    string hardwareInfo = R"({
        "hardware_info": {"UB_SIZE": 253952, "CORE_NUM": 56, "vector_core_cnt": 56, "socVersion": "Ascend950"}
                          })";
    GetPlatFormInfos(hardwareInfo.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platFormInfo.Init();
}

struct FusedCeMaxSumUtCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t sysWorkspaceSize = 0;
    int64_t ubSizePlatForm = 0;
};

static void DoRegbaseTiling(gert::KernelRunContextHolder& holder, fe::PlatFormInfos& platFormInfo,
                            map<string, string>& socInfos, map<string, string>& aicoreSpec,
                            map<string, string>& intrinsics, map<string, string>& socVersionInfos,
                            uint64_t expectTilingKey, int64_t expectBlockDim,
                            FusedCrossEntropyLossWithMaxSumRegBaseTilingData& tilingDataOut)
{
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    std::string op_type("FusedCrossEntropyLossWithMaxSum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), expectTilingKey);
    EXPECT_EQ(tiling_context->GetBlockDim(), expectBlockDim);
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    memcpy(&tilingDataOut, raw_tiling_data->GetData(), sizeof(FusedCrossEntropyLossWithMaxSumRegBaseTilingData));
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_tiling_full_fp32)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitRegbasePlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos);

    FusedCeMaxSumUtCompileInfo compileInfo;
    gert::StorageShape input0 = {{1024}, {1024}};
    gert::StorageShape input1 = {{1024}, {1024}};
    gert::StorageShape input2 = {{1024}, {1024}};
    gert::StorageShape input3 = {{1024}, {1024}};
    gert::StorageShape input4 = {{1024}, {1024}};
    gert::StorageShape input5 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape output0 = {{1024}, {1024}};
    gert::StorageShape output1 = {{1024, 4096}, {1024, 4096}};

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0, &input1, &input2, &input3, &input4, &input5})
                      .OutputShapes({&output0, &output1})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    FusedCrossEntropyLossWithMaxSumRegBaseTilingData tilingData;
    // full路径(schId=0)：bt=1024, CORE_NUM=56(950PR实测) -> 16核各19行+40核各18行；vPerLoop =
    // FloorAlign((253952-3328)/128, 64) = 1920
    DoRegbaseTiling(holder, platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos, 0, 56, tilingData);
    EXPECT_EQ(tilingData.formerCoreNum, 16);
    EXPECT_EQ(tilingData.formerRows, 19);
    EXPECT_EQ(tilingData.latterRows, 18);
    EXPECT_EQ(tilingData.vPerLoop, 1920);
    EXPECT_EQ(tilingData.vLen, 4096);
    EXPECT_EQ(tilingData.vCores, 1);
    EXPECT_EQ(tilingData.vChunk, 4096);
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_tiling_full_bf16_small_bt)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitRegbasePlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos);

    FusedCeMaxSumUtCompileInfo compileInfo;
    gert::StorageShape input0 = {{8}, {8}};
    gert::StorageShape input1 = {{8}, {8}};
    gert::StorageShape input2 = {{8}, {8}};
    gert::StorageShape input3 = {{8}, {8}};
    gert::StorageShape input4 = {{8}, {8}};
    gert::StorageShape input5 = {{8, 128}, {8, 128}};
    gert::StorageShape output0 = {{8}, {8}};
    gert::StorageShape output1 = {{8, 128}, {8, 128}};

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0, &input1, &input2, &input3, &input4, &input5})
                      .OutputShapes({&output0, &output1})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    FusedCrossEntropyLossWithMaxSumRegBaseTilingData tilingData;
    // bt=8 < CORE_NUM=64 -> 启用8核每核1行；v=128整载，vPerLoop=128
    DoRegbaseTiling(holder, platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos, 0, 8, tilingData);
    EXPECT_EQ(tilingData.formerCoreNum, 0);
    EXPECT_EQ(tilingData.formerRows, 2);
    EXPECT_EQ(tilingData.latterRows, 1);
    EXPECT_EQ(tilingData.vPerLoop, 128);
    EXPECT_EQ(tilingData.vLen, 128);
    EXPECT_EQ(tilingData.vCores, 1);
    EXPECT_EQ(tilingData.vChunk, 128);
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_tiling_for_memory)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitRegbasePlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos);

    FusedCeMaxSumUtCompileInfo compileInfo;
    gert::StorageShape input0 = {{1024}, {1024}};
    gert::StorageShape input1 = {{1024}, {1024}};
    gert::StorageShape input2 = {{1024}, {1024}};
    gert::StorageShape output0 = {{1024}, {1024}};
    gert::StorageShape output1 = {{1024, 4096}, {1024, 4096}};

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input0, &input1, &input2})
                      .OutputShapes({&output0, &output1})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    FusedCrossEntropyLossWithMaxSumRegBaseTilingData tilingData;
    // 省显存路径(schId=1)：elementsNumber = FloorAlign((253952-2048)/24, 64) = 10496
    DoRegbaseTiling(holder, platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos, 1, 56, tilingData);
    EXPECT_EQ(tilingData.formerCoreNum, 16);
    EXPECT_EQ(tilingData.latterRows, 18);
    EXPECT_EQ(tilingData.elementsNumber, 10496);
    EXPECT_EQ(tilingData.vCores, 1);
    EXPECT_EQ(tilingData.vChunk, 0);
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_tiling_full_fp16_v_split)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitRegbasePlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos);

    FusedCeMaxSumUtCompileInfo compileInfo;
    gert::StorageShape input0 = {{8}, {8}};
    gert::StorageShape input1 = {{8}, {8}};
    gert::StorageShape input2 = {{8}, {8}};
    gert::StorageShape input3 = {{8}, {8}};
    gert::StorageShape input4 = {{8}, {8}};
    gert::StorageShape input5 = {{8, 8192}, {8, 8192}};
    gert::StorageShape output0 = {{8}, {8}};
    gert::StorageShape output1 = {{8, 8192}, {8, 8192}};

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0, &input1, &input2, &input3, &input4, &input5})
                      .OutputShapes({&output0, &output1})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    FusedCrossEntropyLossWithMaxSumRegBaseTilingData tilingData;
    // v切分：bt=8 < CORE_NUM=56，fp16 vPerLoop=2560 -> vCoresNeed=ceil(8192/2560)=4, vCoresMax=56/8=7
    // -> vCores=4，rowCores=8，总核数=32，vChunk=2048
    DoRegbaseTiling(holder, platFormInfo, socInfos, aicoreSpec, intrinsics, socVersionInfos, 0, 32, tilingData);
    EXPECT_EQ(tilingData.formerCoreNum, 0);
    EXPECT_EQ(tilingData.formerRows, 2);
    EXPECT_EQ(tilingData.latterRows, 1);
    EXPECT_EQ(tilingData.vPerLoop, 2560);
    EXPECT_EQ(tilingData.vLen, 8192);
    EXPECT_EQ(tilingData.vCores, 4);
    EXPECT_EQ(tilingData.vChunk, 2048);
}

static ge::graphStatus CheckRegbaseShapes(std::vector<gert::StorageShape> shapes, bool fullPath,
                                          ge::DataType vocabDtype = ge::DT_FLOAT, uint32_t invalidIndex = 8,
                                          ge::DataType invalidDtype = ge::DT_FLOAT)
{
    fe::PlatFormInfos platform;
    map<string, string> socInfos, aicoreSpec, intrinsics;
    map<string, string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitRegbasePlatForm(platform, socInfos, aicoreSpec, intrinsics, version);
    platform.SetPlatformRes("SoCInfo", socInfos);
    platform.SetPlatformRes("AICoreSpec", aicoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platform.SetPlatformRes("version", version);
    FusedCeMaxSumUtCompileInfo compileInfo;
    auto data = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    auto faker = gert::TilingContextFaker();
    faker.NodeIoNum(fullPath ? 6 : 3, 2)
        .OutputShapes({&shapes[6], &shapes[7]})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .NodeInputTd(0, invalidIndex == 0 ? invalidDtype : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, invalidIndex == 1 ? invalidDtype : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, invalidIndex == 2 ? invalidDtype : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, invalidIndex == 6 ? invalidDtype : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, invalidIndex == 7 ? invalidDtype : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .TilingData(data.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    if (fullPath) {
        faker.IrInstanceNum({1, 1, 1, 1, 1, 1})
            .InputShapes({&shapes[0], &shapes[1], &shapes[2], &shapes[3], &shapes[4], &shapes[5]})
            .NodeInputTd(3, invalidIndex == 3 ? invalidDtype : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(4, invalidIndex == 4 ? invalidDtype : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(5, invalidIndex == 5 ? invalidDtype : vocabDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    } else {
        faker.IrInstanceNum({1, 1, 1}).InputShapes({&shapes[0], &shapes[1], &shapes[2]});
    }
    auto holder = faker.Build();
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedCrossEntropyLossWithMaxSum")->tiling;
    return tiling(holder.GetContext<gert::TilingContext>());
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_reject_mismatched_buffers)
{
    std::vector<gert::StorageShape> shapes = {{{8}, {8}}, {{8}, {8}},         {{8}, {8}}, {{8}, {8}},
                                              {{8}, {8}}, {{8, 64}, {8, 64}}, {{8}, {8}}, {{8, 64}, {8, 64}}};
    for (bool fullPath : {false, true}) {
        SCOPED_TRACE(fullPath);
        EXPECT_EQ(CheckRegbaseShapes(shapes, fullPath), ge::GRAPH_SUCCESS);
        for (size_t index : {1U, 2U, 6U}) {
            SCOPED_TRACE(index);
            auto invalid = shapes;
            invalid[index] = {{4}, {4}};
            EXPECT_EQ(CheckRegbaseShapes(invalid, fullPath), ge::GRAPH_FAILED);
        }
    }
    shapes[7] = {{8, 32}, {8, 32}};
    EXPECT_EQ(CheckRegbaseShapes(shapes, true), ge::GRAPH_FAILED);
    // Memory-only execution must continue to ignore the softmax placeholder.
    shapes[7] = {{1}, {1}};
    EXPECT_EQ(CheckRegbaseShapes(shapes, false), ge::GRAPH_SUCCESS);
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_reject_missing_dimensions)
{
    std::vector<gert::StorageShape> shapes = {{{8}, {8}}, {{8}, {8}},         {{8}, {8}}, {{8}, {8}},
                                              {{8}, {8}}, {{8, 64}, {8, 64}}, {{8}, {8}}, {{8, 64}, {8, 64}}};
    auto invalid = shapes;
    for (size_t index : {0U, 1U, 2U, 6U}) {
        invalid[index] = {{}, {}};
    }
    EXPECT_EQ(CheckRegbaseShapes(invalid, true), ge::GRAPH_FAILED);
    EXPECT_EQ(CheckRegbaseShapes(invalid, false), ge::GRAPH_FAILED);
    for (auto vocab : {gert::StorageShape{{}, {}}, gert::StorageShape{{8}, {8}}}) {
        invalid = shapes;
        invalid[5] = invalid[7] = vocab;
        EXPECT_EQ(CheckRegbaseShapes(invalid, true), ge::GRAPH_FAILED);
    }
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_reject_multidimensional_rows)
{
    std::vector<gert::StorageShape> shapes = {{{2}, {2}}, {{2}, {2}},       {{2}, {2}}, {{2}, {2}},
                                              {{2}, {2}}, {{2, 5}, {2, 5}}, {{2}, {2}}, {{2, 5}, {2, 5}}};
    for (bool fullPath : {false, true}) {
        EXPECT_EQ(CheckRegbaseShapes(shapes, fullPath), ge::GRAPH_SUCCESS);
        auto invalid = shapes;
        for (size_t index : {0U, 1U, 2U, 6U}) {
            invalid[index] = {{2, 3}, {2, 3}};
        }
        EXPECT_EQ(CheckRegbaseShapes(invalid, fullPath), ge::GRAPH_FAILED);
    }
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_reject_multidimensional_vocab)
{
    std::vector<gert::StorageShape> shapes = {{{2}, {2}}, {{2}, {2}},       {{2}, {2}}, {{2}, {2}},
                                              {{2}, {2}}, {{2, 3}, {2, 3}}, {{2}, {2}}, {{2, 3}, {2, 3}}};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        SCOPED_TRACE(dtype);
        EXPECT_EQ(CheckRegbaseShapes(shapes, true, dtype), ge::GRAPH_SUCCESS);
        auto invalid = shapes;
        // Keep dim0 and both output shapes consistent to isolate the rank violation.
        invalid[5] = invalid[7] = {{2, 3, 4}, {2, 3, 4}};
        EXPECT_EQ(CheckRegbaseShapes(invalid, true, dtype), ge::GRAPH_FAILED);
    }
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_large_half_vocab_remains_supported)
{
    // Descriptor-only test: output row stride exceeds UINT32_MAX; no huge allocation.
    const int64_t v = (int64_t{1} << 30) + 2560;
    std::vector<gert::StorageShape> shapes = {{{57}, {57}}, {{57}, {57}},       {{57}, {57}}, {{57}, {57}},
                                              {{57}, {57}}, {{57, v}, {57, v}}, {{57}, {57}}, {{57, v}, {57, v}}};
    EXPECT_EQ(CheckRegbaseShapes(shapes, true, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(CheckRegbaseShapes(shapes, true, ge::DT_BF16), ge::GRAPH_SUCCESS);
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_reject_unsupported_dtypes)
{
    std::vector<gert::StorageShape> shapes = {{{8}, {8}}, {{8}, {8}},         {{8}, {8}}, {{8}, {8}},
                                              {{8}, {8}}, {{8, 64}, {8, 64}}, {{8}, {8}}, {{8, 64}, {8, 64}}};
    for (auto dtype : {ge::DT_BOOL, ge::DT_DOUBLE, ge::DT_INT64, ge::DT_UINT8, ge::DT_INT16, ge::DT_INT8}) {
        for (uint32_t index : {0U, 1U, 2U, 5U, 6U, 7U}) {
            SCOPED_TRACE(index);
            SCOPED_TRACE(dtype);
            EXPECT_EQ(CheckRegbaseShapes(shapes, true, ge::DT_FLOAT, index, dtype), ge::GRAPH_FAILED);
            if (index != 5 && index != 7) {
                EXPECT_EQ(CheckRegbaseShapes(shapes, false, ge::DT_FLOAT, index, dtype), ge::GRAPH_FAILED);
            }
        }
    }
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_capacity_boundaries)
{
    struct CapacityCase {
        int64_t bt;
        int64_t v;
        ge::DataType dtype;
    };
    const CapacityCase cases[] = {
        {1, 2147483646, ge::DT_FLOAT16}, {1, 2147483647, ge::DT_FLOAT16}, {32768, 65536, ge::DT_FLOAT16},
        {65535, 65537, ge::DT_FLOAT16},  {65536, 65536, ge::DT_FLOAT16},  {641, 6700417, ge::DT_FLOAT16},
        {1, 1073741823, ge::DT_FLOAT},   {32768, 32768, ge::DT_FLOAT},    {5, 214748365, ge::DT_FLOAT}};
    for (const auto& item : cases) {
        const auto bt = item.bt;
        const auto v = item.v;
        std::vector<gert::StorageShape> shapes = {{{bt}, {bt}}, {{bt}, {bt}},       {{bt}, {bt}}, {{bt}, {bt}},
                                                  {{bt}, {bt}}, {{bt, v}, {bt, v}}, {{bt}, {bt}}, {{bt, v}, {bt, v}}};
        EXPECT_EQ(CheckRegbaseShapes(shapes, true, item.dtype), ge::GRAPH_SUCCESS);
    }
    for (int64_t bt : {2147483646LL, 2147483647LL, 2147483648LL}) {
        std::vector<gert::StorageShape> shapes = {{{bt}, {bt}}, {{bt}, {bt}}, {{bt}, {bt}}, {{bt}, {bt}},
                                                  {{bt}, {bt}}, {{1}, {1}},   {{bt}, {bt}}, {{1}, {1}}};
        EXPECT_EQ(CheckRegbaseShapes(shapes, false), ge::GRAPH_SUCCESS);
    }
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_wide_stride_boundaries)
{
    constexpr int64_t maxV = ((int64_t{1} << 40) - 1) / 4;
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int64_t v : {(int64_t{1} << 30) - 1, int64_t{1} << 30, (int64_t{1} << 30) + 1, (int64_t{1} << 31) - 1,
                          int64_t{1} << 31, (int64_t{1} << 31) + 1, maxV - 1, maxV, maxV + 1}) {
            SCOPED_TRACE(dtype);
            SCOPED_TRACE(v);
            // 57 rows force a two-row tile on the 56-core platform. Descriptors
            // exercise the real tiling without allocating multi-terabyte tensors.
            std::vector<gert::StorageShape> shapes = {{{57}, {57}}, {{57}, {57}},      {{57}, {57}},
                                                      {{57}, {57}}, {{57}, {57}},      {{57, v}, {57, v}},
                                                      {{57}, {57}}, {{57, v}, {57, v}}};
            EXPECT_EQ(CheckRegbaseShapes(shapes, true, dtype), v <= maxV ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
        }
    }
}

TEST_F(FusedCrossEntropyLossWithMaxSumArch3510Tiling, test_regbase_reject_byte_offset_overflow)
{
    constexpr int64_t v = 64;
    constexpr int64_t maxBt = INT64_MAX / 4 / v;
    for (int64_t bt : {maxBt, maxBt + 1}) {
        std::vector<gert::StorageShape> shapes = {{{bt}, {bt}}, {{bt}, {bt}},       {{bt}, {bt}}, {{bt}, {bt}},
                                                  {{bt}, {bt}}, {{bt, v}, {bt, v}}, {{bt}, {bt}}, {{bt, v}, {bt, v}}};
        EXPECT_EQ(CheckRegbaseShapes(shapes, true), bt <= maxBt ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
    }
}
