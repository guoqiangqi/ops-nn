/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>
#include "log/log.h"
#include "ut_op_util.h"
#include "kernel_run_context_faker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "control/sleep/op_kernel/sleep_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SleepTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "SleepTilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SleepTilingTest TearDown" << std::endl;
    }
};

static void InitPlatformInfo(gert::TilingContext* tilingContext, const std::string& socVersion)
{
    map<string, string> soc_version_infos = {{"Short_SoC_version", socVersion}, {"NpuArch", "3510"}};
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 64,
                          "cube_core_cnt": 64, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                          })";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1650";

    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
}

static gert::KernelRunContextHolder RunTiling(int64_t cycles, const std::string& socVersion)
{
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    gert::StorageShape cyclesShape({1});
    int64_t cyclesValue = cycles;

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 0)
                      .InputShape({&cyclesShape})
                      .InputDataType({ge::DT_INT64})
                      .ConstInputData({reinterpret_cast<uint8_t*>(&cyclesValue), sizeof(int64_t)})
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    InitPlatformInfo(tilingContext, socVersion);
    return holder;
}

TEST_F(SleepTilingTest, Ascend950_cycles_pass_through)
{
    int64_t cycles = 1650000;
    auto holder = RunTiling(cycles, "Ascend950");

    std::string opType("Sleep");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    auto* tilingData = tilingContext->GetTilingData<SleepTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->cycles, cycles);

    EXPECT_EQ(tilingContext->GetBlockDim(), 1U);
}

TEST_F(SleepTilingTest, Ascend950_cycles_minimum)
{
    int64_t cycles = 1;
    auto holder = RunTiling(cycles, "Ascend950");

    std::string opType("Sleep");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    auto* tilingData = tilingContext->GetTilingData<SleepTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->cycles, 1);
}

TEST_F(SleepTilingTest, cycles_zero_failed)
{
    int64_t cycles = 0;
    auto holder = RunTiling(cycles, "Ascend950");

    std::string opType("Sleep");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(SleepTilingTest, cycles_negative_failed)
{
    int64_t cycles = -100;
    auto holder = RunTiling(cycles, "Ascend950");

    std::string opType("Sleep");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(SleepTilingTest, cycles_exceed_upper_limit_failed)
{
    int64_t cycles = 100000000000LL + 1; // 1e11 + 1
    auto holder = RunTiling(cycles, "Ascend950");

    std::string opType("Sleep");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(SleepTilingTest, unsupported_soc_failed)
{
    int64_t cycles = 1000000;
    auto holder = RunTiling(cycles, "Ascend910B");

    std::string opType("Sleep");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}
