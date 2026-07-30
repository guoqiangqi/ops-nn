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
 * \file test_ctc_loss_v3_grad_tiling.cpp
 * \brief CTCLossV3Grad arch35 tiling UT.
 */

#include <iostream>
#include <map>
#include <string>

#include <gtest/gtest.h>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/ctc_loss_v3_grad_tiling_arch35.h"

using namespace ge;
using namespace ut_util;

namespace {
constexpr uint64_t TILING_KEY_INT32 = 0;
constexpr size_t TILING_FIELD_COUNT = 27;
constexpr size_t ALPHA_LENGTH_IDX = 0;
constexpr size_t MAX_INPUT_LENGTH_IDX = 1;
constexpr size_t SYMBOL_SET_IDX = 2;
constexpr size_t BATCH_SIZE_IDX = 3;
constexpr size_t BLOCK_DIM_X_IDX = 9;
constexpr size_t BLOCK_DIM_Y_IDX = 10;
constexpr size_t LOG_BETA_THREAD_NUM_IDX = 12;
constexpr size_t UPDATE_LCAB_THREAD_NUM_IDX = 13;
constexpr size_t CAL_GRAD_THREAD_NUM_IDX = 14;

void InitAscend950Platform(fe::PlatFormInfos& platformInfo, std::map<std::string, std::string>& socInfos,
                           std::map<std::string, std::string>& aicoreSpec,
                           std::map<std::string, std::string>& intrinsics,
                           std::map<std::string, std::string>& socVersion)
{
    std::string compileInfoString = R"({
        "hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "CORE_NUM": 64, "socVersion": "Ascend950"}
    })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platformInfo.Init();
}
} // namespace

class CTCLossV3GradArch35Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CTCLossV3GradArch35Tiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "CTCLossV3GradArch35Tiling TearDown" << std::endl; }
};

TEST_F(CTCLossV3GradArch35Tiling, ctc_loss_v3_grad_tilingkey_fp32_int64)
{
    fe::PlatFormInfos platformInfo;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersion = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitAscend950Platform(platformInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::CTCLossV3GradForCompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape gradOutShape = {{1}, {1}};
    gert::StorageShape logProbsShape = {{32, 1, 1024}, {32, 1, 1024}};
    gert::StorageShape targetsShape = {{1, 32}, {1, 32}};
    gert::StorageShape inputLengthsShape = {{1}, {1}};
    gert::StorageShape targetLengthsShape = {{1}, {1}};
    gert::StorageShape lossShape = {{1}, {1}};
    gert::StorageShape logAlphaShape = {{1, 32, 65}, {1, 32, 65}};
    gert::StorageShape gradShape = {{32, 1, 1024}, {32, 1, 1024}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("CTCLossV3Grad")
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&gradOutShape, &logProbsShape, &targetsShape, &inputLengthsShape,
                                    &targetLengthsShape, &lossShape, &logAlphaShape})
                      .OutputShapes({&gradShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"blank", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"zero_infinity", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(workspaceSize)
                      .Build();

    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(optiling::Tiling4CTCLossV3GradForAscendC(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), TILING_KEY_INT32);
    EXPECT_EQ(tilingContext->GetBlockDim(), 64);

    auto* rawTiling = tilingContext->GetRawTilingData();
    ASSERT_NE(rawTiling, nullptr);
    ASSERT_GE(rawTiling->GetDataSize(), TILING_FIELD_COUNT * sizeof(int64_t));
    const auto* td = reinterpret_cast<const int64_t*>(rawTiling->GetData());
    EXPECT_EQ(td[MAX_INPUT_LENGTH_IDX], 32);
    EXPECT_EQ(td[ALPHA_LENGTH_IDX], 65);
    EXPECT_EQ(td[SYMBOL_SET_IDX], 1024);
    EXPECT_EQ(td[BATCH_SIZE_IDX], 1);
    EXPECT_EQ(td[BLOCK_DIM_X_IDX], 96);
    EXPECT_EQ(td[BLOCK_DIM_Y_IDX], 1);
    EXPECT_EQ(td[LOG_BETA_THREAD_NUM_IDX], 96);
    EXPECT_EQ(td[UPDATE_LCAB_THREAD_NUM_IDX], 32);
    EXPECT_EQ(td[CAL_GRAD_THREAD_NUM_IDX], 512);
}
