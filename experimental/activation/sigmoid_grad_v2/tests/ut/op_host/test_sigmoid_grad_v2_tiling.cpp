/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file test_sigmoid_grad_v2_tiling.cpp
 */

#include <new>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../op_kernel/sigmoid_grad_v2_tiling_data.h"

namespace {
constexpr uint64_t FLOAT_TILING_KEY = 0;
constexpr uint64_t FLOAT16_TILING_KEY = 1;
constexpr uint64_t BFLOAT16_TILING_KEY = 2;
constexpr uint64_t DATA_NUM = 8192;
constexpr uint64_t FLOAT_TILE_DATA_NUM = 10880;
constexpr uint64_t HALF_TILE_DATA_NUM = 21760;

struct SigmoidGradV2CompileInfo {};

void RunTilingCase(ge::DataType dtype, gert::StorageShape yShape, gert::StorageShape dyShape,
                   ge::graphStatus expectedStatus, uint64_t expectedKey, uint64_t expectedTileDataNum)
{
    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 1048576,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 1}
    })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    SigmoidGradV2CompileInfo compileInfo;
    gert::StorageShape outputShape = yShape;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);

    auto contextHolder = gert::TilingContextFaker()
        .SetOpType("SigmoidGradV2")
        .NodeIoNum(2, 1)
        .InputShapes({&yShape, &dyShape})
        .OutputShapes({&outputShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
        .Build();
    auto* context = contextHolder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidGradV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    const ge::graphStatus status = opImpl->tiling(context);
    EXPECT_EQ(status, expectedStatus);
    if (status != ge::GRAPH_SUCCESS) {
        return;
    }

    EXPECT_EQ(context->GetTilingKey(), expectedKey);
    EXPECT_EQ(context->GetBlockDim(), 1);
    ASSERT_EQ(context->GetWorkspaceNum(), 1);
    EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0);

    const auto* rawData = context->GetRawTilingData();
    ASSERT_NE(rawData, nullptr);
    ASSERT_EQ(rawData->GetDataSize(), sizeof(SigmoidGradV2TilingData));
    const auto* data = reinterpret_cast<const SigmoidGradV2TilingData*>(rawData->GetData());
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->smallCoreDataNum, DATA_NUM);
    EXPECT_EQ(data->bigCoreDataNum, DATA_NUM);
    EXPECT_EQ(data->finalBigTileNum, 1);
    EXPECT_EQ(data->finalSmallTileNum, 1);
    EXPECT_EQ(data->tileDataNum, expectedTileDataNum);
    EXPECT_EQ(data->smallTailDataNum, DATA_NUM);
    EXPECT_EQ(data->bigTailDataNum, DATA_NUM);
    EXPECT_EQ(data->tailBlockNum, 0);
    EXPECT_EQ(data->totalDataNum, DATA_NUM);
}
}  // namespace

class SigmoidGradV2TilingTest : public testing::Test {};

TEST_F(SigmoidGradV2TilingTest, float32_success)
{
    RunTilingCase(ge::DT_FLOAT, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}},
                  ge::GRAPH_SUCCESS, FLOAT_TILING_KEY, FLOAT_TILE_DATA_NUM);
}

TEST_F(SigmoidGradV2TilingTest, float16_success)
{
    RunTilingCase(ge::DT_FLOAT16, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}},
                  ge::GRAPH_SUCCESS, FLOAT16_TILING_KEY, HALF_TILE_DATA_NUM);
}

TEST_F(SigmoidGradV2TilingTest, bfloat16_success)
{
    RunTilingCase(ge::DT_BF16, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}},
                  ge::GRAPH_SUCCESS, BFLOAT16_TILING_KEY, FLOAT_TILE_DATA_NUM);
}

TEST_F(SigmoidGradV2TilingTest, rejects_mismatched_shape)
{
    RunTilingCase(ge::DT_BF16, {{8, 32}, {8, 32}}, {{4, 64}, {4, 64}},
                  ge::GRAPH_FAILED, 0, 0);
}
