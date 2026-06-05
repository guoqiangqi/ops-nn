/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"

#include "../../../op_kernel/elu_grad_v2_tiling_data.h"
#include "../../../op_kernel/elu_grad_v2_tiling_key.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
struct TilingCase {
    vector<int64_t> shape;
    ge::DataType inputType;
    ge::DataType outputType;
    float alpha;
    float scale;
    float inputScale;
    bool isResult;
    uint32_t expectedSchMode;
    uint32_t expectedBlockDim;
    uint32_t expectedTileDataNum;
    uint32_t expectedComputeChunk;
    uint32_t expectedBufferOpen;
};

string GetCompileInfo()
{
    return R"({
        "hardware_info": {
            "BT_SIZE": 0,
            "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false,
            "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true,
            "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 196608,
            "L2_SIZE": 33554432,
            "L1_SIZE": 524288,
            "L0A_SIZE": 65536,
            "L0B_SIZE": 65536,
            "L0C_SIZE": 131072,
            "CORE_NUM": 48
        }
    })";
}

void InitPlatformInfoResources(
    const string& compileInfoString, map<string, string>& socInfos, map<string, string>& aicoreSpec,
    map<string, string>& intrinsics)
{
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
}

struct EluGradV2CompileInfo {};

}  // namespace

class EluGradV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "EluGradV2TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "EluGradV2TilingTest TearDown" << std::endl;
    }
};

static void RunTilingCase(const TilingCase& param)
{
    const string compileInfoString = GetCompileInfo();
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    InitPlatformInfoResources(compileInfoString, socInfos, aicoreSpec, intrinsics);

    EluGradV2CompileInfo compileInfo;
    gert::StorageShape inputShape = {{param.shape}, {param.shape}};
    gert::StorageShape outputShape = {{param.shape}, {param.shape}};

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("EluGradV2");
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    ASSERT_NE(tilingFunc, nullptr);

    auto paramHolder = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(paramHolder, nullptr);
    ASSERT_NE(workspace, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("EluGradV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape, &inputShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, param.inputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.inputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.outputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("alpha", param.alpha)
                      .Attr("scale", param.scale)
                      .Attr("input_scale", param.inputScale)
                      .Attr("is_result", param.isResult)
                      .TilingData(paramHolder.get())
                      .Workspace(workspace)
                      .Build();
    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), GET_TPL_TILING_KEY(param.expectedSchMode));
    EXPECT_EQ(tilingContext->GetBlockDim(), param.expectedBlockDim);

    auto* tilingData = reinterpret_cast<const EluGradV2TilingData*>(paramHolder->GetData());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->tileDataNum, param.expectedTileDataNum);
    EXPECT_EQ(tilingData->computeChunk, param.expectedComputeChunk);
    EXPECT_EQ(tilingData->bufferOpen, param.expectedBufferOpen);
    EXPECT_EQ(static_cast<bool>(tilingData->isResult), param.isResult);
    EXPECT_FLOAT_EQ(tilingData->alpha, param.alpha);
    EXPECT_FLOAT_EQ(tilingData->scale, param.scale);
    EXPECT_FLOAT_EQ(tilingData->inputScale, param.inputScale);
}

TEST_F(EluGradV2TilingTest, SmallFloat32ExpUsesSingleTilePath)
{
    RunTilingCase({{512},
                   ge::DT_FLOAT,
                   ge::DT_FLOAT,
                   1.3F,
                   0.7F,
                   1.1F,
                   false,
                   ELU_GRAD_V2_TPL_SCH_MODE_SINGLE_TILE_EXP,
                   1U,
                   512U,
                   ELU_GRAD_V2_FLOAT_EXP_COMPUTE_CHUNK,
                   0U});
}

TEST_F(EluGradV2TilingTest, GenericFloat32ResultUsesSafeResultSingleChunkTile)
{
    RunTilingCase({{5000},
                   ge::DT_FLOAT,
                   ge::DT_FLOAT,
                   1.1F,
                   1.2F,
                   0.9F,
                   true,
                   ELU_GRAD_V2_TPL_SCH_MODE_SAFE_RESULT,
                   5U,
                   ELU_GRAD_V2_FLOAT_RESULT_COMPUTE_CHUNK,
                   ELU_GRAD_V2_FLOAT_RESULT_COMPUTE_CHUNK,
                   0U});
}

TEST_F(EluGradV2TilingTest, Float16AlignedExpFastPathSelected)
{
    RunTilingCase({{4096},
                   ge::DT_FLOAT16,
                   ge::DT_FLOAT16,
                   1.0F,
                   1.0F,
                   1.0F,
                   false,
                   ELU_GRAD_V2_TPL_SCH_MODE_FLOAT16_EXP_FAST,
                   4U,
                   1024U,
                   ELU_GRAD_V2_MIXED_EXP_COMPUTE_CHUNK,
                   0U});
}

TEST_F(EluGradV2TilingTest, Bfloat16AlignedResultFastPathSelected)
{
    RunTilingCase({{4096},
                   ge::DT_BF16,
                   ge::DT_BF16,
                   1.4F,
                   0.8F,
                   1.2F,
                   true,
                   ELU_GRAD_V2_TPL_SCH_MODE_MIXED_RESULT_FAST,
                   4U,
                   1024U,
                   ELU_GRAD_V2_MIXED_RESULT_COMPUTE_CHUNK,
                   0U});
}

TEST_F(EluGradV2TilingTest, EmptyTensorReturnsGracefulSuccess)
{
    const string compileInfoString = GetCompileInfo();
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    InitPlatformInfoResources(compileInfoString, socInfos, aicoreSpec, intrinsics);
    EluGradV2CompileInfo compileInfo;
    gert::StorageShape emptyShape = {{0}, {0}};

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("EluGradV2");
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    ASSERT_NE(tilingFunc, nullptr);

    auto paramHolder = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(paramHolder, nullptr);
    ASSERT_NE(workspace, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("EluGradV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&emptyShape, &emptyShape})
                      .OutputShapes({&emptyShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Attr("alpha", 1.0F)
                      .Attr("scale", 1.0F)
                      .Attr("input_scale", 1.0F)
                      .Attr("is_result", false)
                      .TilingData(paramHolder.get())
                      .Workspace(workspace)
                      .Build();
    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetBlockDim(), 1U);

    auto* tilingData = reinterpret_cast<const EluGradV2TilingData*>(paramHolder->GetData());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->totalLength, 0U);
    EXPECT_EQ(tilingData->tileDataNum, ELU_GRAD_V2_MIXED_EXP_COMPUTE_CHUNK);
    EXPECT_EQ(tilingData->bufferOpen, 0U);
}
