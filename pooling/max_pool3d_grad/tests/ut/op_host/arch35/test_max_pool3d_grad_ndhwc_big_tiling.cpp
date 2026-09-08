/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_max_pool3d_grad_ndhwc_big_tiling.cpp
 * \brief tiling UT for the MaxPool3DGrad NDHWC big-kernel template (SE phase-1, overlap-only).
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../../op_host/arch35/max_pool3d_grad_ndhwc_big_kernel_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace Pool3DGradNameSpace;

class MaxPool3DGradNdhwcBigTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPool3DGradNdhwcBigTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPool3DGradNdhwcBigTiling TearDown" << std::endl; }
};

static void RunBigTilingCase(gert::StorageShape& xShape, gert::StorageShape& yShape, gert::StorageShape& dxShape,
                             std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrList, ge::DataType dataType,
                             uint64_t expectTilingKey, bool expectBig = true, int64_t expectArgmaxBytes = -1)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrList)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    std::map<std::string, std::string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", versionInfos);

    std::printf("[DBG-UT] before tiling call\n");
    fflush(stdout);
    EXPECT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext), ge::GRAPH_SUCCESS);
    std::printf("[DBG-UT] after tiling call\n");
    fflush(stdout);
    ASSERT_EQ(tilingContext->GetTilingKey(), expectTilingKey);
    ASSERT_GT(tilingContext->GetBlockDim(), 0);
    if (!expectBig) {
        return;
    }
    const auto* tilingData = tilingContext->GetTilingData<Pool3DGradNDHWCTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->base.highAxisInner, 1);
    EXPECT_EQ(tilingData->base.dOutputInner, static_cast<int64_t>(xShape.GetStorageShape().GetDim(1)));
    EXPECT_EQ(tilingData->base.hOutputInner, static_cast<int64_t>(xShape.GetStorageShape().GetDim(2)));
    EXPECT_EQ(tilingData->base.wOutputInner, static_cast<int64_t>(xShape.GetStorageShape().GetDim(3)));
    EXPECT_EQ(tilingData->cDim, static_cast<int64_t>(xShape.GetStorageShape().GetDim(4)));
    EXPECT_EQ(tilingData->isBigKernel, 1);
    if (expectArgmaxBytes >= 0) {
        EXPECT_EQ(tilingData->base.argmaxBufferSize, expectArgmaxBytes);
    }
    const int64_t nX = static_cast<int64_t>(xShape.GetStorageShape().GetDim(0));
    EXPECT_GE(tilingData->base.normalCoreProcessNum, 1);
    EXPECT_EQ(tilingData->base.normalCoreProcessNum * (tilingData->base.usedCoreNum - 1) +
                  tilingData->base.tailCoreProcessNum,
              nX);
    EXPECT_EQ(static_cast<int64_t>(tilingContext->GetBlockDim()), tilingData->base.usedCoreNum);
}

static std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(std::vector<int64_t> ksize,
                                                                        std::vector<int64_t> strides,
                                                                        std::string padding, std::vector<int64_t> pads)
{
    return {{"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(ksize)},
            {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(strides)},
            {"padding", Ops::NN::AnyValue::CreateFrom<string>(padding)},
            {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(pads)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_overlap_small_c_fp16)
{
    gert::StorageShape xShape = {{1, 6, 6, 6, 32}, {1, 6, 6, 6, 32}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 32}, {1, 1, 1, 1, 32}};
    gert::StorageShape dxShape = {{1, 6, 6, 6, 32}, {1, 6, 6, 6, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_overlap_stride2_fp16)
{
    gert::StorageShape xShape = {{1, 6, 6, 6, 16}, {1, 6, 6, 6, 16}};
    gert::StorageShape yShape = {{1, 3, 3, 3, 16}, {1, 3, 3, 3, 16}};
    gert::StorageShape dxShape = {{1, 6, 6, 6, 16}, {1, 6, 6, 6, 16}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 2, 2, 2, 1}, "SAME", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_multicore_n64_fp16)
{
    gert::StorageShape xShape = {{64, 6, 6, 6, 32}, {64, 6, 6, 6, 32}};
    gert::StorageShape yShape = {{64, 1, 1, 1, 32}, {64, 1, 1, 1, 32}};
    gert::StorageShape dxShape = {{64, 6, 6, 6, 32}, {64, 6, 6, 6, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_unaligned_c40_fp16)
{
    gert::StorageShape xShape = {{1, 6, 6, 6, 40}, {1, 6, 6, 6, 40}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 40}, {1, 1, 1, 1, 40}};
    gert::StorageShape dxShape = {{1, 6, 6, 6, 40}, {1, 6, 6, 6, 40}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_pad3_stride2_fp16)
{
    gert::StorageShape xShape = {{1, 8, 8, 8, 32}, {1, 8, 8, 8, 32}};
    gert::StorageShape yShape = {{1, 5, 5, 5, 32}, {1, 5, 5, 5, 32}};
    gert::StorageShape dxShape = {{1, 8, 8, 8, 32}, {1, 8, 8, 8, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 2, 2, 2, 1}, "CALCULATED", {3, 3, 3, 3, 3, 3});
    int64_t expectArgmaxBytes = 5 * 5 * 5 * 32 * 4;
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     expectArgmaxBytes);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, reject_non_overlap_falls_to_simt)
{
    gert::StorageShape xShape = {{1, 12, 12, 12, 32}, {1, 12, 12, 12, 32}};
    gert::StorageShape yShape = {{1, 2, 2, 2, 32}, {1, 2, 2, 2, 32}};
    gert::StorageShape dxShape = {{1, 12, 12, 12, 32}, {1, 12, 12, 12, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 6, 6, 6, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 1, 1, 0, 0), false);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, reject_channel_gt_half_vreg_falls_to_simt)
{
    gert::StorageShape xShape = {{1, 6, 6, 6, 256}, {1, 6, 6, 6, 256}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 256}, {1, 1, 1, 1, 256}};
    gert::StorageShape dxShape = {{1, 6, 6, 6, 256}, {1, 6, 6, 6, 256}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 1, 1, 0, 0), false);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, reject_small_ksize_falls_to_simt)
{
    gert::StorageShape xShape = {{1, 6, 6, 6, 32}, {1, 6, 6, 6, 32}};
    gert::StorageShape yShape = {{1, 5, 5, 5, 32}, {1, 5, 5, 5, 32}};
    gert::StorageShape dxShape = {{1, 6, 6, 6, 32}, {1, 6, 6, 6, 32}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 1, 1, 0, 0), false);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, reject_huge_ksize_falls_to_simt)
{
    gert::StorageShape xShape = {{1, 16, 16, 16, 32}, {1, 16, 16, 16, 32}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 32}, {1, 1, 1, 1, 32}};
    gert::StorageShape dxShape = {{1, 16, 16, 16, 32}, {1, 16, 16, 16, 32}};
    auto attrs = MakeAttrs({1, 16, 16, 16, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 1, 1, 0, 0), false);
}
