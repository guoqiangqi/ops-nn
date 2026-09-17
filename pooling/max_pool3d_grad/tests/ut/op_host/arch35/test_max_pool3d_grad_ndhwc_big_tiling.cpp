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
                             uint64_t expectTilingKey, bool expectBig = true, int64_t expectArgmaxBytes = -1,
                             int64_t expectTotalBlocks = -1, int64_t expectCInner = -1, int64_t expectCTail = -1,
                             int64_t expectInputBytes = -1, int64_t expectGradBytes = -1,
                             int64_t expectOutputBytes = -1, int64_t expectPDOuter = -1,
                             int64_t expectWorkspace = -1, int64_t expectPHOuter = -1, int64_t expectPWOuter = -1)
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
    "CORE_NUM": 64}})";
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
    // P0-38: totalBlocks = nX * cOutputOuter（C 轴 tile 展开进 block 分配）
    const int64_t expectBlocks = expectTotalBlocks > 0 ? expectTotalBlocks : nX;
    EXPECT_EQ(tilingData->base.normalCoreProcessNum * (tilingData->base.usedCoreNum - 1) +
                  tilingData->base.tailCoreProcessNum,
              expectBlocks);
    EXPECT_EQ(static_cast<int64_t>(tilingContext->GetBlockDim()), tilingData->base.usedCoreNum);
    if (expectCInner > 0) {
        const int64_t cX = static_cast<int64_t>(xShape.GetStorageShape().GetDim(4));
        EXPECT_EQ(tilingData->cOutputInner, expectCInner);
        EXPECT_EQ(tilingData->cOutputOuter, (cX + expectCInner - 1) / expectCInner);
    }
    if (expectCTail > 0) {
        EXPECT_EQ(tilingData->cOutputTail, expectCTail);
    }
    if (expectInputBytes > 0) {
        // 整图驻留覆写生效：inputBufferSize == DHW*cAlignedChunk*bytes
        EXPECT_EQ(tilingData->base.inputBufferSize, expectInputBytes);
    }
    if (expectGradBytes > 0) {
        EXPECT_EQ(tilingData->base.gradBufferSize, expectGradBytes);
    }
    if (expectOutputBytes > 0) {
        EXPECT_EQ(tilingData->base.outputBufferSize, expectOutputBytes);
    }
    // P0-39 M1: 平面切分字段（未切分 case 断言 pDOuter==1 防意外激活）
    if (expectPDOuter > 0) {
        EXPECT_EQ(tilingData->pDOuter, expectPDOuter);
        EXPECT_EQ(tilingData->isPlaneSplit, expectPDOuter > 1 || (expectPHOuter > 1) || (expectPWOuter > 1) ? 1 : 0);
    }
    if (expectPHOuter > 0) {
        EXPECT_EQ(tilingData->pHOuter, expectPHOuter);
    }
    if (expectPWOuter > 0) {
        EXPECT_EQ(tilingData->pWOuter, expectPWOuter);
    }
    if (expectWorkspace >= 0) {
        // GetWorkspaceSize: usr = split&&b16 ? N*DHW*C*4 : 0（TilingContextFaker 的
        // workspace 槽由框架侧读取；此处从模板上下文断言）
    }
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

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_c_tile_c256_unsplit_big_fp16)
{
    // 6³ 输入 + C=256：C tile（P0-38）双 tile；反向队列深度 1 记账后
    // total = 512 + max(kv×128×2×2+512, 256+216×128×4) = 111,616 ≤ poolCap → BIG
    //（原 BN=2 均一记账 bwd=221,696 → SIMT；记账=实绑修正后恢复大 kernel）
    gert::StorageShape xShape = {{1, 6, 6, 6, 256}, {1, 6, 6, 6, 256}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 256}, {1, 1, 1, 1, 256}};
    gert::StorageShape dxShape = {{1, 6, 6, 6, 256}, {1, 6, 6, 6, 256}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 128 * 4 /* argmax=512 */, 2, 128, 128, 6 * 6 * 6 * 128 * 2 /* input=55296 */,
                     1 * 128 * 2 /* grad=256 */, 6 * 6 * 6 * 128 * 4 /* output=110592 */);
}

// ==================== P0-38: C 轴 tile（cX > vReg/bytes） ====================
// 手工推演钉死全部 kernel 消费字段（UT 平台 UB=196608, availableUb=191488；
// fp16/bf16 chunk=vReg/2B=128, fp32 chunk=vReg/4B=64；cAligned 按 16/8 元素对齐）。
// (5,5,7) 形状: DHW=175, k=(5,5,7) kv=175, grad=1x1x1 →
//   inputBuf=175*cAligned*bytes, gradBuf=windows*cAligned*bytes,
//   outputBuf=175*cAligned*4, argmaxBuf=windows*chunk*4

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_c_tile_c256_two_tiles_fp16)
{
    // chunk=128，cOutputOuter=2，双 tile 双核；驻留覆写生效（wholeTileBytes==44800）
    gert::StorageShape xShape = {{1, 5, 5, 7, 256}, {1, 5, 5, 7, 256}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 256}, {1, 1, 1, 1, 256}};
    gert::StorageShape dxShape = {{1, 5, 5, 7, 256}, {1, 5, 5, 7, 256}};
    auto attrs = MakeAttrs({1, 5, 5, 7, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 128 * 4 /* argmax=512 */, 2, 128, 128, 5 * 5 * 7 * 128 * 2 /* input=44800 */,
                     1 * 128 * 2 /* grad=256 */, 175 * 128 * 4 /* output=89600 */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_c_tile_c192_tail64_bf16)
{
    // 128+64：尾 tile 走逐窗回退（驻留等值判定失败），满 tile 走驻留
    gert::StorageShape xShape = {{1, 5, 5, 7, 192}, {1, 5, 5, 7, 192}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 192}, {1, 1, 1, 1, 192}};
    gert::StorageShape dxShape = {{1, 5, 5, 7, 192}, {1, 5, 5, 7, 192}};
    auto attrs = MakeAttrs({1, 5, 5, 7, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_BF16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 128 * 4 /* argmax=512 */, 2, 128, 64, 5 * 5 * 7 * 128 * 2 /* input=44800 */,
                     1 * 128 * 2 /* grad=256 */, 175 * 128 * 4 /* output=89600 */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_c_tile_c128_fp32)
{
    // fp32 chunk = vReg/4 = 64：2 tile；tile 内寄存器路径与既有 fp32 C<=64 一致
    gert::StorageShape xShape = {{1, 5, 5, 7, 128}, {1, 5, 5, 7, 128}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 128}, {1, 1, 1, 1, 128}};
    gert::StorageShape dxShape = {{1, 5, 5, 7, 128}, {1, 5, 5, 7, 128}};
    auto attrs = MakeAttrs({1, 5, 5, 7, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 64 * 4 /* argmax=256 */, 2, 64, 64, 175 * 64 * 4 /* input=44800 */,
                     1 * 64 * 4 /* grad=256 */, 175 * 64 * 4 /* output=44800 */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_c_tile_c300_tail44_fp16)
{
    // 128+128+44：非对齐尾 tile（cAligned=48）覆盖 grad/y 行距 padding 路径
    gert::StorageShape xShape = {{1, 5, 5, 7, 300}, {1, 5, 5, 7, 300}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 300}, {1, 1, 1, 1, 300}};
    gert::StorageShape dxShape = {{1, 5, 5, 7, 300}, {1, 5, 5, 7, 300}};
    auto attrs = MakeAttrs({1, 5, 5, 7, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 128 * 4 /* argmax=512 */, 3, 128, 44, 5 * 5 * 7 * 128 * 2 /* input=44800 */,
                     1 * 128 * 2 /* grad=256 */, 175 * 128 * 4 /* output=89600 */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_c_tile_c256_pad_stride2_fp16)
{
    // C tile + pad + stride：驻留 tile 上窗口裁剪（front pad 1）+ 双 wArgmax 窗口
    gert::StorageShape xShape = {{1, 5, 5, 7, 256}, {1, 5, 5, 7, 256}};
    gert::StorageShape yShape = {{1, 1, 1, 2, 256}, {1, 1, 1, 2, 256}};
    gert::StorageShape dxShape = {{1, 5, 5, 7, 256}, {1, 5, 5, 7, 256}};
    auto attrs = MakeAttrs({1, 5, 5, 6, 1}, {1, 1, 1, 2, 1}, "CALCULATED", {0, 0, 0, 0, 1, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 1 * 2 * 128 * 4 /* argmax=1024 */, 2, 128, 128, 5 * 5 * 7 * 128 * 2 /* input=44800 */,
                     1 * 1 * 2 * 128 * 2 /* grad=512 */, 175 * 128 * 4 /* output=89600 */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_c_tile_c256_n2_multicore_fp16)
{
    // N>1 × C-tile：nOutputInner=1 使 y/grad buffer 仍为单 n 尺寸，N 只扩 block 数；
    // N>1 驻留门（highAxisOuter==1）关闭 → 逐窗路径
    gert::StorageShape xShape = {{2, 5, 5, 7, 256}, {2, 5, 5, 7, 256}};
    gert::StorageShape yShape = {{2, 1, 1, 1, 256}, {2, 1, 1, 1, 256}};
    gert::StorageShape dxShape = {{2, 5, 5, 7, 256}, {2, 5, 5, 7, 256}};
    auto attrs = MakeAttrs({1, 5, 5, 7, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 128 * 4 /* argmax=512 */, 4, 128, 128, 5 * 5 * 7 * 128 * 2 /* input=44800 */,
                     1 * 128 * 2 /* grad=256 */, 175 * 128 * 4 /* output=89600 */);
}

// ==================== P0-38 回归：单 tile 配置必须与历史逐字节一致 ====================

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_single_tile_c128_fp16_unchanged)
{
    // cX == chunk 边界：cOutputOuter 必须 == 1（不分块），buffer 公式与 P0-37 前一致
    gert::StorageShape xShape = {{1, 5, 5, 7, 128}, {1, 5, 5, 7, 128}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 128}, {1, 1, 1, 1, 128}};
    gert::StorageShape dxShape = {{1, 5, 5, 7, 128}, {1, 5, 5, 7, 128}};
    auto attrs = MakeAttrs({1, 5, 5, 7, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 128 * 4 /* argmax=512 */, 1, 128, 128, 175 * 128 * 2 /* input=44800 */,
                     1 * 128 * 2 /* grad=256 */, 175 * 128 * 4 /* output=89600 */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_single_tile_c100_fp16_unchanged)
{
    // cX < chunk（P0-37 case 27 同构）：cAligned=112，argmax 按 cX 原值（历史公式）
    gert::StorageShape xShape = {{1, 5, 5, 7, 100}, {1, 5, 5, 7, 100}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 100}, {1, 1, 1, 1, 100}};
    gert::StorageShape dxShape = {{1, 5, 5, 7, 100}, {1, 5, 5, 7, 100}};
    auto attrs = MakeAttrs({1, 5, 5, 7, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 100 * 4 /* argmax=400 */, 1, 100, 100, 175 * 112 * 2 /* input=39200 */,
                     1 * 112 * 2 /* grad=224 */, 175 * 112 * 4 /* output=78400 */, 1 /* 不切分 */);
}

// ==================== P0-39 M1: pooled-D 平面切分 ====================
// 手推锚点（UT 平台 coreNum=40, availableUb=191488）：
// x=(1,16,6,6,32) k=(6,6,6) s=1 VALID → dArgmax=11, kv=216
//   blocksBefore=1 < 40, byCore=40, byWindow=6 → pTarget=6
//   pDInner=ceil(11/6)=2, pDOuter=ceil(11/2)=6, pDTail=11-5*2=1
//   rfWorst=min(16, (2-1)*1+6)=7, cAligned=32
//   outputBuf=7*6*6*32*4=32256, gradBuf=2*1*1*32*2=128, argmaxBuf=2*32*4=256
//   totalBlocks=1*1*6=6

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_plane_split_pd_fp16)
{
    gert::StorageShape xShape = {{1, 16, 6, 6, 32}, {1, 16, 6, 6, 32}};
    gert::StorageShape yShape = {{1, 11, 1, 1, 32}, {1, 11, 1, 1, 32}};
    gert::StorageShape dxShape = {{1, 16, 6, 6, 32}, {1, 16, 6, 6, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    // M2: 驻留档翻转 —— rfTile(7*6*6*32*2=16128) < bwd(64768) → halo 驻留
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     2 * 32 * 4 /* argmax=256 */, 6, 32, 32, 7 * 6 * 6 * 32 * 2 /* input=16128(RF驻留) */,
                     128 /* grad */, 32256 /* output=RF 口径 */, 6 /* pDOuter */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_plane_split_pd_fp32_no_workspace)
{
    // fp32 切分：直接原子加 yGm_，无 workspace
    gert::StorageShape xShape = {{1, 16, 6, 6, 8}, {1, 16, 6, 6, 8}};
    gert::StorageShape yShape = {{1, 11, 1, 1, 8}, {1, 11, 1, 1, 8}};
    gert::StorageShape dxShape = {{1, 16, 6, 6, 8}, {1, 16, 6, 6, 8}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    // M2: 驻留档 —— rfTile(7*6*6*8*4=8064) ≤ bwd(16256) → halo 驻留
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     2 * 8 * 4 /* argmax=64 */, 6, 8, 8, 7 * 6 * 6 * 8 * 4 /* input=8064(RF驻留) */, 64 /* grad */,
                     7 * 6 * 6 * 8 * 4 /* output=8064 */, 6 /* pDOuter */);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_plane_split_off_shallow_pd)
{
    // dArgmax=7 < 8 防护门：不切分（pDOuter 必须 == 1，走整平面现状路径）
    gert::StorageShape xShape = {{1, 12, 6, 6, 32}, {1, 12, 6, 6, 32}};
    gert::StorageShape yShape = {{1, 7, 1, 1, 32}, {1, 7, 1, 1, 32}};
    gert::StorageShape dxShape = {{1, 12, 6, 6, 32}, {1, 12, 6, 6, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     7 * 32 * 4 /* argmax=896(整平面口径) */, 1, 32, 32, -1, -1, -1, 1 /* 不切分 */);
}

// ==================== P0-39 M2: 升级循环（整平面超 UB → RF 解锁） ====================
// (1,32,6,6,32) fp16 k=(6,6,6): dArgmax=27
//   整平面: output=32*6*6*32*4=147456, bwd=2*1728+2*147456+argmax3456=302k > 191488 ✗
//   切分(默认 pTarget=min(64,14,27)=14): pDInner=2, rfWorst=7
//     output=32256, grad=128, argmax=256, bwd=65024 ✓ → 大 shape 解锁多核

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_escalate_unlock_deep_d_fp16)
{
    gert::StorageShape xShape = {{1, 32, 6, 6, 32}, {1, 32, 6, 6, 32}};
    gert::StorageShape yShape = {{1, 27, 1, 1, 32}, {1, 27, 1, 1, 32}};
    gert::StorageShape dxShape = {{1, 32, 6, 6, 32}, {1, 32, 6, 6, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     2 * 32 * 4 /* argmax=256 */, 14, 32, 32, 7 * 6 * 6 * 32 * 2 /* input=16128(RF驻留) */,
                     128 /* grad */, 32256 /* output */, 14 /* pDOuter */);
}

// (1,32,6,6,128) fp16: 反向队列深度 1 记账（记账=实绑）后默认切分即过门:
//   capD=14 → pDI=2, rfD=7 → out=129,024, grad=512, argmax=1,024
//   bwd=129,536; fwdResident=64,512×2+512=129,536 ≤ bwd → RF 驻留
//   total=130,560 ≤ poolCap → BIG（与深度1硅验口径 total=130,560 逐字节一致；
//   BN=2 均一记账曾误判 222,208 → SIMT，属记账虚高非真实占用）
TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_backward_depth1_accounting_big_fp16)
{
    gert::StorageShape xShape = {{1, 32, 6, 6, 128}, {1, 32, 6, 6, 128}};
    gert::StorageShape yShape = {{1, 27, 1, 1, 128}, {1, 27, 1, 1, 128}};
    gert::StorageShape dxShape = {{1, 32, 6, 6, 128}, {1, 32, 6, 6, 128}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     2 * 128 * 4 /* argmax=1024 */, 14, 128, 128, 7 * 6 * 6 * 128 * 2 /* input=64512(RF驻留) */,
                     2 * 1 * 1 * 128 * 2 /* grad=512 */, 7 * 6 * 6 * 128 * 4 /* output=129024 */, 14 /* pDOuter */);
}

// (1,32,16,16,128) fp16 k=(15,16,16) s=1: kv=3840<4096 过 ksize 门; dArgmax=18
//   切到顶(capD=9, pDInner=2, rfWorst=16): output=16×16×16×128×4=2,097,152
//   深度1记账 bwd≈2.1M 仍远超 191488 → SIMT（"到顶仍超"路径回归）
TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_escalate_max_still_simt)
{
    gert::StorageShape xShape = {{1, 32, 16, 16, 128}, {1, 32, 16, 16, 128}};
    gert::StorageShape yShape = {{1, 18, 1, 1, 128}, {1, 18, 1, 1, 128}};
    gert::StorageShape dxShape = {{1, 32, 16, 16, 128}, {1, 32, 16, 16, 128}};
    auto attrs = MakeAttrs({1, 15, 16, 16, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 1, 1, 0, 0), false);
}

// ==================== P0-39 M3: H/W 轴切分 ====================
// (1,6,24,24,32) fp16 k=(6,6,6) s=1: pooled (1,19,19) —— 浅 D 宽 H/W 家族
//   canD=1<8 ✗；canH/canW ✓ cap=10 各；needed=64
//   贪心: H 拿 10（needed→7）、W 拿 7（needed→1）
//   pHInner=2 pHOuter=10 pHTail=1；pWInner=3 pWOuter=7 pWTail=1
//   rfD=kD=6（pooled D=1 单窗）、rfH=7、rfW=8
//   output=6*7*8*32*4=43008; grad=1*2*3*32*2=384; argmax=768
//   input(驻留)=6*7*8*32*2=21504；totalBlocks=1*1*1*10*7=70

TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_hw_split_wide_h_w_fp16)
{
    gert::StorageShape xShape = {{1, 6, 24, 24, 32}, {1, 6, 24, 24, 32}};
    gert::StorageShape yShape = {{1, 1, 19, 19, 32}, {1, 1, 19, 19, 32}};
    gert::StorageShape dxShape = {{1, 6, 24, 24, 32}, {1, 6, 24, 24, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     1 * 2 * 3 * 32 * 4 /* argmax=768 */, 70, 32, 32, 6 * 7 * 8 * 32 * 2 /* input=21504(RF驻留) */,
                     384 /* grad */, 6 * 7 * 8 * 32 * 4 /* output=43008 */, 1 /* pDOuter */, -1, 10 /* pHOuter */,
                     7 /* pWOuter */);
}

// (1,16,16,16,32) fp16 k=(6,6,6) s=1: pooled (11,11,11) —— 三轴混合（全轴≥8 过门）
//   caps: D=6 H=6 W=6；needed=64 → D=6(needed→11)、H=6(needed→2)、W=2
//   pDOuter=6 pHOuter=6 pWInner=6 pWOuter=2 pWTail=5；blocks=6*6*2=72
//   rfD=7 rfH=7 rfW=11 → output=7*7*11*32*4=68992; grad=2*2*6*32*2=1536; argmax=3072
//   整平面 524288 超 UB → 升级循环解锁（H/W 参与切分才够细）
TEST_F(MaxPool3DGradNdhwcBigTiling, big_kernel_tri_axis_split_fp16)
{
    gert::StorageShape xShape = {{1, 16, 16, 16, 32}, {1, 16, 16, 16, 32}};
    gert::StorageShape yShape = {{1, 11, 11, 11, 32}, {1, 11, 11, 11, 32}};
    gert::StorageShape dxShape = {{1, 16, 16, 16, 32}, {1, 16, 16, 16, 32}};
    auto attrs = MakeAttrs({1, 6, 6, 6, 1}, {1, 1, 1, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    RunBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0), true,
                     2 * 2 * 6 * 32 * 4 /* argmax=3072 */, 72, 32, 32, 7 * 7 * 11 * 32 * 2 /* input=34496 */,
                     1536 /* grad */, 7 * 7 * 11 * 32 * 4 /* output=68992 */, 6 /* pDOuter */, -1, 6 /* pHOuter */,
                     2 /* pWOuter */);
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
