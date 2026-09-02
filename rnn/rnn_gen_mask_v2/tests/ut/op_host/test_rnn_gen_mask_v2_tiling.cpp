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
 * \file test_rnn_gen_mask_v2_tiling.cpp
 * \brief RnnGenMaskV2 tiling UT：验证策略选择、tiling数据与blockDim
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "rnn/rnn_gen_mask_v2/op_kernel/arch35/rnn_gen_mask_v2_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
const string COMPILE_INFO_STRING_950 = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 32, "socVersion": "Ascend950"}
                        })";
} // namespace

class RnnGenMaskV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RnnGenMaskV2TilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RnnGenMaskV2TilingTest TearDown" << std::endl; }
};

struct TilingResult {
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    RnnGenMaskV2TilingData tilingData;
};

static void RunTilingCase(gert::StorageShape& seqLenShape, gert::StorageShape& xShape, gert::StorageShape& outShape,
                          ge::DataType xDtype, int64_t hiddenSize, ge::graphStatus expectRet,
                          TilingResult* result = nullptr)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    GetPlatFormInfos(COMPILE_INFO_STRING_950.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    // tiling函数未使用compileInfo，此处仅为占位
    struct RnnGenMaskV2CompileInfoStub {
    } compileInfo;

    string opType("RnnGenMaskV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING_950.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&seqLenShape, &xShape})
                      .OutputShapes({&outShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"hidden_size", Ops::NN::AnyValue::CreateFrom<int64_t>(hiddenSize)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tilingFunc(tilingContext), expectRet);
    if (expectRet != ge::GRAPH_SUCCESS || result == nullptr) {
        return;
    }
    result->tilingKey = tilingContext->GetTilingKey();
    result->blockDim = tilingContext->GetBlockDim();
    auto* tilingData = reinterpret_cast<const RnnGenMaskV2TilingData*>(tilingContext->GetRawTilingData()->GetData());
    result->tilingData = *tilingData;
}

// H=128(fp32, 按32B对齐且k=16<=31)，走BRCB策略，按T切核
TEST_F(RnnGenMaskV2TilingTest, tiling_fp32_small_h_aligned_brcb)
{
    gert::StorageShape seqLenShape = {{16}, {16}};
    gert::StorageShape xShape = {{100, 16, 32}, {100, 16, 32}};
    gert::StorageShape outShape = {{100, 16, 128}, {100, 16, 128}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_SUCCESS, &ret);
    // tilingKey = dtype(0, fp32) | (schMode=1) << 8
    EXPECT_EQ(ret.tilingKey, (1UL << 8));
    EXPECT_EQ(ret.tilingData.totalRows, 100 * 16);
    EXPECT_EQ(ret.tilingData.batchSize, 16);
    EXPECT_EQ(ret.tilingData.hiddenSize, 128);
    EXPECT_EQ(ret.blockDim, 25U); // T=100, tFactor=CeilDiv(100,32)=4, blockDim=CeilDiv(100,4)=25
    EXPECT_EQ(ret.tilingData.blockFactor, 4);
    EXPECT_GE(ret.tilingData.tileFactor, 1);
}

// H=1024超BRCB上限(k=128>31)，走DUP策略，按行切核
TEST_F(RnnGenMaskV2TilingTest, tiling_fp32_large_h_dup)
{
    gert::StorageShape seqLenShape = {{16}, {16}};
    gert::StorageShape xShape = {{100, 16, 32}, {100, 16, 32}};
    gert::StorageShape outShape = {{100, 16, 1024}, {100, 16, 1024}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 1024, ge::GRAPH_SUCCESS, &ret);
    EXPECT_EQ(ret.tilingKey, 0UL); // fp32 + DUP
    EXPECT_EQ(ret.tilingData.totalRows, 1600);
    EXPECT_EQ(ret.tilingData.blockFactor, 50); // CeilDiv(1600, 32)
    EXPECT_EQ(ret.blockDim, 32U);
    EXPECT_GE(ret.tilingData.tileFactor, 1);
    // DUP单tile需满足: 2*H*4 + 4 <= UB预算
    EXPECT_LE(ret.tilingData.tileFactor * 1024 * 4 * 2, 245760 - 4096);
}

// H=16为fp16的BRCB最小可用块（32B块=16个half）
TEST_F(RnnGenMaskV2TilingTest, tiling_fp16_h16_brcb)
{
    gert::StorageShape seqLenShape = {{8}, {8}};
    gert::StorageShape xShape = {{64, 8, 4}, {64, 8, 4}};
    gert::StorageShape outShape = {{64, 8, 16}, {64, 8, 16}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT16, 16, ge::GRAPH_SUCCESS, &ret);
    // fp16 dtype值为1，schMode=1: key = 1 | (1 << 8)
    EXPECT_EQ(ret.tilingKey, 1UL | (1UL << 8));
    EXPECT_EQ(ret.tilingData.totalRows, 512);
    EXPECT_EQ(ret.tilingData.tileFactor, 255); // min(UB限制, 2040/8=255)
}

// 空tensor：blockDim=1，策略DUP
TEST_F(RnnGenMaskV2TilingTest, tiling_empty)
{
    gert::StorageShape seqLenShape = {{0}, {0}};
    gert::StorageShape xShape = {{0, 0, 8}, {0, 0, 8}};
    gert::StorageShape outShape = {{0, 0, 16}, {0, 0, 16}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 16, ge::GRAPH_SUCCESS, &ret);
    EXPECT_EQ(ret.tilingKey, 0UL);
    EXPECT_EQ(ret.blockDim, 1U);
    EXPECT_EQ(ret.tilingData.totalRows, 0);
}

// T不足半数核（T=15<16）时BRCB退化为DUP满核切分
TEST_F(RnnGenMaskV2TilingTest, tiling_t_lt_half_cores_degrade_dup)
{
    gert::StorageShape seqLenShape = {{224}, {224}};
    gert::StorageShape xShape = {{15, 224, 32}, {15, 224, 32}};
    gert::StorageShape outShape = {{15, 224, 128}, {15, 224, 128}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_SUCCESS, &ret);
    EXPECT_EQ(ret.tilingKey, 0UL);              // DUP
    EXPECT_EQ(ret.tilingData.blockFactor, 105); // CeilDiv(15*224=3360, 32)
    EXPECT_EQ(ret.blockDim, 32U);               // 满核
}

// T=16达到半数核阈值，保持BRCB按T切核
TEST_F(RnnGenMaskV2TilingTest, tiling_t_half_cores_keep_brcb)
{
    gert::StorageShape seqLenShape = {{224}, {224}};
    gert::StorageShape xShape = {{16, 224, 32}, {16, 224, 32}};
    gert::StorageShape outShape = {{16, 224, 128}, {16, 224, 128}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_SUCCESS, &ret);
    EXPECT_EQ(ret.tilingKey, 1UL << 8);       // BRCB
    EXPECT_EQ(ret.tilingData.blockFactor, 1); // CeilDiv(16, 32) = 1
    EXPECT_EQ(ret.blockDim, 16U);             // T切分用16核
}

// B非8的倍数时退化为DUP策略
TEST_F(RnnGenMaskV2TilingTest, tiling_b_not_multiple_of_8_dup)
{
    gert::StorageShape seqLenShape = {{5}, {5}};
    gert::StorageShape xShape = {{100, 5, 32}, {100, 5, 32}};
    gert::StorageShape outShape = {{100, 5, 64}, {100, 5, 64}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 64, ge::GRAPH_SUCCESS, &ret);
    EXPECT_EQ(ret.tilingKey, 0UL);             // DUP
    EXPECT_EQ(ret.tilingData.blockFactor, 16); // CeilDiv(500, 32)
    EXPECT_EQ(ret.blockDim, 32U);
}

// seq_length为标量且B=1：允许（BlockLSTM兼容）
TEST_F(RnnGenMaskV2TilingTest, tiling_seq_len_scalar_b1)
{
    gert::StorageShape seqLenShape = {{}, {}}; // 标量
    gert::StorageShape xShape = {{10, 1, 32}, {10, 1, 32}};
    gert::StorageShape outShape = {{10, 1, 128}, {10, 1, 128}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_SUCCESS, &ret);
    EXPECT_EQ(ret.tilingData.batchSize, 1);
    EXPECT_EQ(ret.tilingData.totalRows, 10);
}

// seq_length为标量但B>1：拒绝（kernel会越界读seq_length）
TEST_F(RnnGenMaskV2TilingTest, tiling_seq_len_scalar_b_gt1_failed)
{
    gert::StorageShape seqLenShape = {{}, {}}; // 标量
    gert::StorageShape xShape = {{10, 4, 32}, {10, 4, 32}};
    gert::StorageShape outShape = {{10, 4, 128}, {10, 4, 128}};
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_FAILED);
}

// x为2维：允许，取前两维作T/B
TEST_F(RnnGenMaskV2TilingTest, tiling_x_2dim)
{
    gert::StorageShape seqLenShape = {{4}, {4}};
    gert::StorageShape xShape = {{10, 4}, {10, 4}};
    gert::StorageShape outShape = {{10, 4, 64}, {10, 4, 64}};
    TilingResult ret;
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 64, ge::GRAPH_SUCCESS, &ret);
    EXPECT_EQ(ret.tilingData.batchSize, 4);
    EXPECT_EQ(ret.tilingData.totalRows, 40);
}

// B不匹配时报错
TEST_F(RnnGenMaskV2TilingTest, tiling_batch_mismatch_failed)
{
    gert::StorageShape seqLenShape = {{8}, {8}};
    gert::StorageShape xShape = {{64, 16, 4}, {64, 16, 4}};
    gert::StorageShape outShape = {{64, 16, 8}, {64, 16, 8}};
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 8, ge::GRAPH_FAILED);
}

// hidden_size过大（单行双缓冲超UB）报错
TEST_F(RnnGenMaskV2TilingTest, tiling_hidden_too_large_failed)
{
    gert::StorageShape seqLenShape = {{4}, {4}};
    gert::StorageShape xShape = {{8, 4, 4}, {8, 4, 4}};
    gert::StorageShape outShape = {{8, 4, 1000000}, {8, 4, 1000000}};
    RunTilingCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 1000000, ge::GRAPH_FAILED);
}
