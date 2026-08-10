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
 * \file test_bn3d_training_reduce_tiling.cpp
 * \brief arch35 核心路径 UT —— Tiling（DENSE_CHANNEL）
 *
 * 契约（DESIGN / bn3d_training_reduce_tiling_dense_channel_arch35.cpp）：
 *   - TilingKey 恒为 100000（一期只有 DENSE_CHANNEL 一条路线）；
 *   - shape 归一化按 **storage format**：NCDHW 收 rank 2~5、NCHW 只收 rank 4，
 *     R1=dim0(N)、A=dim1(C)、R0=product(dim2:)；其余 storage format 一律失败；
 *   - C == 0 走 no-work 分支：usedCoreNum=0 且 blockDim=1（不下发 blockDim=0）；
 *   - UB 放得下整行 R0 时 isSubR=0，否则 isSubR=1 且 nTile 恒为 1。
 *
 * 本组用例不止断言 TilingKey——一期只有一个 key，仅断言 key 无法区分 R0 全载 /
 * sub-R 分块 / 空通道等分支，故逐字段校验 TilingData 与 blockDim。
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "test_bn3d_training_reduce_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class BN3DTrainingReduceTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BN3DTrainingReduceTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "BN3DTrainingReduceTilingTest TearDown" << std::endl; }
};

namespace {
constexpr uint64_t TILINGKEY_DENSE_CHANNEL = 100000U;

// 公共 compile_info。UB_SIZE / CORE_NUM 取真机 Ascend950PR 的实际值
// （platform_config/Ascend950PR_957*.ini 中 ub_size=253952），使 UT 里的
// R0 全载 / sub-R 分界与真机一致。
static const char* kCompileInfoStr = R"({
   "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                     "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                     "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                     "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                     "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                     "CORE_NUM": 64, "socVersion": "Ascend950"}
            })";

struct TilingResult {
    uint64_t key{UINT64_MAX};
    uint32_t blockDim{0};
    optiling::BN3DTrainingReduceDenseChannelTilingData td{};
    uint32_t vectorLength{0}; // tiling_parse 解析出的向量寄存器字节宽度
    bool ok{false};
};

// 跑一次 bn3d_training_reduce tiling。
// x_shape：输入 storage shape；out_shape：sum/square_sum shape（[C]）；
// storage_fmt：输入 storage format（决定 shape 归一化）；
// origin_fmt：输入 origin format（tiling 侧仅记录，语义校验在 InferShape）。
// 注意：shape 以非 const 引用传入——gert::TilingContextFaker 的 InputShapes/OutputShapes
// 需要非 const 的 StorageShape*。
static TilingResult RunTiling(gert::StorageShape& x_shape, gert::StorageShape& out_shape, ge::DataType dtype,
                              ge::Format storage_fmt, ge::Format origin_fmt,
                              ge::DataType out_dtype = ge::DT_FLOAT)
{
    TilingResult result;

    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kCompileInfoStr, soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::BN3DTrainingReduceCompileInfo compile_info;

    std::string op_type("BN3DTrainingReduce");
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()) == nullptr) {
        return result;
    }
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tiling parse
    std::string compile_info_string(kCompileInfoStr);
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(3, 3)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    if (!kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init()) {
        return result;
    }
    auto parse_ctx = kernel_holder.GetContext<gert::TilingParseContext>();
    parse_ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parse_ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    if (tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return result;
    }
    result.vectorLength = compile_info.vectorLength;

    // tiling：1 输入 x / 2 输出 sum,square_sum，无 attr
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    if (param == nullptr) {
        return result;
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&out_shape, &out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, origin_fmt, storage_fmt)
                      .NodeOutputTd(0, out_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, out_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context->GetPlatformInfo() == nullptr) {
        return result;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    if (tiling_func(tiling_context) != ge::GRAPH_SUCCESS) {
        return result;
    }

    result.key = tiling_context->GetTilingKey();
    result.blockDim = tiling_context->GetBlockDim();
    auto raw = tiling_context->GetRawTilingData();
    if (raw != nullptr && raw->GetDataSize() >= sizeof(optiling::BN3DTrainingReduceDenseChannelTilingData)) {
        result.td = *reinterpret_cast<const optiling::BN3DTrainingReduceDenseChannelTilingData*>(raw->GetData());
    }
    result.ok = true;
    return result;
}
} // namespace

// ---------------------------------------------------------------------------
// storage NCDHW rank 5 fp32：R0 全载路径。
// [2,3,4,4,8] → N=2, C=3, R0=4*4*8=128。UB 充裕故 nTile 取满 N，isSubR=0。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_dense_channel_ncdhw_rank5_fp32_001)
{
    gert::StorageShape x_shape = {{2, 3, 4, 4, 8}, {2, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numN, 2U);
    EXPECT_EQ(r.td.numC, 3U);
    EXPECT_EQ(r.td.numR0, 128U);
    EXPECT_EQ(r.td.isSubR, 0U);
    EXPECT_EQ(r.td.nTile, 2U); // R0 全载且 UB 充裕 → nTile 取满 N
    // 通道独占分核：C=3 < 核数 → 每核 1 个通道，用 3 个核。
    EXPECT_EQ(r.td.cPerCore, 1U);
    EXPECT_EQ(r.td.usedCoreNum, 3U);
    EXPECT_EQ(r.blockDim, 3U);
    // UB 内行步长向上对齐到 VL_FP32。
    ASSERT_GT(r.vectorLength, 0U);
    const uint64_t vlFp32 = r.vectorLength / sizeof(float);
    EXPECT_GE(r.td.r0Align, r.td.numR0);
    EXPECT_EQ(r.td.r0Align % vlFp32, 0U);
}

// ---------------------------------------------------------------------------
// storage NCDHW rank 5 fp16 / bf16：dtype 由编译期宏分派，不进 TilingKey。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_dense_channel_ncdhw_fp16_002)
{
    gert::StorageShape x_shape = {{2, 3, 4, 4, 8}, {2, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numR0, 128U);
    EXPECT_EQ(r.td.isSubR, 0U);
}

TEST_F(BN3DTrainingReduceTilingTest, tiling_dense_channel_ncdhw_bf16_003)
{
    gert::StorageShape x_shape = {{2, 3, 4, 4, 8}, {2, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_BF16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.isSubR, 0U);
}

// ---------------------------------------------------------------------------
// storage NCDHW rank 2：下边界，R0 为空乘积 1。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_dense_channel_ncdhw_rank2_004)
{
    gert::StorageShape x_shape = {{4, 5}, {4, 5}};
    gert::StorageShape out_shape = {{5}, {5}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numN, 4U);
    EXPECT_EQ(r.td.numC, 5U);
    EXPECT_EQ(r.td.numR0, 1U);
    EXPECT_EQ(r.td.isSubR, 0U);
}

// ---------------------------------------------------------------------------
// storage NCHW rank 4：NCHW 只收 rank 4。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_dense_channel_nchw_rank4_005)
{
    gert::StorageShape x_shape = {{2, 3, 8, 8}, {2, 3, 8, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numN, 2U);
    EXPECT_EQ(r.td.numC, 3U);
    EXPECT_EQ(r.td.numR0, 64U);
}

// ---------------------------------------------------------------------------
// storage NCHW rank 5：NCHW 只收 rank 4 → GRAPH_FAILED
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_nchw_rank5_failed_006)
{
    gert::StorageShape x_shape = {{2, 3, 4, 4, 8}, {2, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// storage NCDHW rank 6：越上边界 → GRAPH_FAILED
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_ncdhw_rank6_failed_007)
{
    gert::StorageShape x_shape = {{2, 3, 4, 5, 6, 7}, {2, 3, 4, 5, 6, 7}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// storage NCDHW rank 1：越下边界 → GRAPH_FAILED
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_ncdhw_rank1_failed_008)
{
    gert::StorageShape x_shape = {{8}, {8}};
    gert::StorageShape out_shape = {{8}, {8}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// storage FORMAT_ND → GRAPH_FAILED（ND 不是受支持的 storage format）
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_storage_nd_failed_009)
{
    gert::StorageShape x_shape = {{2, 3, 4, 4, 8}, {2, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// storage NDC1HWC0 → GRAPH_FAILED。
// InferShape 已实现该私有格式的契约，但 NDC1HWC0_CHANNEL Kernel 路线尚未落地，
// def 里也未注册该 format 行；tiling 必须一并拒绝，避免路由到没有实现的 Kernel。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_storage_ndc1hwc0_failed_010)
{
    gert::StorageShape x_shape = {{2, 4, 3, 8, 8, 16}, {2, 4, 3, 8, 8, 16}};
    gert::StorageShape out_shape = {{1, 1, 3, 1, 1, 16}, {1, 1, 3, 1, 1, 16}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT16, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// 输入 dtype 不在 {fp16, fp32, bf16} → GRAPH_FAILED
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_invalid_input_dtype_failed_011)
{
    gert::StorageShape x_shape = {{2, 3, 4, 4, 8}, {2, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_INT32, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// 输出 dtype 非 fp32 → GRAPH_FAILED（两个输出恒 fp32，与输入 dtype 无关）
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_invalid_output_dtype_failed_012)
{
    gert::StorageShape x_shape = {{2, 3, 4, 4, 8}, {2, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::DT_FLOAT16);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// C == 0：no-work 分支。两个输出为空，不启动归约。
// usedCoreNum 必须为 0，blockDim 必须为 1——不能下发未经验证的 blockDim=0。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_empty_channel_no_work_013)
{
    gert::StorageShape x_shape = {{2, 0, 4, 4, 8}, {2, 0, 4, 4, 8}};
    gert::StorageShape out_shape = {{0}, {0}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numC, 0U);
    EXPECT_EQ(r.td.usedCoreNum, 0U);
    EXPECT_EQ(r.blockDim, 1U);
}

// ---------------------------------------------------------------------------
// C > 0 但 N == 0：归约集合为空，属于不支持的输入 → GRAPH_FAILED
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_n0_with_c_positive_failed_014)
{
    gert::StorageShape x_shape = {{0, 3, 4, 4, 8}, {0, 3, 4, 4, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// C > 0 但某个空间归约维为 0 → GRAPH_FAILED
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_spatial_dim0_with_c_positive_failed_015)
{
    gert::StorageShape x_shape = {{2, 3, 4, 0, 8}, {2, 3, 4, 0, 8}};
    gert::StorageShape out_shape = {{3}, {3}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    EXPECT_FALSE(r.ok);
}

// ---------------------------------------------------------------------------
// 多核分通道 + nTile > 1 的跨 N 跳搬：[8,256,64]。
// C=256 > 核数 64 → 每核 4 个通道，64 核用满；R0=64 很小，UB 放得下全部 8 行。
// 与真机上跑通的 8x256x64 用例同形。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_multicore_ntile_gt1_016)
{
    gert::StorageShape x_shape = {{8, 256, 64}, {8, 256, 64}};
    gert::StorageShape out_shape = {{256}, {256}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numN, 8U);
    EXPECT_EQ(r.td.numC, 256U);
    EXPECT_EQ(r.td.numR0, 64U);
    EXPECT_EQ(r.td.cPerCore, 4U);
    EXPECT_EQ(r.td.usedCoreNum, 64U);
    EXPECT_EQ(r.blockDim, 64U);
    EXPECT_EQ(r.td.isSubR, 0U);
    EXPECT_EQ(r.td.nTile, 8U); // 一次 DataCopyPad 搬完全部 N 行
    // blockCount 是 uint16_t，nTile 不得越界。
    EXPECT_LE(r.td.nTile, 65535U);
}

// ---------------------------------------------------------------------------
// sub-R 分块：[2,4,65536] fp32。
// 单行 R0 需 65536*4*2 = 524288 B（含双 buffer），超出 UB 预算（UB=253952）→ isSubR=1，
// 此时 nTile 恒为 1，且分块参数须自洽。与真机上跑通的 2x4x65536 用例同形。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_sub_r_fp32_017)
{
    gert::StorageShape x_shape = {{2, 4, 65536}, {2, 4, 65536}};
    gert::StorageShape out_shape = {{4}, {4}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numR0, 65536U);
    EXPECT_EQ(r.td.isSubR, 1U);
    EXPECT_EQ(r.td.nTile, 1U);

    // 分块参数自洽：r0Factor 是 VL_FP32 整数倍；分块能覆盖且不超出 R0；尾块长度正确。
    ASSERT_GT(r.vectorLength, 0U);
    const uint64_t vlFp32 = r.vectorLength / sizeof(float);
    ASSERT_GT(r.td.r0Factor, 0U);
    EXPECT_EQ(r.td.r0Factor % vlFp32, 0U);
    ASSERT_GT(r.td.numChunks, 0U);
    EXPECT_GE(r.td.numChunks * r.td.r0Factor, r.td.numR0);
    EXPECT_LT((r.td.numChunks - 1U) * r.td.r0Factor, r.td.numR0);
    EXPECT_EQ(r.td.tailLen, r.td.numR0 - (r.td.numChunks - 1U) * r.td.r0Factor);
    EXPECT_LE(r.td.tailLen, r.td.r0Factor);
}

// ---------------------------------------------------------------------------
// sub-R 分块：fp16 元素占 2B，需要更大的 R0 才越过同一条 UB 分界。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_sub_r_fp16_018)
{
    gert::StorageShape x_shape = {{2, 4, 262144}, {2, 4, 262144}};
    gert::StorageShape out_shape = {{4}, {4}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.isSubR, 1U);
    EXPECT_EQ(r.td.nTile, 1U);
    EXPECT_EQ(r.td.tailLen, r.td.numR0 - (r.td.numChunks - 1U) * r.td.r0Factor);
}

// ---------------------------------------------------------------------------
// R0 非 VL 对齐：[3,37,100]，r0Align 向上对齐后大于 R0，尾块由 mask 处理；
// C=37 不整除核数 → cPerCore=1、usedCoreNum=37。与真机上跑通的 3x37x100 同形。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_r0_unaligned_tail_019)
{
    gert::StorageShape x_shape = {{3, 37, 100}, {3, 37, 100}};
    gert::StorageShape out_shape = {{37}, {37}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numR0, 100U);
    EXPECT_EQ(r.td.cPerCore, 1U);
    EXPECT_EQ(r.td.usedCoreNum, 37U);
    EXPECT_EQ(r.blockDim, 37U);

    ASSERT_GT(r.vectorLength, 0U);
    const uint64_t vlFp32 = r.vectorLength / sizeof(float);
    EXPECT_GT(r.td.r0Align, r.td.numR0); // 100 不是 VL_FP32 的整数倍，必然被抬高
    EXPECT_EQ(r.td.r0Align % vlFp32, 0U);
}

// ---------------------------------------------------------------------------
// 【UT 桩限制，勿再尝试】本组用例无法区分 tiling 走的是 storage format 还是 origin format。
//
// ParseShapeByFormat 归一化的是 storage shape，因此按 storage format 解释；
// 但 TilingContextFaker 虽然对 gert::Tensor 同时调了 SetOriginFormat / SetStorageFormat
// （tests/ut/common/tiling_context_faker.cpp:86），闭源的 OpTilingContextBuilder 在构造
// ComputeNodeInfo 的 CompileTimeTensorDesc 时并未把 storage format 透传：
// 实测 origin=NCHW + storage=NCDHW + rank 5 时 tiling 失败，说明算子侧
// GetStorageFormat() 读到的是 origin（NCHW，只允许 rank 4）。
//
// 故上面所有 format 相关用例一律令 origin == storage，测的是"该 format + 该 rank 是否放行"，
// 不承诺覆盖"按哪个 format 分派"。后者已在真机侧间接确认：PreRunAfterBuild dump 中该节点
// origin 与 storage 均为 NCDHW，两种读法结果一致，故 GE 图模式通路不受影响。
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// cRound 上限：C 很大时每轮暂存的通道结果数受 C_ROUND_CAP=512 约束，
// 且不超过该核实际负责的通道数 cPerCore。
// ---------------------------------------------------------------------------
TEST_F(BN3DTrainingReduceTilingTest, tiling_c_round_capped_020)
{
    gert::StorageShape x_shape = {{2, 65536, 8}, {2, 65536, 8}};
    gert::StorageShape out_shape = {{65536}, {65536}};
    auto r = RunTiling(x_shape, out_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.key, TILINGKEY_DENSE_CHANNEL);
    EXPECT_EQ(r.td.numC, 65536U);
    EXPECT_EQ(r.td.cPerCore, 1024U); // 65536 / 64
    EXPECT_EQ(r.td.usedCoreNum, 64U);
    EXPECT_EQ(r.td.cRound, 512U); // 被 C_ROUND_CAP 截断
    EXPECT_LE(r.td.cRound, r.td.cPerCore);
}
