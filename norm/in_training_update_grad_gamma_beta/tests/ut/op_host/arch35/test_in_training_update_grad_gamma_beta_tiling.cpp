/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_in_training_update_grad_gamma_beta_tiling.cpp
 * \brief Tiling UT for INTrainingUpdateGradGammaBeta (arch35, single TilingKey via TPL).
 *        覆盖：tiling 注册、入口防御校验（rank=0 / 双输入 shape 不一致）、ND 展平、
 *        32KB 单核阈值、M-split 多核、满宽退化（rowsPerBatch=1）、窄列 M=1、
 *        N=0 / M=0 clamp 合法性、v1.1 收紧（rowsPerBatch<=32 恒成立、
 *        tileCapacity=FloorAlign((UB-1536)/24,64)）。
 *        平台基线：CORE_NUM=64、UB_SIZE=253952（Ascend950 规格），可按用例覆写。
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../../op_kernel/arch35/in_training_update_grad_gamma_beta_tiling_data.h"

using namespace std;
using namespace ge;

namespace {
constexpr const char* kOpType = "INTrainingUpdateGradGammaBeta";
// Ascend950PR AIV count / UB size baseline (UB 253952B = DESIGN §3.9 upper bound).
constexpr int64_t kCoreNum = 64;
constexpr int64_t kUbSize = 253952;
// v1.1 tightened tile capacity: FloorAlign((253952 - 6*256) / 24, 64) = 10496 fp32 elements.
constexpr int64_t kTileCapacity950 = 10496;
constexpr int64_t kSingleAivThresholdBytes = 32L * 1024L;
constexpr int64_t kMaxRowBatch = 32;
// faker Build 需要 CompileInfo 槽位；本算子 tiling 不读 compile info，传哑指针占位
constexpr int32_t kDummyCompileInfo = 0;

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    INTrainingUpdateGradGammaBetaTilingData td{};
};

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

// 双输入（res_gamma/res_beta）双输出，dtype fp32。平台参数（核数/UB）经 compile_info 注入，
// GetCoreNumAiv / GetCoreMemSize(UB) 从 faker 平台信息读取（batch_norm arch35 同款链路）。
TilingResult RunTiling(const std::vector<int64_t>& gammaDims, const std::vector<int64_t>& betaDims,
                       int64_t coreNum = kCoreNum, int64_t ubSize = kUbSize)
{
    TilingResult result;
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                                 to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": )" +
                                 to_string(coreNum) + R"(, "socVersion": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    if (op_impl == nullptr || op_impl->tiling == nullptr) {
        return result;
    }
    auto tiling_func = op_impl->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        return result;
    }
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::StorageShape gamma = MakeShape(gammaDims);
    gert::StorageShape beta = MakeShape(betaDims);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(kOpType) // 走 TilingRegistry 模板注册表，必须设置 op type 才能命中模板
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gamma, &beta})
                      .OutputShapes({&gamma, &beta})
                      .CompileInfo(&kDummyCompileInfo) // tiling 不读 compile info，占位槽位（缺失会使 Build 失败）
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
        return result;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version);

    result.status = tiling_func(tiling_context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.tilingKey = tiling_context->GetTilingKey();
        result.blockDim = tiling_context->GetBlockDim();
        auto* raw = tiling_context->GetRawTilingData();
        if (raw != nullptr && raw->GetData() != nullptr) {
            result.td = *reinterpret_cast<const INTrainingUpdateGradGammaBetaTilingData*>(raw->GetData());
        }
    }
    return result;
}

int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
} // namespace

class INTrainingUpdateGradGammaBetaTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "INTrainingUpdateGradGammaBetaTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "INTrainingUpdateGradGammaBetaTiling TearDown" << std::endl; }
};

// tiling / tiling_parse 均注册；tiling_parse 空上下文返回 SUCCESS。
TEST_F(INTrainingUpdateGradGammaBetaTiling, in_training_update_grad_gamma_beta_tiling_registered)
{
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->tiling, nullptr);
    ASSERT_NE(op_impl->tiling_parse, nullptr);

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    auto kernel_holder = gert::KernelRunContextFaker()
                             .SetOpType(kOpType)
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Build();
    auto* parse_context = kernel_holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parse_context, nullptr);
    ASSERT_TRUE(parse_context->GetPlatformInfo()->Init());
    parse_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parse_context->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    EXPECT_EQ(op_impl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

// ---------------- 入口防御校验（error_code: shape_mismatch 落点） ----------------

// rank=0 标量：dim0 不存在，(N, M) 不可推导 -> GRAPH_FAILED
TEST_F(INTrainingUpdateGradGammaBetaTiling, reject_rank_zero_scalar)
{
    auto r = RunTiling({}, {});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// res_beta 与 res_gamma shape 不一致：kernel 以同一 (N,M) 访问两 tensor，会 GM 越界 -> GRAPH_FAILED
TEST_F(INTrainingUpdateGradGammaBetaTiling, reject_beta_shape_mismatch)
{
    auto r = RunTiling({32, 64, 1, 1}, {32, 64, 1, 2});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// 不一致的另一种形态：rank 不同
TEST_F(INTrainingUpdateGradGammaBetaTiling, reject_beta_rank_mismatch)
{
    auto r = RunTiling({32, 64}, {32, 64, 1});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// ---------------- tiling 公式：典型与边界 shape ----------------

// 典型 NCHW [32,64,1,1]：N=32, M=64；双输入合计 16KB <= 32KB -> 单核；
// blockFactor=64, tileElements=64, rowsPerBatch=min(N,32)=32；fp32 唯一 TilingKey=0。
TEST_F(INTrainingUpdateGradGammaBetaTiling, typical_shape_single_core)
{
    auto r = RunTiling({32, 64, 1, 1}, {32, 64, 1, 1});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.reduceCount, 32U);
    EXPECT_EQ(r.td.outputElements, 64U);
    EXPECT_EQ(r.td.blockFactor, 64U);
    EXPECT_EQ(r.td.tileElements, 64U);
    EXPECT_EQ(r.td.rowsPerBatch, 32U);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
    EXPECT_EQ(r.blockDim, 1U);
    EXPECT_EQ(r.tilingKey, 0U); // fp32 唯一模板实例
}

// NHWC [8,2,2,96]：N=8, M=384，双输入 24KB <= 32KB -> 单核；rowsPerBatch=min(8,32)=8。
TEST_F(INTrainingUpdateGradGammaBetaTiling, typical_nhwc_single_core)
{
    auto r = RunTiling({8, 2, 2, 96}, {8, 2, 2, 96});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.reduceCount, 8U);
    EXPECT_EQ(r.td.outputElements, 384U);
    EXPECT_EQ(r.td.blockFactor, 384U);
    EXPECT_EQ(r.td.tileElements, 384U);
    EXPECT_EQ(r.td.rowsPerBatch, 8U);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
}

// 32KB 阈值边界：N*M=4096，双输入恰好 32768B（<= 阈值）-> 仍单核。
TEST_F(INTrainingUpdateGradGammaBetaTiling, single_core_threshold_boundary_exact_32kb)
{
    auto r = RunTiling({1024, 4}, {1024, 4});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
    EXPECT_EQ(r.blockDim, 1U);
    EXPECT_EQ(r.td.blockFactor, 4U);
    EXPECT_EQ(r.td.tileElements, 4U);
    // rowStride=CeilDiv(4,8)*8=8，rowsPerBatch=min(FloorDiv(10496,8), min(1024,32))=32
    EXPECT_EQ(r.td.rowsPerBatch, 32U);
}

// 阈值上界：N=64, M=64（双输入恰好 32768B）-> 单核。
TEST_F(INTrainingUpdateGradGammaBetaTiling, single_core_threshold_square_64x64)
{
    auto r = RunTiling({64, 64, 1, 1}, {64, 64, 1, 1});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
    EXPECT_EQ(r.td.reduceCount, 64U);
    EXPECT_EQ(r.td.outputElements, 64U);
    EXPECT_EQ(r.td.rowsPerBatch, 32U);
}

// 刚超阈值（32800B > 32KB）且 M=4 < 核数：M-split 少核退化 usedCoreNum=min(64,4)=4。
TEST_F(INTrainingUpdateGradGammaBetaTiling, msplit_small_m_few_core_above_threshold)
{
    auto r = RunTiling({1025, 4}, {1025, 4});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.usedCoreNum, 4U);
    EXPECT_EQ(r.blockDim, 4U);
    EXPECT_EQ(r.td.blockFactor, 1U); // CeilDiv(4,4)
    EXPECT_EQ(r.td.tileElements, 1U);
    EXPECT_EQ(r.td.rowsPerBatch, 32U);
}

// M-split 满核：N=2048, M=512 -> usedCoreNum=64，blockFactor=CeilDiv(512,64)=8。
TEST_F(INTrainingUpdateGradGammaBetaTiling, msplit_full_cores)
{
    auto r = RunTiling({2048, 512}, {2048, 512});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.usedCoreNum, 64U);
    EXPECT_EQ(r.blockDim, 64U);
    EXPECT_EQ(r.td.blockFactor, 8U);
    EXPECT_EQ(r.td.tileElements, 8U);
    EXPECT_EQ(r.td.rowsPerBatch, 32U);
}

// 满宽退化：blockFactor=10938 >= tileCapacity=10496 -> tileElements=10496（v1.1 收紧公式），
// rowStride=10496，rowsPerBatch=FloorDiv(10496,10496)=1（官方逐行满宽形态）。
TEST_F(INTrainingUpdateGradGammaBetaTiling, full_width_degenerate_rows_per_batch_one)
{
    auto r = RunTiling({2, 700000}, {2, 700000});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.usedCoreNum, 64U);
    EXPECT_EQ(r.td.blockFactor, 10938U);            // CeilDiv(700000, 64)
    EXPECT_EQ(r.td.tileElements, kTileCapacity950); // FloorAlign((253952-1536)/24, 64)
    EXPECT_EQ(r.td.rowsPerBatch, 1U);
    // 行批 UB 占用：rowsPerBatch * CeilDiv(tileElements,8)*8 = 10496 元素 <= tileCapacity
    EXPECT_LE(static_cast<int64_t>(r.td.rowsPerBatch) * CeilDiv(r.td.tileElements, 8) * 8, kTileCapacity950);
}

// 窄列 M=1（rank-1 输入）：N=8192 超阈值但 M-split 沿 M -> 单核；
// rowsPerBatch=min(N,32)=32（v1.1 MAX_ROW_BATCH=32 收紧前此处可为 1312）。
TEST_F(INTrainingUpdateGradGammaBetaTiling, narrow_column_m_one_rows_per_batch_min_n_32)
{
    auto r = RunTiling({8192}, {8192});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.reduceCount, 8192U);
    EXPECT_EQ(r.td.outputElements, 1U);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
    EXPECT_EQ(r.td.blockFactor, 1U);
    EXPECT_EQ(r.td.tileElements, 1U);
    EXPECT_EQ(r.td.rowsPerBatch, 32U); // min(N, 32)
}

// 大 N 小 M：rowsPerBatch 恒 <= 32（v1.1 收紧守护，DAV_3510 strided blockCount 隐式上限）。
TEST_F(INTrainingUpdateGradGammaBetaTiling, rows_per_batch_capped_at_32_for_huge_n)
{
    auto r = RunTiling({100000, 8}, {100000, 8});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.usedCoreNum, 8U); // min(64, 8)
    EXPECT_EQ(r.td.rowsPerBatch, 32U);
    EXPECT_LE(r.td.rowsPerBatch, static_cast<uint32_t>(kMaxRowBatch));
}

// N=0（空归约）：reduceCount=0，rowBatchLimit clamp 到 1（行循环 0 次），tiling 合法。
TEST_F(INTrainingUpdateGradGammaBetaTiling, n_zero_empty_reduction_clamp)
{
    auto r = RunTiling({0, 64}, {0, 64});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.reduceCount, 0U);
    EXPECT_EQ(r.td.outputElements, 64U);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
    EXPECT_EQ(r.td.blockFactor, 64U);
    EXPECT_EQ(r.td.tileElements, 64U);
    EXPECT_EQ(r.td.rowsPerBatch, 1U); // clamp(…, 1, min(0,32)->1)
}

// M=0（空输出直通）：outputElements=0，blockFactor=0，tileElements clamp 到 1（buffer 分配仍合法）。
TEST_F(INTrainingUpdateGradGammaBetaTiling, m_zero_empty_output_clamp)
{
    auto r = RunTiling({8, 0}, {8, 0});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.reduceCount, 8U);
    EXPECT_EQ(r.td.outputElements, 0U);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
    EXPECT_EQ(r.td.blockFactor, 0U);
    EXPECT_EQ(r.td.tileElements, 1U); // clamp 下限，kernel coreElements=0 直接返回
    EXPECT_EQ(r.td.rowsPerBatch, 8U); // min(FloorDiv(10496,8), min(8,32))
}

// 多 rank ND 展平：5D [3,2,4,5,6] -> N=3, M=240；rowsPerBatch=min(3,32)=3。
TEST_F(INTrainingUpdateGradGammaBetaTiling, nd_flatten_rank5)
{
    auto r = RunTiling({3, 2, 4, 5, 6}, {3, 2, 4, 5, 6});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.td.reduceCount, 3U);
    EXPECT_EQ(r.td.outputElements, 240U); // 2*4*5*6
    EXPECT_EQ(r.td.blockFactor, 240U);
    EXPECT_EQ(r.td.tileElements, 240U);
    EXPECT_EQ(r.td.rowsPerBatch, 3U);
    EXPECT_EQ(r.td.usedCoreNum, 1U);
}

// v1.1 tileCapacity 公式逐点验证：tileCapacity=FloorAlign((UB-1536)/24, 64) 在不同 UB 下成立
// （通过满宽用例读回 tileElements == 期望容量）。
TEST_F(INTrainingUpdateGradGammaBetaTiling, tile_capacity_formula_various_ub)
{
    struct UbCase {
        int64_t ubSize;
        int64_t expectedCapacity;
    };
    const std::vector<UbCase> cases = {
        {253952, 10496}, // Ascend950 规格：(253952-1536)/24=10517 -> FloorAlign 64 -> 10496
        {240000, 9920},  // (240000-1536)/24=9936 -> FloorAlign 64 -> 9920
        {131072, 5376},  // (131072-1536)/24=5397 -> FloorAlign 64 -> 5376
    };
    for (const auto& c : cases) {
        // M 取大值保证 blockFactor >= tileCapacity（满宽），tileElements 即 tileCapacity。
        auto r = RunTiling({2, 2000000}, {2, 2000000}, kCoreNum, c.ubSize);
        ASSERT_EQ(r.status, ge::GRAPH_SUCCESS) << "ubSize=" << c.ubSize;
        EXPECT_EQ(r.td.tileElements, static_cast<uint32_t>(c.expectedCapacity)) << "ubSize=" << c.ubSize;
        EXPECT_EQ(r.td.rowsPerBatch, 1U) << "ubSize=" << c.ubSize;
        // 6-buffer UB 预算上界：6 * tileCapacity * 4B + 6*256B <= UB
        EXPECT_LE(6L * c.expectedCapacity * 4L + 6L * 256L, c.ubSize) << "ubSize=" << c.ubSize;
    }
}

// UB 过小（< 24 + 1536B 预算）时拒绝，而非产生非法 tileCapacity。
TEST_F(INTrainingUpdateGradGammaBetaTiling, reject_ub_too_small)
{
    auto r = RunTiling({4, 8}, {4, 8}, kCoreNum, 1024);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// 成功路径的 workspace 语义：GetLibApiWorkSpaceSize（>=0 即合法），此处通过 SUCCESS 间接覆盖。
TEST_F(INTrainingUpdateGradGammaBetaTiling, workspace_and_blockdim_consistency)
{
    auto r = RunTiling({128, 4096}, {128, 4096});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    // blockDim 与 usedCoreNum 一致（kernel 侧 GetBlockIdx 分片依赖）
    EXPECT_EQ(r.blockDim, r.td.usedCoreNum);
    // 不变式：usedCoreNum = min(cores, M)（超阈值分支）
    EXPECT_EQ(r.td.usedCoreNum, 64U);
    // 不变式：blockFactor = CeilDiv(M, usedCoreNum) 且 M <= blockFactor * usedCoreNum
    EXPECT_EQ(r.td.blockFactor, static_cast<uint64_t>(CeilDiv(4096, 64)));
    EXPECT_LE(r.td.outputElements, r.td.blockFactor * r.td.usedCoreNum);
    // 不变式：tileElements <= blockFactor 且 rowsPerBatch <= min(N, 32)
    EXPECT_LE(r.td.tileElements, r.td.blockFactor);
    EXPECT_LE(r.td.rowsPerBatch, static_cast<uint32_t>(kMaxRowBatch));
}
