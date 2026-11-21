/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fused_linear_cross_entropy_loss_grad_arch35_tiling.cpp
 * \brief fused_linear_cross_entropy_loss_grad A5（DAV_3510/arch35）host tiling 单元测试。
 *
 * 覆盖 PLAN.md iterations[1].wave2.a2 核心路径 + iterations[2] 全组合扩展：
 *   1. ASCENDC_TPL TilingKey 编码（KEY = mode×4 + inDtype×2 + idxDtype，声明顺序 T_IDX→T_IN→MODE）；
 *   2. arch35 tiling 主线计算（MatmulApiTiling dgrad transA=false / wgrad transA=true 的 M/N/K 映射、
 *      多核收缩网格不变量、vector 编排参数、workspace = 16MB sys + U 全量动态）；
 *   3. BT=0 / H=0 空 tensor 短路（tiling 层标志：GEMM/Vector tiling 不参与、wsU=0、KEY=0）；
 *   4. 迭代二 dtype/mode 全矩阵（8 组合成功 + KEY 编码：fp16/bf16 × int64/int32 × 两模式）；
 *   5. 省显存模式 tiling（KEY=4、fwd 网格不变量（R=128, transB, C=FP32）、stripe/wave 参数、
 *      workspace = sys + U + logits 双缓冲 2×R×V×4B、BT=13 尾 stripe）；
 *   6. 根 tiling 入口的运行期 soc 分发桩（D-1：NpuArch=3510 → arch35；非 3510 → A2/3 回退零改动）。
 *
 * 本文件位于 tests/ut/op_host/arch35/，仅 ascend950 UT 构建（target_dir=arch35）时由
 * add_modules_ut_sources 的 glob 接入；910b/910_93 构建不编译（arch35 tiling 符号缺席）。
 *
 * 生命周期注意：TilingContext 内部持有 platform_info / StorageShape / TilingData / Workspace 的
 * 指针，全部对象必须存活于测试作用域（FlcegTilingEnv），禁止建在构造辅助函数的栈上。
 */

#include <algorithm>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "array_ops.h"
#include "kernel_run_context_facker.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
// arch35 tiling 入口与 TPL 声明（含 flceg_tiling_data.h / flceg_tiling_key.h）
#include "../../../../op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.h"

using namespace std;
using namespace ge;

namespace {

// 950PR 平台 mock（conv3d_transpose_v2 arch35 UT 同款键集，GetCoreNumAic/Aiv=32/64，MatmulApiTiling 可用）
const string FLCEG_COMPILE_INFO_950 = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                      "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                      "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                      "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                      "Intrinsic_fix_pipe_pre_conv_cast": true,
                      "Intrinsic_data_move_l12bt": true,
                      "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                      "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                      })";

constexpr uint32_t FLCEG_EXPECTED_AIC = 32;  // mock 平台核数（GetCoreNumAic）
constexpr uint32_t FLCEG_EXPECTED_AIV = 64;  // GetCoreNumAiv
constexpr uint64_t FLCEG_SYS_WORKSPACE = 16ULL * 1024ULL * 1024ULL;  // RESERVED_WORKSPACE(3510)（P1-13 实测口径）
constexpr uint64_t FLCEG_A23_HIGH_PERF_KEY = 100UL;  // A2/3 高性能分支 tiling key（fallback 断言锚点）

// TPL 维度取值（与 flceg_tiling_key.h 一致）
constexpr uint64_t FLCEG_MODE_HIGH_PERF_V = 0;
constexpr uint64_t FLCEG_MODE_MEM_SAVE_V = 1;
constexpr uint64_t FLCEG_T_IN_FP16_V = 0;
constexpr uint64_t FLCEG_T_IN_BF16_V = 1;
constexpr uint64_t FLCEG_T_IDX_INT64_V = 0;
constexpr uint64_t FLCEG_T_IDX_INT32_V = 1;

// 共享注册 max_tiling_data_size=2048B 预算（DESIGN.md §3.3 / D-2）——编译期硬约束
static_assert(sizeof(FusedLinearCrossEntropyLossGradTilingData) <= 2048,
    "FusedLinearCrossEntropyLossGradTilingData exceeds shared max_tiling_data_size budget");

inline uint32_t CeilDiv(uint64_t a, uint64_t b)
{
    return static_cast<uint32_t>((a + b - 1) / b);
}

inline uint64_t AlignUp(uint64_t a, uint64_t align)
{
    return (a + align - 1) / align * align;
}

struct FlcegTilingCase {
    bool memSave;                 // true: softmaxOptional 缺席；false: 出席（高性能）
    std::initializer_list<int64_t> grad;
    std::initializer_list<int64_t> input;
    std::initializer_list<int64_t> weight;
    std::initializer_list<int64_t> targetMask;
    std::initializer_list<int64_t> maskedTarget;
    std::initializer_list<int64_t> logitsMax;   // memSave 用（本迭代不消费）
    std::initializer_list<int64_t> sumExp;      // memSave 用（本迭代不消费）
    std::initializer_list<int64_t> softmax;
    std::initializer_list<int64_t> inputGradOut;
    std::initializer_list<int64_t> weightGradOut;
    ge::DataType dtypeInput;      // input/weight dtype
    ge::DataType dtypeIdx;        // maskedTarget dtype
    ge::DataType dtypeMask;       // targetMask dtype
    ge::graphStatus expectStatus;
};

// 测试作用域持有的全部 faker 资源（TilingContext 内部指针的宿主，禁止跨测试析构）
struct FlcegTilingEnv {
    static constexpr size_t N_INPUT = 8;
    static constexpr size_t N_OUTPUT = 2;
    static constexpr size_t IDX_GRAD = 0;
    static constexpr size_t IDX_INPUT = 1;
    static constexpr size_t IDX_WEIGHT = 2;
    static constexpr size_t IDX_MASK = 3;
    static constexpr size_t IDX_TARGET = 4;
    static constexpr size_t IDX_LMAX = 5;
    static constexpr size_t IDX_SUM = 6;
    static constexpr size_t IDX_SOFTMAX = 7;

    fe::PlatFormInfos platform;
    gert::StorageShape in[N_INPUT];
    gert::StorageShape out[N_OUTPUT];
    char compileInfo[8] = {0};
    std::unique_ptr<uint8_t[]> tilingBuf;
    std::unique_ptr<uint8_t[]> wsHolder;
    gert::KernelRunContextHolder holder;
    gert::TilingContext *ctx = nullptr;
};

// 用例数据填充 env 并构造 faker（ctx 指向 env 内部存储；shortSocVersion 非空时 mock 运行期平台版本，
// 供根 tiling 入口的运行期 soc 分发桩消费；useRegistry=true 时走 OpImplRegistry 注册入口）
static void BuildTilingEnv(const FlcegTilingCase &c, FlcegTilingEnv &env, const string &shortSocVersion = "")
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(FLCEG_COMPILE_INFO_950.c_str(), soc_infos, aicore_spec, intrinsics);
    env.platform.Init();

    env.in[FlcegTilingEnv::IDX_GRAD] = {c.grad, c.grad};
    env.in[FlcegTilingEnv::IDX_INPUT] = {c.input, c.input};
    env.in[FlcegTilingEnv::IDX_WEIGHT] = {c.weight, c.weight};
    env.in[FlcegTilingEnv::IDX_MASK] = {c.targetMask, c.targetMask};
    env.in[FlcegTilingEnv::IDX_TARGET] = {c.maskedTarget, c.maskedTarget};
    env.in[FlcegTilingEnv::IDX_LMAX] = {c.logitsMax, c.logitsMax};
    env.in[FlcegTilingEnv::IDX_SUM] = {c.sumExp, c.sumExp};
    env.in[FlcegTilingEnv::IDX_SOFTMAX] = {c.softmax, c.softmax};
    env.out[0] = {c.inputGradOut, c.inputGradOut};
    env.out[1] = {c.weightGradOut, c.weightGradOut};

    env.tilingBuf = gert::TilingData::CreateCap(4096);
    ASSERT_NE(env.tilingBuf.get(), nullptr);
    env.wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(env.wsHolder.get(), nullptr);
    auto *ws = reinterpret_cast<gert::ContinuousVector *>(env.wsHolder.get());

    const string opType("FusedLinearCrossEntropyLossGrad");
    env.holder = gert::TilingContextFaker()
        .SetOpType(opType)
        .NodeIoNum(FlcegTilingEnv::N_INPUT, FlcegTilingEnv::N_OUTPUT)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&env.in[0], &env.in[1], &env.in[2], &env.in[3], &env.in[4],
                      c.memSave ? &env.in[5] : static_cast<gert::StorageShape *>(nullptr),
                      c.memSave ? &env.in[6] : static_cast<gert::StorageShape *>(nullptr),
                      c.memSave ? static_cast<gert::StorageShape *>(nullptr) : &env.in[7]})
        .OutputShapes({&env.out[0], &env.out[1]})
        .CompileInfo(static_cast<void *>(env.compileInfo))
        .PlatformInfo(reinterpret_cast<char *>(&env.platform))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, c.dtypeMask, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, c.dtypeIdx, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
        .TilingData(env.tilingBuf.get())
        .Workspace(ws)
        .Build();
    env.ctx = env.holder.GetContext<gert::TilingContext>();
    ASSERT_NE(env.ctx, nullptr);
    ASSERT_NE(env.ctx->GetPlatformInfo(), nullptr);
    env.ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    env.ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    env.ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    env.ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (!shortSocVersion.empty()) {
        map<string, string> versionInfos = {{"SoC_version", shortSocVersion},
                                            {"Short_SoC_version", shortSocVersion},
                                            {"NpuArch", shortSocVersion}};
        env.ctx->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    }
}

// 断言双 GEMM 网格不变量（多核收缩 ShrinkSingleCoreTile 的输出契约）：
//   Ka/Kb == K（K 维不切分）；(cnt-1)*sc < M <= cnt*sc；0 < tail <= sc；
//   维度 16 整除：sc 16 对齐且 >= base（收缩循环约束）；
//   维度非 16 整除（含 tiny <16）：API 自适应单块 sc == 维度（P1-6 实测语义推广——
//   非 16 对齐 dim 下 GetTiling 返回 raw 维单块、baseM=AlignUp(dim,16)>sc 使收缩循环不触发；
//   V=129/1025 双模式 NPU 实证通过（tests/ut/logs/iter3_vna_smoke_npu.log，ratio=1.0））
static void AssertGemmGrid(const FlcegTCubeTiling &t, uint32_t mCnt, uint32_t nCnt, int32_t tailM, int32_t tailN,
    uint64_t m, uint64_t n, uint64_t k, const char *tag)
{
    const uint32_t scM = static_cast<uint32_t>(t.singleCoreM);
    const uint32_t scN = static_cast<uint32_t>(t.singleCoreN);
    EXPECT_EQ(t.Ka, static_cast<int32_t>(k)) << tag << ": Ka must equal K (K never split across cores)";
    EXPECT_EQ(t.Kb, static_cast<int32_t>(k)) << tag << ": Kb must equal K";
    EXPECT_EQ(mCnt, CeilDiv(m, scM)) << tag << ": M grid count";
    EXPECT_EQ(nCnt, CeilDiv(n, scN)) << tag << ": N grid count";
    EXPECT_GT(scM, 0U) << tag;
    EXPECT_GT(scN, 0U) << tag;
    if (m % 16 == 0) {
        EXPECT_EQ(scM % 16, 0U) << tag << ": singleCoreM must keep 16 alignment after shrink";
        EXPECT_GE(scM, static_cast<uint32_t>(t.baseM)) << tag << ": singleCoreM must not shrink below baseM";
    } else {
        // 非 16 对齐维（含 tiny）：API 自适应单块 sc == 维度（raw），mCnt 恒 1
        EXPECT_EQ(scM, static_cast<uint32_t>(m)) << tag << ": non-16-aligned M adapts to single raw block";
        EXPECT_EQ(mCnt, 1U) << tag << ": non-16-aligned M is a single block";
    }
    if (n % 16 == 0) {
        EXPECT_EQ(scN % 16, 0U) << tag << ": singleCoreN must keep 16 alignment after shrink";
        EXPECT_GE(scN, static_cast<uint32_t>(t.baseN)) << tag << ": singleCoreN must not shrink below baseN";
    } else {
        EXPECT_EQ(scN, static_cast<uint32_t>(n)) << tag << ": non-16-aligned N adapts to single raw block";
        EXPECT_EQ(nCnt, 1U) << tag << ": non-16-aligned N is a single block";
    }
    EXPECT_GT(tailM, 0) << tag;
    EXPECT_GT(tailN, 0) << tag;
    EXPECT_LE(static_cast<uint32_t>(tailM), scM) << tag << ": tail M block rows";
    EXPECT_LE(static_cast<uint32_t>(tailN), scN) << tag << ": tail N block cols";
    EXPECT_EQ(static_cast<uint64_t>(tailM), m - (mCnt - 1) * scM) << tag << ": tail M";
    EXPECT_EQ(static_cast<uint64_t>(tailN), n - (nCnt - 1) * scN) << tag << ": tail N";
}

}  // namespace

class FusedLinearCrossEntropyLossGradTilingArch35 : public testing::Test {
  protected:
    static void SetUpTestCase()
    {
        std::cout << "FusedLinearCrossEntropyLossGradTilingArch35 SetUp (sizeof(FusedLinearCrossEntropyLossGradTilingData)="
                  << sizeof(FusedLinearCrossEntropyLossGradTilingData) << "B, budget 2048B)" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FusedLinearCrossEntropyLossGradTilingArch35 TearDown" << std::endl;
    }
};

// ── 1. ASCENDC_TPL TilingKey 编码：声明顺序 T_IDX(bit0)→T_IN(bit1)→MODE(bit2)，
//       KEY = mode×4 + inDtype×2 + idxDtype 必须对 8 组组合全部成立（DESIGN.md §3.2）──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, tpl_key_encoding_all_8_combos)
{
    struct Combo {
        uint64_t mode;
        uint64_t in;
        uint64_t idx;
    };
    const std::vector<Combo> combos = {
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT64_V},  // 迭代一主线 KEY=0
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT32_V},
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT64_V},
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT32_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT64_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT32_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT64_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT32_V},
    };
    uint64_t expectKey = 0;
    for (const auto &c : combos) {
        const uint64_t key = AscendC::FastEncodeTilingKeyDirect(g_tilingDeclareParams, {c.idx, c.in, c.mode});
        EXPECT_EQ(key, expectKey) << "TPL encode: mode=" << c.mode << " in=" << c.in << " idx=" << c.idx;
        EXPECT_EQ(key, c.mode * 4 + c.in * 2 + c.idx) << "TPL encode must follow DESIGN formula";
        expectKey++;
    }
}

// ── 2. 高性能主线典型 shape：tiling 计算 + 模板分发（KEY=0）+ workspace + vector 编排参数 ──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, high_perf_mainline_typical_success)
{
    constexpr int64_t bt = 8192;
    constexpr int64_t h = 4096;
    constexpr int64_t v = 19392;
    FlcegTilingCase c{false,
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);

    // 模板分发：主线 KEY=0（highPerf × fp16 × int64）
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->bt, bt);
    EXPECT_EQ(td->v, v);
    EXPECT_EQ(td->h, h);
    // TOPK-6：uint8 targetMask → 位图语义标志
    EXPECT_EQ(td->maskIsBitmap, 1U);
    // blockDim = min(aic, aiv) = 32（运行期动态获取，禁硬编码——以 mock 平台值为准）
    EXPECT_EQ(td->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    EXPECT_EQ(env.ctx->GetBlockDim(), td->blockDim);
    // TOPK-11：成功路径须置 BATCH_MODE_SCHEDULE=1（kernel 使用 SyncAll 的多 stream 死锁防护）
    EXPECT_EQ(env.ctx->GetScheduleMode(), 1U);

    // dgrad：SetShape(M=BT, N=H, K=V)，A=U transA=false
    AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
        bt, h, v, "dgrad");
    EXPECT_EQ(td->dgradBlockCnt, td->dgradMIdxCnt * td->dgradNIdxCnt);
    // wgrad：SetShape(M=V, N=H, K=BT)，A=U^T transA=true（M=V/K=BT 的映射即转置表达的 host 侧锚点）
    AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
        v, h, bt, "wgrad");
    EXPECT_EQ(td->wgradBlockCnt, td->wgradMIdxCnt * td->wgradNIdxCnt);

    // 多核切分扩展后，两 GEMM 网格应铺满核数或已到 tile 下限（收缩循环终止条件）
    EXPECT_TRUE(td->dgradBlockCnt >= td->blockDim ||
                td->dgradT.singleCoreM == 16 || td->dgradT.singleCoreN == 16 ||
                (td->dgradT.singleCoreM <= td->dgradT.baseM * 2 && td->dgradT.singleCoreN <= td->dgradT.baseN * 2))
        << "dgrad grid should saturate cores or hit shrink floor";
    EXPECT_TRUE(td->wgradBlockCnt >= td->blockDim ||
                td->wgradT.singleCoreM == 16 || td->wgradT.singleCoreN == 16 ||
                (td->wgradT.singleCoreM <= td->wgradT.baseM * 2 && td->wgradT.singleCoreN <= td->wgradT.baseN * 2))
        << "wgrad grid should saturate cores or hit shrink floor";

    // vector 编排参数（自研 tiling）：rb=16；cb=min(alignUp(V,16),1024)=1024（迭代三性能定稿
    // VEC_V_TILE_MAX=1024，穿刺全工作量口径实证）；行/列计数与尾块
    EXPECT_EQ(td->vecBtTile, 16U);
    EXPECT_EQ(td->vecVTile, 1024U);
    EXPECT_EQ(td->vecRowCnt, CeilDiv(bt, 16));
    EXPECT_EQ(td->vecRowTail, static_cast<uint32_t>(bt - (CeilDiv(bt, 16) - 1) * 16));
    EXPECT_EQ(td->vecColCnt, CeilDiv(v, 1024));
    EXPECT_EQ(td->vecColTail, static_cast<uint32_t>(v - (CeilDiv(v, 1024) - 1) * 1024));
    EXPECT_EQ(td->vecTileCnt, td->vecRowCnt * td->vecColCnt);

    // 高性能模式：省显存 fwd/stripe/wave 字段全部清零（迭代二起由 mode 分支填充）
    EXPECT_EQ(td->stripeRows, 0U);
    EXPECT_EQ(td->stripeCnt, 0U);
    EXPECT_EQ(td->stripeTailRows, 0U);
    EXPECT_EQ(td->waveCnt, 0U);
    EXPECT_EQ(td->fwdMIdxCnt, 0U);
    EXPECT_EQ(td->fwdNIdxCnt, 0U);

    // workspace = 16MB 系统空间 + U 全量（BT×V×2B，32B 对齐）
    const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * v * 2, 32);
    EXPECT_EQ(td->wsUSize, static_cast<int64_t>(expectU));
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU);

    // tiling 数据序列化大小（共享注册 2048B 预算内的实际值；P1-8 实测 736B）
    EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
    EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
}

// ── 3. 小 shape 多核收缩：网格公式不变量 + cb 自适应 ──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, high_perf_small_shape_shrink_grid)
{
    constexpr int64_t bt = 16;
    constexpr int64_t h = 16;
    constexpr int64_t v = 128;
    FlcegTilingCase c{false,
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
        bt, h, v, "dgrad");
    AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
        v, h, bt, "wgrad");
    // V=128 小 shape：cb 自适应为 alignUp(128,16)=128（非默认 256）
    EXPECT_EQ(td->vecVTile, 128U);
    EXPECT_EQ(td->vecColCnt, 1U);
    EXPECT_EQ(td->vecColTail, 128U);
    const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * v * 2, 32);
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU);
}

// ── 3b. cb 自适应 16 对齐/上限钳制分支（DESIGN §3.4 步骤 6：cb = alignUp(min(V,1024),16)）──
//    V=129（非 16 整数倍）→ alignUp 进位分支 cb=144（ST NPU 已实证 V=129 用例的 host 侧锚点）；
//    V=1025 → 上限钳制 cb=1024 + 极小列尾 vecColTail=1（列尾 1 元素的 32B/字节粒度边界）。
//    两例同时断言 dgrad K=V 非 16 对齐下的 GEMM 网格不变量（K 维不切分 + GetTiling 自适应）。
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, high_perf_cb_adaptive_alignup_and_clamp)
{
    struct VsCase {
        int64_t v;
        uint32_t expectCb;
        uint32_t expectColCnt;
        uint32_t expectColTail;
    };
    const std::vector<VsCase> cases = {
        {129, 144U, 1U, 129U},     // alignUp(129,16)=144：进位分支
        {1025, 1024U, 2U, 1U},     // min(1025,1024)=1024：上限钳制 + 列尾 1
    };
    constexpr int64_t bt = 8;
    constexpr int64_t h = 4;
    for (const auto &c : cases) {
        FlcegTilingCase tc{false,
            {bt}, {bt, h}, {c.v, h}, {bt}, {bt}, {bt}, {bt}, {bt, c.v}, {bt, h}, {c.v, h},
            ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(tc, env));
        ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS)
            << "V=" << c.v;
        EXPECT_EQ(env.ctx->GetTilingKey(), 0UL) << "V=" << c.v;
        auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
        ASSERT_NE(td, nullptr);
        // cb 自适应公式锚点（VEC_V_TILE_MAX=1024 迭代三定稿）
        EXPECT_EQ(td->vecVTile, c.expectCb) << "V=" << c.v << ": cb must follow alignUp(min(V,1024),16)";
        EXPECT_EQ(td->vecBtTile, 16U) << "V=" << c.v;
        EXPECT_EQ(td->vecRowCnt, 1U) << "V=" << c.v;
        EXPECT_EQ(td->vecRowTail, static_cast<uint32_t>(bt)) << "V=" << c.v;
        EXPECT_EQ(td->vecColCnt, c.expectColCnt) << "V=" << c.v;
        EXPECT_EQ(td->vecColTail, c.expectColTail) << "V=" << c.v;
        EXPECT_EQ(td->vecTileCnt, td->vecRowCnt * td->vecColCnt) << "V=" << c.v;
        // K=V 非 16 对齐（129/1025 均非 16 整数倍）的 GEMM 网格不变量：Ka/Kb==K 不切 + tiny 维自适应
        AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
            bt, h, static_cast<uint64_t>(c.v), "dgrad");
        AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
            static_cast<uint64_t>(c.v), h, bt, "wgrad");
        // workspace = sys + U（32B 对齐），高性能模式无 logits 槽
        const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * c.v * 2, 32);
        EXPECT_EQ(td->wsUSize, static_cast<int64_t>(expectU)) << "V=" << c.v;
        auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
        ASSERT_NE(wsSizes, nullptr);
        EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU) << "V=" << c.v;
    }
}

// ── 4. BT=0 空 tensor 短路：tiling 提前返回，GEMM/Vector tiling 不参与（全零）、wsU=0 ──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, bt0_short_circuit)
{
    constexpr int64_t v = 128;
    constexpr int64_t h = 4;
    FlcegTilingCase c{false,
        {0}, {0, h}, {v, h}, {0}, {0}, {0}, {0}, {0, v}, {0, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->bt, 0);
    EXPECT_EQ(td->v, v);
    EXPECT_EQ(td->h, h);
    EXPECT_EQ(td->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    // 短路标志：U workspace 为 0，GEMM 网格/计数全零（整结构清零后未进入 GEMM tiling）
    EXPECT_EQ(td->wsUSize, 0);
    EXPECT_EQ(td->dgradBlockCnt, 0U);
    EXPECT_EQ(td->wgradBlockCnt, 0U);
    EXPECT_EQ(td->vecTileCnt, 0U);
    EXPECT_EQ(td->dgradT.Ka, 0);  // 未进入 MatmulApiTiling（整结构清零）
    // workspace 仅系统空间：kernel 侧走 weightGradOut [V,H] 全 0 清零路径（不使用 U）
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE);
}

// ── 5. H=0 空 hidden 短路：两输出均无元素，wsU=0、提前返回 ──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, h0_short_circuit)
{
    constexpr int64_t bt = 8;
    constexpr int64_t v = 128;
    FlcegTilingCase c{false,
        {bt}, {bt, 0}, {v, 0}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, 0}, {v, 0},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->bt, bt);
    EXPECT_EQ(td->h, 0);
    EXPECT_EQ(td->wsUSize, 0);
    EXPECT_EQ(td->dgradBlockCnt, 0U);
    EXPECT_EQ(td->wgradBlockCnt, 0U);
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE);
}

// ── 6. 省显存模式（softmaxOptional 缺席，迭代二交付）：KEY=4 + fwd/stripe/wave tiling + logits workspace ──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, mem_save_mainline_typical_success)
{
    constexpr int64_t bt = 320;   // 3 stripes（128+128+64）→ 2 waves：多 wave 循环 + 尾 stripe
    constexpr int64_t h = 8;
    constexpr int64_t v = 256;    // fwd N 网格经收缩切分（transB 列切分闭合的 host 侧锚点）
    FlcegTilingCase c{true,
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);

    // 模板分发：memSave × fp16 × int64 → KEY = 1×4 + 0×2 + 0 = 4（DESIGN §3.2）
    EXPECT_EQ(env.ctx->GetTilingKey(), 4UL);

    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->bt, bt);
    EXPECT_EQ(td->v, v);
    EXPECT_EQ(td->h, h);
    EXPECT_EQ(td->maskIsBitmap, 1U);  // TOPK-6：uint8 位图语义
    EXPECT_EQ(td->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    // TOPK-11：memSave 主线（wave 循环 SyncAll）同样须置 BATCH_MODE_SCHEDULE
    EXPECT_EQ(env.ctx->GetScheduleMode(), 1U);

    // dgrad/wgrad 网格不变量（与高性能模式同款）
    AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
        bt, h, v, "dgrad");
    AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
        v, h, bt, "wgrad");
    EXPECT_EQ(td->dgradBlockCnt, td->dgradMIdxCnt * td->dgradNIdxCnt);
    EXPECT_EQ(td->wgradBlockCnt, td->wgradMIdxCnt * td->wgradNIdxCnt);
    // fwd：SetShape(M=R=128, N=V, K=H)，transB=true、C=FP32；M/N 网格不变量（K 维不切）
    AssertGemmGrid(td->fwdT, td->fwdMIdxCnt, td->fwdNIdxCnt,
        static_cast<int32_t>(128 - (td->fwdMIdxCnt - 1) * td->fwdT.singleCoreM),
        static_cast<int32_t>(v - (td->fwdNIdxCnt - 1) * td->fwdT.singleCoreN), 128, v, h, "fwd");
    EXPECT_EQ(td->fwdT.Ka, static_cast<int32_t>(h));

    // vector 编排参数（memSave 与高性能共用字段；重建链按 tile 消费 logits 槽）
    EXPECT_EQ(td->vecBtTile, 16U);
    EXPECT_EQ(td->vecVTile, 256U);  // V=256 → cb = alignUp(min(256, 1024), 16) = 256（< 新上限，不受影响）
    EXPECT_EQ(td->vecRowCnt, CeilDiv(bt, 16));
    EXPECT_EQ(td->vecRowTail, static_cast<uint32_t>(bt - (CeilDiv(bt, 16) - 1) * 16));
    EXPECT_EQ(td->vecColCnt, CeilDiv(v, 256));
    EXPECT_EQ(td->vecColTail, static_cast<uint32_t>(v - (CeilDiv(v, 256) - 1) * 256));
    EXPECT_EQ(td->vecTileCnt, td->vecRowCnt * td->vecColCnt);

    // stripe/wave 编排参数（DESIGN §3.3/§3.4）：R=128（16 对齐、rb 整数倍）；wave = ceil(stripeCnt/2)
    EXPECT_EQ(td->stripeRows, 128U);
    EXPECT_EQ(td->stripeCnt, CeilDiv(bt, 128));
    EXPECT_EQ(td->stripeTailRows, static_cast<uint32_t>(bt - (td->stripeCnt - 1) * 128));
    EXPECT_EQ(td->waveCnt, CeilDiv(td->stripeCnt, 2));

    // workspace = 16MB sys + U（BT×V×2B）+ logits 双缓冲（2×R×V×4B），均 32B 对齐
    const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * v * 2, 32);
    const uint64_t expectLogits = AlignUp(2ULL * 128 * v * 4, 32);
    EXPECT_EQ(td->wsUSize, static_cast<int64_t>(expectU));
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU + expectLogits);

    // tiling 数据总大小：3×TCubeTiling + vector 全字段序列化后 ≤ 共享注册 2048B 预算
    EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
    EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
}

// ── 6b. 省显存 BT=13 位图尾块：单 stripe（尾行 < R）+ 短路外全字段 ──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, mem_save_bt13_bitmap_tail)
{
    constexpr int64_t bt = 13;  // stripeCnt=1（尾 stripe 即全部 13 行）→ waveCnt=1
    constexpr int64_t h = 4;
    constexpr int64_t v = 128;
    FlcegTilingCase c{true,
        {bt}, {bt, h}, {v, h}, {2}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 4UL);
    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->stripeCnt, 1U);
    EXPECT_EQ(td->stripeTailRows, 13U);
    EXPECT_EQ(td->waveCnt, 1U);
}

// ── 7. 迭代二 dtype 矩阵：bf16 / int32 组合全成功（KEY = mode×4 + inDtype×2 + idxDtype）──
//    逐格（8/8）核算而非抽查：每组合同时断言 KEY 编码（TilingKey 镜像字段已随 GEN-1.3 清理）、
//    dgrad/wgrad（及 memSave 组合的 fwd）GEMM 网格不变量、vector 编排参数与 workspace——
//    dtype 维度只允许影响 KEY 编码与 MatmulApiTiling 的 dtype 面，网格/编排/workspace 语义
//    必须逐格一致（穿透3 int32 零开销扩展、穿刺2 bf16 模板实例化的 host 侧锚点）。
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dtype_matrix_all_combos_success)
{
    constexpr int64_t bt = 8;
    constexpr int64_t h = 4;
    constexpr int64_t v = 128;
    struct Combo {
        ge::DataType inDtype;
        ge::DataType idxDtype;
        bool memSave;
        uint64_t expectKey;
    };
    const std::vector<Combo> combos = {
        {ge::DT_FLOAT16, ge::DT_INT64, false, 0},   // 迭代一主线回归
        {ge::DT_FLOAT16, ge::DT_INT32, false, 1},   // 穿刺3：int32 零开销扩展
        {ge::DT_BF16, ge::DT_INT64, false, 2},      // 穿刺2：bf16 模板实例化
        {ge::DT_BF16, ge::DT_INT32, false, 3},
        {ge::DT_FLOAT16, ge::DT_INT64, true, 4},    // 穿刺1：省显存模式
        {ge::DT_FLOAT16, ge::DT_INT32, true, 5},
        {ge::DT_BF16, ge::DT_INT64, true, 6},
        {ge::DT_BF16, ge::DT_INT32, true, 7},
    };
    for (const auto &c : combos) {
        FlcegTilingCase tc{c.memSave,
            {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
            c.inDtype, c.idxDtype, ge::DT_UINT8, ge::GRAPH_SUCCESS};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(tc, env));
        ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS)
            << "inDtype=" << c.inDtype << " idxDtype=" << c.idxDtype << " memSave=" << c.memSave;
        EXPECT_EQ(env.ctx->GetTilingKey(), c.expectKey)
            << "KEY = mode*4 + inDtype*2 + idxDtype (mode=" << c.memSave
            << " in=" << c.inDtype << " idx=" << c.idxDtype << ")";
        auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
        ASSERT_NE(td, nullptr);

        // 逐格：GEMM 网格不变量（bt=8/H=4 为 tiny 维度 → 单块自适应；K 维不切）
        AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
            bt, h, v, "dgrad");
        AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
            v, h, bt, "wgrad");
        EXPECT_EQ(td->dgradBlockCnt, td->dgradMIdxCnt * td->dgradNIdxCnt);
        EXPECT_EQ(td->wgradBlockCnt, td->wgradMIdxCnt * td->wgradNIdxCnt);
        if (c.memSave) {
            // memSave 格：fwd（M=R=128, N=V, K=H，transB 列切分）+ stripe/wave + logits workspace
            AssertGemmGrid(td->fwdT, td->fwdMIdxCnt, td->fwdNIdxCnt,
                static_cast<int32_t>(128 - (td->fwdMIdxCnt - 1) * td->fwdT.singleCoreM),
                static_cast<int32_t>(v - (td->fwdNIdxCnt - 1) * td->fwdT.singleCoreN), 128, v, h, "fwd");
            EXPECT_EQ(td->fwdT.Ka, static_cast<int32_t>(h));
            EXPECT_EQ(td->stripeRows, 128U);
            EXPECT_EQ(td->stripeCnt, 1U);
            EXPECT_EQ(td->stripeTailRows, 8U);
            EXPECT_EQ(td->waveCnt, 1U);
        } else {
            // 高性能格：省显存 fwd/stripe/wave 字段全零（模式分支隔离锚点）
            EXPECT_EQ(td->stripeRows, 0U);
            EXPECT_EQ(td->stripeCnt, 0U);
            EXPECT_EQ(td->stripeTailRows, 0U);
            EXPECT_EQ(td->waveCnt, 0U);
            EXPECT_EQ(td->fwdMIdxCnt, 0U);
            EXPECT_EQ(td->fwdNIdxCnt, 0U);
                }

        // 逐格：vector 编排参数与 workspace（dtype 不改变任何编排字段）
        EXPECT_EQ(td->vecBtTile, 16U);
        EXPECT_EQ(td->vecVTile, 128U);  // V=128 → cb = alignUp(128, 16) = 128
        EXPECT_EQ(td->vecRowCnt, 1U);
        EXPECT_EQ(td->vecRowTail, 8U);
        EXPECT_EQ(td->vecColCnt, 1U);
        EXPECT_EQ(td->vecColTail, 128U);
        EXPECT_EQ(td->vecTileCnt, 1U);
        const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * v * 2, 32);
        EXPECT_EQ(td->wsUSize, static_cast<int64_t>(expectU));
        auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
        ASSERT_NE(wsSizes, nullptr);
        if (c.memSave) {
            const uint64_t expectLogits = AlignUp(2ULL * 128 * v * 4, 32);
                    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU + expectLogits);
        } else {
            EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU);
        }

        // 逐格：tiling 数据总大小（3×TCubeTiling + vector 全字段）≤ 共享注册 2048B 预算
        EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
        EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
    }
}

// ── 8. 运行期 soc 分发桩（D-1）：NpuArch=3510 时 arch35 接管（判别锚点：arch35 memSave
//       KEY=4；若未接管则 A2/3 MemFriendly 路径会置 KEY=101 且 tiling 数据结构完全不同）──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dispatch_stub_arch35_takes_over_on_3510)
{
    constexpr int64_t bt = 8192;
    constexpr int64_t h = 4096;
    constexpr int64_t v = 19392;
    FlcegTilingCase c{true,  // softmax 缺席 → memSave：arch35 置 KEY=4（A2/3 MemFriendly 为 101）
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env, "3510"));
    const string opType("FusedLinearCrossEntropyLossGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(env.ctx), ge::GRAPH_SUCCESS);  // arch35 接管（memSave 迭代二起成功）
    EXPECT_EQ(env.ctx->GetTilingKey(), 4UL);  // 4=arch35 memSave KEY；101=A2/3 MemFriendly（未接管）
}

// ── 9. 运行期 soc 分发桩回退：非 3510 平台走 A2/3 既有路径零改动（高性能分支 KEY=100）──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dispatch_stub_falls_back_to_a23_on_non_3510)
{
    constexpr int64_t bt = 8192;
    constexpr int64_t h = 4096;
    constexpr int64_t v = 19392;
    FlcegTilingCase c{false,  // softmax 出席 + A2/3 UT 既有成功 dtype 组合（fp16×int32×bool）
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT32, ge::DT_BOOL, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env, "Ascend910B"));
    const string opType("FusedLinearCrossEntropyLossGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(env.ctx), ge::GRAPH_SUCCESS);  // A2/3 HighPerf 既有路径
    // A2/3 HighPerfTilingFunc 的既有 tiling key（HIGH_PERF_KEY=100）——回退路径零改动锚点
    EXPECT_EQ(env.ctx->GetTilingKey(), FLCEG_A23_HIGH_PERF_KEY);
}

// ── 10. MC2-7.7：bt/v/h 上界校验（uint64 读入后、uint32 窄化前）——超界 GRAPH_FAILED，
//        防止网格按截断值计算而 workspace 按全值分配的静默错果（spec 上界 2^63-1，实现上界 INT32_MAX）──
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, upper_bound_rejects_oversized_dims)
{
    constexpr int64_t overDim = static_cast<int64_t>(0x7FFFFFFFULL) + 1;  // INT32_MAX + 1
    struct OverCase {
        int64_t bt;
        int64_t h;
        int64_t v;
        const char *tag;
    };
    const std::vector<OverCase> overCases = {
        {overDim, 128, 128, "bt"},        // BT 超界（U ≥ BT×256B 实际不可达，防护性拒绝）
        {8, 128, overDim, "v"},        // V 超界（spec 合法大 V，窄化后静默错果——本条主防）
        {8, overDim, 128, "h"},        // H 超界
        {overDim, overDim, overDim, "all"},  // 全部超界
    };
    for (const auto &oc : overCases) {
        FlcegTilingCase c{false,
            {oc.bt}, {oc.bt, oc.h}, {oc.v, oc.h}, {oc.bt}, {oc.bt}, {oc.bt}, {oc.bt}, {oc.bt, oc.v},
            {oc.bt, oc.h}, {oc.v, oc.h},
            ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_FAILED};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
        EXPECT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_FAILED)
            << "oversized dim (" << oc.tag << ") must be rejected before uint32 narrowing";
    }
}

// ── 11. TOPK-6：targetMask DT_BOOL → per-element 语义标志（maskIsBitmap=0），TilingKey 编码不变──
//        950 注册继承 A2/3 的 8 签名同集含 bool bin（4/8），arch35 tiling 读取实际 dtype 下发语义开关
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, bool_target_mask_sets_per_element_flag)
{
    constexpr int64_t bt = 8;
    constexpr int64_t h = 4;
    constexpr int64_t v = 128;
    struct BoolCase {
        bool memSave;
        ge::DataType maskDtype;
        uint64_t expectKey;
        const char *tag;
    };
    const std::vector<BoolCase> boolCases = {
        {false, ge::DT_BOOL, 0UL, "highPerf"},   // bool × highPerf → KEY=0（编码不受 mask dtype 影响）
        {true, ge::DT_BOOL, 4UL, "memSave"},     // bool × memSave → KEY=4
        {false, ge::DT_UINT8, 0UL, "uint8-highPerf"},  // 对照组：位图语义标志=1
        {true, ge::DT_UINT8, 4UL, "uint8-memSave"},
    };
    for (const auto &bc : boolCases) {
        FlcegTilingCase c{bc.memSave,
            {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
            ge::DT_FLOAT16, ge::DT_INT64, bc.maskDtype, ge::GRAPH_SUCCESS};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
        ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS)
            << bc.tag;
        EXPECT_EQ(env.ctx->GetTilingKey(), bc.expectKey) << bc.tag;  // TilingKey 编码不变（maskIsBitmap 不进 KEY）
        auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
        ASSERT_NE(td, nullptr);
        EXPECT_EQ(td->maskIsBitmap, (bc.maskDtype == ge::DT_UINT8) ? 1U : 0U)
            << bc.tag << ": maskIsBitmap must follow targetMask dtype semantics";
    }
}
