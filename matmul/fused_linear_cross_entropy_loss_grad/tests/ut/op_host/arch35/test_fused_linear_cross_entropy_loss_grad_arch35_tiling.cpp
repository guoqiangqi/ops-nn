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
 * \brief Ascend 950 (arch35) host tiling unit test.
 *
 * Covers: TPL TilingKey encoding (KEY = mode*4 + inDtype*2 + idxDtype);
 * mainline tiling (GEMM grids, multi-core shrink invariants, vector layout,
 * workspace sizing); BT=0 / H=0 short-circuits; the full dtype/mode matrix
 * (8 combos); memSave fwd/stripe/wave tiling; and the runtime soc-dispatch
 * stub in the root tiling entry (NpuArch=3510 -> arch35, otherwise ascend910b/ascend910_93).
 *
 * Only compiled for the ascend950 UT build (target_dir=arch35).
 * Lifetime note: TilingContext holds raw pointers into FlcegTilingEnv, so all
 * objects must outlive the test scope (never build them on a helper's stack).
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
// arch35 tiling entry + TPL declarations
#include "../../../../op_host/op_tiling/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.h"

using namespace std;
using namespace ge;

namespace {

// 950PR platform mock (GetCoreNumAic/Aiv = 32/64, MatmulApiTiling available)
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

constexpr uint32_t FLCEG_EXPECTED_AIC = 32;  // Mocked core count (GetCoreNumAic)
constexpr uint32_t FLCEG_EXPECTED_AIV = 64;  // GetCoreNumAiv
constexpr uint64_t FLCEG_SYS_WORKSPACE = 16ULL * 1024ULL * 1024ULL;  // RESERVED_WORKSPACE(3510)
constexpr uint64_t FLCEG_FALLBACK_HIGH_PERF_KEY = 100UL;  // ascend910b/ascend910_93 high-perf tiling key (fallback anchor)

// TPL dimension values (must match flceg_tiling_key.h)
constexpr uint64_t FLCEG_MODE_HIGH_PERF_V = 0;
constexpr uint64_t FLCEG_MODE_MEM_SAVE_V = 1;
constexpr uint64_t FLCEG_T_IN_FP16_V = 0;
constexpr uint64_t FLCEG_T_IN_BF16_V = 1;
constexpr uint64_t FLCEG_T_IDX_INT64_V = 0;
constexpr uint64_t FLCEG_T_IDX_INT32_V = 1;

// Shared max_tiling_data_size budget (2048B) - compile-time hard constraint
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
    bool memSave;                 // true: softmaxOptional absent (memSave); false: present
    std::initializer_list<int64_t> grad;
    std::initializer_list<int64_t> input;
    std::initializer_list<int64_t> weight;
    std::initializer_list<int64_t> targetMask;
    std::initializer_list<int64_t> maskedTarget;
    std::initializer_list<int64_t> logitsMax;   // memSave input
    std::initializer_list<int64_t> sumExp;      // memSave input
    std::initializer_list<int64_t> softmax;
    std::initializer_list<int64_t> inputGradOut;
    std::initializer_list<int64_t> weightGradOut;
    ge::DataType dtypeInput;      // input/weight dtype
    ge::DataType dtypeIdx;        // maskedTarget dtype
    ge::DataType dtypeMask;       // targetMask dtype
    ge::graphStatus expectStatus;
};

// All faker resources owned by the test scope (host of TilingContext's internal pointers)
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

// Fill env from the case and build the faker (ctx points into env; shortSocVersion,
// when non-empty, mocks the runtime platform version consumed by the dispatch stub)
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

// Dual-GEMM grid invariants (contract of the multi-core shrink):
//   Ka/Kb == K (K never split); (cnt-1)*sc < M <= cnt*sc; 0 < tail <= sc;
//   16-divisible dims: sc 16-aligned and >= base; non-16-aligned (or tiny) dims:
//   the API adapts to a single raw block with sc == dim (shrink loop not triggered)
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
        // Non-16-aligned dim (or tiny): API adapts to a single raw block, mCnt is always 1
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

// 1. TPL TilingKey encoding: KEY = mode*4 + inDtype*2 + idxDtype must hold for all 8 combos
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, tpl_key_encoding_all_8_combos)
{
    struct Combo {
        uint64_t mode;
        uint64_t in;
        uint64_t idx;
    };
    const std::vector<Combo> combos = {
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT64_V},  // mainline KEY=0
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

// 2. High-perf mainline typical shape: tiling + dispatch (KEY=0) + workspace + vector layout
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

    // Template dispatch: mainline KEY=0 (highPerf x fp16 x int64)
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->bt, bt);
    EXPECT_EQ(td->v, v);
    EXPECT_EQ(td->h, h);
    // uint8 targetMask -> bitmap semantics
    EXPECT_EQ(td->maskIsBitmap, 1U);
    // blockDim = min(aic, aiv), obtained from the platform at runtime
    EXPECT_EQ(td->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    EXPECT_EQ(env.ctx->GetBlockDim(), td->blockDim);
    // Success path must set BATCH_MODE_SCHEDULE=1 (kernel uses SyncAll; multi-stream deadlock guard)
    EXPECT_EQ(env.ctx->GetScheduleMode(), 1U);

    // dgrad: SetShape(M=BT, N=H, K=V), A=U with transA=false
    AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
        bt, h, v, "dgrad");
    EXPECT_EQ(td->dgradBlockCnt, td->dgradMIdxCnt * td->dgradNIdxCnt);
    // wgrad: SetShape(M=V, N=H, K=BT), A=U^T with transA=true
    AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
        v, h, bt, "wgrad");
    EXPECT_EQ(td->wgradBlockCnt, td->wgradMIdxCnt * td->wgradNIdxCnt);

    // After the multi-core extension both grids must saturate cores or hit the shrink floor
    EXPECT_TRUE(td->dgradBlockCnt >= td->blockDim ||
                td->dgradT.singleCoreM == 16 || td->dgradT.singleCoreN == 16 ||
                (td->dgradT.singleCoreM <= td->dgradT.baseM * 2 && td->dgradT.singleCoreN <= td->dgradT.baseN * 2))
        << "dgrad grid should saturate cores or hit shrink floor";
    EXPECT_TRUE(td->wgradBlockCnt >= td->blockDim ||
                td->wgradT.singleCoreM == 16 || td->wgradT.singleCoreN == 16 ||
                (td->wgradT.singleCoreM <= td->wgradT.baseM * 2 && td->wgradT.singleCoreN <= td->wgradT.baseN * 2))
        << "wgrad grid should saturate cores or hit shrink floor";

    // Vector layout: rb=16; cb=min(alignUp(V,16),1024)=1024; row/col counts and tails
    EXPECT_EQ(td->vecBtTile, 16U);
    EXPECT_EQ(td->vecVTile, 1024U);
    EXPECT_EQ(td->vecRowCnt, CeilDiv(bt, 16));
    EXPECT_EQ(td->vecRowTail, static_cast<uint32_t>(bt - (CeilDiv(bt, 16) - 1) * 16));
    EXPECT_EQ(td->vecColCnt, CeilDiv(v, 1024));
    EXPECT_EQ(td->vecColTail, static_cast<uint32_t>(v - (CeilDiv(v, 1024) - 1) * 1024));
    EXPECT_EQ(td->vecTileCnt, td->vecRowCnt * td->vecColCnt);

    // High-perf mode: all memSave fwd/stripe/wave fields stay zero
    EXPECT_EQ(td->stripeRows, 0U);
    EXPECT_EQ(td->stripeCnt, 0U);
    EXPECT_EQ(td->stripeTailRows, 0U);
    EXPECT_EQ(td->waveCnt, 0U);
    EXPECT_EQ(td->fwdMIdxCnt, 0U);
    EXPECT_EQ(td->fwdNIdxCnt, 0U);

    // workspace = 16MB system + full U (BT*V*2B, 32B aligned)
    const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * v * 2, 32);
    EXPECT_EQ(td->wsUSize, static_cast<int64_t>(expectU));
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU);

    // Serialized tiling data must stay within the shared 2048B budget
    EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
    EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
}

// 3. Small-shape multi-core shrink: grid invariants + adaptive cb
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
    // V=128 small shape: cb adapts to alignUp(128,16)=128
    EXPECT_EQ(td->vecVTile, 128U);
    EXPECT_EQ(td->vecColCnt, 1U);
    EXPECT_EQ(td->vecColTail, 128U);
    const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * v * 2, 32);
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU);
}

// 3b. Adaptive cb: alignUp and clamp branches (cb = alignUp(min(V,1024),16)):
//     V=129 -> carry branch cb=144; V=1025 -> clamp cb=1024 + single-element col tail.
//     Also asserts the dgrad K=V grid invariants for non-16-aligned K.
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, high_perf_cb_adaptive_alignup_and_clamp)
{
    struct VsCase {
        int64_t v;
        uint32_t expectCb;
        uint32_t expectColCnt;
        uint32_t expectColTail;
    };
    const std::vector<VsCase> cases = {
        {129, 144U, 1U, 129U},     // alignUp(129,16)=144: carry branch
        {1025, 1024U, 2U, 1U},     // min(1025,1024)=1024: clamp + single-element tail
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
        // cb adaptive formula anchor
        EXPECT_EQ(td->vecVTile, c.expectCb) << "V=" << c.v << ": cb must follow alignUp(min(V,1024),16)";
        EXPECT_EQ(td->vecBtTile, 16U) << "V=" << c.v;
        EXPECT_EQ(td->vecRowCnt, 1U) << "V=" << c.v;
        EXPECT_EQ(td->vecRowTail, static_cast<uint32_t>(bt)) << "V=" << c.v;
        EXPECT_EQ(td->vecColCnt, c.expectColCnt) << "V=" << c.v;
        EXPECT_EQ(td->vecColTail, c.expectColTail) << "V=" << c.v;
        EXPECT_EQ(td->vecTileCnt, td->vecRowCnt * td->vecColCnt) << "V=" << c.v;
        // Grid invariants for non-16-aligned K=V: Ka/Kb==K + tiny-dim adaptation
        AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
            bt, h, static_cast<uint64_t>(c.v), "dgrad");
        AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
            static_cast<uint64_t>(c.v), h, bt, "wgrad");
        // workspace = sys + U (32B aligned); no logits slots in high-perf mode
        const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * c.v * 2, 32);
        EXPECT_EQ(td->wsUSize, static_cast<int64_t>(expectU)) << "V=" << c.v;
        auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
        ASSERT_NE(wsSizes, nullptr);
        EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU) << "V=" << c.v;
    }
}

// 4. BT=0 short-circuit: tiling returns early, GEMM/vector fields all zero, wsU=0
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
    // Short-circuit marks: U workspace 0, GEMM grids/counts all zero (struct zero-init, no GEMM tiling)
    EXPECT_EQ(td->wsUSize, 0);
    EXPECT_EQ(td->dgradBlockCnt, 0U);
    EXPECT_EQ(td->wgradBlockCnt, 0U);
    EXPECT_EQ(td->vecTileCnt, 0U);
    EXPECT_EQ(td->dgradT.Ka, 0);  // MatmulApiTiling never entered (zero-init struct)
    // Workspace is system-only: the kernel takes the weightGradOut [V,H] zeroing path (U unused)
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE);
}

// 5. H=0 short-circuit: both outputs empty, wsU=0, early return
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

// 6. memSave mode (softmaxOptional absent): KEY=4 + fwd/stripe/wave tiling + logits workspace
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, mem_save_mainline_typical_success)
{
    constexpr int64_t bt = 320;   // 3 stripes (128+128+64) -> 2 waves: multi-wave loop + tail stripe
    constexpr int64_t h = 8;
    constexpr int64_t v = 256;    // fwd N grid is shrunk/split (transB column-slice anchor)
    FlcegTilingCase c{true,
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);

    // Template dispatch: memSave x fp16 x int64 -> KEY = 1*4 + 0*2 + 0 = 4
    EXPECT_EQ(env.ctx->GetTilingKey(), 4UL);

    auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->bt, bt);
    EXPECT_EQ(td->v, v);
    EXPECT_EQ(td->h, h);
    EXPECT_EQ(td->maskIsBitmap, 1U);  // uint8 bitmap semantics
    EXPECT_EQ(td->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    // memSave (wave-loop SyncAll) must also set BATCH_MODE_SCHEDULE
    EXPECT_EQ(env.ctx->GetScheduleMode(), 1U);

    // dgrad/wgrad grid invariants (same as high-perf)
    AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
        bt, h, v, "dgrad");
    AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
        v, h, bt, "wgrad");
    EXPECT_EQ(td->dgradBlockCnt, td->dgradMIdxCnt * td->dgradNIdxCnt);
    EXPECT_EQ(td->wgradBlockCnt, td->wgradMIdxCnt * td->wgradNIdxCnt);
    // fwd: SetShape(M=R=128, N=V, K=H), transB=true, C=FP32; grid invariants (K never split)
    AssertGemmGrid(td->fwdT, td->fwdMIdxCnt, td->fwdNIdxCnt,
        static_cast<int32_t>(128 - (td->fwdMIdxCnt - 1) * td->fwdT.singleCoreM),
        static_cast<int32_t>(v - (td->fwdNIdxCnt - 1) * td->fwdT.singleCoreN), 128, v, h, "fwd");
    EXPECT_EQ(td->fwdT.Ka, static_cast<int32_t>(h));

    // Vector layout (fields shared with high-perf; the rebuild chain consumes logits slots per tile)
    EXPECT_EQ(td->vecBtTile, 16U);
    EXPECT_EQ(td->vecVTile, 256U);  // V=256 -> cb = alignUp(min(256,1024),16) = 256
    EXPECT_EQ(td->vecRowCnt, CeilDiv(bt, 16));
    EXPECT_EQ(td->vecRowTail, static_cast<uint32_t>(bt - (CeilDiv(bt, 16) - 1) * 16));
    EXPECT_EQ(td->vecColCnt, CeilDiv(v, 256));
    EXPECT_EQ(td->vecColTail, static_cast<uint32_t>(v - (CeilDiv(v, 256) - 1) * 256));
    EXPECT_EQ(td->vecTileCnt, td->vecRowCnt * td->vecColCnt);

    // stripe/wave layout: R=128 (16-aligned, multiple of rb); wave = ceil(stripeCnt/2)
    EXPECT_EQ(td->stripeRows, 128U);
    EXPECT_EQ(td->stripeCnt, CeilDiv(bt, 128));
    EXPECT_EQ(td->stripeTailRows, static_cast<uint32_t>(bt - (td->stripeCnt - 1) * 128));
    EXPECT_EQ(td->waveCnt, CeilDiv(td->stripeCnt, 2));

    // workspace = 16MB sys + U (BT*V*2B) + logits double-buffer (2*R*V*4B), all 32B aligned
    const uint64_t expectU = AlignUp(static_cast<uint64_t>(bt) * v * 2, 32);
    const uint64_t expectLogits = AlignUp(2ULL * 128 * v * 4, 32);
    EXPECT_EQ(td->wsUSize, static_cast<int64_t>(expectU));
    auto *wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectU + expectLogits);

    // Serialized tiling data must stay within the shared 2048B budget
    EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
    EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
}

// 6b. memSave BT=13 bitmap tail: single stripe (tail rows < R) + all fields outside the shortcut
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, mem_save_bt13_bitmap_tail)
{
    constexpr int64_t bt = 13;  // stripeCnt=1 (the single tail stripe covers all 13 rows) -> waveCnt=1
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

// 7. dtype matrix: bf16 / int32 combos all succeed (KEY = mode*4 + inDtype*2 + idxDtype).
//    Per-cell checks (8/8): the dtype dimension may only affect the KEY encoding and the
//    MatmulApiTiling dtype faces; grid/layout/workspace semantics must be identical per cell.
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
        {ge::DT_FLOAT16, ge::DT_INT64, false, 0},   // mainline regression
        {ge::DT_FLOAT16, ge::DT_INT32, false, 1},   
        {ge::DT_BF16, ge::DT_INT64, false, 2},      
        {ge::DT_BF16, ge::DT_INT32, false, 3},
        {ge::DT_FLOAT16, ge::DT_INT64, true, 4},    // memSave mode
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

        // Per cell: GEMM grid invariants (bt=8/H=4 are tiny dims -> single-block adapt; K never split)
        AssertGemmGrid(td->dgradT, td->dgradMIdxCnt, td->dgradNIdxCnt, td->dgradTailM, td->dgradTailN,
            bt, h, v, "dgrad");
        AssertGemmGrid(td->wgradT, td->wgradMIdxCnt, td->wgradNIdxCnt, td->wgradTailM, td->wgradTailN,
            v, h, bt, "wgrad");
        EXPECT_EQ(td->dgradBlockCnt, td->dgradMIdxCnt * td->dgradNIdxCnt);
        EXPECT_EQ(td->wgradBlockCnt, td->wgradMIdxCnt * td->wgradNIdxCnt);
        if (c.memSave) {
            // memSave cell: fwd (M=R=128, N=V, K=H, transB) + stripe/wave + logits workspace
            AssertGemmGrid(td->fwdT, td->fwdMIdxCnt, td->fwdNIdxCnt,
                static_cast<int32_t>(128 - (td->fwdMIdxCnt - 1) * td->fwdT.singleCoreM),
                static_cast<int32_t>(v - (td->fwdNIdxCnt - 1) * td->fwdT.singleCoreN), 128, v, h, "fwd");
            EXPECT_EQ(td->fwdT.Ka, static_cast<int32_t>(h));
            EXPECT_EQ(td->stripeRows, 128U);
            EXPECT_EQ(td->stripeCnt, 1U);
            EXPECT_EQ(td->stripeTailRows, 8U);
            EXPECT_EQ(td->waveCnt, 1U);
        } else {
            // high-perf cell: memSave fwd/stripe/wave fields all zero (mode-branch isolation)
            EXPECT_EQ(td->stripeRows, 0U);
            EXPECT_EQ(td->stripeCnt, 0U);
            EXPECT_EQ(td->stripeTailRows, 0U);
            EXPECT_EQ(td->waveCnt, 0U);
            EXPECT_EQ(td->fwdMIdxCnt, 0U);
            EXPECT_EQ(td->fwdNIdxCnt, 0U);
                }

        // Per cell: vector layout and workspace (dtype must not change any layout field)
        EXPECT_EQ(td->vecBtTile, 16U);
        EXPECT_EQ(td->vecVTile, 128U);  // V=128 -> cb = alignUp(128, 16) = 128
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

        // Per cell: serialized tiling data must stay within the shared 2048B budget
        EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
        EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
    }
}

// 8. Runtime soc dispatch: NpuArch=3510 lets arch35 take over (discriminator: arch35 memSave
//    KEY=4; without takeover the ascend910b/ascend910_93 MemFriendly path would set KEY=101 with a different layout)
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dispatch_stub_arch35_takes_over_on_3510)
{
    constexpr int64_t bt = 8192;
    constexpr int64_t h = 4096;
    constexpr int64_t v = 19392;
    FlcegTilingCase c{true,  // softmax absent -> memSave: arch35 sets KEY=4 (ascend910b/ascend910_93 MemFriendly is 101)
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env, "3510"));
    const string opType("FusedLinearCrossEntropyLossGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(env.ctx), ge::GRAPH_SUCCESS);  // arch35 takes over (memSave)
    EXPECT_EQ(env.ctx->GetTilingKey(), 4UL);  // 4 = arch35 memSave KEY; 101 = ascend910b/ascend910_93 MemFriendly (no takeover)
}

// 9. Runtime soc dispatch fallback: non-3510 platforms keep the ascend910b/ascend910_93 path untouched (high-perf KEY=100)
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dispatch_stub_falls_back_to_a23_on_non_3510)
{
    constexpr int64_t bt = 8192;
    constexpr int64_t h = 4096;
    constexpr int64_t v = 19392;
    FlcegTilingCase c{false,  // softmax present + known-good ascend910b/ascend910_93 dtype combo (fp16 x int32 x bool)
        {bt}, {bt, h}, {v, h}, {bt}, {bt}, {bt}, {bt}, {bt, v}, {bt, h}, {v, h},
        ge::DT_FLOAT16, ge::DT_INT32, ge::DT_BOOL, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env, "Ascend910B"));
    const string opType("FusedLinearCrossEntropyLossGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(env.ctx), ge::GRAPH_SUCCESS);  // existing ascend910b/ascend910_93 high-perf path
    // ascend910b/ascend910_93 HighPerfTilingFunc keeps its existing tiling key (100) - fallback untouched
    EXPECT_EQ(env.ctx->GetTilingKey(), FLCEG_FALLBACK_HIGH_PERF_KEY);
}

// 10. Upper-bound rejection for bt/v/h (> INT32_MAX) - GRAPH_FAILED before uint32 narrowing,
//     preventing silent grid truncation while workspace uses the full value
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
        {overDim, 128, 128, "bt"},        // oversized BT (defensive reject)
        {8, 128, overDim, "v"},        // oversized V (main guard: silent truncation would occur)
        {8, overDim, 128, "h"},        // oversized H
        {overDim, overDim, overDim, "all"},  // all oversized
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

// 11. targetMask DT_BOOL -> per-element semantics flag (maskIsBitmap=0), TilingKey unchanged
//     (the 950 registration inherits the ascend910b/ascend910_93 8-signature set including the bool bin)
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
        {false, ge::DT_BOOL, 0UL, "highPerf"},   // bool x highPerf -> KEY=0 (mask dtype not in KEY)
        {true, ge::DT_BOOL, 4UL, "memSave"},     // bool x memSave -> KEY=4
        {false, ge::DT_UINT8, 0UL, "uint8-highPerf"},  // control group: bitmap flag=1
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
        EXPECT_EQ(env.ctx->GetTilingKey(), bc.expectKey) << bc.tag;  // TilingKey unchanged (maskIsBitmap not in KEY)
        auto *td = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
        ASSERT_NE(td, nullptr);
        EXPECT_EQ(td->maskIsBitmap, (bc.maskDtype == ge::DT_UINT8) ? 1U : 0U)
            << bc.tag << ": maskIsBitmap must follow targetMask dtype semantics";
    }
}
