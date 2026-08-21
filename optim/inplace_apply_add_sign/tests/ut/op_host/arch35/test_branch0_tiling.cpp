/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_branch0_tiling.cpp
 * \brief test_branch0_tiling source file
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "graph/ascend_string.h"
#include "graph/types.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "exe_graph/runtime/expand_dims_type.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_data.h"
#include "exe_graph/runtime/tensor.h"
#include "base/context_builder/op_tiling_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

#include "../../../../op_kernel/arch35/inplace_apply_add_sign_tiling_data.h"

// ===========================================================================
// 最小测试框架（EXPECT_* 宏 + RUN_TEST）
// ===========================================================================

static int g_passed = 0;
static int g_failed = 0;
static bool g_current_ok = true;

#define EXPECT_EQ(a, b) do { \
    auto _va = (a); auto _vb = (b); \
    if (!(_va == _vb)) { \
        g_current_ok = false; \
        std::fprintf(stderr, "  [FAIL] %s:%d EXPECT_EQ(%s, %s)\n", __FILE__, __LINE__, #a, #b); \
    } \
} while (0)

#define EXPECT_NE(a, b) do { \
    auto _va = (a); auto _vb = (b); \
    if ((_va == _vb)) { \
        g_current_ok = false; \
        std::fprintf(stderr, "  [FAIL] %s:%d EXPECT_NE(%s, %s)\n", __FILE__, __LINE__, #a, #b); \
    } \
} while (0)

#define EXPECT_FLOAT_EQ(a, b) do { \
    float _va = static_cast<float>(a); float _vb = static_cast<float>(b); \
    float _tol = 1e-6f * std::fmax(std::fabs(_va), std::fabs(_vb)); \
    if (_tol < 1e-7f) _tol = 1e-7f; \
    if (std::fabs(_va - _vb) > _tol) { \
        g_current_ok = false; \
        std::fprintf(stderr, "  [FAIL] %s:%d EXPECT_FLOAT_EQ(%s, %s): %.9g vs %.9g\n", \
                     __FILE__, __LINE__, #a, #b, _va, _vb); \
    } \
} while (0)

#define EXPECT_TRUE(a) do { \
    if (!(a)) { \
        g_current_ok = false; \
        std::fprintf(stderr, "  [FAIL] %s:%d EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #a); \
    } \
} while (0)

#define RUN_TEST(test_name) do { \
    g_current_ok = true; \
    test_name(); \
    if (g_current_ok) { ++g_passed; std::printf("[  PASSED  ] %s\n", #test_name); } \
    else { ++g_failed; std::printf("[  FAILED  ] %s\n", #test_name); } \
} while (0)

namespace {

// ===========================================================================
// §1. Branch-0 (FP32) 常量（来源：DESIGN-BRANCH-0.md §2.1 / §2.2 / §2.3，手抄）
// ===========================================================================
//   §2.2 多核切分常量
constexpr int64_t MIN_TILING_BITS_PER_CORE = 32768;   // §2.2: 每核最少 4KB（bits）
constexpr int64_t ELEM_ALIGN_FACTOR        = 512;     // §2.2: blockFormer 对齐因子（元素）
//   §2.3 UB 切分常量
constexpr int64_t ALIGN_256                = 256;     // §2.3: UB 对齐字节数
//   §2.1 / §2.3 FP32 分支 dtype 常量
constexpr int32_t FP32_ELEM_BYTES          = 4;       // sizeof(float)
constexpr int32_t FP32_ELEM_BITS           = 32;      // FP32 minDtypeBits = 4*8
constexpr int32_t FP32_BUFFER_NUM          = 5;       // B0_var/B1_m_out/B2_grad/B3_sign_grad/B4_sign_m_out
constexpr int32_t FP32_K                   = 0;       // 无 FP32 中间 Buffer（原 dtype 直算）
constexpr int64_t FP32_BUFFER_DIVISOR      = 20;      // 5*4 + 0*4 = 20 B/elem
constexpr int64_t FP32_ALIGN_FACTOR        = 64;      // 256 / 4 = 64
//   §2.3 代入 Ascend950 AIV UB = 196608 B 的预期值（手算）
constexpr int64_t UBI_SIZE                 = 196608;  // §2.3: Ascend950 AIV UB = 192KiB
constexpr int32_t AVAIL_CORE_NUM           = 32;      // §2.3: Ascend950 AIV 代表核数
constexpr int64_t FP32_MAX_ELEM_NUM        = 9830;    // 196608 / 20 = 9830
constexpr int64_t FP32_UB_FORMER           = 9792;    // AlignDown(9830, 64) = 153*64 = 9792
constexpr int64_t FP32_PER_BUF_BYTES       = 39168;   // 9792 * 4 = 39168

// ===========================================================================
// §2. 辅助函数（与被测 TilingFunc 完全独立的手写实现）
// ===========================================================================

inline int64_t CeilDiv(int64_t a, int64_t b) {
    if (b <= 0) return 0;
    return (a + b - 1) / b;
}
inline int64_t AlignUp(int64_t v, int64_t f) {
    if (f <= 0) return v;
    return CeilDiv(v, f) * f;
}
inline int64_t AlignDown(int64_t v, int64_t f) {
    if (f <= 0) return v;
    return (v / f) * f;
}

// ===========================================================================
// §3. 独立 oracle（DESIGN-BRANCH-0.md §2 公式手算，非被测 TilingFunc）
//    以下函数纯手写公式，不 include / 不调用任何 optiling:: 被测函数。
// ===========================================================================

// §2.4: FP32 → tilingKey = 0
constexpr int32_t ORACLE_TILING_KEY_FP32 = 0;

// §2 期望 TilingData 全字段（Branch-0 / FP32）
struct ExpectedBranch0 {
    int64_t  dim0;
    int32_t  coreNum;
    int64_t  blockFormer;
    int64_t  blockNum;
    int64_t  ubFormer;
    int64_t  ubLoopOfFormerBlock;
    int64_t  ubTailOfFormerBlock;
    int64_t  ubLoopOfTailBlock;
    int64_t  ubTailOfTailBlock;
    float    lrFp32;
    float    alphaFp32;
    float    signDecayFp32;
    float    betaFp32;
    float    oneMinusBetaFp32;
    int64_t  isEmpty;
    uint64_t tilingKey;
    uint32_t blockDim;
};

// §2.1 / §2.2 / §2.3 / §2.4: Branch-0 (FP32) 期望 TilingData
//   varShape: var/m/grad 同 shape（EleWise 展平 1D，§2.1）
//   ubiSize / availCoreNum: 平台值（§2.2 / §2.3 取自 GetPlatformInfo，UT 用代表值）
ExpectedBranch0 OracleComputeBranch0(const std::vector<int64_t>& varShape,
                                     float lr, float alpha, float signDecay, float beta,
                                     int64_t ubiSize, int32_t availCoreNum) {
    ExpectedBranch0 exp{};
    exp.lrFp32           = lr;
    exp.alphaFp32        = alpha;
    exp.signDecayFp32    = signDecay;
    exp.betaFp32         = beta;
    exp.oneMinusBetaFp32 = 1.0f - beta;
    exp.tilingKey        = static_cast<uint64_t>(ORACLE_TILING_KEY_FP32);  // §2.4

    // §2.1: dim0 = ∏(var.shape)（空 shape → 1，匹配 rank=0 标量）
    int64_t dim0 = 1;
    for (int64_t d : varShape) { dim0 *= d; }
    exp.dim0 = dim0;

    if (dim0 == 0) {  // §2.1 空 tensor 短路（§2.2/§2.3 跳过，避免除零）
        exp.isEmpty = 1;
        exp.coreNum = 0;
        exp.blockFormer = 0;
        exp.blockNum = 0;
        exp.ubFormer = 0;
        exp.ubLoopOfFormerBlock = 0;
        exp.ubTailOfFormerBlock = 0;
        exp.ubLoopOfTailBlock = 0;
        exp.ubTailOfTailBlock = 0;
        // 被测 TilingFunc 对空 tensor 设 blockDim=1（框架安全，SetBlockDim(0) 会被框架拒绝），
        //   oracle 同口径（与 Branch-1 test 一致）。
        exp.blockDim = 1;
        return exp;
    }

    exp.isEmpty = 0;

    // --- §2.2 多核切分（FP32 minDtypeBits=32）---
    int64_t minDtypeBits = FP32_ELEM_BITS;                                   // §2.2: 32
    int64_t rawCores = CeilDiv(dim0 * minDtypeBits, MIN_TILING_BITS_PER_CORE);
    int64_t coreNum = std::min(rawCores, static_cast<int64_t>(availCoreNum));
    if (coreNum < 1) coreNum = 1;
    exp.coreNum = static_cast<int32_t>(coreNum);

    int64_t perCore     = CeilDiv(dim0, coreNum);
    exp.blockFormer     = AlignUp(perCore, ELEM_ALIGN_FACTOR);               // §2.2: 512 对齐
    exp.blockNum        = CeilDiv(dim0, exp.blockFormer);
    int64_t blockTail   = dim0 - (exp.blockNum - 1) * exp.blockFormer;

    // --- §2.3 UB 切分（FP32 bufferDivisor=20 B/elem, alignFactor=64）---
    int64_t bufferDivisor = FP32_BUFFER_DIVISOR;                             // §2.3: 20
    int64_t maxElemNum    = ubiSize / bufferDivisor;                         // §2.3: 9830
    int64_t alignFactor   = FP32_ALIGN_FACTOR;                               // §2.3: 64
    int64_t ubFormer      = AlignDown(maxElemNum, alignFactor);              // §2.3: 9792
    if (ubFormer < 1) ubFormer = alignFactor;
    exp.ubFormer = ubFormer;

    // --- §2.3 首/尾 block UB 循环次数与尾块大小 ---
    exp.ubLoopOfFormerBlock = CeilDiv(exp.blockFormer, ubFormer);
    exp.ubTailOfFormerBlock = exp.blockFormer - (exp.ubLoopOfFormerBlock - 1) * ubFormer;
    exp.ubLoopOfTailBlock   = CeilDiv(blockTail, ubFormer);
    exp.ubTailOfTailBlock   = blockTail - (exp.ubLoopOfTailBlock - 1) * ubFormer;

    exp.blockDim = static_cast<uint32_t>(coreNum);
    return exp;
}

// ===========================================================================
// §4. 测试基础设施（dlopen op_host .so + 构造 TilingContext）
//    复用 test_tiling.cpp 的加载机制：OpImplSpaceRegistryV2 查表取 TilingFunc。
// ===========================================================================

constexpr const char* kOpType       = "InplaceApplyAddSign";
constexpr const char* kOpHostSoName = "libinplace_apply_add_sign_op_host_ut_lib.so";

gert::OpImplKernelRegistry::TilingKernelFunc g_tilingFunc = nullptr;

gert::OpImplKernelRegistry::TilingKernelFunc LoadTilingKernel(const char* exePath) {
    namespace fs = std::filesystem;
    fs::path p(exePath);
    p = p.is_relative() ? fs::weakly_canonical(fs::current_path() / p) : fs::canonical(p);
    std::string soPath = p.parent_path().string() + "/" + kOpHostSoName;

    gert::OppSoDesc soDesc({ge::AscendString(soPath.c_str())}, ge::AscendString("op_host_so"));
    auto spaceReg = std::make_shared<gert::OpImplSpaceRegistryV2>();
    if (spaceReg->AddSoToRegistry(soDesc) != ge::GRAPH_SUCCESS) {
        std::fprintf(stderr, "[setup] FAILED to add op_host .so to registry\n");
        return nullptr;
    }
    gert::DefaultOpImplSpaceRegistryV2::GetInstance().SetSpaceRegistry(spaceReg);

    auto reg = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    if (reg == nullptr) return nullptr;
    const auto* impl = reg->GetOpImpl(kOpType);
    if (impl == nullptr || impl->tiling == nullptr) {
        std::fprintf(stderr, "[setup] FAILED: tiling kernel for '%s' not found\n", kOpType);
        return nullptr;
    }
    return impl->tiling;
}

gert::StorageShape MakeShape(const std::vector<int64_t>& dims) {
    gert::StorageShape s;
    for (int64_t d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

gert::StorageFormat MakeFormat(ge::Format fmt) {
    return gert::StorageFormat(fmt, fmt, gert::ExpandDimsType());
}

// Branch-0 全 FP32：var/m/grad 同 shape，4 标量 rank=0。
//   dataBuf 仅用于标量 tensor（var/m/grad 传 nullptr，TilingFunc 不读其数据）。
gert::Tensor MakeTensor(const std::vector<int64_t>& dims, ge::DataType dt, void* dataBuf) {
    return gert::Tensor(MakeShape(dims), MakeFormat(ge::FORMAT_ND), gert::kOnHost, dt,
                        static_cast<gert::TensorAddress>(dataBuf));
}

struct InvokeResult {
    uint32_t retStatus;
    InplaceApplyAddSignTilingData td;
    uint64_t tilingKey;
    uint32_t blockDim;
};

// 构造全 FP32 输入（Branch-0 进入条件 var.dtype == float32）并调用 TilingFunc。
InvokeResult InvokeBranch0(const std::vector<int64_t>& varShape,
                           float lrVal, float alphaVal, float signDecayVal, float betaVal) {
    InvokeResult res{};
    std::memset(&res.td, 0, sizeof(res.td));

    // 4 标量 FP32 数据（rank=0 tensor，存 host）
    float scalarBuf[4] = {lrVal, alphaVal, signDecayVal, betaVal};

    gert::Tensor varTensor       = MakeTensor(varShape, ge::DT_FLOAT, nullptr);
    gert::Tensor mTensor         = MakeTensor(varShape, ge::DT_FLOAT, nullptr);
    gert::Tensor lrTensor        = MakeTensor({},        ge::DT_FLOAT, &scalarBuf[0]);
    gert::Tensor alphaTensor     = MakeTensor({},        ge::DT_FLOAT, &scalarBuf[1]);
    gert::Tensor signDecayTensor = MakeTensor({},        ge::DT_FLOAT, &scalarBuf[2]);
    gert::Tensor betaTensor      = MakeTensor({},        ge::DT_FLOAT, &scalarBuf[3]);
    gert::Tensor gradTensor      = MakeTensor(varShape, ge::DT_FLOAT, nullptr);

    gert::Tensor varOutTensor    = MakeTensor(varShape, ge::DT_FLOAT, nullptr);
    gert::Tensor mOutTensor      = MakeTensor(varShape, ge::DT_FLOAT, nullptr);

    auto tilingDataBuf = gert::TilingData::CreateCap(sizeof(InplaceApplyAddSignTilingData));
    auto wsBuf = gert::ContinuousVector::Create<size_t>(16);

    struct DummyCompileInfo {} compileInfo;
    fe::PlatFormInfos platformInfo;

    gert::OpTilingContextBuilder builder;
    builder.OpType(ge::AscendString(kOpType))
        .OpName(ge::AscendString(kOpType))
        .IONum(7, 2)
        .InputTensors({&varTensor, &mTensor, &lrTensor, &alphaTensor,
                       &signDecayTensor, &betaTensor, &gradTensor})
        .OutputTensors({&varOutTensor, &mOutTensor})
        .AppendAttr(false)  // use_locking = false
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platformInfo)
        .TilingData(reinterpret_cast<gert::TilingData*>(tilingDataBuf.get()))
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsBuf.get()));
    auto holder = builder.Build();
    gert::TilingContext* ctx = holder.GetContext();
    if (ctx == nullptr || g_tilingFunc == nullptr) {
        res.retStatus = static_cast<uint32_t>(ge::GRAPH_FAILED);
        return res;
    }

    res.retStatus = g_tilingFunc(ctx);

    auto* rawTd = ctx->GetRawTilingData();
    if (rawTd != nullptr && rawTd->GetData() != nullptr) {
        std::memcpy(&res.td, rawTd->GetData(),
                    std::min(rawTd->GetDataSize(), sizeof(InplaceApplyAddSignTilingData)));
    }
    res.tilingKey = ctx->GetTilingKey();
    res.blockDim  = ctx->GetBlockDim();
    return res;
}

// ===========================================================================
// §5. 逐字段比对（字段名对齐 §7.2 / DESIGN-BRANCH-0.md §1 字段表）
// ===========================================================================

void ExpectBranch0Matches(const InplaceApplyAddSignTilingData& act,
                          const ExpectedBranch0& exp) {
    EXPECT_EQ(act.dim0,                   exp.dim0);
    EXPECT_EQ(act.coreNum,                exp.coreNum);
    EXPECT_EQ(act.blockFormer,            exp.blockFormer);
    EXPECT_EQ(act.blockNum,               exp.blockNum);
    EXPECT_EQ(act.ubFormer,               exp.ubFormer);
    EXPECT_EQ(act.ubLoopOfFormerBlock,    exp.ubLoopOfFormerBlock);
    EXPECT_EQ(act.ubTailOfFormerBlock,    exp.ubTailOfFormerBlock);
    EXPECT_EQ(act.ubLoopOfTailBlock,      exp.ubLoopOfTailBlock);
    EXPECT_EQ(act.ubTailOfTailBlock,      exp.ubTailOfTailBlock);
    EXPECT_FLOAT_EQ(act.lrFp32,           exp.lrFp32);
    EXPECT_FLOAT_EQ(act.alphaFp32,        exp.alphaFp32);
    EXPECT_FLOAT_EQ(act.signDecayFp32,    exp.signDecayFp32);
    EXPECT_FLOAT_EQ(act.betaFp32,         exp.betaFp32);
    EXPECT_FLOAT_EQ(act.oneMinusBetaFp32, exp.oneMinusBetaFp32);
    EXPECT_EQ(act.isEmpty,                exp.isEmpty);
    // blockDim is a TilingContext property (not a TilingData field); callers
    // compare res.blockDim against exp.blockDim separately (mirrors test_tiling.cpp).
}

// ===========================================================================
// §6. Branch-0 (FP32) 用例
//    覆盖 DESIGN-BRANCH-0.md §9.1 FP32 数值用例子集 + §2 公式各路径：
//      - rank=0 标量 (numel=1)        → §2.1 末段单元素路径
//      - 空 tensor 短路 (numel=0)     → §2.1 / §2.2 / §2.3 短路
//      - 主块对齐 (L0-1 [3,3,64,1])   → §2.2 单核 blockFormer=1024
//      - 多核全对齐 (L0-4 [512,4,4,4])→ §2.2 32 核 blockFormer=1024
//      - 非对齐尾块 (L1-11 [3,3,77])  → §2.3 尾 block 非 32B
//      - 大 shape 多 tile (DS-1)      → §2.3 UB 多 tile 循环
//      - UB 多 tile (blockFormer>9792)→ §2.3 ubLoopOfFormerBlock>1
//      - 多 block 非对齐尾            → §2.2 blockNum>1, blockTail 非 512 倍
//      - 512 边界 (dim0=512)          → §2.2 blockFormer=512
//      - 跨 512 边界 (dim0=513)       → §2.2 blockFormer=1024
// ===========================================================================

// 标量默认值（非极值，仅用于触发 TilingFunc 标量读取路径；极值场景归 Kernel ST）
const float LR = 0.01f, ALPHA = 1.0f, SD = 0.9f, BETA = 0.9f;

// ---- §2.3 FP32 UB 常量锚点（独立断言，验证 bufferDivisor=20 / alignFactor=64 /
//      ubFormer=9792 / per_buf_bytes=39168 落到 TilingData）----
void B0_UbConstants_Anchor() {
    // 用一个 dim0 足够大的 case 触发 ubFormer 落到 AlignDown(9830,64)=9792
    std::vector<int64_t> shape = {100000};
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    // oracle 自检：FP32 UB 常量与 §2.3 手算值一致
    EXPECT_EQ(exp.ubFormer, FP32_UB_FORMER);         // 9792
    EXPECT_EQ(FP32_BUFFER_DIVISOR, 20);               // 5*4 + 0*4
    EXPECT_EQ(FP32_ALIGN_FACTOR, 64);                 // 256/4
    EXPECT_EQ(FP32_MAX_ELEM_NUM, 9830);               // 196608/20
    EXPECT_EQ(FP32_PER_BUF_BYTES, 39168);             // 9792*4
    // 被测 TilingFunc 输出 ubFormer 须等于 oracle 的 9792
    EXPECT_EQ(res.td.ubFormer, exp.ubFormer);
    EXPECT_EQ(res.td.ubFormer, FP32_UB_FORMER);
}

// ---- L0-7: rank=0 标量 (numel=1) — §2.1 末段单元素路径 ----
void B0_L0_7_Rank0Scalar() {
    std::vector<int64_t> shape = {};  // rank=0
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 1);
    EXPECT_EQ(exp.isEmpty, 0);
    EXPECT_EQ(exp.coreNum, 1);
    EXPECT_EQ(exp.blockFormer, 512);   // AlignUp(CeilDiv(1,1),512)=512
    EXPECT_EQ(exp.blockNum, 1);
    EXPECT_EQ(exp.ubFormer, FP32_UB_FORMER);
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 512);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);
    EXPECT_EQ(exp.ubTailOfTailBlock, 1);
    EXPECT_EQ(exp.tilingKey, ORACLE_TILING_KEY_FP32);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- L1-1: 空 tensor 短路 (numel=0) — §2.1/§2.2/§2.3 短路 ----
void B0_L1_1_EmptyTensor() {
    std::vector<int64_t> shape = {0, 4};  // numel=0
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 0);
    EXPECT_EQ(exp.isEmpty, 1);
    EXPECT_EQ(exp.coreNum, 0);
    EXPECT_EQ(exp.blockFormer, 0);
    EXPECT_EQ(exp.blockNum, 0);
    EXPECT_EQ(exp.ubFormer, 0);
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 0);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 0);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 0);
    EXPECT_EQ(exp.ubTailOfTailBlock, 0);
    EXPECT_EQ(exp.blockDim, 1);           // impl 对空 tensor 设 blockDim=1（框架安全）
    // 空 tensor 仍按 dtype 路由到 key=0（§2.4 / §0）
    EXPECT_EQ(exp.tilingKey, ORACLE_TILING_KEY_FP32);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- L0-1: 主块对齐 [3,3,64,1]=576 — §2.2 单核 blockFormer=1024 ----
void B0_L0_1_MainBlockAligned() {
    std::vector<int64_t> shape = {3, 3, 64, 1};  // dim0=576
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 576);
    EXPECT_EQ(exp.coreNum, 1);              // CeilDiv(576*32,32768)=1
    EXPECT_EQ(exp.blockFormer, 1024);       // AlignUp(576,512)=1024
    EXPECT_EQ(exp.blockNum, 1);
    // blockTail = 576 - 0 = 576
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);  // CeilDiv(1024,9792)=1
    EXPECT_EQ(exp.ubTailOfFormerBlock, 1024);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);    // CeilDiv(576,9792)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 576);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- L0-4: 多核全对齐 [512,4,4,4]=32768 — §2.2 32 核 blockFormer=1024 ----
void B0_L0_4_MultiCoreAllAligned() {
    std::vector<int64_t> shape = {512, 4, 4, 4};  // dim0=32768
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 32768);
    EXPECT_EQ(exp.coreNum, 32);             // CeilDiv(32768*32,32768)=32, min(32,32)=32
    EXPECT_EQ(exp.blockFormer, 1024);       // AlignUp(CeilDiv(32768,32)=1024,512)=1024
    EXPECT_EQ(exp.blockNum, 32);            // CeilDiv(32768,1024)=32
    // blockTail = 32768 - 31*1024 = 1024
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 1024);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);
    EXPECT_EQ(exp.ubTailOfTailBlock, 1024);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- L1-11: 非对齐尾块 [3,3,77]=693 — §2.3 尾 block 非 32B（693*4=2772B, 2772/32 非
//      整数）----
void B0_L1_11_NonAlignedTail() {
    std::vector<int64_t> shape = {3, 3, 77};  // dim0=693
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 693);
    EXPECT_EQ(exp.coreNum, 1);              // CeilDiv(693*32,32768)=CeilDiv(22176,32768)=1
    EXPECT_EQ(exp.blockFormer, 1024);       // AlignUp(693,512)=1024
    EXPECT_EQ(exp.blockNum, 1);
    // blockTail = 693 - 0 = 693 (非 32B 对齐：693*4=2772, 2772%32=20)
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);    // CeilDiv(693,9792)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 693);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- DS-1: 大 shape 多 tile [1024,1024]=1048576 — §2.3 UB 多 tile 循环 ----
void B0_DS_1_LargeMultiTile() {
    std::vector<int64_t> shape = {1024, 1024};  // dim0=1048576
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 1048576);
    EXPECT_EQ(exp.coreNum, 32);             // CeilDiv(1048576*32,32768)=1024, min(1024,32)=32
    EXPECT_EQ(exp.blockFormer, 32768);      // AlignUp(CeilDiv(1048576,32)=32768,512)=32768
    EXPECT_EQ(exp.blockNum, 32);            // CeilDiv(1048576,32768)=32
    // blockTail = 1048576 - 31*32768 = 32768
    // ubLoopOfFormerBlock = CeilDiv(32768,9792) = 4  (32768+9792-1=42559, /9792=4)
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 4);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 3392);   // 32768 - 3*9792 = 32768-29376 = 3392
    EXPECT_EQ(exp.ubLoopOfTailBlock, 4);
    EXPECT_EQ(exp.ubTailOfTailBlock, 3392);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- UB 多 tile (blockFormer > ubFormer=9792) — §2.3 ubLoopOfFormerBlock>1 的单核
//      触发场景：dim0=400000 → 32 核, perCore=12500, blockFormer=12800 > 9792 ----
void B0_UbMultiTileBlockFormer() {
    std::vector<int64_t> shape = {400000};
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 400000);
    EXPECT_EQ(exp.coreNum, 32);             // CeilDiv(400000*32,32768)=391, min(391,32)=32
    EXPECT_EQ(exp.blockFormer, 12800);      // AlignUp(CeilDiv(400000,32)=12500,512)=12800
    EXPECT_EQ(exp.blockNum, 32);            // CeilDiv(400000,12800)=32 (400000/12800=31.25)
    // blockTail = 400000 - 31*12800 = 400000-396800 = 3200
    // ubLoopOfFormerBlock = CeilDiv(12800,9792) = 2  (12800+9792-1=22591, /9792=2)
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 2);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 3008);   // 12800 - 1*9792 = 3008
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);        // CeilDiv(3200,9792)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 3200);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- 多 block 非对齐尾 — §2.2 blockNum>1 且 blockTail 非 512 倍数 ----
//      dim0=1124 → 2 核, perCore=562, blockFormer=1024, blockNum=2, blockTail=100
void B0_MultiBlockNonAlignedTail() {
    std::vector<int64_t> shape = {1124};
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 1124);
    EXPECT_EQ(exp.coreNum, 2);              // CeilDiv(1124*32,32768)=CeilDiv(35968,32768)=2
    EXPECT_EQ(exp.blockFormer, 1024);       // AlignUp(CeilDiv(1124,2)=562,512)=1024
    EXPECT_EQ(exp.blockNum, 2);             // CeilDiv(1124,1024)=2
    // blockTail = 1124 - 1*1024 = 100 (非 32B 对齐：100*4=400, 400%32=16)
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 1024);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);    // CeilDiv(100,9792)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 100);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- 512 边界 (dim0=512) — §2.2 blockFormer=512（恰好对齐）----
void B0_Boundary_ExactAlign512() {
    std::vector<int64_t> shape = {512};
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 512);
    EXPECT_EQ(exp.coreNum, 1);              // CeilDiv(512*32,32768)=CeilDiv(16384,32768)=1
    EXPECT_EQ(exp.blockFormer, 512);        // AlignUp(512,512)=512
    EXPECT_EQ(exp.blockNum, 1);
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 512);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);
    EXPECT_EQ(exp.ubTailOfTailBlock, 512);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- 跨 512 边界 (dim0=513) — §2.2 blockFormer 跳到 1024 ----
void B0_Boundary_OverAlign512() {
    std::vector<int64_t> shape = {513};
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 513);
    EXPECT_EQ(exp.coreNum, 1);              // CeilDiv(513*32,32768)=CeilDiv(16416,32768)=1
    EXPECT_EQ(exp.blockFormer, 1024);       // AlignUp(513,512)=1024
    EXPECT_EQ(exp.blockNum, 1);
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 1024);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);
    EXPECT_EQ(exp.ubTailOfTailBlock, 513);
    ExpectBranch0Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- §2.4 SetTilingKey(0) dtype 路由独立断言（FP32 → key=0）----
void B0_TilingKeyRoute_FP32() {
    std::vector<int64_t> shape = {8};
    auto exp = OracleComputeBranch0(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch0(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.tilingKey, 0);            // §2.4: INPLACE_APPLY_ADD_SIGN_DTYPE_FP32 = 0
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
    EXPECT_EQ(res.tilingKey, 0u);
}

} // namespace

// ===========================================================================
// main: dlopen op_host .so → 注册 TilingFunc → 运行全部 Branch-0 用例 → 汇总
// ===========================================================================

int main(int argc, char** argv) {
    g_tilingFunc = LoadTilingKernel(argv[0]);
    if (g_tilingFunc == nullptr) {
        std::fprintf(stderr, "Aborting: could not load tiling kernel.\n");
        return 1;
    }

    // §2.3 FP32 UB 常量锚点
    RUN_TEST(B0_UbConstants_Anchor);
    // §2.1 末段 / §2.2 / §2.3 边界
    RUN_TEST(B0_L0_7_Rank0Scalar);
    RUN_TEST(B0_L1_1_EmptyTensor);
    RUN_TEST(B0_Boundary_ExactAlign512);
    RUN_TEST(B0_Boundary_OverAlign512);
    // §2.2 主块 / 多核
    RUN_TEST(B0_L0_1_MainBlockAligned);
    RUN_TEST(B0_L0_4_MultiCoreAllAligned);
    RUN_TEST(B0_MultiBlockNonAlignedTail);
    // §2.3 非对齐尾块 / UB 多 tile
    RUN_TEST(B0_L1_11_NonAlignedTail);
    RUN_TEST(B0_DS_1_LargeMultiTile);
    RUN_TEST(B0_UbMultiTileBlockFormer);
    // §2.4 SetTilingKey(0)
    RUN_TEST(B0_TilingKeyRoute_FP32);

    int total = g_passed + g_failed;
    std::printf("\n==== Branch-0 Tiling UT summary: %d/%d cases PASSED, %d FAILED ====\n",
                g_passed, total, g_failed);
    return (g_failed > 0) ? 1 : 0;
}
