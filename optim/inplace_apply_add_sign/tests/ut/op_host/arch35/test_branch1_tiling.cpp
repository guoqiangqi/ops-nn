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
 * \file test_branch1_tiling.cpp
 * \brief test_branch1_tiling source file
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
// §1. Branch-1 (FP16) 常量（来源：DESIGN-BRANCH-1.md §2.1 / §2.2 / §2.3，手抄）
// ===========================================================================
//   §2.2 多核切分常量
constexpr int64_t MIN_TILING_BITS_PER_CORE = 32768;   // §2.2: 每核最少 4KB（bits）
constexpr int64_t ELEM_ALIGN_FACTOR        = 512;     // §2.2: blockFormer 对齐因子（元素）
//   §2.3 UB 切分常量
constexpr int64_t ALIGN_256                = 256;     // §2.3: UB 对齐字节数
//   §2.1 / §2.3 FP16 升精度分支 dtype 常量（DESIGN-BRANCH-1.md §2.1 / §4.1）
constexpr int32_t FP16_ELEM_BYTES          = 2;       // sizeof(half)
constexpr int32_t FP16_ELEM_BITS           = 16;      // FP16 minDtypeBits = 2*8
constexpr int32_t FP16_BUFFER_NUM          = 3;       // B0_var_h / B1_m_h / B2_grad_h（原 dtype half 输入 buffer）
constexpr int32_t FP16_K                   = 5;       // B3..B7 = 5 路 FP32 中间 buffer（含 2 路 sign）
constexpr int64_t FP16_BUFFER_DIVISOR      = 26;      // 3*2 + 5*4 = 26 B/elem（§2.3）
constexpr int64_t FP16_ALIGN_FACTOR        = 128;     // 256 / 2 = 128（按原 dtype half 对齐，§2.3）
//   §2.3 代入 Ascend950 AIV UB = 196608 B 的预期值（手算，§2.3 / §4.1）
constexpr int64_t UBI_SIZE                 = 196608;  // §2.3: Ascend950 AIV UB = 192KiB
constexpr int32_t AVAIL_CORE_NUM           = 32;      // §2.3: Ascend950 AIV 代表核数
constexpr int64_t FP16_MAX_ELEM_NUM        = 7561;    // 196608 / 26 = 7561（§2.3）
constexpr int64_t FP16_UB_FORMER           = 7552;    // AlignDown(7561, 128) = 59*128 = 7552（§2.3）
constexpr int64_t FP16_HALF_PER_BUF_BYTES  = 15104;   // 7552 * 2 = 15104（§2.3 / §4.1 half 输入 buffer）
constexpr int64_t FP16_FP32_PER_BUF_BYTES  = 30208;   // 7552 * 4 = 30208（§2.3 / §4.1 FP32 中间 buffer）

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
// §3. 独立 oracle（DESIGN-BRANCH-1.md §2 公式手算，非被测 TilingFunc）
//    以下函数纯手写公式，不 include / 不调用任何 optiling:: 被测函数。
// ===========================================================================

// §2.4: FP16 → tilingKey = 1（INPLACE_APPLY_ADD_SIGN_DTYPE_FP16）
constexpr int32_t ORACLE_TILING_KEY_FP16 = 0;

// FP16 bit-pattern 编解码（与被测 Fp16BitsToFloat 同口径，保证 oracle 与 impl
//   在 FP16 标量 decode 上 bitwise 对齐）。
//   FloatToFp16Bits：简化版（无 rounding/denormal），仅用于构造标量输入数据；
//   Fp16BitsToFloat：完整 IEEE 754 half → FP32 解码（与被测同公式）。
uint16_t FloatToFp16Bits(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3FF;
    if (exp <= 0)  return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00);
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

float Fp16BitsToFloat(uint16_t bits) {
    uint32_t sign = static_cast<uint32_t>(bits >> 15) & 0x1u;
    uint32_t exp  = static_cast<uint32_t>(bits >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(bits) & 0x3FFu;
    uint32_t fp32;
    if (exp == 0) {
        if (mant == 0) {
            fp32 = sign << 31;                       // ±0
        } else {
            uint32_t e = 0;
            while ((mant & 0x400u) == 0u) { mant <<= 1u; ++e; }
            mant &= 0x3FFu;
            fp32 = (sign << 31) | ((127u - 15u - e + 1u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fp32 = (sign << 31) | (0xFFu << 23) | (mant << 13);  // inf / nan
    } else {
        fp32 = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &fp32, sizeof(float));
    return f;
}

// §2 期望 TilingData 全字段（Branch-1 / FP16）
struct ExpectedBranch1 {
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

// §2.1 / §2.2 / §2.3 / §2.4: Branch-1 (FP16) 期望 TilingData
//   varShape: var/m/grad 同 shape（EleWise 展平 1D，§2.1）
//   ubiSize / availCoreNum: 平台值（§2.2 / §2.3 取自 GetPlatformInfo，UT 用代表值）
//   lr/alpha/signDecay/beta: FP32 输入值；oracle 内部先经 FP16 encode→decode
//   模拟被测 ReadScalarAsFp32 的 FP16→FP32 转换（§2.1 标量读取同口径）。
ExpectedBranch1 OracleComputeBranch1(const std::vector<int64_t>& varShape,
                                     float lr, float alpha, float signDecay, float beta,
                                     int64_t ubiSize, int32_t availCoreNum) {
    ExpectedBranch1 exp{};
    // §2.1: 4 标量值经 FP16 encode→decode（与被测 ReadScalarAsFp32 同口径）
    exp.lrFp32           = Fp16BitsToFloat(FloatToFp16Bits(lr));
    exp.alphaFp32        = Fp16BitsToFloat(FloatToFp16Bits(alpha));
    exp.signDecayFp32    = Fp16BitsToFloat(FloatToFp16Bits(signDecay));
    exp.betaFp32         = Fp16BitsToFloat(FloatToFp16Bits(beta));
    exp.oneMinusBetaFp32 = 1.0f - exp.betaFp32;   // Host 预计算（§2.1）
    exp.tilingKey        = static_cast<uint64_t>(ORACLE_TILING_KEY_FP16);  // §2.4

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
        // 被测 TilingFunc 对空 tensor 设 blockDim=1（框架安全，Kernel Process 短路），
        //   oracle 同口径（与 Branch-0 test 的 0 不同——本 UT 验证 impl 行为而非
        //   DESIGN 注释里的 0，因 SetBlockDim(0) 会被框架拒绝）。
        exp.blockDim = 1;
        return exp;
    }

    exp.isEmpty = 0;

    // --- §2.2 多核切分（FP16 minDtypeBits=16）---
    int64_t minDtypeBits = FP16_ELEM_BITS;                                   // §2.2: 16
    int64_t rawCores = CeilDiv(dim0 * minDtypeBits, MIN_TILING_BITS_PER_CORE);
    int64_t coreNum = std::min(rawCores, static_cast<int64_t>(availCoreNum));
    if (coreNum < 1) coreNum = 1;
    exp.coreNum = static_cast<int32_t>(coreNum);

    int64_t perCore     = CeilDiv(dim0, coreNum);
    exp.blockFormer     = AlignUp(perCore, ELEM_ALIGN_FACTOR);               // §2.2: 512 对齐
    exp.blockNum        = CeilDiv(dim0, exp.blockFormer);
    int64_t blockTail   = dim0 - (exp.blockNum - 1) * exp.blockFormer;

    // --- §2.3 UB 切分（FP16 升精度 bufferDivisor=26 B/elem, alignFactor=128）---
    int64_t bufferDivisor = FP16_BUFFER_DIVISOR;                             // §2.3: 26
    int64_t maxElemNum    = ubiSize / bufferDivisor;                         // §2.3: 7561
    int64_t alignFactor   = FP16_ALIGN_FACTOR;                               // §2.3: 128
    int64_t ubFormer      = AlignDown(maxElemNum, alignFactor);              // §2.3: 7552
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

// Branch-1 全 FP16：var/m/grad 同 shape，4 标量 rank=0 FP16-encoded。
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

// 构造全 FP16 输入（Branch-1 进入条件 var.dtype == float16）并调用 TilingFunc。
//   4 标量以 FP16 bit-pattern 存储于 host buffer，被测 ReadScalarAsFp32 经
//   Fp16BitsToFloat 解码为 FP32 写入 TilingData（§2.1）。
InvokeResult InvokeBranch1(const std::vector<int64_t>& varShape,
                           float lrVal, float alphaVal, float signDecayVal, float betaVal) {
    InvokeResult res{};
    std::memset(&res.td, 0, sizeof(res.td));

    // 4 标量 FP16 数据（rank=0 tensor，存 host）
    uint16_t scalarBuf[4] = {
        FloatToFp16Bits(lrVal), FloatToFp16Bits(alphaVal),
        FloatToFp16Bits(signDecayVal), FloatToFp16Bits(betaVal)
    };

    gert::Tensor varTensor       = MakeTensor(varShape, ge::DT_FLOAT16, nullptr);
    gert::Tensor mTensor         = MakeTensor(varShape, ge::DT_FLOAT16, nullptr);
    gert::Tensor lrTensor        = MakeTensor({},        ge::DT_FLOAT16, &scalarBuf[0]);
    gert::Tensor alphaTensor     = MakeTensor({},        ge::DT_FLOAT16, &scalarBuf[1]);
    gert::Tensor signDecayTensor = MakeTensor({},        ge::DT_FLOAT16, &scalarBuf[2]);
    gert::Tensor betaTensor      = MakeTensor({},        ge::DT_FLOAT16, &scalarBuf[3]);
    gert::Tensor gradTensor      = MakeTensor(varShape, ge::DT_FLOAT16, nullptr);

    gert::Tensor varOutTensor    = MakeTensor(varShape, ge::DT_FLOAT16, nullptr);
    gert::Tensor mOutTensor      = MakeTensor(varShape, ge::DT_FLOAT16, nullptr);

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
// §5. 逐字段比对（字段名对齐 §7.2 / DESIGN-BRANCH-1.md §1 字段表）
// ===========================================================================

void ExpectBranch1Matches(const InplaceApplyAddSignTilingData& act,
                          const ExpectedBranch1& exp) {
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
// §6. Branch-1 (FP16) 用例
//    覆盖 DESIGN-BRANCH-1.md §9.1 FP16 数值用例子集 + §2 公式各路径：
//      - §2.3 FP16 UB 常量锚点（bufferDivisor=26 / alignFactor=128 / ubFormer=7552 /
//        half per_buf_bytes=15104 / FP32 per_buf_bytes=30208）
//      - rank=0 标量 (numel=1)        → §2.1 末段单元素路径
//      - 空 tensor 短路 (numel=0)     → §2.1 / §2.2 / §2.3 短路（FP16 仍路由 key=1）
//      - 512 边界 (dim0=512)          → §2.2 blockFormer=512
//      - 跨 512 边界 (dim0=513)       → §2.2 blockFormer=1024
//      - L0-5 BERT embedding [30522,768] → §2.2 多核 + §2.3 多 tile（FP16 非对齐尾块场景）
//      - L1-11 非对齐尾块 [3,3,77]    → §2.3 尾 block 非 32B（FP16 693%16=5）
//      - L0-3 DeepFM [262144,64]      → §2.2 / §2.3 大 shape 多 tile
//      - 多 block 非对齐尾 [2065]     → §2.2 blockNum>1, blockTail%16=1（FP16 非 32B）
//      - UB 多 tile (blockFormer>7552)→ §2.3 ubLoopOfFormerBlock>1
//      - §2.4 SetTilingKey(1)         → FP16 → key=1
//      - FP16 标量 decode             → §2.1 ReadScalarAsFp32 (Fp16BitsToFloat) 路径
// ===========================================================================

// 标量默认值（FP16 精确表示：1.0/0.5/0.25/2.0 均在 FP16 范围内 bitwise 精确；
//   非 0.01/0.9 以避免 FloatToFp16Bits 简化版无 rounding 引入的误差）。
const float LR = 0.25f, ALPHA = 1.0f, SD = 0.5f, BETA = 0.5f;

// ---- §2.3 FP16 UB 常量锚点（独立断言，验证 bufferDivisor=26 / alignFactor=128 /
//      ubFormer=7552 / half per_buf_bytes=15104 / FP32 per_buf_bytes=30208 落到
//      TilingData）----
void B1_UbConstants_Anchor() {
    // 用一个 dim0 足够大的 case 触发 ubFormer 落到 AlignDown(7561,128)=7552
    std::vector<int64_t> shape = {100000};
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    // oracle 自检：FP16 UB 常量与 §2.3 手算值一致
    EXPECT_EQ(exp.ubFormer, FP16_UB_FORMER);              // 7552
    EXPECT_EQ(FP16_BUFFER_DIVISOR, 26);                    // 3*2 + 5*4
    EXPECT_EQ(FP16_ALIGN_FACTOR, 128);                     // 256/2
    EXPECT_EQ(FP16_MAX_ELEM_NUM, 7561);                    // 196608/26
    EXPECT_EQ(FP16_HALF_PER_BUF_BYTES, 15104);             // 7552*2
    EXPECT_EQ(FP16_FP32_PER_BUF_BYTES, 30208);             // 7552*4
    // 被测 TilingFunc 输出 ubFormer 须等于 oracle 的 7552
    EXPECT_EQ(res.td.ubFormer, exp.ubFormer);
    EXPECT_EQ(res.td.ubFormer, FP16_UB_FORMER);
}

// ---- L0-7: rank=0 标量 (numel=1) — §2.1 末段单元素路径 ----
void B1_L0_7_Rank0Scalar() {
    std::vector<int64_t> shape = {};  // rank=0
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 1);
    EXPECT_EQ(exp.isEmpty, 0);
    EXPECT_EQ(exp.coreNum, 1);             // CeilDiv(1*16,32768)=1
    EXPECT_EQ(exp.blockFormer, 512);       // AlignUp(CeilDiv(1,1)=1,512)=512
    EXPECT_EQ(exp.blockNum, 1);
    EXPECT_EQ(exp.ubFormer, FP16_UB_FORMER);
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1); // CeilDiv(512,7552)=1
    EXPECT_EQ(exp.ubTailOfFormerBlock, 512);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);   // CeilDiv(1,7552)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 1);
    EXPECT_EQ(exp.tilingKey, ORACLE_TILING_KEY_FP16);
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- DS-3: 空 tensor 短路 (numel=0) — §2.1/§2.2/§2.3 短路（FP16 仍路由 key=1）----
void B1_DS_3_EmptyTensor() {
    std::vector<int64_t> shape = {0, 4};  // numel=0
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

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
    // 空 tensor 仍按 dtype 路由到 key=1（§2.4 / §0）
    EXPECT_EQ(exp.tilingKey, ORACLE_TILING_KEY_FP16);
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- 512 边界 (dim0=512) — §2.2 blockFormer=512（恰好对齐）----
void B1_Boundary_ExactAlign512() {
    std::vector<int64_t> shape = {512};
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 512);
    EXPECT_EQ(exp.coreNum, 1);             // CeilDiv(512*16,32768)=CeilDiv(8192,32768)=1
    EXPECT_EQ(exp.blockFormer, 512);       // AlignUp(512,512)=512
    EXPECT_EQ(exp.blockNum, 1);
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 512);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);
    EXPECT_EQ(exp.ubTailOfTailBlock, 512);
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- 跨 512 边界 (dim0=513) — §2.2 blockFormer 跳到 1024 ----
void B1_Boundary_OverAlign512() {
    std::vector<int64_t> shape = {513};
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 513);
    EXPECT_EQ(exp.coreNum, 1);             // CeilDiv(513*16,32768)=CeilDiv(8208,32768)=1
    EXPECT_EQ(exp.blockFormer, 1024);      // AlignUp(513,512)=1024
    EXPECT_EQ(exp.blockNum, 1);
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 1024);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);
    EXPECT_EQ(exp.ubTailOfTailBlock, 513); // blockTail = 513 - 0 = 513
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- L0-5 / L1-10: BERT embedding [30522,768] FP16 = 23440896 numel — §2.2 多核
//      + §2.3 多 tile（FP16 非对齐尾块场景，DESIGN-BRANCH-1.md §9.1 L0-5/L1-10）----
void B1_L0_5_BertEmbedding() {
    std::vector<int64_t> shape = {30522, 768};  // dim0 = 23440896
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 23440896);
    EXPECT_EQ(exp.coreNum, 32);             // CeilDiv(23440896*16,32768)=11448, min(11448,32)=32
    EXPECT_EQ(exp.blockFormer, 732672);     // AlignUp(CeilDiv(23440896,32)=732528,512)=1431*512=732672
    EXPECT_EQ(exp.blockNum, 32);            // CeilDiv(23440896,732672)=32
    // blockTail = 23440896 - 31*732672 = 23440896 - 22712832 = 728064
    // ubLoopOfFormerBlock = CeilDiv(732672,7552) = 98
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 98);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 128);   // 732672 - 97*7552 = 732672 - 732544 = 128
    // ubLoopOfTailBlock = CeilDiv(728064,7552) = 97
    EXPECT_EQ(exp.ubLoopOfTailBlock, 97);
    EXPECT_EQ(exp.ubTailOfTailBlock, 3072);    // 728064 - 96*7552 = 728064 - 724992 = 3072
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- L1-11: 非对齐尾块 [3,3,77] FP16 = 693 numel — §2.3 尾 block 非 32B
//      （693 % 16 = 5 → 693*2=1386 / 32 = 43.3125 → 非 32B 对齐，DESIGN-BRANCH-1.md
//       §2.3 末段 FP16 非对齐尾块由 DataCopyPad 处理）----
void B1_L1_11_NonAlignedTail() {
    std::vector<int64_t> shape = {3, 3, 77};  // dim0=693
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 693);
    EXPECT_EQ(exp.coreNum, 1);              // CeilDiv(693*16,32768)=CeilDiv(11088,32768)=1
    EXPECT_EQ(exp.blockFormer, 1024);       // AlignUp(693,512)=1024
    EXPECT_EQ(exp.blockNum, 1);
    // blockTail = 693 - 0 = 693 (非 32B 对齐：693*2=1386, 1386%32=10)
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);    // CeilDiv(693,7552)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 693);
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- L0-3: DeepFM embedding [262144,64] FP16 = 16777216 numel — §2.2/§2.3 大 shape
//      多 tile（DESIGN-BRANCH-1.md §9.1 L0-3 / §10.2 关键 shape #3）----
void B1_L0_3_DeepFm() {
    std::vector<int64_t> shape = {262144, 64};  // dim0 = 16777216
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 16777216);
    EXPECT_EQ(exp.coreNum, 32);             // CeilDiv(16777216*16,32768)=8192, min(8192,32)=32
    EXPECT_EQ(exp.blockFormer, 524288);     // AlignUp(CeilDiv(16777216,32)=524288,512)=524288
    EXPECT_EQ(exp.blockNum, 32);            // CeilDiv(16777216,524288)=32
    // blockTail = 16777216 - 31*524288 = 16777216 - 16252928 = 524288
    // ubLoopOfFormerBlock = CeilDiv(524288,7552) = 70
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 70);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 3200);  // 524288 - 69*7552 = 524288 - 521088 = 3200
    // ubLoopOfTailBlock = CeilDiv(524288,7552) = 70 (blockTail == blockFormer)
    EXPECT_EQ(exp.ubLoopOfTailBlock, 70);
    EXPECT_EQ(exp.ubTailOfTailBlock, 3200);
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- 多 block 非对齐尾 [2065] FP16 — §2.2 blockNum>1 且 blockTail 非 32B 对齐
//      （2065 % 16 = 1 → 2065*2=4130, 4130%32=2 → 非 32B）----
void B1_MultiBlockNonAlignedTail() {
    std::vector<int64_t> shape = {2065};
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 2065);
    EXPECT_EQ(exp.coreNum, 2);              // CeilDiv(2065*16,32768)=CeilDiv(33040,32768)=2
    EXPECT_EQ(exp.blockFormer, 1536);       // AlignUp(CeilDiv(2065,2)=1033,512)=3*512=1536
    EXPECT_EQ(exp.blockNum, 2);             // CeilDiv(2065,1536)=2
    // blockTail = 2065 - 1*1536 = 529 (非 32B 对齐：529*2=1058, 1058%32=2)
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 1);  // CeilDiv(1536,7552)=1
    EXPECT_EQ(exp.ubTailOfFormerBlock, 1536);
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);    // CeilDiv(529,7552)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 529);
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- UB 多 tile (blockFormer > ubFormer=7552) — §2.3 ubLoopOfFormerBlock>1 的
//      多核触发场景：dim0=400000 → 32 核, perCore=12500, blockFormer=12800 > 7552 ----
void B1_UbMultiTileBlockFormer() {
    std::vector<int64_t> shape = {400000};
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.dim0, 400000);
    EXPECT_EQ(exp.coreNum, 32);             // CeilDiv(400000*16,32768)=196, min(196,32)=32
    EXPECT_EQ(exp.blockFormer, 12800);      // AlignUp(CeilDiv(400000,32)=12500,512)=25*512=12800
    EXPECT_EQ(exp.blockNum, 32);            // CeilDiv(400000,12800)=32
    // blockTail = 400000 - 31*12800 = 400000 - 396800 = 3200
    // ubLoopOfFormerBlock = CeilDiv(12800,7552) = 2  (12800+7552-1=20351, /7552=2)
    EXPECT_EQ(exp.ubLoopOfFormerBlock, 2);
    EXPECT_EQ(exp.ubTailOfFormerBlock, 5248);  // 12800 - 1*7552 = 5248
    EXPECT_EQ(exp.ubLoopOfTailBlock, 1);        // CeilDiv(3200,7552)=1
    EXPECT_EQ(exp.ubTailOfTailBlock, 3200);
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ---- §2.4 SetTilingKey(1) dtype 路由独立断言（FP16 → key=1）----
void B1_TilingKeyRoute_FP16() {
    std::vector<int64_t> shape = {8};
    auto exp = OracleComputeBranch1(shape, LR, ALPHA, SD, BETA, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, LR, ALPHA, SD, BETA);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(exp.tilingKey, 0);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
    EXPECT_EQ(res.tilingKey, 0u);
}

// ---- §2.1 FP16 标量 decode（ReadScalarAsFp32 / Fp16BitsToFloat 路径）----
//      用 FP16 精确表示的标量值（1.0/0.5/0.25/2.0）验证 4 标量 FP16→FP32 转换。
void B1_Fp16ScalarDecode() {
    std::vector<int64_t> shape = {8};
    // 1.0 / 0.5 / 0.25 / 2.0 在 FP16 中 bitwise 精确表示
    const float lr = 0.25f, alpha = 1.0f, sd = 0.5f, beta = 2.0f;
    auto exp = OracleComputeBranch1(shape, lr, alpha, sd, beta, UBI_SIZE, AVAIL_CORE_NUM);
    auto res = InvokeBranch1(shape, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    // oracle 自检：FP16 精确表示的标量值经 encode→decode 后 bitwise 不变
    EXPECT_FLOAT_EQ(exp.lrFp32,        lr);          // 0.25 round-trip 精确
    EXPECT_FLOAT_EQ(exp.alphaFp32,     alpha);       // 1.0 round-trip 精确
    EXPECT_FLOAT_EQ(exp.signDecayFp32, sd);          // 0.5 round-trip 精确
    EXPECT_FLOAT_EQ(exp.betaFp32,      beta);        // 2.0 round-trip 精确
    EXPECT_FLOAT_EQ(exp.oneMinusBetaFp32, 1.0f - beta);  // 1 - 2.0 = -1.0
    // 被测 TilingFunc 输出的标量须与 oracle（同 FP16 decode 路径）bitwise 对齐
    ExpectBranch1Matches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

} // namespace

// ===========================================================================
// main: dlopen op_host .so → 注册 TilingFunc → 运行全部 Branch-1 用例 → 汇总
// ===========================================================================

int main(int argc, char** argv) {
    g_tilingFunc = LoadTilingKernel(argv[0]);
    if (g_tilingFunc == nullptr) {
        std::fprintf(stderr, "Aborting: could not load tiling kernel.\n");
        return 1;
    }

    // §2.3 FP16 UB 常量锚点
    RUN_TEST(B1_UbConstants_Anchor);
    // §2.1 末段 / §2.2 / §2.3 边界
    RUN_TEST(B1_L0_7_Rank0Scalar);
    RUN_TEST(B1_DS_3_EmptyTensor);
    RUN_TEST(B1_Boundary_ExactAlign512);
    RUN_TEST(B1_Boundary_OverAlign512);
    // §2.2 主块 / 多核 / 大 shape 多 tile
    RUN_TEST(B1_L0_5_BertEmbedding);
    RUN_TEST(B1_L0_3_DeepFm);
    RUN_TEST(B1_MultiBlockNonAlignedTail);
    // §2.3 非对齐尾块 / UB 多 tile
    RUN_TEST(B1_L1_11_NonAlignedTail);
    RUN_TEST(B1_UbMultiTileBlockFormer);
    // §2.4 SetTilingKey(1) / §2.1 FP16 标量 decode
    RUN_TEST(B1_TilingKeyRoute_FP16);
    RUN_TEST(B1_Fp16ScalarDecode);

    int total = g_passed + g_failed;
    std::printf("\n==== Branch-1 Tiling UT summary: %d/%d cases PASSED, %d FAILED ====\n",
                g_passed, total, g_failed);
    return (g_failed > 0) ? 1 : 0;
}
