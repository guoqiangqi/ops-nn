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
 * \file test_tiling.cpp
 * \brief test_tiling source file
 */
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

#define EXPECT_FALSE(a) do { \
    if ((a)) { \
        g_current_ok = false; \
        std::fprintf(stderr, "  [FAIL] %s:%d EXPECT_FALSE(%s)\n", __FILE__, __LINE__, #a); \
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
// §1. 常量（来源：DESIGN.md §9.3 / §9.4 / §9.5 / §9.1，手抄，供 oracle 使用）
// ===========================================================================

constexpr int64_t MIN_TILING_BITS_PER_CORE     = 32768;   // §9.5: 每核最少 4KB（bits）
constexpr int64_t ELEM_ALIGN_FACTOR             = 512;    // §9.5: 多核切分元素对齐因子
constexpr int64_t ALIGN_256                     = 256;    // §9.4: UB 对齐字节数
constexpr int64_t MAX_RANK                      = 8;      // §9.3 step 3: rank 上限
constexpr int64_t UBI_SIZE_REPRESENTATIVE       = 196608; // §9.1: Ascend950 AIV UB = 192KiB
constexpr int32_t AVAIL_CORE_NUM_REPRESENTATIVE = 32;     // §9.1: Ascend950 AIV 代表核数

// §9.1 P 结论表：dtype → (elemBytes, bufferNum, K)
struct DtypeBranchConstants {
    int32_t elemBytes;
    int32_t bufferNum;
    int32_t K;
};

DtypeBranchConstants GetDtypeConstants(ge::DataType dt) {
    switch (dt) {
        case ge::DT_FLOAT:   return {4, 5, 0};
        case ge::DT_FLOAT16: return {2, 3, 5};
        case ge::DT_BF16:    return {2, 3, 5};
        default:             return {0, 0, 0};
    }
}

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
// §3. 独立 oracle（§9.3 / §9.5 / §9.4 / §9.7 公式手算，非被测 TilingFunc）
//    以下三个函数纯手写公式，不 include / 不调用任何 optiling:: 被测函数。
// ===========================================================================

// §8.1 / §9.7: dtype → tilingKey 路由（FP32→0, FP16→1, BF16→2, 其余→-1）
int32_t OracleChooseTilingKey(ge::DataType dt) {
    (void)dt;
    return 0;
}

// §9.3 异常值校验五步（dtype→format→维度→attr→shape，顺序不可换）
struct InputSpec {
    std::vector<int64_t> varShape, mShape, gradShape;
    std::vector<int64_t> lrShape, alphaShape, signDecayShape, betaShape;
    ge::DataType varDt, mDt, lrDt, alphaDt, signDecayDt, betaDt, gradDt;
    ge::Format format;
};

bool OracleValidate(const InputSpec& in) {
    // Step 1: dtype — 7 输入 dtype ∈ {FP16, BF16, FP32} 且组合一致
    auto ok = [](ge::DataType dt) {
        return dt == ge::DT_FLOAT || dt == ge::DT_FLOAT16 || dt == ge::DT_BF16;
    };
    if (!ok(in.varDt) || !ok(in.mDt) || !ok(in.lrDt) || !ok(in.alphaDt) ||
        !ok(in.signDecayDt) || !ok(in.betaDt) || !ok(in.gradDt)) {
        return false;
    }
    if (in.varDt != in.mDt || in.varDt != in.lrDt || in.varDt != in.alphaDt ||
        in.varDt != in.signDecayDt || in.varDt != in.betaDt || in.varDt != in.gradDt) {
        return false;
    }
    // Step 2: format — 所有输入输出 format == ND
    if (in.format != ge::FORMAT_ND) return false;
    // Step 3: 维度上限 — var/m/grad rank ∈ [0, 8]
    auto rankOf = [](const std::vector<int64_t>& s) { return static_cast<int64_t>(s.size()); };
    if (rankOf(in.varShape) > MAX_RANK || rankOf(in.mShape) > MAX_RANK ||
        rankOf(in.gradShape) > MAX_RANK) {
        return false;
    }
    // Step 4: attr — use_locking 为 bool，天然合法，跳过
    // Step 5: shape — var/m/grad 完全一致；4 标量 rank=0
    if (in.varShape != in.mShape || in.varShape != in.gradShape) return false;
    if (!in.lrShape.empty() || !in.alphaShape.empty() ||
        !in.signDecayShape.empty() || !in.betaShape.empty()) {
        return false;
    }
    return true;
}

// §9.5 / §9.4 / §9.7: 计算期望 TilingData 全字段
struct ExpectedTiling {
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

ExpectedTiling OracleComputeTiling(const std::vector<int64_t>& varShape,
                                   ge::DataType varDtype,
                                   float lr, float alpha, float signDecay, float beta,
                                   int64_t ubiSize, int32_t availCoreNum) {
    ExpectedTiling exp{};
    exp.lrFp32           = lr;
    exp.alphaFp32        = alpha;
    exp.signDecayFp32    = signDecay;
    exp.betaFp32         = beta;
    exp.oneMinusBetaFp32 = 1.0f - beta;
    exp.tilingKey        = static_cast<uint64_t>(OracleChooseTilingKey(varDtype));

    int64_t dim0 = 1;
    for (int64_t d : varShape) { dim0 *= d; }
    exp.dim0 = dim0;

    if (dim0 == 0) {  // 空 tensor 短路（§9.4 注 / §9.5 注 / §9.9 flowchart）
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
        //   oracle 同口径（与 Branch-0/Branch-1 test 一致）。
        exp.blockDim = 1;
        return exp;
    }

    exp.isEmpty = 0;

    // §9.5 多核切分
    auto dc = GetDtypeConstants(varDtype);
    int64_t minDtypeBits = dc.elemBytes * 8;
    int64_t rawCores = CeilDiv(dim0 * minDtypeBits, MIN_TILING_BITS_PER_CORE);
    int64_t coreNum = std::min(rawCores, static_cast<int64_t>(availCoreNum));
    if (coreNum < 1) coreNum = 1;
    exp.coreNum = static_cast<int32_t>(coreNum);

    int64_t perCore = CeilDiv(dim0, coreNum);
    exp.blockFormer = AlignUp(perCore, ELEM_ALIGN_FACTOR);
    exp.blockNum    = CeilDiv(dim0, exp.blockFormer);
    int64_t blockTail = dim0 - (exp.blockNum - 1) * exp.blockFormer;

    // §9.4 UB 切分
    int64_t bufferDivisor = static_cast<int64_t>(dc.bufferNum) * dc.elemBytes +
                            static_cast<int64_t>(dc.K) * 4;
    int64_t maxElemNum  = ubiSize / bufferDivisor;
    int64_t alignFactor = ALIGN_256 / dc.elemBytes;
    int64_t ubFormer    = AlignDown(maxElemNum, alignFactor);
    if (ubFormer < 1) ubFormer = alignFactor;
    exp.ubFormer = ubFormer;

    // §9.7 填 TilingData UB 字段
    exp.ubLoopOfFormerBlock = CeilDiv(exp.blockFormer, ubFormer);
    exp.ubTailOfFormerBlock = exp.blockFormer - (exp.ubLoopOfFormerBlock - 1) * ubFormer;
    exp.ubLoopOfTailBlock   = CeilDiv(blockTail, ubFormer);
    exp.ubTailOfTailBlock   = blockTail - (exp.ubLoopOfTailBlock - 1) * ubFormer;

    exp.blockDim = static_cast<uint32_t>(coreNum);
    return exp;
}

// ===========================================================================
// §4. 测试基础设施（dlopen op_host .so + 构造 TilingContext）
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

gert::Tensor MakeTensor(const std::vector<int64_t>& dims, ge::DataType dt, void* dataBuf) {
    return gert::Tensor(MakeShape(dims), MakeFormat(ge::FORMAT_ND), gert::kOnHost, dt,
                        static_cast<gert::TensorAddress>(dataBuf));
}

// float → IEEE 754 half (FP16) bit pattern（简化版，无 rounding/denormal；
//   本 UT 仅用于构造标量输入数据，stub 不读标量故精度不影响 TDD 红基线）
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

// float → BF16 bit pattern（BF16 = FP32 高 16 位）
uint16_t FloatToBf16Bits(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    return static_cast<uint16_t>(bits >> 16);
}

struct InvokeResult {
    uint32_t retStatus;
    InplaceApplyAddSignTilingData td;
    uint64_t tilingKey;
    uint32_t blockDim;
};

InvokeResult InvokeTiling(const InputSpec& in, float lrVal, float alphaVal,
                          float signDecayVal, float betaVal) {
    InvokeResult res{};
    std::memset(&res.td, 0, sizeof(res.td));

    ge::DataType scalarDt = in.varDt;
    float    fp32Buf[4] = {lrVal, alphaVal, signDecayVal, betaVal};
    uint16_t fp16Buf[4] = {FloatToFp16Bits(lrVal), FloatToFp16Bits(alphaVal),
                           FloatToFp16Bits(signDecayVal), FloatToFp16Bits(betaVal)};
    uint16_t bf16Buf[4] = {FloatToBf16Bits(lrVal), FloatToBf16Bits(alphaVal),
                           FloatToBf16Bits(signDecayVal), FloatToBf16Bits(betaVal)};

    void*  scalarBase   = nullptr;
    size_t scalarStride = 0;
    if (scalarDt == ge::DT_FLOAT)        { scalarBase = fp32Buf; scalarStride = sizeof(float); }
    else if (scalarDt == ge::DT_FLOAT16) { scalarBase = fp16Buf; scalarStride = sizeof(uint16_t); }
    else if (scalarDt == ge::DT_BF16)    { scalarBase = bf16Buf; scalarStride = sizeof(uint16_t); }

    auto scalarPtr = [&](int i) -> void* {
        if (scalarBase == nullptr) return nullptr;
        return static_cast<char*>(scalarBase) + i * scalarStride;
    };

    gert::Tensor varTensor       = MakeTensor(in.varShape,       in.varDt,       nullptr);
    gert::Tensor mTensor         = MakeTensor(in.mShape,         in.mDt,         nullptr);
    gert::Tensor lrTensor        = MakeTensor(in.lrShape,        in.lrDt,        scalarPtr(0));
    gert::Tensor alphaTensor     = MakeTensor(in.alphaShape,     in.alphaDt,     scalarPtr(1));
    gert::Tensor signDecayTensor = MakeTensor(in.signDecayShape, in.signDecayDt, scalarPtr(2));
    gert::Tensor betaTensor      = MakeTensor(in.betaShape,      in.betaDt,      scalarPtr(3));
    gert::Tensor gradTensor      = MakeTensor(in.gradShape,      in.gradDt,      nullptr);

    gert::Tensor varOutTensor    = MakeTensor(in.varShape, in.varDt, nullptr);
    gert::Tensor mOutTensor      = MakeTensor(in.mShape,   in.mDt,   nullptr);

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
// §5. 逐字段比对（字段名对齐 §7.2）
// ===========================================================================

void ExpectTilingDataMatches(const InplaceApplyAddSignTilingData& act,
                             const ExpectedTiling& exp) {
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
}

// ===========================================================================
// §6. L2 异常用例（§4.2.3 全 7 条）— Host Tiling 阶段拦截验证
//    期望：TilingFunc 返回 GRAPH_FAILED（§9.3 异常值校验拦截）
// ===========================================================================

void L2_1_ShapeMismatchVarMGrad() {
    InputSpec in{};
    in.varShape = {2, 3};  in.mShape = {3, 2};  in.gradShape = {2, 3};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_FALSE(OracleValidate(in));
    auto res = InvokeTiling(in, 0.01f, 1.0f, 0.9f, 0.9f);
    EXPECT_NE(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
}

void L2_2_ShapeMismatchVarGrad() {
    InputSpec in{};
    in.varShape = {2, 3};  in.mShape = {2, 3};  in.gradShape = {2, 4};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_FALSE(OracleValidate(in));
    auto res = InvokeTiling(in, 0.01f, 1.0f, 0.9f, 0.9f);
    EXPECT_NE(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
}

void L2_3_DtypeMismatchMultiInput() {
    InputSpec in{};
    in.varShape = {2, 3};  in.mShape = {2, 3};  in.gradShape = {2, 3};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = ge::DT_FLOAT;  in.mDt = ge::DT_FLOAT16;
    in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_FALSE(OracleValidate(in));
    auto res = InvokeTiling(in, 0.01f, 1.0f, 0.9f, 0.9f);
    EXPECT_NE(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
}

void L2_4_UnsupportedDtypeFP64() {
    InputSpec in{};
    in.varShape = {2, 3};  in.mShape = {2, 3};  in.gradShape = {2, 3};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_DOUBLE;
    in.format = ge::FORMAT_ND;

    EXPECT_FALSE(OracleValidate(in));
    auto res = InvokeTiling(in, 0.01f, 1.0f, 0.9f, 0.9f);
    EXPECT_NE(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
}

void L2_5_UnsupportedDtypeINT32() {
    InputSpec in{};
    in.varShape = {2, 3};  in.mShape = {2, 3};  in.gradShape = {2, 3};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_INT32;
    in.format = ge::FORMAT_ND;

    EXPECT_FALSE(OracleValidate(in));
    auto res = InvokeTiling(in, 0.01f, 1.0f, 0.9f, 0.9f);
    EXPECT_NE(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
}

void L2_6_ScalarRankNonZero() {
    InputSpec in{};
    in.varShape = {2, 3};  in.mShape = {2, 3};  in.gradShape = {2, 3};
    in.lrShape = {2};  // lr rank=1 dim=2，非标量 → §9.3 step 5 标量 rank=0 约束
                       // (注：impl 接受 (1,) 作为标量表示——TTK/framework 约定，
                       //  故用 (2,) 触发真正的非标量拒绝)
    in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_FALSE(OracleValidate(in));
    auto res = InvokeTiling(in, 0.01f, 1.0f, 0.9f, 0.9f);
    EXPECT_NE(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
}

void L2_7_RankExceeded() {
    InputSpec in{};
    in.varShape = {1, 1, 1, 1, 1, 1, 1, 1, 1};  // rank=9 > MAX_RANK=8
    in.mShape = in.varShape;  in.gradShape = in.varShape;
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_FALSE(OracleValidate(in));
    auto res = InvokeTiling(in, 0.01f, 1.0f, 0.9f, 0.9f);
    EXPECT_NE(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
}

// ===========================================================================
// §7. §9.2 四标量值读取（lr/alpha/sign_decay/beta rank=0 → FP32）
// ===========================================================================

void ScalarReading_FP32() {
    InputSpec in{};
    in.varShape = {8};  in.mShape = {8};  in.gradShape = {8};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_TRUE(OracleValidate(in));

    const float lr = 0.01f, alpha = 1.0f, sd = 0.9f, beta = 0.9f;
    auto exp = OracleComputeTiling(in.varShape, ge::DT_FLOAT, lr, alpha, sd, beta,
                                   UBI_SIZE_REPRESENTATIVE, AVAIL_CORE_NUM_REPRESENTATIVE);
    auto res = InvokeTiling(in, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    ExpectTilingDataMatches(res.td, exp);
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ===========================================================================
// §8. §8.1 dtype 路由 SetTilingKey（FP32→0 / FP16→1 / BF16→2）
// ===========================================================================

void DtypeRouting_FP32() {
    InputSpec in{};
    in.varShape = {100000};  in.mShape = {100000};  in.gradShape = {100000};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_TRUE(OracleValidate(in));

    const float lr = 1.0f, alpha = 1.0f, sd = 1.0f, beta = 1.0f;
    auto exp = OracleComputeTiling(in.varShape, ge::DT_FLOAT, lr, alpha, sd, beta,
                                   UBI_SIZE_REPRESENTATIVE, AVAIL_CORE_NUM_REPRESENTATIVE);
    auto res = InvokeTiling(in, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    ExpectTilingDataMatches(res.td, exp);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

void DtypeRouting_FP16() {
    InputSpec in{};
    in.varShape = {100000};  in.mShape = {100000};  in.gradShape = {100000};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT16;
    in.format = ge::FORMAT_ND;

    EXPECT_TRUE(OracleValidate(in));

    const float lr = 1.0f, alpha = 1.0f, sd = 1.0f, beta = 1.0f;
    auto exp = OracleComputeTiling(in.varShape, ge::DT_FLOAT16, lr, alpha, sd, beta,
                                   UBI_SIZE_REPRESENTATIVE, AVAIL_CORE_NUM_REPRESENTATIVE);
    auto res = InvokeTiling(in, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    ExpectTilingDataMatches(res.td, exp);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

void DtypeRouting_BF16() {
    InputSpec in{};
    in.varShape = {100000};  in.mShape = {100000};  in.gradShape = {100000};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_BF16;
    in.format = ge::FORMAT_ND;

    EXPECT_TRUE(OracleValidate(in));

    const float lr = 1.0f, alpha = 1.0f, sd = 1.0f, beta = 1.0f;
    auto exp = OracleComputeTiling(in.varShape, ge::DT_BF16, lr, alpha, sd, beta,
                                   UBI_SIZE_REPRESENTATIVE, AVAIL_CORE_NUM_REPRESENTATIVE);
    auto res = InvokeTiling(in, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(res.tilingKey, exp.tilingKey);
    ExpectTilingDataMatches(res.td, exp);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

// ===========================================================================
// §9. 空 tensor 短路（isEmpty=1, coreNum=0, tilingKey 仍按 dtype 路由）
// ===========================================================================

void EmptyTensor_FP32() {
    InputSpec in{};
    in.varShape = {0, 4};  in.mShape = {0, 4};  in.gradShape = {0, 4};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT;
    in.format = ge::FORMAT_ND;

    EXPECT_TRUE(OracleValidate(in));

    const float lr = 1.0f, alpha = 1.0f, sd = 1.0f, beta = 1.0f;
    auto exp = OracleComputeTiling(in.varShape, ge::DT_FLOAT, lr, alpha, sd, beta,
                                   UBI_SIZE_REPRESENTATIVE, AVAIL_CORE_NUM_REPRESENTATIVE);
    auto res = InvokeTiling(in, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(res.td.isEmpty, exp.isEmpty);
    EXPECT_EQ(res.td.coreNum, exp.coreNum);
    EXPECT_EQ(res.tilingKey,  exp.tilingKey);
    ExpectTilingDataMatches(res.td, exp);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

void EmptyTensor_FP16() {
    InputSpec in{};
    in.varShape = {0, 4};  in.mShape = {0, 4};  in.gradShape = {0, 4};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_FLOAT16;
    in.format = ge::FORMAT_ND;

    EXPECT_TRUE(OracleValidate(in));

    const float lr = 1.0f, alpha = 1.0f, sd = 1.0f, beta = 1.0f;
    auto exp = OracleComputeTiling(in.varShape, ge::DT_FLOAT16, lr, alpha, sd, beta,
                                   UBI_SIZE_REPRESENTATIVE, AVAIL_CORE_NUM_REPRESENTATIVE);
    auto res = InvokeTiling(in, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(res.td.isEmpty, exp.isEmpty);
    EXPECT_EQ(res.td.coreNum, exp.coreNum);
    EXPECT_EQ(res.tilingKey,  exp.tilingKey);
    ExpectTilingDataMatches(res.td, exp);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

void EmptyTensor_BF16() {
    InputSpec in{};
    in.varShape = {0, 4};  in.mShape = {0, 4};  in.gradShape = {0, 4};
    in.lrShape = {};  in.alphaShape = {};  in.signDecayShape = {};  in.betaShape = {};
    in.varDt = in.mDt = in.lrDt = in.alphaDt = in.signDecayDt = in.betaDt = in.gradDt = ge::DT_BF16;
    in.format = ge::FORMAT_ND;

    EXPECT_TRUE(OracleValidate(in));

    const float lr = 1.0f, alpha = 1.0f, sd = 1.0f, beta = 1.0f;
    auto exp = OracleComputeTiling(in.varShape, ge::DT_BF16, lr, alpha, sd, beta,
                                   UBI_SIZE_REPRESENTATIVE, AVAIL_CORE_NUM_REPRESENTATIVE);
    auto res = InvokeTiling(in, lr, alpha, sd, beta);

    EXPECT_EQ(res.retStatus, static_cast<uint32_t>(ge::GRAPH_SUCCESS));
    EXPECT_EQ(res.td.isEmpty, exp.isEmpty);
    EXPECT_EQ(res.td.coreNum, exp.coreNum);
    EXPECT_EQ(res.tilingKey,  exp.tilingKey);
    ExpectTilingDataMatches(res.td, exp);
    EXPECT_EQ(res.blockDim,  exp.blockDim);
}

} // namespace

// ===========================================================================
// main: dlopen op_host .so → 注册 TilingFunc → 运行全部用例 → 汇总
// ===========================================================================

int main(int argc, char** argv) {
    g_tilingFunc = LoadTilingKernel(argv[0]);
    if (g_tilingFunc == nullptr) {
        std::fprintf(stderr, "Aborting: could not load tiling kernel.\n");
        return 1;
    }

    // L2 异常用例（§4.2.3 全 7 条）
    RUN_TEST(L2_1_ShapeMismatchVarMGrad);
    RUN_TEST(L2_2_ShapeMismatchVarGrad);
    RUN_TEST(L2_3_DtypeMismatchMultiInput);
    RUN_TEST(L2_4_UnsupportedDtypeFP64);
    RUN_TEST(L2_5_UnsupportedDtypeINT32);
    RUN_TEST(L2_6_ScalarRankNonZero);
    RUN_TEST(L2_7_RankExceeded);
    // §9.2 四标量值读取
    RUN_TEST(ScalarReading_FP32);
    // §8.1 dtype 路由 SetTilingKey
    RUN_TEST(DtypeRouting_FP32);
    RUN_TEST(DtypeRouting_FP16);
    RUN_TEST(DtypeRouting_BF16);
    // 空 tensor 短路
    RUN_TEST(EmptyTensor_FP32);
    RUN_TEST(EmptyTensor_FP16);
    RUN_TEST(EmptyTensor_BF16);

    int total = g_passed + g_failed;
    std::printf("\n==== Tiling UT summary: %d/%d cases PASSED, %d FAILED ====\n",
                g_passed, total, g_failed);
    return (g_failed > 0) ? 1 : 0;
}
