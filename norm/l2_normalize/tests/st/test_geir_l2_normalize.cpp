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
 * \file test_geir_l2_normalize.cpp
 * \brief L2Normalize ST 测试入口（GE IR 构图 + registry invoke）。
 *
 * 本算子无 aclnn 接口（REQUIREMENTS §5），唯一调用方式为 GE IR 构图（REG_OP(L2Normalize)）
 * 后经 registry invoke 执行 —— 测试入口形态对齐同族 l2_normalize_grad 与
 * ascendc-registry-invoke-template 的 GEIR 调用样例，不是 aclnn 两段式。
 *
 * 模式：
 *   Mock（-DUSE_MOCK，bash run.sh --mock）：无 NPU/CANN 依赖，验证测试框架全流程——
 *     [1] CPU Golden 正确性自测（解析用手例 + fp16 转换锚点/往返）
 *     [2] 独立参考实现对拍（tests/assets/golden.py numpy FP64 生成的 fixture，20 条 fp16 迭代一子集）
 *     [3] 比较器健全性（混合容差双门槛的通过/拒绝正负向验证）
 *     [4] Mock 管线演练（30 条 L0：确定性 PRNG 输入 → FP64 golden → 输出 dtype 量化 → 混合容差比对）
 *   Real（默认，bash run.sh）：GE IR 构图 → ge::Session::RunGraph（registry invoke）→
 *     输出与 CPU FP64 golden 混合容差比对。需算子包已部署 + NPU 可用。
 *
 * Golden 红线（spec.yaml math_semantics / TEST.md §6.2，canndev 公式）：
 *     y = x / sqrt(max(sum_axis(x^2, keepdims), eps))    ★ 先 max 后 sqrt（eps 在 sqrt 内部）
 *     axis=[] 不归约（s = x^2）；负轴按 rank 转正；多轴 keepdims 后内部广播回 x.shape；
 *     严禁 PyTorch F.normalize 式 x/max(sqrt(Σx²),eps)（eps 在 sqrt 外部，语义不同）。
 *     FP64 计算，不复刻被测 Kernel 低精度误差；golden 保留 FP64（精度比对域）。
 *
 * 精度验收（spec.yaml numerical_tolerance.per_dtype 真值源）：
 *     逐元素 |actual - golden| <= atol + rtol * |golden|
 *     且 matched_ratio >= 0.99 且 max_abs_error <= max_abs_error_limit（双门槛）
 *       float16: rtol = atol = 2^-9 = 0.001953125,            limit = 0.1
 *       float32: rtol = 2^-10 = 0.0009765625, atol = 2^-16 = 0.0000152587890625, limit = 0.01
 *
 * 用例来源（真值源 CSV）：tests/st/testcases/l2_normalize_l0_test_cases.csv（30 条 L0，
 * 全部 is_enabled=1；迭代一执行子集 = 其中 20 条 float16，见 L0_CASES.md）。
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifndef USE_MOCK
#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph.h"
#include "graph/error_codes.h"
#include "l2_normalize_proto.h" // 算子自带 REG_OP（与内置基线逐 token 一致，含共存 guard）
#include "tensor.h"
#include "types.h"

using namespace ge; // GE IR 构图 API（op::Data / op::L2Normalize / Graph / Session 等）
#endif

// ============================================================================
// 基础宏 / 日志
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

static std::string FmtG(double v)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", v);
    return std::string(buf);
}

// ============================================================================
// fp16 转换（IEEE 754 binary16，round-to-nearest-even）
// ============================================================================
// 自带实现保证可移植与确定性；TestGoldenCorrectness 中以已知锚点 + 全量有限位型往返
// 自检（并在编译器支持 _Float16 时与编译器内建转换交叉验证）。

static uint16_t DoubleToFp16Bits(double d)
{
    uint64_t bits;
    std::memcpy(&bits, &d, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000ULL);
    const int32_t expF = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    const uint64_t frac = bits & 0xFFFFFFFFFFFFFULL;

    if (expF == 0x7FF) {                                    // Inf / NaN
        return frac ? static_cast<uint16_t>(sign | 0x7E00U) // 静默 NaN
                      :
                      static_cast<uint16_t>(sign | 0x7C00U);
    }
    const int32_t e2 = expF - 1023; // double 指数（2 的幂次）
    int32_t eH = e2 + 15;           // fp16 指数字段目标值
    if (eH >= 0x1F) {               // 上溢 → Inf（保留符号）
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (eH <= 0) {      // 次正常（含趋零舍入）
        if (e2 < -25) { // 小于最小次正常的一半 → 0
            return sign;
        }
        const uint64_t mant = (1ULL << 52) | frac; // 53 位尾数
        const int32_t shift = 28 - e2;             // e2∈[-25,-15] → shift∈[43,53]
        uint32_t m;
        if (shift <= 52) {
            const uint64_t half = 1ULL << (shift - 1);
            const uint64_t rem = mant & ((half << 1) - 1);
            m = static_cast<uint32_t>(mant >> shift);
            if (rem > half || (rem == half && (m & 1U))) {
                ++m; // round-to-nearest-even
            }
        } else { // shift == 53：仅当超过一半时进位到最小次正常
            m = (mant > (1ULL << 52)) ? 1U : 0U;
        }
        if (m == 0x400U) { // 次正常空间进位到最小正常数
            return static_cast<uint16_t>(sign | 0x0400U);
        }
        return static_cast<uint16_t>(sign | m);
    }
    // 正常数：尾数 52→10 位舍入
    uint32_t m10 = static_cast<uint32_t>(frac >> 42);
    const uint64_t half = 1ULL << 41;
    const uint64_t rem = frac & ((half << 1) - 1);
    if (rem > half || (rem == half && (m10 & 1U))) {
        ++m10;
    }
    if (m10 == 0x400U) { // 尾数进位
        m10 = 0;
        ++eH;
        if (eH >= 0x1F) {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(eH) << 10) | m10);
}

static double Fp16BitsToDouble(uint16_t h)
{
    const uint64_t sign = (h & 0x8000U) ? 0x8000000000000000ULL : 0ULL;
    const uint32_t e = (h >> 10) & 0x1FU;
    const uint32_t f = h & 0x3FFU;
    uint64_t bits;
    if (e == 0) {
        if (f == 0) {
            bits = sign; // ±0
        } else {         // 次正常：f * 2^-24，归一化到 double
            uint32_t m = f;
            int32_t shift = 0;
            while ((m & 0x400U) == 0) {
                m <<= 1;
                ++shift;
            }
            const int32_t expD = -14 - shift + 1023;
            bits = sign | (static_cast<uint64_t>(expD) << 52) | (static_cast<uint64_t>(m & 0x3FFU) << 42);
        }
    } else if (e == 0x1F) {
        bits = sign | 0x7FF0000000000000ULL | (f ? (1ULL << 51) : 0ULL); // Inf / NaN
    } else {
        bits = sign | (static_cast<uint64_t>(e - 15 + 1023) << 52) | (static_cast<uint64_t>(f) << 42);
    }
    double d;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

// ============================================================================
// 确定性 PRNG（xorshift64*，输入生成；Real 模式与 Mock 管线共用同一份输入）
// ============================================================================
struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t Next()
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    double Uniform01()
    { // 53 位分辨率
        return static_cast<double>(Next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

static uint64_t SeedFromName(const std::string& name)
{
    // FNV-1a 64（与 Python 侧 sha256 派生种子不同源也无妨：fixture 用例输入以 bin 文件为准，
    // C++ 自生成输入只需本程序内确定即可）
    uint64_t h = 0xCBF29CE484222325ULL;
    for (char ch : name) {
        h ^= static_cast<uint64_t>(static_cast<unsigned char>(ch));
        h *= 0x100000001B3ULL;
    }
    return h ^ 0x9E3779B97F4A7C15ULL;
}

// ============================================================================
// 精度容差（spec numerical_tolerance.per_dtype 真值源）
// ============================================================================
struct Tol {
    double rtol;
    double atol;
    double matchedRatioReq;
    double maxAbsLimit;
};

static const Tol kTolFp16 = {0.001953125, 0.001953125, 0.99, 0.1};
static const Tol kTolFp32 = {0.0009765625, 0.0000152587890625, 0.99, 0.01};

static Tol TolOf(bool isFp16) { return isFp16 ? kTolFp16 : kTolFp32; }

// ============================================================================
// L0 用例表（真值源：tests/st/testcases/l2_normalize_l0_test_cases.csv，30 条全部启用）
// ============================================================================
enum class DType { FP16, FP32 };

struct L0Case {
    const char* name;
    DType dtype;
    int32_t rank;
    int64_t shape[8];
    int32_t axisCount; // 0 = 空 axis（属性省略或显式 []，均不归约）
    int64_t axis[8];   // 原始轴值（可为负）；用例均无重复轴（spec 公开契约）
    double eps;        // 已解析默认值（属性省略 → 1e-4）
    double rangeLo, rangeHi;
    const char* branch; // TilingKey 分支（CSV remark 留痕，典型 UB 口径推断）
    bool iter1;         // 迭代一执行子集（float16 L0）
};

static const std::vector<L0Case>& GetL0Cases()
{
    static const std::vector<L0Case> kCases = {
        // ---------------- 脚本基线 15 条（auto_bc 分支直通） ----------------
        {"l2_normalize_L0_001",
         DType::FP16,
         1,
         {5},
         1,
         {0},
         0.0009428311949264,
         -0.001,
         0,
         "7000 AR_FULLLOAD R=5",
         true},
        {"l2_normalize_L0_002",
         DType::FP32,
         4,
         {9267, 2, 2, 9},
         0,
         {},
         1e-4,
         -1,
         -0.01,
         "1000 ELEWISE axis-empty (attrs omitted)",
         false},
        {"l2_normalize_L0_003",
         DType::FP16,
         2,
         {16, 21},
         1,
         {0},
         0.0792695811887929,
         1,
         2,
         "7020 ARA_STRIDED R=16,C=24,rChunk=16,fullload",
         true},
        {"l2_normalize_L0_004",
         DType::FP16,
         3,
         {1, 12, 2},
         1,
         {0},
         0.0001,
         -0.01,
         0.01,
         "7020 ARA_STRIDED R=1,C=24,rChunk=1,fullload",
         true},
        {"l2_normalize_L0_005",
         DType::FP16,
         5,
         {27, 352, 4, 2, 8},
         1,
         {-1},
         0.8150320557548275,
         10,
         1000,
         "7000 AR_FULLLOAD R=8",
         true},
        {"l2_normalize_L0_006",
         DType::FP16,
         7,
         {13, 7, 11, 35, 1, 1, 4},
         1,
         {-1},
         0.0587170181741489,
         2,
         10,
         "7000 AR_FULLLOAD R=4",
         true},
        {"l2_normalize_L0_007",
         DType::FP16,
         8,
         {3, 2943, 4, 1, 4, 2, 2, 3},
         1,
         {-1},
         0.0004145912183284,
         -2,
         -1,
         "7000 AR_FULLLOAD R=3",
         true},
        {"l2_normalize_L0_008",
         DType::FP32,
         6,
         {1, 1, 1, 1, 1, 6},
         1,
         {0},
         0.0001,
         -10,
         -2,
         "7020 ARA_STRIDED R=1,C=8,rChunk=1,fullload",
         false},
        {"l2_normalize_L0_009",
         DType::FP16,
         1,
         {125726},
         1,
         {-1},
         0.0093325340071764,
         0.01,
         1,
         "7010 AR_SPLIT_D R=125726>thr20117",
         true},
        {"l2_normalize_L0_010",
         DType::FP16,
         1,
         {5507199},
         1,
         {-1},
         0.0921045610583052,
         -100,
         100,
         "7010 AR_SPLIT_D R=5507199>thr20117",
         true},
        {"l2_normalize_L0_011",
         DType::FP16,
         2,
         {1, 444},
         1,
         {0},
         0.0001,
         -1,
         1,
         "7020 ARA_STRIDED R=1,C=448,rChunk=1,fullload",
         true},
        {"l2_normalize_L0_012",
         DType::FP16,
         3,
         {7852, 8, 55},
         1,
         {0},
         0.0002206046740674,
         -0.01,
         -0.001,
         "7020 ARA_STRIDED R=7852,C=440,rChunk=45,rowsplit",
         true},
        {"l2_normalize_L0_013", DType::FP16, 3, {1, 1, 11}, 1, {-1}, 0.0001, -1000, -10, "7000 AR_FULLLOAD R=11", true},
        {"l2_normalize_L0_014",
         DType::FP16,
         3,
         {1, 1, 3},
         1,
         {0},
         0.0004552470630871,
         0,
         0,
         "7020 ARA_STRIDED R=1,C=8,rChunk=1,fullload (all-zero input)",
         true},
        {"l2_normalize_L0_015",
         DType::FP16,
         3,
         {1069, 3, 17},
         1,
         {-1},
         0.0009680551748704,
         0.001,
         0.01,
         "7000 AR_FULLLOAD R=17",
         true},
        // ---------------- 规格分支直通 15 条（tk_*） ----------------
        {"l2_normalize_L0_tk_elewise_default_4096",
         DType::FP16,
         1,
         {4096},
         0,
         {},
         1e-4,
         -1,
         1,
         "1000 ELEWISE default-attrs axis={}/eps=1e-4; PLAN probe1 shape",
         true},
        {"l2_normalize_L0_tk_elewise_empty_2x3",
         DType::FP16,
         2,
         {2, 3},
         0,
         {},
         1e-4,
         -1,
         1,
         "1000 ELEWISE explicit empty axis; spec bc1 shape",
         true},
        {"l2_normalize_L0_tk_elewise_4096_fp32",
         DType::FP32,
         1,
         {4096},
         0,
         {},
         1e-4,
         -1,
         1,
         "1000 ELEWISE fp32 axis-empty",
         false},
        {"l2_normalize_L0_tk_ar_full_128x768",
         DType::FP16,
         2,
         {128, 768},
         1,
         {-1},
         1e-4,
         -1,
         1,
         "7000 AR_FULLLOAD R=768; PLAN iter1 mainline",
         true},
        {"l2_normalize_L0_tk_ar_full_128x768_fp32",
         DType::FP32,
         2,
         {128, 768},
         1,
         {-1},
         1e-4,
         -1,
         1,
         "7000 AR_FULLLOAD fp32 R=768; mainline fp32",
         false},
        {"l2_normalize_L0_tk_ar_full_2048x256",
         DType::FP32,
         2,
         {2048, 256},
         1,
         {1},
         1e-4,
         -1,
         1,
         "7000 AR_FULLLOAD fp32 R=256; multi-core+tail",
         false},
        {"l2_normalize_L0_tk_ar_split_8x65536",
         DType::FP16,
         2,
         {8, 65536},
         1,
         {1},
         1e-4,
         -1,
         1,
         "7010 AR_SPLIT_D R=65536>thr20117; PLAN probe2 large-D",
         true},
        {"l2_normalize_L0_tk_ar_split_8x65536_fp32",
         DType::FP32,
         2,
         {8, 65536},
         1,
         {1},
         1e-4,
         -1,
         1,
         "7010 AR_SPLIT_D fp32 R=65536>thr12070; large-D fp32",
         false},
        {"l2_normalize_L0_tk_ara_4x64x128",
         DType::FP16,
         3,
         {4, 64, 128},
         1,
         {1},
         1e-4,
         -1,
         1,
         "7020 ARA_STRIDED R=64,C=128,rChunk=64,fullload; PLAN probe3 shape",
         true},
        {"l2_normalize_L0_tk_ara_4x64x128_fp32",
         DType::FP32,
         3,
         {4, 64, 128},
         1,
         {1},
         1e-4,
         -1,
         1,
         "7020 ARA_STRIDED fp32 R=64,C=128,rChunk=64,fullload",
         false},
        {"l2_normalize_L0_tk_mseg_2x3x4_ax02",
         DType::FP16,
         3,
         {2, 3, 4},
         2,
         {0, 2},
         1e-4,
         -1,
         1,
         "7030 MULTI_SEG seg=2; PLAN probe4 / spec bc4 shape",
         true},
        {"l2_normalize_L0_tk_mseg_2x3x4_ax02_fp32",
         DType::FP32,
         3,
         {2, 3, 4},
         2,
         {0, 2},
         1e-4,
         -1,
         1,
         "7030 MULTI_SEG fp32 seg=2; multi-seg fp32",
         false},
        {"l2_normalize_L0_tk_canndev_1x16x32_ax01",
         DType::FP32,
         3,
         {1, 16, 32},
         2,
         {0, 1},
         1e-4,
         -1,
         1,
         "7020 ARA_STRIDED fp32 R=16,C=32; canndev ST baseline form",
         false},
        {"l2_normalize_L0_tk_canndev_16x16_ax1",
         DType::FP32,
         2,
         {16, 16},
         1,
         {1},
         1e-4,
         -1,
         1,
         "7000 AR_FULLLOAD fp32 R=16; canndev ST baseline form",
         false},
        {"l2_normalize_L0_tk_ar_full_16x16_neg1",
         DType::FP16,
         2,
         {16, 16},
         1,
         {-1},
         1e-4,
         -1,
         1,
         "7000 AR_FULLLOAD fp16 R=16; negative-axis fullload",
         true},
    };
    return kCases;
}

static int64_t NumelOf(const L0Case& c)
{
    int64_t n = 1;
    for (int32_t d = 0; d < c.rank; ++d) {
        n *= c.shape[d];
    }
    return n;
}

static int ElemSizeOf(DType t) { return t == DType::FP16 ? 2 : 4; }

// ============================================================================
// CPU Golden：FP64 canndev 公式（spec math_semantics.formula 直译）
// ============================================================================
//   axes = 负轴转正后的集合；空 → 不归约（s = x²）
//   s    = Σ_axis x²（keepdims）
//   den  = sqrt(max(s, eps))        ★ 先 max 后 sqrt
//   y    = x / den（分母 keepdims 广播回 x.shape）
// 说明：输出保留 FP64（精度比对域）；被测算子负责输出侧 cast 回输入 dtype
// （y.dtype = x.dtype 由 Real 模式结构断言覆盖）。
static void ComputeGoldenL2Norm(const double* x, int32_t rank, const int64_t* shape, int32_t axisCount,
                                const int64_t* axisIn, double eps, double* y)
{
    int64_t numel = 1;
    for (int32_t d = 0; d < rank; ++d) {
        numel *= shape[d];
    }

    bool isReduce[8] = {false};
    for (int32_t i = 0; i < axisCount; ++i) {
        int64_t a = axisIn[i];
        if (a < 0) {
            a += rank; // 负轴按 rank 转正
        }
        isReduce[static_cast<int32_t>(a)] = true;
    }

    if (axisCount == 0) {
        // 空 axis：逐元素路径（s = x²），禁止隐式替换为全轴归约/默认轴 1
        for (int64_t i = 0; i < numel; ++i) {
            const double s = x[i] * x[i];
            y[i] = x[i] / std::sqrt(std::max(s, eps));
        }
        return;
    }

    // keepdims 分母空间（归约维压成 1）
    int64_t denShape[8];
    int64_t denSize = 1;
    for (int32_t d = 0; d < rank; ++d) {
        denShape[d] = isReduce[d] ? 1 : shape[d];
        denSize *= denShape[d];
    }
    std::vector<double> den(denSize);

    // row-major 步长（stride[d] = Π_{k>d} shape[k]）
    int64_t stride[8];
    int64_t kStride[8];
    stride[rank - 1] = 1;
    kStride[rank - 1] = 1;
    for (int32_t d = rank - 2; d >= 0; --d) {
        stride[d] = stride[d + 1] * shape[d + 1];
        kStride[d] = kStride[d + 1] * denShape[d + 1];
    }

    // 第一遍：按 keepdims 空间累加平方和
    for (int64_t i = 0; i < numel; ++i) {
        int64_t rem = i;
        int64_t kIdx = 0;
        for (int32_t d = 0; d < rank; ++d) {
            const int64_t coord = rem / stride[d];
            rem %= stride[d];
            if (!isReduce[d]) {
                kIdx += coord * kStride[d];
            }
        }
        den[kIdx] += x[i] * x[i];
    }
    // 分母：先 max(eps) 后 sqrt（红线顺序）
    for (int64_t k = 0; k < denSize; ++k) {
        den[k] = std::sqrt(std::max(den[k], eps));
    }
    // 第二遍：除法（分母广播）
    for (int64_t i = 0; i < numel; ++i) {
        int64_t rem = i;
        int64_t kIdx = 0;
        for (int32_t d = 0; d < rank; ++d) {
            const int64_t coord = rem / stride[d];
            rem %= stride[d];
            if (!isReduce[d]) {
                kIdx += coord * kStride[d];
            }
        }
        y[i] = x[i] / den[kIdx];
    }
}

static void ComputeGoldenForCase(const L0Case& c, const double* x, double* y)
{
    ComputeGoldenL2Norm(x, c.rank, c.shape, c.axisCount, c.axis, c.eps, y);
}

// ============================================================================
// 混合容差比对（spec numerical_tolerance：逐元素公式 + matched_ratio/max_abs 双门槛）
// ============================================================================
struct CompareReport {
    bool pass;
    int64_t matched;
    int64_t total;
    double matchedRatio;
    double maxAbsErr;
};

static CompareReport CompareWithTolerance(const double* actual, const double* golden, int64_t n, const Tol& tol)
{
    CompareReport r{true, 0, n, 0.0, 0.0};
    if (n == 0) {
        r.matchedRatio = 1.0;
        return r;
    }
    for (int64_t i = 0; i < n; ++i) {
        const double g = golden[i];
        const double a = actual[i];
        const double absErr = std::fabs(a - g);
        if (absErr > r.maxAbsErr) {
            r.maxAbsErr = absErr;
        }
        if (absErr <= tol.atol + tol.rtol * std::fabs(g)) {
            ++r.matched;
        }
    }
    r.matchedRatio = static_cast<double>(r.matched) / static_cast<double>(n);
    r.pass = (r.matchedRatio >= tol.matchedRatioReq) && (r.maxAbsErr <= tol.maxAbsLimit);
    return r;
}

// ============================================================================
// 输入数据生成 / dtype 量化（Mock 管线与 Real 模式共用，确定性可复现）
// ============================================================================
struct CaseData {
    std::vector<double> x;      // 量化后输入值（设备所见），double 域
    std::vector<uint8_t> xbits; // 输入比特（小端：fp16=2B/elt，fp32=4B/elt）
};

static CaseData GenerateCaseData(const L0Case& c)
{
    CaseData d;
    const int64_t n = NumelOf(c);
    d.x.resize(static_cast<size_t>(n));
    d.xbits.resize(static_cast<size_t>(n) * ElemSizeOf(c.dtype));
    XorShift64 rng(SeedFromName(c.name));
    for (int64_t i = 0; i < n; ++i) {
        double v = c.rangeLo + (c.rangeHi - c.rangeLo) * rng.Uniform01();
        if (c.dtype == DType::FP16) {
            const uint16_t h = DoubleToFp16Bits(v);
            std::memcpy(&d.xbits[static_cast<size_t>(i) * 2], &h, 2);
            d.x[static_cast<size_t>(i)] = Fp16BitsToDouble(h);
        } else {
            const float f = static_cast<float>(v);
            std::memcpy(&d.xbits[static_cast<size_t>(i) * 4], &f, 4);
            d.x[static_cast<size_t>(i)] = static_cast<double>(f);
        }
    }
    return d;
}

// golden → 输出 dtype 量化 → double（模拟被测算子的输出侧 cast，用于 Mock 管线）
static std::vector<double> QuantizeAsOutput(DType t, const std::vector<double>& g)
{
    std::vector<double> out(g.size());
    for (size_t i = 0; i < g.size(); ++i) {
        out[i] = (t == DType::FP16) ? Fp16BitsToDouble(DoubleToFp16Bits(g[i])) :
                                      static_cast<double>(static_cast<float>(g[i]));
    }
    return out;
}

// ============================================================================
// [1] CPU Golden 正确性自测（解析用手例，手算期望值）
// ============================================================================
static bool ExpectNear(double actual, double expected, double relTol, const char* what)
{
    const double diff = std::fabs(actual - expected);
    const double scale = std::max(1.0, std::fabs(expected));
    const bool ok = diff <= relTol * scale;
    LOG_PRINT("  [%s] %s: actual=%.17g expected=%.17g", ok ? "PASS" : "FAIL", what, actual, expected);
    return ok;
}

static bool TestGoldenCorrectness()
{
    LOG_PRINT("");
    LOG_PRINT("------------------------------------------------------------");
    LOG_PRINT("[1] CPU Golden 正确性自测（FP64 canndev 公式，解析用手例）");
    LOG_PRINT("------------------------------------------------------------");
    bool all = true;

    // (1) 基础归约：x=[3,4], axis=[0], eps=1e-12 → Σx²=25, y=[0.6,0.8]
    {
        const double x[] = {3.0, 4.0};
        double y[2];
        const int64_t shape[] = {2};
        const int64_t axis[] = {0};
        ComputeGoldenL2Norm(x, 1, shape, 1, axis, 1e-12, y);
        LOG_PRINT("  (1) 基础单轴归约 [3,4]x[0]");
        all = ExpectNear(y[0], 0.6, 1e-15, "y[0]=3/5") && all;
        all = ExpectNear(y[1], 0.8, 1e-15, "y[1]=4/5") && all;
    }

    // (2) 空 axis 逐元素路径：x=[2,-3,0], axis=[], eps=1e-4 → s=x², y=[1,-1,0]
    {
        const double x[] = {2.0, -3.0, 0.0};
        double y[3];
        const int64_t shape[] = {3};
        ComputeGoldenL2Norm(x, 1, shape, 0, nullptr, 1e-4, y);
        LOG_PRINT("  (2) 空 axis 不归约（s=x²） [2,-3,0]x[]");
        all = ExpectNear(y[0], 1.0, 1e-15, "y[0]=2/sqrt(4)") && all;
        all = ExpectNear(y[1], -1.0, 1e-15, "y[1]=-3/sqrt(9)") && all;
        all = ExpectNear(y[2], 0.0, 1e-15, "y[2]=0/sqrt(eps)") && all;
    }

    // (3) eps 位置红线（canndev vs PyTorch 判别式）：
    //     x=[0.001,0], axis=[], eps=1e-4 → canndev: 0.001/sqrt(max(1e-6,1e-4)) = 0.1
    //     PyTorch F.normalize: 0.001/max(sqrt(1e-6),1e-4) = 1.0（严禁混用）
    {
        const double x[] = {0.001, 0.0};
        double y[2];
        const int64_t shape[] = {2};
        ComputeGoldenL2Norm(x, 1, shape, 0, nullptr, 1e-4, y);
        LOG_PRINT("  (3) eps 位于 sqrt 内部（先 max 后 sqrt） [0.001,0]x[], eps=1e-4");
        all = ExpectNear(y[0], 0.1, 1e-12, "y[0]=0.001/sqrt(1e-4)") && all;
        all = ExpectNear(y[1], 0.0, 1e-15, "y[1]=0") && all;
    }

    // (4) 负轴按 rank 转正：axis=[-1] ≡ axis=[2]、axis=[-3] ≡ axis=[0]（bitwise 一致）
    {
        const int64_t shape[] = {2, 3, 4};
        double x[24], y1[24], y2[24];
        XorShift64 rng(0x1234ABCD);
        for (int i = 0; i < 24; ++i) {
            x[i] = -1.0 + 2.0 * rng.Uniform01();
        }
        const int64_t axNeg1[] = {-1};
        const int64_t axPos2[] = {2};
        const int64_t axNeg3[] = {-3};
        const int64_t axPos0[] = {0};
        ComputeGoldenL2Norm(x, 3, shape, 1, axNeg1, 1e-4, y1);
        ComputeGoldenL2Norm(x, 3, shape, 1, axPos2, 1e-4, y2);
        bool same = std::memcmp(y1, y2, sizeof(y1)) == 0;
        LOG_PRINT("  (4a) 负轴转正 axis=[-1] == axis=[2]（24 元素 bitwise）");
        LOG_PRINT("  [%s] %s", same ? "PASS" : "FAIL", same ? "逐元素一致" : "存在不一致元素");
        all = all && same;
        ComputeGoldenL2Norm(x, 3, shape, 1, axNeg3, 1e-4, y1);
        ComputeGoldenL2Norm(x, 3, shape, 1, axPos0, 1e-4, y2);
        same = std::memcmp(y1, y2, sizeof(y1)) == 0;
        LOG_PRINT("  (4b) 负轴转正 axis=[-3] == axis=[0]（24 元素 bitwise）");
        LOG_PRINT("  [%s] %s", same ? "PASS" : "FAIL", same ? "逐元素一致" : "存在不一致元素");
        all = all && same;
    }

    // (5) 多轴 keepdims + 内部广播：x=(2,2,2) 值 1..8, axis=[0,2]
    //     keep d1=0: Σx²=1+4+25+36=66 → y=x/sqrt(66)；keep d1=1: 9+16+49+64=138 → y=x/sqrt(138)
    {
        const double x[] = {1, 2, 3, 4, 5, 6, 7, 8};
        double y[8];
        const int64_t shape[] = {2, 2, 2};
        const int64_t axis[] = {0, 2};
        ComputeGoldenL2Norm(x, 3, shape, 2, axis, 1e-4, y);
        LOG_PRINT("  (5) 多轴归约 keepdims 广播 (2,2,2)x[0,2]");
        all = ExpectNear(y[0], 1.0 / std::sqrt(66.0), 1e-15, "y[000]=1/sqrt(66)") && all;
        all = ExpectNear(y[1], 2.0 / std::sqrt(66.0), 1e-15, "y[001]=2/sqrt(66)") && all;
        all = ExpectNear(y[2], 3.0 / std::sqrt(138.0), 1e-15, "y[010]=3/sqrt(138)") && all;
        all = ExpectNear(y[3], 4.0 / std::sqrt(138.0), 1e-15, "y[011]=4/sqrt(138)") && all;
        all = ExpectNear(y[4], 5.0 / std::sqrt(66.0), 1e-15, "y[100]=5/sqrt(66)") && all;
        all = ExpectNear(y[7], 8.0 / std::sqrt(138.0), 1e-15, "y[111]=8/sqrt(138)") && all;
    }

    // (6) eps > 平方和（下限生效）与 eps=0（无值域拦截，bc5/bc6 语义）
    {
        const double x[] = {0.01, 0.02};
        double y[2];
        const int64_t shape[] = {2};
        const int64_t axis[] = {0};
        ComputeGoldenL2Norm(x, 1, shape, 1, axis, 1.0, y); // max(0.0005,1.0)=1.0 → y=x
        LOG_PRINT("  (6a) eps 下限生效 [0.01,0.02]x[0], eps=1.0 → den=1");
        all = ExpectNear(y[0], 0.01, 1e-15, "y[0]=0.01") && all;
        all = ExpectNear(y[1], 0.02, 1e-15, "y[1]=0.02") && all;
        const double x2[] = {3.0, 4.0};
        ComputeGoldenL2Norm(x2, 1, shape, 1, axis, 0.0, y); // max(25,0)=25 → 同 (1)
        LOG_PRINT("  (6b) eps=0 非零和（不施加 eps>0 校验） [3,4]x[0], eps=0");
        all = ExpectNear(y[0], 0.6, 1e-15, "y[0]=3/5") && all;
        all = ExpectNear(y[1], 0.8, 1e-15, "y[1]=4/5") && all;
    }

    // (7) 全零输入 + 正 eps（xt1 语义）：输出全零
    {
        const double x[] = {0.0, 0.0, 0.0};
        double y[3];
        const int64_t shape[] = {3};
        const int64_t axis[] = {0};
        ComputeGoldenL2Norm(x, 1, shape, 1, axis, 1e-4, y);
        LOG_PRINT("  (7) 全零输入 + eps=1e-4 → 输出全零（den=sqrt(eps)）");
        all = ExpectNear(y[0], 0.0, 1e-15, "y[0]") && all;
        all = ExpectNear(y[2], 0.0, 1e-15, "y[2]") && all;
    }

    // (8) fp16 转换锚点（golden 输入侧/输出侧量化的基础）
    {
        LOG_PRINT("  (8) fp16 转换锚点（IEEE754 binary16, RNE）");
        struct Anchor {
            uint16_t bits;
            double val;
        };
        const Anchor anchors[] = {
            {0x0000, 0.0},
            {0x3C00, 1.0},
            {0x4000, 2.0},
            {0x3800, 0.5},
            {0xC000, -2.0},
            {0x7BFF, 65504.0},
            {0x0400, 6.103515625e-05},
            {0x0001, 5.9604644775390625e-08},
            {0x03FF, 6.0975551605224609e-05},
            {0x7C00, std::numeric_limits<double>::infinity()},
        };
        for (const auto& a : anchors) {
            const double dec = Fp16BitsToDouble(a.bits);
            bool ok = (std::isinf(a.val) && std::isinf(dec)) ||
                      (std::fabs(dec - a.val) <= 1e-18 * std::max(1.0, std::fabs(a.val)));
            LOG_PRINT("  [%s] decode(0x%04X) = %.17g (期望 %.17g)", ok ? "PASS" : "FAIL", a.bits, dec, a.val);
            all = all && ok;
        }
        const uint16_t h60000 = DoubleToFp16Bits(60000.0);
        all = ExpectNear(Fp16BitsToDouble(h60000), 60000.0, 0.0, "encode/decode(60000) 【fp16 上溢边界 xt2 依赖】") &&
              all;
        all = ExpectNear(Fp16BitsToDouble(DoubleToFp16Bits(0.1)), 0.0999755859375, 0.0,
                         "encode/decode(0.1) 最近可表示值") &&
              all;
    }

    // (9) fp16 全量有限位型往返：decode → encode 还原同一位型（0x0000..0x7BFF，含符号）
    {
        LOG_PRINT("  (9) fp16 全量有限位型往返（%d 个位型 x 正负）", 0x7C00);
        int64_t bad = 0;
        for (uint32_t h = 0; h <= 0x7BFFU; ++h) {
            const uint16_t pos = static_cast<uint16_t>(h);
            const uint16_t neg = static_cast<uint16_t>(h | 0x8000U);
            if (DoubleToFp16Bits(Fp16BitsToDouble(pos)) != pos) {
                ++bad;
            }
            if (DoubleToFp16Bits(Fp16BitsToDouble(neg)) != neg) {
                ++bad;
            }
        }
        const bool ok = bad == 0;
        LOG_PRINT("  [%s] 往返不一致位型数 = %lld（期望 0）", ok ? "PASS" : "FAIL", static_cast<long long>(bad));
        all = all && ok;
    }

#ifdef __FLT16_MAX__
    // (10) 与编译器内建 _Float16 转换交叉验证（额外一致性证据）
    {
        LOG_PRINT("  (10) 与编译器内建 _Float16 转换交叉验证");
        int64_t bad = 0;
        int64_t checked = 0;
        for (uint32_t h = 0; h <= 0x7BFFU; h += 97) { // 抽样步进，覆盖指数/尾数区间
            const uint16_t pos = static_cast<uint16_t>(h);
            const uint16_t neg = static_cast<uint16_t>(h | 0x8000U);
            const double minePos = Fp16BitsToDouble(pos);
            const double mineNeg = Fp16BitsToDouble(neg);
            const _Float16 refPos = static_cast<_Float16>(minePos);
            const _Float16 refNeg = static_cast<_Float16>(mineNeg);
            if (std::fabs(static_cast<double>(refPos) - minePos) != 0.0) {
                ++bad;
            }
            if (std::fabs(static_cast<double>(refNeg) - mineNeg) != 0.0) {
                ++bad;
            }
            checked += 2;
            // 反向：值 → _Float16 位型 → 自实现位型
            const uint16_t refBits = *reinterpret_cast<const uint16_t*>(&refPos);
            if (DoubleToFp16Bits(static_cast<double>(refPos)) != refBits) {
                ++bad;
            }
            ++checked;
        }
        const bool ok = bad == 0;
        LOG_PRINT("  [%s] 交叉验证不一致数 = %lld / %lld 项（期望 0）", ok ? "PASS" : "FAIL",
                  static_cast<long long>(bad), static_cast<long long>(checked));
        all = all && ok;
    }
#endif

    return all;
}

// ============================================================================
// [2] 独立参考实现对拍（tests/assets/golden.py numpy FP64 生成的 fixture）
// ============================================================================
struct FixtureRow {
    std::string name;
    std::string dtype;
    int32_t rank = 0;
    int64_t dims[8] = {0};
    int32_t axisCount = 0;
    int64_t axis[8] = {0};
    double eps = 0.0;
    double lo = 0.0, hi = 0.0;
    int64_t numel = 0;
    uint64_t seed = 0;
};

static std::vector<std::string> SplitTab(const std::string& line)
{
    std::vector<std::string> fields;
    std::istringstream ss(line);
    std::string f;
    while (std::getline(ss, f, '\t')) {
        fields.push_back(f);
    }
    return fields;
}

static std::vector<int64_t> ParseIntList(const std::string& s)
{
    std::vector<int64_t> out;
    std::istringstream ss(s);
    std::string f;
    while (std::getline(ss, f, ',')) {
        if (!f.empty()) {
            out.push_back(std::strtoll(f.c_str(), nullptr, 10));
        }
    }
    return out;
}

static bool LoadManifest(const std::string& path, std::vector<FixtureRow>& rows, std::string& err)
{
    std::ifstream mf(path);
    if (!mf.is_open()) {
        err = "无法打开 manifest: " + path;
        return false;
    }
    std::string line;
    int lineNo = 0;
    while (std::getline(mf, line)) {
        ++lineNo;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto fields = SplitTab(line);
        if (fields.size() != 10) {
            err = "manifest 第 " + std::to_string(lineNo) + " 行字段数=" + std::to_string(fields.size()) +
                  "（期望 10）";
            return false;
        }
        FixtureRow r;
        r.name = fields[0];
        r.dtype = fields[1];
        r.rank = static_cast<int32_t>(std::strtol(fields[2].c_str(), nullptr, 10));
        const auto dims = ParseIntList(fields[3]);
        const auto axis = ParseIntList(fields[4]);
        for (size_t i = 0; i < dims.size() && i < 8; ++i) {
            r.dims[i] = dims[i];
        }
        r.axisCount = static_cast<int32_t>(axis.size());
        for (size_t i = 0; i < axis.size() && i < 8; ++i) {
            r.axis[i] = axis[i];
        }
        r.eps = std::strtod(fields[5].c_str(), nullptr);
        r.lo = std::strtod(fields[6].c_str(), nullptr);
        r.hi = std::strtod(fields[7].c_str(), nullptr);
        r.numel = std::strtoll(fields[8].c_str(), nullptr, 10);
        r.seed = std::strtoull(fields[9].c_str(), nullptr, 10);
        rows.push_back(r);
    }
    return true;
}

static bool ReadBinaryFile(const std::string& path, std::vector<uint8_t>& buf)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    f.seekg(0, std::ios::beg);
    buf.resize(static_cast<size_t>(sz));
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return f.good() || f.eof();
}

static bool RowMatchesCase(const L0Case& c, const FixtureRow& r, std::string& why)
{
    const bool isFp16 = c.dtype == DType::FP16;
    if (r.dtype != (isFp16 ? "float16" : "float32")) {
        why = "dtype 不一致";
        return false;
    }
    if (r.rank != c.rank) {
        why = "rank 不一致";
        return false;
    }
    for (int32_t d = 0; d < c.rank; ++d) {
        if (r.dims[d] != c.shape[d]) {
            why = "shape[" + std::to_string(d) + "] 不一致";
            return false;
        }
    }
    if (r.axisCount != c.axisCount) {
        why = "axis 数量不一致";
        return false;
    }
    for (int32_t i = 0; i < c.axisCount; ++i) {
        if (r.axis[i] != c.axis[i]) {
            why = "axis[" + std::to_string(i) + "] 不一致";
            return false;
        }
    }
    if (std::fabs(r.eps - c.eps) > 1e-15 * std::max(1.0, std::fabs(c.eps))) {
        why = "eps 不一致";
        return false;
    }
    if (std::fabs(r.lo - c.rangeLo) > 1e-15 * std::max(1.0, std::fabs(c.rangeLo)) ||
        std::fabs(r.hi - c.rangeHi) > 1e-15 * std::max(1.0, std::fabs(c.rangeHi))) {
        why = "数据值域不一致";
        return false;
    }
    if (r.numel != NumelOf(c)) {
        why = "元素数不一致";
        return false;
    }
    return true;
}

// 对拍阈值：C++（顺序累加）与 numpy（成对累加）的求和次序差异在 FP64 下约 1e-14 相对量级，
// 取 1e-12 相对阈值（留 100 倍裕量），远小于 fp16 验收容差 1.953125e-3。
static bool TestGoldenAgainstFixtures(const std::string& fixtureDir, const std::string& filter, int& passCnt,
                                      int& failCnt)
{
    LOG_PRINT("");
    LOG_PRINT("------------------------------------------------------------");
    LOG_PRINT("[2] 独立参考实现对拍（numpy FP64 fixture，迭代一 float16 子集）");
    LOG_PRINT("    fixture 目录: %s", fixtureDir.c_str());
    LOG_PRINT("------------------------------------------------------------");
    passCnt = 0;
    failCnt = 0;

    std::vector<FixtureRow> rows;
    std::string err;
    if (!LoadManifest(fixtureDir + "/manifest.tsv", rows, err)) {
        LOG_PRINT("  [FAIL] %s", err.c_str());
        return false;
    }

    bool all = true;
    int checked = 0;
    for (const auto& c : GetL0Cases()) {
        if (!c.iter1) {
            continue; // 对拍范围 = 迭代一 fp16 子集（fixture 由 gen_l2n_fixture.py 按 dtype 生成）
        }
        if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) {
            continue;
        }
        ++checked;
        const auto it = std::find_if(rows.begin(), rows.end(), [&](const FixtureRow& r) { return r.name == c.name; });
        if (it == rows.end()) {
            LOG_PRINT("  [FAIL] %s: manifest 缺少该用例", c.name);
            ++failCnt;
            all = false;
            continue;
        }
        std::string why;
        if (!RowMatchesCase(c, *it, why)) {
            LOG_PRINT("  [FAIL] %s: 元数据与 C++ 用例表不一致（%s）——两侧用例表漂移", c.name, why.c_str());
            ++failCnt;
            all = false;
            continue;
        }

        std::vector<uint8_t> inBuf;
        std::vector<uint8_t> goldBuf;
        if (!ReadBinaryFile(fixtureDir + "/" + c.name + ".input.f16.bin", inBuf) ||
            !ReadBinaryFile(fixtureDir + "/" + c.name + ".golden.f64.bin", goldBuf)) {
            LOG_PRINT("  [FAIL] %s: 读取 input/golden bin 失败", c.name);
            ++failCnt;
            all = false;
            continue;
        }
        const int64_t n = NumelOf(c);
        if (static_cast<int64_t>(inBuf.size()) != n * 2 || static_cast<int64_t>(goldBuf.size()) != n * 8) {
            LOG_PRINT("  [FAIL] %s: bin 尺寸不符（input=%lldB golden=%lldB，期望 %lldB/%lldB）", c.name,
                      static_cast<long long>(inBuf.size()), static_cast<long long>(goldBuf.size()),
                      static_cast<long long>(n * 2), static_cast<long long>(n * 8));
            ++failCnt;
            all = false;
            continue;
        }

        // 装载输入（fp16 位型 → double 域）
        std::vector<double> x(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, &inBuf[static_cast<size_t>(i) * 2], 2);
            x[static_cast<size_t>(i)] = Fp16BitsToDouble(h);
        }

        // C++ golden vs Python numpy golden（FP64 对拍）
        std::vector<double> yCpp(static_cast<size_t>(n));
        ComputeGoldenForCase(c, x.data(), yCpp.data());
        double maxAbs = 0.0;
        double maxScale = 1.0;
        for (int64_t i = 0; i < n; ++i) {
            double g;
            std::memcpy(&g, &goldBuf[static_cast<size_t>(i) * 8], 8);
            const double diff = std::fabs(yCpp[static_cast<size_t>(i)] - g);
            if (diff > maxAbs) {
                maxAbs = diff;
            }
            maxScale = std::max(maxScale, std::fabs(g));
        }
        const bool ok = maxAbs <= 1e-12 * maxScale;
        LOG_PRINT("  [%s] %-44s n=%-8lld max|cpp-py|=%.3e (阈值 %.3e)", ok ? "PASS" : "FAIL", c.name,
                  static_cast<long long>(n), maxAbs, 1e-12 * maxScale);
        if (ok) {
            ++passCnt;
        } else {
            ++failCnt;
            all = false;
        }
    }
    if (checked == 0) {
        LOG_PRINT("  [WARN] 无匹配用例（filter=%s）", filter.c_str());
    }
    LOG_PRINT("  对拍汇总: %d/%d 通过", passCnt, checked);
    return all;
}

// ============================================================================
// [3] 比较器健全性（混合容差双门槛的正/负向验证，防“永真”比较器）
// ============================================================================
static bool TestComparatorSanity()
{
    LOG_PRINT("");
    LOG_PRINT("------------------------------------------------------------");
    LOG_PRINT("[3] 比较器健全性（matched_ratio 与 max_abs_error 双门槛）");
    LOG_PRINT("------------------------------------------------------------");
    bool all = true;

    const int64_t n = 1000;
    std::vector<double> g(static_cast<size_t>(n));
    XorShift64 rng(0xDEADBEEF);
    for (int64_t i = 0; i < n; ++i) {
        g[static_cast<size_t>(i)] = -1.0 + 2.0 * rng.Uniform01(); // |g| ≤ 1
    }
    const Tol tol = kTolFp16;

    { // (a) 完全一致 → 通过
        const auto r = CompareWithTolerance(g.data(), g.data(), n, tol);
        const bool ok = r.pass && r.matchedRatio == 1.0 && r.maxAbsErr == 0.0;
        LOG_PRINT("  [%s] (a) identical → pass（ratio=%.4f maxAbs=%.1e）", ok ? "PASS" : "FAIL", r.matchedRatio,
                  r.maxAbsErr);
        all = all && ok;
    }
    { // (b) 输出侧 fp16 量化误差（半 ulp ≈ 2^-11 ≈ 4.88e-4）→ 通过（容差口径自证）
        const auto a = QuantizeAsOutput(DType::FP16, g);
        const auto r = CompareWithTolerance(a.data(), g.data(), n, tol);
        const bool ok = r.pass && r.matchedRatio == 1.0 && r.maxAbsErr <= 4.88e-4;
        LOG_PRINT("  [%s] (b) fp16 输出量化误差 ≤ 半 ulp → pass（ratio=%.4f maxAbs=%.3e）", ok ? "PASS" : "FAIL",
                  r.matchedRatio, r.maxAbsErr);
        all = all && ok;
    }
    { // (c) 全量 +0.01 偏移 → matched_ratio 门限拒绝（|g|≤1 时 0.01 > atol+rtol·|g|）
        std::vector<double> a(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            a[static_cast<size_t>(i)] = g[static_cast<size_t>(i)] + 0.01;
        }
        const auto r = CompareWithTolerance(a.data(), g.data(), n, tol);
        const bool ok = !r.pass && r.matchedRatio < tol.matchedRatioReq;
        LOG_PRINT("  [%s] (c) 全量偏移 +0.01 → 拒绝（ratio=%.4f < %.2f）", ok ? "PASS" : "FAIL", r.matchedRatio,
                  tol.matchedRatioReq);
        all = all && ok;
    }
    { // (d) 仅 2/1000 元素大偏移 → max_abs_error 门限拒绝（ratio 通过但 maxAbs 0.5 > 0.1）
        std::vector<double> a = g;
        a[3] += 0.5;
        a[777] -= 0.5;
        const auto r = CompareWithTolerance(a.data(), g.data(), n, tol);
        const bool ok = !r.pass && r.matchedRatio >= tol.matchedRatioReq && r.maxAbsErr > tol.maxAbsLimit;
        LOG_PRINT("  [%s] (d) 少数元素大偏移 → 拒绝（ratio=%.4f ≥ %.2f 但 maxAbs=%.3e > %.2f）", ok ? "PASS" : "FAIL",
                  r.matchedRatio, tol.matchedRatioReq, r.maxAbsErr, tol.maxAbsLimit);
        all = all && ok;
    }
    return all;
}

// ============================================================================
// [4] Mock 管线演练（30 条 L0 全量：用例表 + 输入生成 + golden + 容差全链路）
// ============================================================================
static bool RunMockPipeline(const std::string& filter, int& passCnt, int& failCnt, int& iter1Pass, int& iter1Total)
{
    LOG_PRINT("");
    LOG_PRINT("------------------------------------------------------------");
    LOG_PRINT("[4] Mock 管线演练（L0 30 条：PRNG 输入 → FP64 golden → 输出量化 → 混合容差）");
    LOG_PRINT("------------------------------------------------------------");
    passCnt = 0;
    failCnt = 0;
    iter1Pass = 0;
    iter1Total = 0;
    bool all = true;
    for (const auto& c : GetL0Cases()) {
        if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) {
            continue;
        }
        const int64_t n = NumelOf(c);
        const CaseData d = GenerateCaseData(c);
        std::vector<double> golden(static_cast<size_t>(n));
        ComputeGoldenForCase(c, d.x.data(), golden.data());
        const auto actual = QuantizeAsOutput(c.dtype, golden); // 模拟被测算子输出侧 cast
        const auto rep = CompareWithTolerance(actual.data(), golden.data(), n, TolOf(c.dtype == DType::FP16));
        const bool ok = rep.pass;
        LOG_PRINT("  [%s] %-44s %-7s n=%-8lld ratio=%.6f maxAbs=%.3e | %s", ok ? "PASS" : "FAIL", c.name,
                  c.dtype == DType::FP16 ? "fp16" : "fp32", static_cast<long long>(n), rep.matchedRatio, rep.maxAbsErr,
                  c.branch);
        if (ok) {
            ++passCnt;
        } else {
            ++failCnt;
            all = false;
        }
        if (c.iter1) {
            ++iter1Total;
            if (ok) {
                ++iter1Pass;
            }
        }
    }
    LOG_PRINT("  管线汇总: %d 通过 / %d 失败；迭代一验收子集（float16）: %d/%d 通过", passCnt, failCnt, iter1Pass,
              iter1Total);
    return all;
}

// ============================================================================
// Real 模式：GE IR 构图 + registry invoke（ge::Session::RunGraph）
// ============================================================================
#ifndef USE_MOCK

static ge::DataType GeDTypeOf(DType t) { return t == DType::FP16 ? ge::DT_FLOAT16 : ge::DT_FLOAT; }

static bool RunCaseOnGe(const L0Case& c, ge::Session& session, uint32_t graphId)
{
    const int64_t n = NumelOf(c);
    const CaseData d = GenerateCaseData(c);

    // ---- GE IR 构图：op::Data(x) → op::L2Normalize(axis, eps) → y ----
    ge::Graph graph(c.name);
    std::vector<int64_t> shapeVec(c.shape, c.shape + c.rank);
    ge::TensorDesc inDesc(ge::Shape(shapeVec), ge::FORMAT_ND, GeDTypeOf(c.dtype));
    inDesc.SetPlacement(ge::kPlacementHost);
    inDesc.SetRealDimCnt(c.rank);
    auto dataOp = op::Data("x");
    dataOp.set_attr_index(0);
    dataOp.update_input_desc_x(inDesc);

    auto l2n = op::L2Normalize("l2n");
    l2n.set_input_x(dataOp);
    std::vector<int64_t> axisVec(c.axis, c.axis + c.axisCount); // 空向量 = 空 axis（默认 {}）
    l2n.set_attr_axis(axisVec);
    l2n.set_attr_eps(static_cast<float>(c.eps));
    ge::TensorDesc outDesc(ge::Shape(shapeVec), ge::FORMAT_ND, GeDTypeOf(c.dtype));
    l2n.update_output_desc_y(outDesc);

    std::vector<ge::Operator> inputs{dataOp};
    std::vector<ge::Operator> outputs{l2n};
    graph.SetInputs(inputs).SetOutputs(outputs);

    // ---- 输入 Tensor（host 数据，RunGraph 时由 GE 拷贝下发） ----
    ge::TensorDesc feedDesc(ge::Shape(shapeVec), ge::FORMAT_ND, GeDTypeOf(c.dtype));
    feedDesc.SetRealDimCnt(c.rank);
    ge::Tensor inTensor(feedDesc, const_cast<uint8_t*>(d.xbits.data()), static_cast<size_t>(n) * ElemSizeOf(c.dtype));
    std::vector<ge::Tensor> feed{inTensor};

    // ---- AddGraph + RunGraph（registry invoke） ----
    std::map<ge::AscendString, ge::AscendString> graphOptions;
    if (session.AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
        LOG_PRINT("  [FAIL] %s: AddGraph 失败", c.name);
        return false;
    }
    std::vector<ge::Tensor> result;
    if (session.RunGraph(graphId, feed, result) != ge::SUCCESS) {
        LOG_PRINT("  [FAIL] %s: RunGraph 失败（算子包是否已部署？ttk/GE 是否可找到 ascend950 实现）", c.name);
        session.RemoveGraph(graphId);
        return false;
    }
    session.RemoveGraph(graphId);

    // ---- 输出结构断言（y.shape = x.shape / y.dtype = x.dtype，spec outputs 规则） ----
    if (result.size() != 1) {
        LOG_PRINT("  [FAIL] %s: 输出 Tensor 数 = %zu（期望 1）", c.name, result.size());
        return false;
    }
    const ge::Tensor& out = result[0];
    const int64_t outNumel = out.GetTensorDesc().GetShape().GetShapeSize();
    const ge::DataType outDtype = out.GetTensorDesc().GetDataType();
    if (outNumel != n || outDtype != GeDTypeOf(c.dtype)) {
        LOG_PRINT("  [FAIL] %s: 输出结构不符（numel=%lld dtype=%d，期望 %lld/%d）", c.name,
                  static_cast<long long>(outNumel), static_cast<int>(outDtype), static_cast<long long>(n),
                  static_cast<int>(GeDTypeOf(c.dtype)));
        return false;
    }
    const uint8_t* outBytes = out.GetData();
    if (outBytes == nullptr) {
        LOG_PRINT("  [FAIL] %s: 输出数据为空", c.name);
        return false;
    }

    // ---- 输出上转 double 域 ----
    std::vector<double> actual(static_cast<size_t>(n));
    if (c.dtype == DType::FP16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, outBytes + i * 2, 2);
            actual[static_cast<size_t>(i)] = Fp16BitsToDouble(h);
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            float f;
            std::memcpy(&f, outBytes + i * 4, 4);
            actual[static_cast<size_t>(i)] = static_cast<double>(f);
        }
    }

    // ---- CPU FP64 golden + 混合容差比对 ----
    std::vector<double> golden(static_cast<size_t>(n));
    ComputeGoldenForCase(c, d.x.data(), golden.data());
    const auto rep = CompareWithTolerance(actual.data(), golden.data(), n, TolOf(c.dtype == DType::FP16));
    LOG_PRINT("  [%s] %-44s %-7s n=%-8lld ratio=%.6f maxAbs=%.3e | %s", rep.pass ? "PASS" : "FAIL", c.name,
              c.dtype == DType::FP16 ? "fp16" : "fp32", static_cast<long long>(n), rep.matchedRatio, rep.maxAbsErr,
              c.branch);
    if (!rep.pass) {
        int shown = 0;
        for (int64_t i = 0; i < n && shown < 5; ++i) {
            const double absErr = std::fabs(actual[static_cast<size_t>(i)] - golden[static_cast<size_t>(i)]);
            if (absErr > TolOf(c.dtype == DType::FP16).atol) {
                LOG_PRINT("        不匹配 [%lld]: actual=%.7g golden=%.7g absErr=%.3e", static_cast<long long>(i),
                          actual[static_cast<size_t>(i)], golden[static_cast<size_t>(i)], absErr);
                ++shown;
            }
        }
    }
    return rep.pass;
}

static int RunRealMode(const std::string& filter, bool runAll)
{
    LOG_PRINT("");
    LOG_PRINT("------------------------------------------------------------");
    LOG_PRINT("[Real] GE IR 构图 + registry invoke（ge::Session::RunGraph）");
    LOG_PRINT("    执行范围: %s", runAll ? "全部 30 条 L0" : "迭代一验收子集（float16 L0，20 条）");
    LOG_PRINT("------------------------------------------------------------");

    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        LOG_PRINT("[FATAL] GEInitialize 失败");
        return 1;
    }
    int passCnt = 0, failCnt = 0;
    {
        std::map<ge::AscendString, ge::AscendString> buildOptions;
        ge::Session session(buildOptions);
        uint32_t graphId = 9000;
        for (const auto& c : GetL0Cases()) {
            if (!runAll && !c.iter1) {
                continue;
            }
            if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) {
                continue;
            }
            if (RunCaseOnGe(c, session, graphId++)) {
                ++passCnt;
            } else {
                ++failCnt;
            }
        }
    } // Session 析构
    if (ge::GEFinalize() != ge::SUCCESS) {
        LOG_PRINT("[WARN] GEFinalize 失败");
    }
    LOG_PRINT("------------------------------------------------------------");
    LOG_PRINT("[Real] 汇总: %d 通过 / %d 失败", passCnt, failCnt);
    LOG_PRINT("------------------------------------------------------------");
    return failCnt == 0 ? 0 : 1;
}
#endif // !USE_MOCK

// ============================================================================
// 用例清单打印
// ============================================================================
static void PrintCaseList()
{
    LOG_PRINT("%-46s %-6s %-26s %-10s %-12s %-10s %s", "testcase_name", "dtype", "shape", "axis", "eps", "iter1",
              "branch");
    LOG_PRINT("%s", std::string(150, '-').c_str());
    for (const auto& c : GetL0Cases()) {
        std::string shapeStr = "[";
        for (int32_t d = 0; d < c.rank; ++d) {
            shapeStr += (d ? "," : "") + std::to_string(c.shape[d]);
        }
        shapeStr += "]";
        std::string axisStr = "[";
        for (int32_t i = 0; i < c.axisCount; ++i) {
            axisStr += (i ? "," : "") + std::to_string(c.axis[i]);
        }
        axisStr += "]";
        LOG_PRINT("%-46s %-6s %-26s %-10s %-12s %-10s %s", c.name, c.dtype == DType::FP16 ? "fp16" : "fp32",
                  shapeStr.c_str(), axisStr.c_str(), FmtG(c.eps).c_str(), c.iter1 ? "YES" : "-", c.branch);
    }
}

// ============================================================================
// main
// ============================================================================
static void PrintUsage(const char* prog)
{
    LOG_PRINT("用法: %s [--filter <子串>] [--fixtures <dir>] [--skip-fixture] [--list] [--all]", prog);
    LOG_PRINT("  --filter <子串>    仅执行用例名含子串的用例");
    LOG_PRINT("  --fixtures <dir>   fixture 目录（默认 ./fixtures；Mock [2] 对拍使用）");
    LOG_PRINT("  --skip-fixture     跳过 [2] 对拍（fixture 未生成时）");
    LOG_PRINT("  --list             打印 30 条 L0 用例清单并退出");
    LOG_PRINT("  --all              Real 模式执行全部 30 条（默认仅迭代一 float16 子集）");
}

int main(int argc, char* argv[])
{
    std::string filter;
    std::string fixtureDir = "fixtures";
    bool skipFixture = false;
    bool runAll = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--filter" && i + 1 < argc) {
            filter = argv[++i];
        } else if (arg == "--fixtures" && i + 1 < argc) {
            fixtureDir = argv[++i];
        } else if (arg == "--skip-fixture") {
            skipFixture = true;
        } else if (arg == "--list") {
            PrintCaseList();
            return 0;
        } else if (arg == "--all") {
            runAll = true;
        } else {
            PrintUsage(argv[0]);
            return arg == "--help" ? 0 : 1;
        }
    }

    LOG_PRINT("");
    LOG_PRINT("============================================================================");
    LOG_PRINT("L2Normalize ST 测试（GE IR / registry invoke）");
#ifdef USE_MOCK
    LOG_PRINT("模式: Mock（CPU golden 验证，无 NPU）");
#else
    LOG_PRINT("模式: Real（GE IR 构图 → registry invoke → NPU）");
#endif
    LOG_PRINT("用例真值源: tests/st/testcases/l2_normalize_l0_test_cases.csv（30 条 L0，全启用）");
    LOG_PRINT("精度标准: |a-g| <= atol+rtol*|g| 且 ratio>=0.99 且 maxAbs<=limit（spec per_dtype）");
    LOG_PRINT("============================================================================");

#ifdef USE_MOCK
    // ---- Mock 模式：框架全流程验证（无 NPU） ----
    bool ok = true;
    int passCnt = 0, failCnt = 0;
    int iter1Pass = 0, iter1Total = 0;

    ok = TestGoldenCorrectness() && ok;

    if (!skipFixture) {
        ok = TestGoldenAgainstFixtures(fixtureDir, filter, passCnt, failCnt) && ok;
    } else {
        LOG_PRINT("");
        LOG_PRINT("[2] 独立参考实现对拍：已跳过（--skip-fixture）");
    }

    ok = TestComparatorSanity() && ok;
    ok = RunMockPipeline(filter, passCnt, failCnt, iter1Pass, iter1Total) && ok;

    LOG_PRINT("");
    LOG_PRINT("============================================================================");
    LOG_PRINT("测试报告（Mock）");
    LOG_PRINT("  golden 自测/对拍/比较器/管线: %s", ok ? "ALL PASS" : "EXIST FAIL");
    LOG_PRINT("  迭代一验收子集（float16 L0）: %d/%d", iter1Pass, iter1Total);
    LOG_PRINT("============================================================================");
    return ok ? 0 : 1;
#else
    // ---- Real 模式：GE IR registry invoke（需算子包部署 + NPU） ----
    (void)skipFixture;
    return RunRealMode(filter, runAll);
#endif
}
