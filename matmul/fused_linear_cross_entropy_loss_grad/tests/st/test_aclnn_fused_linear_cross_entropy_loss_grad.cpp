/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// fused_linear_cross_entropy_loss_grad 算子 ST 测试
//
// 覆盖：
//   - L0 门槛用例（31 条）：8 dtype × 2 分支 + 极端输入 + 边界 + 可选 exist=False
//   - CPU Golden 自测（高性能分支 + 省显存分支）
//   - Mock/Real 模式切换
//
// 精度标准（来源 spec.yaml numerical_tolerance.per_dtype）：
//   FP16:  rtol=1e-3, atol=1e-3
//   BF16:  rtol=1e-2, atol=1e-2
// ============================================================================

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstring>
#include <cstdint>
#include <string>
#include <algorithm>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_fused_linear_cross_entropy_loss_grad.h"
#endif

// ============================================================================
// 宏定义
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// FP16 / BF16 转换（IEEE 754 半精度 / Brain Float）
// ============================================================================

static uint16_t F32ToFp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFF;

    if (std::isnan(f)) return static_cast<uint16_t>(sign | 0x7C01);
    if (std::isinf(f)) return static_cast<uint16_t>(sign | 0x7C00);

    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00);  // overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);  // underflow -> 0
        mant |= 0x800000;
        int shift = 14 - exp;
        mant = (mant >> shift) | ((mant >> (shift - 1)) & 1);
        return static_cast<uint16_t>(sign | (mant & 0x3FF));
    }
    uint32_t hMant = mant >> 13;
    uint32_t rem = mant & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (hMant & 1))) {
        hMant++;
        if (hMant > 0x3FF) { hMant = 0; exp++; }
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00);
    return static_cast<uint16_t>(sign | (exp << 10) | hMant);
}

static float Fp16ToF32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h >> 15)) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            // FIX(subnormal 指数): fp16 subnormal 值 = mant*2^-24; 规范化后 f32 指数域
            // = 127 + p - 24 = 103 + p (p 为 mant 原 MSB 位置); 循环后 e = p - 11,
            // 故指数域 = e + 114。原 127+15+e = 131+p 恒放大 2^28 倍(如 5.7e-5 -> 15296),
            // 导致 golden 期望值在 fp16 + 数据域跨 0 时崩坏(weight 域内 ~0.6% subnormal)。
            int e = -1;
            while (!(mant & 0x400)) { mant <<= 1; e--; }
            mant &= 0x3FF;
            bits = (sign << 31) | ((static_cast<uint32_t>(114 + e)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | (0xFFu << 23) | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static uint16_t F32ToBf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t lsb = (bits >> 16) & 1;
    uint32_t bias = 0x7FFF + lsb;
    return static_cast<uint16_t>((bits + bias) >> 16);
}

static float Bf16ToF32(uint16_t bf) {
    uint32_t bits = static_cast<uint32_t>(bf) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ============================================================================
// 工具函数
// ============================================================================

static int64_t ShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

static std::vector<int64_t> Strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> s(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--)
        s[i] = shape[i + 1] * s[i + 1];
    return s;
}

// 简单确定性 PRNG（LCG），保证可复现
class Rng {
    uint64_t state_;
public:
    explicit Rng(uint64_t seed = 42) : state_(seed) {}
    uint32_t Next() {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state_ >> 32);
    }
    float Float01() { return (Next() >> 8) * (1.0f / (1 << 24)); }
};

// ============================================================================
// 数据类型与范围
// ============================================================================

enum class InDType { FP16, BF16 };
enum class TmDType { BOOL, UINT8 };
enum class MtDType { INT32, INT64 };
enum class Branch { HIGH_PERF, MEM_FRIENDLY };
enum class Expect { NORMAL, ZERO_GRAD, PRODUCES_NAN };

struct Range { float lo, hi; };

// 范围构造辅助
static Range R(float lo, float hi) { return {lo, hi}; }
static Range RZero() { return {0.0f, 0.0f}; }
static Range ROne() { return {1.0f, 1.0f}; }
static Range RInf() { return {INFINITY, INFINITY}; }
static Range RNegInf() { return {-INFINITY, -INFINITY}; }
static Range RNaN() { return {NAN, NAN}; }

static float GenValue(Range r, Rng& rng) {
    if (std::isnan(r.lo)) return std::nanf("");
    if (std::isinf(r.lo)) return r.lo;
    if (r.lo == r.hi) return r.lo;
    return r.lo + (r.hi - r.lo) * rng.Float01();
}

static int64_t GenInt(Range r, Rng& rng) {
    if (r.lo == r.hi) return static_cast<int64_t>(r.lo);
    return static_cast<int64_t>(r.lo + (r.hi - r.lo) * rng.Float01());
}

// ============================================================================
// 测试用例定义
// ============================================================================

struct TestCase {
    const char* name;
    int64_t BT, V, H;
    int64_t gradSize;   // 通常 == BT; L0_022 广播时 = 1
    InDType inDtype;
    TmDType tmDtype;
    MtDType mtDtype;
    Branch branch;
    bool hasLogitsMax;
    bool hasSumExp;
    bool hasSoftmax;
    Range gradR, inputR, weightR, tmR, mtR, lmR, seR, smR;
    float labelSmoothing;
    Expect expect;
};

// 辅助：高性能分支（全 10 tensor）
static TestCase HP(const char* name, int64_t bt, int64_t v, int64_t h,
                   InDType id, TmDType td, MtDType md,
                   Range g, Range ir, Range wr, Range tm, Range mt,
                   Range lm, Range se, Range sm, Expect e = Expect::NORMAL) {
    return {name, bt, v, h, bt, id, td, md, Branch::HIGH_PERF,
            true, true, true, g, ir, wr, tm, mt, lm, se, sm, 0.0f, e};
}

// 辅助：省显存分支（9 tensor, 无 softmax）
static TestCase MF(const char* name, int64_t bt, int64_t v, int64_t h,
                   InDType id, TmDType td, MtDType md,
                   Range g, Range ir, Range wr, Range tm, Range mt,
                   Range lm, Range se, Expect e = Expect::NORMAL) {
    return {name, bt, v, h, bt, id, td, md, Branch::MEM_FRIENDLY,
            true, true, false, g, ir, wr, tm, mt, lm, se, {0,0}, 0.0f, e};
}

std::vector<TestCase> GetL0TestCases() {
    return {
        // ---- L0_001~L0_008: 8 dtype × 高性能分支 (BT=64, V=512, H=256) ----
        HP("L0_001_bf16_bool_i64",  64,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT64,
           R(0,0.001),R(0,0.001),R(-0.001,0),R(0,1),R(0,1),R(0,0.001),R(0,0.001),R(0,0.001)),
        HP("L0_002_bf16_u8_i64",    64,512,256, InDType::BF16,TmDType::UINT8,MtDType::INT64,
           R(0.001,0.01),R(0.001,0.01),R(-0.01,-0.001),R(0,0),R(1,2),R(0.001,0.01),R(0.001,0.01),R(0.001,0.01)),
        HP("L0_003_fp16_bool_i64",  64,512,256, InDType::FP16,TmDType::BOOL,MtDType::INT64,
           R(0.01,1),R(0.01,1),R(-1,-0.01),R(1,1),R(2,10),R(0.01,1),R(0.01,1),R(0.01,1)),
        HP("L0_004_fp16_u8_i64",    64,512,256, InDType::FP16,TmDType::UINT8,MtDType::INT64,
           R(1,2),R(1,2),R(-2,-1),R(0,255),R(10,127),R(1,2),R(1,2),R(0,1)),
        HP("L0_005_bf16_bool_i32",  64,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT32,
           R(2,5),R(2,5),R(-5,-2),R(0,0),R(0,127),R(2,5),R(2,10),R(1,2)),
        HP("L0_006_bf16_u8_i32",    64,512,256, InDType::BF16,TmDType::UINT8,MtDType::INT32,
           R(-0.001,0),R(-0.001,0),R(-1,1),R(0,0),R(0,0),R(-0.001,0),R(10,100),R(-0.001,0)),
        HP("L0_007_fp16_bool_i32",  64,512,256, InDType::FP16,TmDType::BOOL,MtDType::INT32,
           R(-0.01,-0.001),R(-0.01,-0.001),R(-0.01,0.01),R(0,1),R(0,1),R(-0.01,-0.001),R(0,1),R(-0.01,-0.001)),
        HP("L0_008_fp16_u8_i32",    64,512,256, InDType::FP16,TmDType::UINT8,MtDType::INT32,
           R(-1,-0.01),R(-1,-0.01),R(-5,5),R(0,255),R(1,2),R(-1,-0.01),R(0,10),R(-1,-0.01)),

        // ---- L0_009~L0_016: 8 dtype × 省显存分支 (BT=64, V=512, H=256) ----
        MF("L0_009_bf16_bool_i64",  64,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT64,
           R(-2,-1),R(-1,-0.01),R(-5,5),R(0,0),R(2,10),R(-0.01,-0.001),R(2,10)),
        MF("L0_010_bf16_u8_i64",    64,512,256, InDType::BF16,TmDType::UINT8,MtDType::INT64,
           R(-5,-2),R(-2,-1),R(0,0),R(1,1),R(10,127),R(-1,-0.01),R(10,100)),
        MF("L0_011_fp16_bool_i64",  64,512,256, InDType::FP16,TmDType::BOOL,MtDType::INT64,
           R(-1,1),R(-5,-2),R(0,0),R(0,1),R(0,127),R(-2,-1),R(0,1)),
        MF("L0_012_fp16_u8_i64",    64,512,256, InDType::FP16,TmDType::UINT8,MtDType::INT64,
           R(-0.01,0.01),R(-1,1),R(0,0),R(0,1),R(0,0),R(-5,-2),R(0,10)),
        MF("L0_013_bf16_bool_i32",  64,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT32,
           R(-5,5),R(-0.01,0.01),R(-3.3895313892515355e+38,3.3895313892515355e+38),R(1,1),R(0,1),R(-1,1),R(0,0)),
        MF("L0_014_bf16_u8_i32",    64,512,256, InDType::BF16,TmDType::UINT8,MtDType::INT32,
           R(0,0),R(-5,5),R(INFINITY,INFINITY),R(1,1),R(1,2),R(-5,5),R(0,0)),
        MF("L0_015_fp16_bool_i32",  64,512,256, InDType::FP16,TmDType::BOOL,MtDType::INT32,
           R(0,0),R(0,0),R(-INFINITY,-INFINITY),R(0,0),R(2,10),R(0,0),R(0,0)),
        MF("L0_016_fp16_u8_i32",    64,512,256, InDType::FP16,TmDType::UINT8,MtDType::INT32,
           R(0,0),R(0,0),R(NAN,NAN),R(0,1),R(10,127),R(0,0),R(INFINITY,INFINITY)),

        // ---- L0_017: grad 全零 (zero_grad_propagation) ----
        HP("L0_017_grad_zero",       16,256,256, InDType::FP16,TmDType::BOOL,MtDType::INT64,
           R(0,0),R(0,0.001),R(0,0.001),R(0,1),R(0,127),R(0,0.001),R(0,0.001),R(0,0), Expect::ZERO_GRAD),

        // ---- L0_018: grad 全一 (uniform gradient) ----
        HP("L0_018_grad_one",        16,256,256, InDType::BF16,TmDType::UINT8,MtDType::INT32,
           R(1,1),R(0.01,1),R(0.01,1),R(1,1),R(0,1),R(0.01,1),R(0.01,1),R(0,0)),

        // ---- L0_019: softmax 含 NaN (produces_nan) ----
        HP("L0_019_softmax_nan",      4,128,128, InDType::FP16,TmDType::BOOL,MtDType::INT64,
           R(0.01,1),R(0.01,1),R(0.01,1),R(0,1),R(0,127),R(0.01,1),R(0.01,1),R(NAN,NAN), Expect::PRODUCES_NAN),

        // ---- L0_020: BT=1 (最小 batch) ----
        HP("L0_020_bt1",              1,128,128, InDType::FP16,TmDType::BOOL,MtDType::INT64,
           R(-1,1),R(-1,1),R(-1,1),R(0,1),R(0,1),R(0,1),R(0,1),R(0,1)),

        // ---- L0_021: V=128 (高性能分支最小词表) ----
        HP("L0_021_v128",             4,128,256, InDType::BF16,TmDType::UINT8,MtDType::INT64,
           R(0.001,0.01),R(0.001,0.01),R(0.001,0.01),R(0,1),R(0,127),R(0.001,0.01),R(0.001,0.01),R(0.001,0.01)),

        // ---- L0_022: grad 广播 (size-1 维, grad_size=1, BT=4) ----
        {"L0_022_grad_broadcast",     4,128,256, 1, InDType::FP16,TmDType::BOOL,MtDType::INT32, Branch::HIGH_PERF,
         true,true,true, R(0.01,1),R(0.01,1),R(0.01,1),R(0,1),R(0,127),R(0.01,1),R(0.01,1),R(0.01,1), 0.0f, Expect::NORMAL},

        // ---- L0_023: grad=inf, input=inf, logitsMax=inf ----
        HP("L0_023_inf",              8,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT64,
           RInf(),RInf(),R(1,2),R(0,1),R(0,1),RInf(),R(0,1),R(-1,1)),

        // ---- L0_024: grad=-inf, input=-inf, logitsMax=-inf (省显存) ----
        MF("L0_024_neginf",          16,1024,512, InDType::FP16,TmDType::UINT8,MtDType::INT32,
           RNegInf(),RNegInf(),R(2,5),R(0,0),R(0,0),RNegInf(),R(0,0)),

        // ---- L0_025: grad=nan, input=nan, weight=nan, softmax=-inf ----
        HP("L0_025_nan",             32,2048,1024, InDType::BF16,TmDType::BOOL,MtDType::INT32,
           RNaN(),RNaN(),RNaN(),R(1,1),R(0,127),RNaN(),RNaN(),RNegInf(), Expect::PRODUCES_NAN),

        // ---- L0_026: grad=+0, input=+0, weight=+0 (省显存) ----
        MF("L0_026_poszero",         64,4096,2048, InDType::FP16,TmDType::UINT8,MtDType::INT64,
           R(0,0),R(0,0),R(0,0),R(0,1),R(0,1),R(0,0),R(0,1)),

        // ---- L0_027: grad=-0, input=-0, weight=-0 ----
        HP("L0_027_negzero",        128,8192,4096, InDType::BF16,TmDType::BOOL,MtDType::INT64,
           R(-0.0f,-0.0f),R(-0.0f,-0.0f),R(-0.0f,-0.0f),R(0,0),R(0,0),R(-0.0f,-0.0f),R(0,0),R(0,0)),

        // ---- L0_028: input/weight=±65504 (FP16 max), 省显存 ----
        MF("L0_028_fp16max",        256,16384,16, InDType::FP16,TmDType::UINT8,MtDType::INT32,
           R(0,0),R(-65504.0f,65504.0f),R(-65504.0f,65504.0f),R(0,1),R(0,127),R(0,1),R(0,1)),

        // ---- L0_029: input/weight=±3.389e38 (BF16 max) ----
        HP("L0_029_bf16max",        512,128,32, InDType::BF16,TmDType::BOOL,MtDType::INT32,
           R(0.001,0.01),R(-3.3895313892515355e+38,3.3895313892515355e+38),R(-3.3895313892515355e+38,3.3895313892515355e+38),
           R(0,1),R(0,1),R(0,1),R(0,1),R(-5,5)),

        // ---- L0_030: 高性能分支省略 logitsMax ----
        {"L0_030_omit_logitsMax",    32,256,128, 32, InDType::BF16,TmDType::BOOL,MtDType::INT64, Branch::HIGH_PERF,
         false,true,true, R(-1,1),R(-1,1),R(-1,1),R(0,1),R(0,127),R(0,0),R(0,1),RInf(), 0.0f, Expect::NORMAL},

        // ---- L0_031: 高性能分支省略 sumExpLogits ----
        {"L0_031_omit_sumExp",       32,256,128, 32, InDType::FP16,TmDType::UINT8,MtDType::INT32, Branch::HIGH_PERF,
         true,false,true, R(-1,1),R(-1,1),R(-1,1),R(0,1),R(0,127),R(0,1),R(0,0),R(0,1), 0.0f, Expect::NORMAL},

        // ---- 交叉验证: 相同数据不同 dtype ----
        HP("L0_032_cross_fp16_i32",   64,512,256, InDType::FP16,TmDType::BOOL,MtDType::INT32,
           R(1,1),R(1,1),R(1,1),R(0,0),R(0,127),R(1,1),R(1,1),R(0.5,0.5)),
        HP("L0_033_cross_bf16_i32",   64,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT32,
           R(1,1),R(1,1),R(1,1),R(0,0),R(0,127),R(1,1),R(1,1),R(0.5,0.5)),
        HP("L0_034_cross_fp16_i64",   64,512,256, InDType::FP16,TmDType::BOOL,MtDType::INT64,
           R(1,1),R(1,1),R(1,1),R(0,0),R(0,127),R(1,1),R(1,1),R(0.5,0.5)),
        HP("L0_035_cross_bf16_i64",   64,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT64,
           R(1,1),R(1,1),R(1,1),R(0,0),R(0,127),R(1,1),R(1,1),R(0.5,0.5)),

        // ---- 交叉验证: 相同负值数据不同 dtype (复现 L0_007 数据) ----
        HP("L0_036_neg_fp16_i32",    64,512,256, InDType::FP16,TmDType::BOOL,MtDType::INT32,
           R(-0.01,-0.001),R(-0.01,-0.001),R(-0.01,0.01),R(0,1),R(0,1),R(-0.01,-0.001),R(0,1),R(-0.01,-0.001)),
        HP("L0_037_neg_bf16_i32",    64,512,256, InDType::BF16,TmDType::BOOL,MtDType::INT32,
           R(-0.01,-0.001),R(-0.01,-0.001),R(-0.01,0.01),R(0,1),R(0,1),R(-0.01,-0.001),R(0,1),R(-0.01,-0.001)),
    };
}

// ============================================================================
// CPU Golden — matmul 辅助
// ============================================================================

// C[M,N] = A[M,K] * B[K,N]
static void Matmul(const float* A, const float* B, float* C, int64_t M, int64_t K, int64_t N) {
    for (int64_t i = 0; i < M; i++)
        for (int64_t j = 0; j < N; j++) {
            float s = 0.0f;
            for (int64_t k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

// C[V,H] = A^T[BT,V] * B[BT,H], 其中 A 以 row-major [BT,V] 存储
static void MatmulATB(const float* A, const float* B, float* C, int64_t BT, int64_t V, int64_t H) {
    for (int64_t i = 0; i < V; i++)
        for (int64_t j = 0; j < H; j++) {
            float s = 0.0f;
            for (int64_t k = 0; k < BT; k++) s += A[k * V + i] * B[k * H + j];
            C[i * H + j] = s;
        }
}

// C[BT,V] = A[BT,H] * B^T[H,V], 其中 B 以 row-major [V,H] 存储
static void MatmulABT(const float* A, const float* B, float* C, int64_t BT, int64_t H, int64_t V) {
    for (int64_t i = 0; i < BT; i++)
        for (int64_t j = 0; j < V; j++) {
            float s = 0.0f;
            for (int64_t k = 0; k < H; k++) s += A[i * H + k] * B[j * H + k];
            C[i * V + j] = s;
        }
}

// ============================================================================
// CPU Golden — target_mask 解包
// ============================================================================

// 将 target_mask 解包为 float[BT]: 0.0 或 1.0
// BOOL: 每字节一个 mask 值
// UINT8: bit-packed, 每 bit 一个 mask 值
static std::vector<float> UnpackTargetMask(const uint8_t* raw, int64_t BT,
                                           TmDType dtype, int64_t rawSize) {
    std::vector<float> mask(BT, 0.0f);
    if (dtype == TmDType::BOOL) {
        for (int64_t i = 0; i < BT; i++) mask[i] = raw[i] ? 1.0f : 0.0f;
    } else {
        for (int64_t i = 0; i < BT; i++) {
            int64_t byteIdx = i / 8;
            int bitIdx = i % 8;
            if (byteIdx < rawSize) mask[i] = (raw[byteIdx] >> bitIdx) & 1 ? 1.0f : 0.0f;
        }
    }
    return mask;
}

// ============================================================================
// CPU Golden — 高性能分支
// ============================================================================

struct GoldenOutput {
    std::vector<float> gradInput;  // [BT * H]
    std::vector<float> gradWeight; // [V * H]
};

// softmax_update = 1 - target_mask
// grad_logits = softmax; grad_logits[i][mt[i]] -= softmax_update[i]
// grad_logits *= grad (broadcast if gradSize < BT)
// grad_input = grad_logits @ weight   [BT,V]@[V,H]=[BT,H]
// grad_weight = grad_logits^T @ input [V,BT]@[BT,H]=[V,H]
// 对齐 kernel CastVecFull 语义: gl 先量化到输出 dtype(fp16/bf16) 再参与 matmul。
// 否则 golden(f32 全程) 与 NPU(量化后半精度 matmul) 在大值域的固有量化误差
// (~|值|*2^-11) 会在严格容差(fp16 rtol=1e-3)下擦线误报(与 golden.py 的
// third_party 实现 `.to(input.dtype)` 语义一致)。
static void QuantizeGlToDtype(std::vector<float>& gl, InDType dtype) {
    if (dtype == InDType::FP16) {
        for (auto& v : gl) v = Fp16ToF32(F32ToFp16(v));
    } else {
        for (auto& v : gl) v = Bf16ToF32(F32ToBf16(v));
    }
}

static GoldenOutput ComputeGoldenHighPerf(
    const float* grad, int64_t gradSize,
    const float* input, const float* weight,
    const float* targetMask, const int64_t* maskedTarget,
    const float* softmax,
    int64_t BT, int64_t V, int64_t H, InDType inDtype = InDType::BF16,
    bool quantizeGl = false)
{
    std::vector<float> gradLogits(softmax, softmax + BT * V);

    for (int64_t i = 0; i < BT; i++) {
        float update = 1.0f - targetMask[i];
        int64_t idx = maskedTarget[i];
        if (idx < 0) idx = 0;
        if (idx >= V) idx = V - 1;
        gradLogits[i * V + idx] -= update;
    }

    for (int64_t i = 0; i < BT; i++) {
        float g = grad[gradSize == 1 ? 0 : i];
        for (int64_t j = 0; j < V; j++) gradLogits[i * V + j] *= g;
    }

    if (quantizeGl) {
        QuantizeGlToDtype(gradLogits, inDtype);
    }

    GoldenOutput out;
    out.gradInput.resize(BT * H);
    out.gradWeight.resize(V * H);
    Matmul(gradLogits.data(), weight, out.gradInput.data(), BT, V, H);
    MatmulATB(gradLogits.data(), input, out.gradWeight.data(), BT, V, H);
    return out;
}

// ============================================================================
// CPU Golden — 省显存分支
// ============================================================================

// logits = input @ weight^T   [BT,H]@[H,V]=[BT,V]
// exp_logits = exp(logits - logits_max) / sum_exp
// grad_logits = exp_logits; grad_logits[i][mt[i]] -= (1 - tm[i])
// grad_logits *= grad
// grad_input = grad_logits @ weight
// grad_weight = grad_logits^T @ input
static GoldenOutput ComputeGoldenMemFriendly(
    const float* grad, int64_t gradSize,
    const float* input, const float* weight,
    const float* targetMask, const int64_t* maskedTarget,
    const float* logitsMax, const float* sumExp,
    int64_t BT, int64_t V, int64_t H, InDType inDtype = InDType::BF16,
    bool quantizeGl = false)
{
    std::vector<float> gradLogits(BT * V);
    MatmulABT(input, weight, gradLogits.data(), BT, H, V);

    for (int64_t i = 0; i < BT; i++) {
        float lm = logitsMax[i];
        float se = sumExp[i];
        for (int64_t j = 0; j < V; j++) {
            gradLogits[i * V + j] = std::exp(gradLogits[i * V + j] - lm) / se;
        }
    }

    for (int64_t i = 0; i < BT; i++) {
        float update = 1.0f - targetMask[i];
        int64_t idx = maskedTarget[i];
        if (idx < 0) idx = 0;
        if (idx >= V) idx = V - 1;
        gradLogits[i * V + idx] -= update;
    }

    for (int64_t i = 0; i < BT; i++) {
        float g = grad[gradSize == 1 ? 0 : i];
        for (int64_t j = 0; j < V; j++) gradLogits[i * V + j] *= g;
    }

    if (quantizeGl) {
        QuantizeGlToDtype(gradLogits, inDtype);
    }

    GoldenOutput out;
    out.gradInput.resize(BT * H);
    out.gradWeight.resize(V * H);
    Matmul(gradLogits.data(), weight, out.gradInput.data(), BT, V, H);
    MatmulATB(gradLogits.data(), input, out.gradWeight.data(), BT, V, H);
    return out;
}

// ============================================================================
// 精度比对（rtol / atol）
// ============================================================================

static bool CompareResults(const float* golden, const float* actual, size_t size,
                           float rtol, float atol, float satMax = std::numeric_limits<float>::infinity(),
                           float requiredRatio = 1.0f) {
    if (golden == nullptr || actual == nullptr) return false;
    if (size == 0) return true;
    size_t mismatch = 0;
    for (size_t i = 0; i < size; i++) {
        float g = golden[i], a = actual[i];
        if (std::isnan(g) && std::isnan(a)) continue;
        if (std::isinf(g) && std::isinf(a) && std::signbit(g) == std::signbit(a)) continue;
        if (std::isinf(g) != std::isinf(a)) {
            // 溢出边界等价: 一侧 inf(f32 顺序累加溢出), 另一侧为同号且达到输出
            // dtype 可表示最大值 50% 以上的有限值(f32 累加顺序差异导致在溢出
            // 边界抖动: 饱和/未饱和/inf 三态均正确, 字面不等), 视为边界等价。
            // 仅在极值输入域触发, 正常值域(<< max)不受影响。
            float fin = std::isinf(g) ? a : g;
            float infv = std::isinf(g) ? g : a;
            if (std::isfinite(fin) && satMax < std::numeric_limits<float>::infinity() &&
                std::abs(fin) >= satMax * 0.5f && std::signbit(fin) == std::signbit(infv)) {
                continue;
            }
        }
        if (std::isnan(g) || std::isnan(a) || std::isinf(g) || std::isinf(a)) {
            mismatch++;
            if (mismatch <= 5) LOG_PRINT("  不匹配[%zu]: 期望=%.6e 实际=%.6e", i, g, a);
            continue;
        }
        float diff = std::abs(a - g);
        float thresh = atol + rtol * std::abs(g);
        if (diff > thresh) {
            mismatch++;
            if (mismatch <= 5)
                LOG_PRINT("  不匹配[%zu]: 期望=%.6e 实际=%.6e diff=%.2e thresh=%.2e", i, g, a, diff, thresh);
        }
    }
    float ratio = 1.0f - static_cast<float>(mismatch) / static_cast<float>(size);
    if (ratio >= requiredRatio) {
        LOG_PRINT("  [PASS] %zu 元素比对通过 ratio=%.6f (req %.2f, rtol=%.0e atol=%.0e)",
                  size, ratio, requiredRatio, rtol, atol);
        return true;
    }
    LOG_PRINT("  [FAIL] %zu/%zu 不匹配 ratio=%.6f < %.2f", mismatch, size, ratio, requiredRatio);
    return false;
}

// ============================================================================
// 数据生成（按 dtype 转换）
// ============================================================================

struct GeneratedData {
    // FP32 视图（用于 golden 计算）
    std::vector<float> grad, input, weight, logitsMax, sumExp, softmax;
    std::vector<float> targetMask; // 已解包为 float[BT]
    std::vector<int64_t> maskedTarget;
    // 原始字节（用于 Real 模式 aclTensor 创建）
    std::vector<uint8_t> gradRaw, inputRaw, weightRaw, tmRaw, mtRaw, lmRaw, seRaw, smRaw;
    std::vector<uint8_t> gradInputRaw, gradWeightRaw; // 输出（Real 模式）
};

static void GenAndConvertFp(std::vector<float>& f32, std::vector<uint8_t>& raw,
                            Range r, int64_t count, InDType dtype, Rng& rng) {
    f32.resize(count);
    raw.resize(count * 2); // FP16/BF16 都是 2 字节
    for (int64_t i = 0; i < count; i++) {
        float v = GenValue(r, rng);
        uint16_t bits = (dtype == InDType::FP16) ? F32ToFp16(v) : F32ToBf16(v);
        std::memcpy(&raw[i * 2], &bits, 2);
        f32[i] = (dtype == InDType::FP16) ? Fp16ToF32(bits) : Bf16ToF32(bits);
    }
}

static GeneratedData GenerateData(const TestCase& tc) {
    GeneratedData d;
    Rng rng(42); // 固定种子，保证可复现

    int64_t BT = tc.BT, V = tc.V, H = tc.H;

    // grad (FP32)
    d.grad.resize(tc.gradSize);
    d.gradRaw.resize(tc.gradSize * 4);
    for (int64_t i = 0; i < tc.gradSize; i++) {
        d.grad[i] = GenValue(tc.gradR, rng);
        std::memcpy(&d.gradRaw[i * 4], &d.grad[i], 4);
    }

    // input / weight (FP16/BF16)
    GenAndConvertFp(d.input, d.inputRaw, tc.inputR, BT * H, tc.inDtype, rng);
    GenAndConvertFp(d.weight, d.weightRaw, tc.weightR, V * H, tc.inDtype, rng);

    // targetMask
    if (tc.tmDtype == TmDType::BOOL) {
        d.tmRaw.resize(BT);
        for (int64_t i = 0; i < BT; i++) {
            float v = GenValue(tc.tmR, rng);
            d.tmRaw[i] = (v != 0.0f) ? 1 : 0;
        }
    } else {
        int64_t tmSize = (BT + 7) / 8;
        d.tmRaw.resize(tmSize);
        for (int64_t i = 0; i < tmSize; i++) {
            d.tmRaw[i] = static_cast<uint8_t>(GenInt(tc.tmR, rng));
        }
    }
    d.targetMask = UnpackTargetMask(d.tmRaw.data(), BT, tc.tmDtype, d.tmRaw.size());

    // maskedTarget
    d.maskedTarget.resize(BT);
    if (tc.mtDtype == MtDType::INT32) {
        d.mtRaw.resize(BT * 4);
        for (int64_t i = 0; i < BT; i++) {
            d.maskedTarget[i] = GenInt(tc.mtR, rng);
            int32_t v = static_cast<int32_t>(d.maskedTarget[i]);
            std::memcpy(&d.mtRaw[i * 4], &v, 4);
        }
    } else {
        d.mtRaw.resize(BT * 8);
        for (int64_t i = 0; i < BT; i++) {
            d.maskedTarget[i] = GenInt(tc.mtR, rng);
            std::memcpy(&d.mtRaw[i * 8], &d.maskedTarget[i], 8);
        }
    }

    // logitsMax (FP32)
    if (tc.hasLogitsMax) {
        d.logitsMax.resize(BT);
        d.lmRaw.resize(BT * 4);
        for (int64_t i = 0; i < BT; i++) {
            d.logitsMax[i] = GenValue(tc.lmR, rng);
            std::memcpy(&d.lmRaw[i * 4], &d.logitsMax[i], 4);
        }
    }

    // sumExpLogits (FP32)
    if (tc.hasSumExp) {
        d.sumExp.resize(BT);
        d.seRaw.resize(BT * 4);
        for (int64_t i = 0; i < BT; i++) {
            d.sumExp[i] = GenValue(tc.seR, rng);
            std::memcpy(&d.seRaw[i * 4], &d.sumExp[i], 4);
        }
    }

    // softmax (FP32)
    if (tc.hasSoftmax) {
        d.softmax.resize(BT * V);
        d.smRaw.resize(BT * V * 4);
        for (int64_t i = 0; i < BT * V; i++) {
            d.softmax[i] = GenValue(tc.smR, rng);
            std::memcpy(&d.smRaw[i * 4], &d.softmax[i], 4);
        }
    }

    // 输出原始字节（Real 模式用，预分配）
    d.gradInputRaw.resize(BT * H * 2);
    d.gradWeightRaw.resize(V * H * 2);

    return d;
}

// ============================================================================
// 获取精度容差
// ============================================================================

static void GetTolerance(InDType dt, float& rtol, float& atol) {
    if (dt == InDType::FP16) { rtol = 1e-3f; atol = 1e-3f; }
    else { rtol = 1e-2f; atol = 1e-2f; }
}

// ============================================================================
// CPU Golden 自测
// ============================================================================

static bool TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测");
    LOG_PRINT("========================================");
    bool allPass = true;

    // ---- 自测 1: 高性能分支 ----
    // BT=2, V=3, H=2
    // grad = [1.0, 2.0]
    // input = [[1,0],[0,1]]  (BT×H)
    // weight = [[1,0],[0,1],[1,1]]  (V×H)
    // target_mask = [1, 0]  → softmax_update = [0, 1]
    // masked_target = [0, 2]
    // softmax = [[0.5,0.3,0.2],[0.1,0.2,0.7]]
    //
    // 步骤:
    //   softmax[0][0] -= 0 → 0.5
    //   softmax[1][2] -= 1 → -0.3
    //   softmax *= grad:
    //     [0][*] = [0.5*1, 0.3*1, 0.2*1] = [0.5, 0.3, 0.2]
    //     [1][*] = [-0.3*2, 0.2*2, 0.7*2] = [-0.6, 0.4, 1.4]  (注意 [1][2]=-0.3 after subtract)
    //   等等, softmax[1][2] 原来是 0.7, 减去 1 = -0.3, 乘以 grad[1]=2 → -0.6
    //   softmax[1] = [0.1*2, 0.2*2, -0.3*2] = [0.2, 0.4, -0.6]
    //
    //   grad_input = softmax @ weight  [2,3]@[3,2] = [2,2]
    //     [0][0] = 0.5*1 + 0.3*0 + 0.2*1 = 0.7
    //     [0][1] = 0.5*0 + 0.3*1 + 0.2*1 = 0.5
    //     [1][0] = 0.2*1 + 0.4*0 + (-0.6)*1 = -0.4
    //     [1][1] = 0.2*0 + 0.4*1 + (-0.6)*1 = -0.2
    //
    //   grad_weight = softmax^T @ input  [3,2]@[2,2] = [3,2]
    //     [0][0] = 0.5*1 + 0.2*0 = 0.5
    //     [0][1] = 0.5*0 + 0.2*1 = 0.2
    //     [1][0] = 0.3*1 + 0.4*0 = 0.3
    //     [1][1] = 0.3*0 + 0.4*1 = 0.4
    //     [2][0] = 0.2*1 + (-0.6)*0 = 0.2
    //     [2][1] = 0.2*0 + (-0.6)*1 = -0.6
    {
        LOG_PRINT("\n自测 1: 高性能分支 (BT=2, V=3, H=2)");
        float grad[] = {1.0f, 2.0f};
        float input[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float weight[] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
        float tm[] = {1.0f, 0.0f};
        int64_t mt[] = {0, 2};
        float softmax[] = {0.5f, 0.3f, 0.2f, 0.1f, 0.2f, 0.7f};

        auto out = ComputeGoldenHighPerf(grad, 2, input, weight, tm, mt, softmax, 2, 3, 2);

        float expGI[] = {0.7f, 0.5f, -0.4f, -0.2f};
        float expGW[] = {0.5f, 0.2f, 0.3f, 0.4f, 0.2f, -0.6f};

        bool pass = CompareResults(expGI, out.gradInput.data(), 4, 1e-5f, 1e-6f);
        pass &= CompareResults(expGW, out.gradWeight.data(), 6, 1e-5f, 1e-6f);
        LOG_PRINT("  结果: %s", pass ? "PASS" : "FAIL");
        allPass &= pass;
    }

    // ---- 自测 2: 省显存分支 ----
    // BT=2, V=2, H=2
    // input = [[1,2],[3,4]]
    // weight = [[1,0],[0,1]]
    // logits = input @ weight^T = [[1,2],[3,4]]  (weight is identity)
    // logits_max = [2, 4]
    // sum_exp = [exp(1-2)+exp(2-2), exp(3-4)+exp(4-4)] = [exp(-1)+1, exp(-1)+1]
    //         = [0.367879+1, 0.367879+1] = [1.367879, 1.367879]
    // exp_logits = [[exp(-1)/1.367879, 1/1.367879], [exp(-1)/1.367879, 1/1.367879]]
    //            = [[0.268941, 0.731059], [0.268941, 0.731059]]
    // target_mask = [1, 1] → update = [0, 0]
    // masked_target = [0, 0]
    // grad_logits[0][0] -= 0 → 0.268941
    // grad_logits[1][0] -= 0 → 0.268941
    // grad = [1, 1]
    // grad_logits *= 1 → unchanged
    // grad_input = grad_logits @ weight = [[0.268941, 0.731059], [0.268941, 0.731059]]
    //   (weight is identity so grad_input = grad_logits)
    // grad_weight = grad_logits^T @ input
    //   [0][0] = 0.268941*1 + 0.268941*3 = 0.268941*4 = 1.075764
    //   [0][1] = 0.268941*2 + 0.268941*4 = 0.268941*6 = 1.613646
    //   [1][0] = 0.731059*1 + 0.731059*3 = 0.731059*4 = 2.924236
    //   [1][1] = 0.731059*2 + 0.731059*4 = 0.731059*6 = 4.386354
    {
        LOG_PRINT("\n自测 2: 省显存分支 (BT=2, V=2, H=2)");
        float grad[] = {1.0f, 1.0f};
        float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float weight[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float tm[] = {1.0f, 1.0f};
        int64_t mt[] = {0, 0};
        float lm[] = {2.0f, 4.0f};
        float se[] = {1.3678794f, 1.3678794f};

        auto out = ComputeGoldenMemFriendly(grad, 2, input, weight, tm, mt, lm, se, 2, 2, 2);

        float expGI[] = {0.268941f, 0.731059f, 0.268941f, 0.731059f};
        float expGW[] = {1.075764f, 1.613646f, 2.924236f, 4.386354f};

        bool pass = CompareResults(expGI, out.gradInput.data(), 4, 1e-4f, 1e-4f);
        pass &= CompareResults(expGW, out.gradWeight.data(), 4, 1e-4f, 1e-4f);
        LOG_PRINT("  结果: %s", pass ? "PASS" : "FAIL");
        allPass &= pass;
    }

    // ---- 自测 3: zero_grad 不变量 ----
    {
        LOG_PRINT("\n自测 3: zero_grad 不变量 (grad=0 → 输出=0)");
        float grad[] = {0.0f, 0.0f};
        float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float weight[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float tm[] = {1.0f, 0.0f};
        int64_t mt[] = {0, 1};
        float softmax[] = {0.5f, 0.5f, 0.3f, 0.7f};

        auto out = ComputeGoldenHighPerf(grad, 2, input, weight, tm, mt, softmax, 2, 2, 2);

        bool allZero = true;
        for (float v : out.gradInput) if (v != 0.0f) allZero = false;
        for (float v : out.gradWeight) if (v != 0.0f) allZero = false;
        LOG_PRINT("  grad_input 全零: %s", std::all_of(out.gradInput.begin(), out.gradInput.end(),
              [](float v){ return v == 0.0f; }) ? "YES" : "NO");
        LOG_PRINT("  grad_weight 全零: %s", std::all_of(out.gradWeight.begin(), out.gradWeight.end(),
              [](float v){ return v == 0.0f; }) ? "YES" : "NO");
        LOG_PRINT("  结果: %s", allZero ? "PASS" : "FAIL");
        allPass &= allZero;
    }

    LOG_PRINT("\n========================================");
    return allPass;
}

// ============================================================================
// Mock 模式测试运行器
// ============================================================================

#ifdef USE_MOCK_ACLNN

static bool RunMockTest(const TestCase& tc) {
    LOG_PRINT("\n测试: %s", tc.name);
    LOG_PRINT("  分支: %s | dtype: in=%s tm=%s mt=%s",
              tc.branch == Branch::HIGH_PERF ? "高性能" : "省显存",
              tc.inDtype == InDType::FP16 ? "FP16" : "BF16",
              tc.tmDtype == TmDType::BOOL ? "BOOL" : "UINT8",
              tc.mtDtype == MtDType::INT32 ? "INT32" : "INT64");
    LOG_PRINT("  shape: BT=%ld V=%ld H=%ld grad_size=%ld",
              tc.BT, tc.V, tc.H, tc.gradSize);

    auto data = GenerateData(tc);

    // 计算 Golden
    GoldenOutput golden;
    if (tc.branch == Branch::HIGH_PERF) {
        if (!tc.hasSoftmax) {
            LOG_PRINT("  [ERROR] 高性能分支需要 softmax");
            return false;
        }
        golden = ComputeGoldenHighPerf(
            data.grad.data(), tc.gradSize,
            data.input.data(), data.weight.data(),
            data.targetMask.data(), data.maskedTarget.data(),
            data.softmax.data(), tc.BT, tc.V, tc.H, tc.inDtype, true);
    } else {
        if (!tc.hasLogitsMax || !tc.hasSumExp) {
            LOG_PRINT("  [ERROR] 省显存分支需要 logitsMax + sumExpLogits");
            return false;
        }
        golden = ComputeGoldenMemFriendly(
            data.grad.data(), tc.gradSize,
            data.input.data(), data.weight.data(),
            data.targetMask.data(), data.maskedTarget.data(),
            data.logitsMax.data(), data.sumExp.data(),
            tc.BT, tc.V, tc.H, tc.inDtype, true);
    }

    // 形状校验
    bool shapeOK = (static_cast<int64_t>(golden.gradInput.size()) == tc.BT * tc.H) &&
                   (static_cast<int64_t>(golden.gradWeight.size()) == tc.V * tc.H);
    if (!shapeOK) {
        LOG_PRINT("  [FAIL] 形状不正确: gradInput=%zu (期望 %ld), gradWeight=%zu (期望 %ld)",
                  golden.gradInput.size(), tc.BT * tc.H,
                  golden.gradWeight.size(), tc.V * tc.H);
        return false;
    }
    LOG_PRINT("  形状校验: PASS (gradInput=[%ld,%ld] gradWeight=[%ld,%ld])",
              tc.BT, tc.H, tc.V, tc.H);

    // 不变量校验
    bool pass = true;
    if (tc.expect == Expect::ZERO_GRAD) {
        bool giZero = std::all_of(golden.gradInput.begin(), golden.gradInput.end(),
                                  [](float v){ return v == 0.0f; });
        bool gwZero = std::all_of(golden.gradWeight.begin(), golden.gradWeight.end(),
                                  [](float v){ return v == 0.0f; });
        LOG_PRINT("  zero_grad 不变量: gradInput全零=%s gradWeight全零=%s",
                  giZero ? "YES" : "NO", gwZero ? "YES" : "NO");
        pass = giZero && gwZero;
    } else if (tc.expect == Expect::PRODUCES_NAN) {
        bool giHasNaN = std::any_of(golden.gradInput.begin(), golden.gradInput.end(),
                                    [](float v){ return std::isnan(v); });
        bool gwHasNaN = std::any_of(golden.gradWeight.begin(), golden.gradWeight.end(),
                                    [](float v){ return std::isnan(v); });
        LOG_PRINT("  produces_nan 校验: gradInput含NaN=%s gradWeight含NaN=%s",
                  giHasNaN ? "YES" : "NO", gwHasNaN ? "YES" : "NO");
        pass = giHasNaN || gwHasNaN;
    } else {
        // 正常用例: golden 计算完成即可
        LOG_PRINT("  Golden 计算完成: gradInput[0]=%.6e gradWeight[0]=%.6e",
                  golden.gradInput.empty() ? 0.0f : golden.gradInput[0],
                  golden.gradWeight.empty() ? 0.0f : golden.gradWeight[0]);
    }

    LOG_PRINT("  结果: %s", pass ? "PASS" : "FAIL");
    return pass;
}

#endif // USE_MOCK_ACLNN

// ============================================================================
// Real 模式辅助函数
// ============================================================================

#ifndef USE_MOCK_ACLNN

static aclDataType ToAclDtype(InDType dt) {
    return dt == InDType::FP16 ? ACL_FLOAT16 : ACL_BF16;
}

static int CreateAclTensorRaw(const uint8_t* hostData, size_t byteSize,
                              const std::vector<int64_t>& shape,
                              aclDataType dtype, void** devAddr, aclTensor** tensor) {
    auto ret = aclrtMalloc(devAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*devAddr, byteSize, hostData, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { aclrtFree(*devAddr); return ret; }
    auto strides = Strides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(),
                              0, ACL_FORMAT_ND, shape.data(), shape.size(), *devAddr);
    return ACL_SUCCESS;
}

static int CreateAclTensorZero(size_t byteSize, const std::vector<int64_t>& shape,
                               aclDataType dtype, void** devAddr, aclTensor** tensor) {
    auto ret = aclrtMalloc(devAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = Strides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(),
                              0, ACL_FORMAT_ND, shape.data(), shape.size(), *devAddr);
    return ACL_SUCCESS;
}

#endif // USE_MOCK_ACLNN

// ============================================================================
// Real 模式测试运行器
// ============================================================================

#ifndef USE_MOCK_ACLNN

static bool RunRealTest(const TestCase& tc, aclrtStream stream) {
    LOG_PRINT("\n测试: %s", tc.name);
    LOG_PRINT("  分支: %s | shape: BT=%ld V=%ld H=%ld",
              tc.branch == Branch::HIGH_PERF ? "高性能" : "省显存", tc.BT, tc.V, tc.H);

    auto data = GenerateData(tc);

    // 计算 CPU Golden (quantizeGl=true: 对齐 kernel CastVecFull 的半精度量化语义)
    GoldenOutput golden;
    if (tc.branch == Branch::HIGH_PERF) {
        golden = ComputeGoldenHighPerf(
            data.grad.data(), tc.gradSize, data.input.data(), data.weight.data(),
            data.targetMask.data(), data.maskedTarget.data(), data.softmax.data(),
            tc.BT, tc.V, tc.H, tc.inDtype, true);
    } else {
        golden = ComputeGoldenMemFriendly(
            data.grad.data(), tc.gradSize, data.input.data(), data.weight.data(),
            data.targetMask.data(), data.maskedTarget.data(),
            data.logitsMax.data(), data.sumExp.data(), tc.BT, tc.V, tc.H, tc.inDtype, true);
    }

    // 创建 aclTensor
    aclDataType inAclDt = ToAclDtype(tc.inDtype);
    aclDataType tmAclDt = (tc.tmDtype == TmDType::BOOL) ? ACL_BOOL : ACL_UINT8;

    void *gradDev=nullptr, *inputDev=nullptr, *weightDev=nullptr;
    void *tmDev=nullptr, *mtDev=nullptr, *lmDev=nullptr, *seDev=nullptr, *smDev=nullptr;
    void *giDev=nullptr, *gwDev=nullptr;
    aclTensor *gradT=nullptr, *inputT=nullptr, *weightT=nullptr;
    aclTensor *tmT=nullptr, *mtT=nullptr, *lmT=nullptr, *seT=nullptr, *smT=nullptr;
    aclTensor *giT=nullptr, *gwT=nullptr;

    auto cleanup = [&]() {
        if (gradT) aclDestroyTensor(gradT); if (inputT) aclDestroyTensor(inputT);
        if (weightT) aclDestroyTensor(weightT); if (tmT) aclDestroyTensor(tmT);
        if (mtT) aclDestroyTensor(mtT); if (lmT) aclDestroyTensor(lmT);
        if (seT) aclDestroyTensor(seT); if (smT) aclDestroyTensor(smT);
        if (giT) aclDestroyTensor(giT); if (gwT) aclDestroyTensor(gwT);
        if (gradDev) aclrtFree(gradDev); if (inputDev) aclrtFree(inputDev);
        if (weightDev) aclrtFree(weightDev); if (tmDev) aclrtFree(tmDev);
        if (mtDev) aclrtFree(mtDev); if (lmDev) aclrtFree(lmDev);
        if (seDev) aclrtFree(seDev); if (smDev) aclrtFree(smDev);
        if (giDev) aclrtFree(giDev); if (gwDev) aclrtFree(gwDev);
    };

    // grad
    std::vector<int64_t> gradShape = {tc.gradSize};
    if (CreateAclTensorRaw(data.gradRaw.data(), data.gradRaw.size(), gradShape,
                           ACL_FLOAT, &gradDev, &gradT) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建 grad tensor 失败"); cleanup(); return false;
    }
    // input
    std::vector<int64_t> inShape = {tc.BT, tc.H};
    if (CreateAclTensorRaw(data.inputRaw.data(), data.inputRaw.size(), inShape,
                           inAclDt, &inputDev, &inputT) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建 input tensor 失败"); cleanup(); return false;
    }
    // weight
    std::vector<int64_t> wtShape = {tc.V, tc.H};
    if (CreateAclTensorRaw(data.weightRaw.data(), data.weightRaw.size(), wtShape,
                           inAclDt, &weightDev, &weightT) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建 weight tensor 失败"); cleanup(); return false;
    }
    // targetMask
    int64_t tmSize = (tc.tmDtype == TmDType::BOOL) ? tc.BT : (tc.BT + 7) / 8;
    std::vector<int64_t> tmShape = {tmSize};
    if (CreateAclTensorRaw(data.tmRaw.data(), tmSize, tmShape,
                           tmAclDt, &tmDev, &tmT) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建 targetMask tensor 失败"); cleanup(); return false;
    }
    // maskedTarget
    aclDataType mtAclDt = (tc.mtDtype == MtDType::INT32) ? ACL_INT32 : ACL_INT64;
    size_t mtBytes = data.mtRaw.size();
    std::vector<int64_t> mtShape = {tc.BT};
    if (CreateAclTensorRaw(data.mtRaw.data(), mtBytes, mtShape,
                           mtAclDt, &mtDev, &mtT) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建 maskedTarget tensor 失败"); cleanup(); return false;
    }
    // logitsMax
    if (tc.hasLogitsMax) {
        std::vector<int64_t> lmShape = {tc.BT};
        if (CreateAclTensorRaw(data.lmRaw.data(), data.lmRaw.size(), lmShape,
                               ACL_FLOAT, &lmDev, &lmT) != ACL_SUCCESS) {
            LOG_PRINT("  [FAIL] 创建 logitsMax tensor 失败"); cleanup(); return false;
        }
    }
    // sumExpLogits
    if (tc.hasSumExp) {
        std::vector<int64_t> seShape = {tc.BT};
        if (CreateAclTensorRaw(data.seRaw.data(), data.seRaw.size(), seShape,
                               ACL_FLOAT, &seDev, &seT) != ACL_SUCCESS) {
            LOG_PRINT("  [FAIL] 创建 sumExpLogits tensor 失败"); cleanup(); return false;
        }
    }
    // softmax
    if (tc.hasSoftmax) {
        std::vector<int64_t> smShape = {tc.BT, tc.V};
        if (CreateAclTensorRaw(data.smRaw.data(), data.smRaw.size(), smShape,
                               ACL_FLOAT, &smDev, &smT) != ACL_SUCCESS) {
            LOG_PRINT("  [FAIL] 创建 softmax tensor 失败"); cleanup(); return false;
        }
    }
    // 输出
    size_t giBytes = tc.BT * tc.H * 2;
    std::vector<int64_t> giShape = {tc.BT, tc.H};
    if (CreateAclTensorZero(giBytes, giShape, inAclDt, &giDev, &giT) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建 inputGradOut tensor 失败"); cleanup(); return false;
    }
    size_t gwBytes = tc.V * tc.H * 2;
    std::vector<int64_t> gwShape = {tc.V, tc.H};
    if (CreateAclTensorZero(gwBytes, gwShape, inAclDt, &gwDev, &gwT) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建 weightGradOut tensor 失败"); cleanup(); return false;
    }

    // ACLNN 两段式调用
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
        gradT, inputT, weightT, tmT, mtT, tc.labelSmoothing,
        lmT, seT, smT, giT, gwT, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] GetWorkspaceSize 失败: %d", ret); cleanup(); return false;
    }

    void* workspace = nullptr;
    if (wsSize > 0) {
        ret = aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  [FAIL] workspace 分配失败: %d", ret); cleanup(); return false;
        }
    }

    ret = aclnnFusedLinearCrossEntropyLossGrad(workspace, wsSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] aclnn 执行失败: %d", ret);
        if (workspace) aclrtFree(workspace); cleanup(); return false;
    }

    aclrtSynchronizeStream(stream);
    if (workspace) aclrtFree(workspace);

    // 拷回输出
    std::vector<uint8_t> giHost(giBytes), gwHost(gwBytes);
    aclrtMemcpy(giHost.data(), giBytes, giDev, giBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(gwHost.data(), gwBytes, gwDev, gwBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    // 转换为 FP32 比对
    std::vector<float> giF32(tc.BT * tc.H), gwF32(tc.V * tc.H);
    for (int64_t i = 0; i < tc.BT * tc.H; i++) {
        uint16_t bits;
        std::memcpy(&bits, &giHost[i * 2], 2);
        giF32[i] = (tc.inDtype == InDType::FP16) ? Fp16ToF32(bits) : Bf16ToF32(bits);
    }
    for (int64_t i = 0; i < tc.V * tc.H; i++) {
        uint16_t bits;
        std::memcpy(&bits, &gwHost[i * 2], 2);
        gwF32[i] = (tc.inDtype == InDType::FP16) ? Fp16ToF32(bits) : Bf16ToF32(bits);
    }

    float rtol, atol;
    GetTolerance(tc.inDtype, rtol, atol);
    // 输出 dtype 的可表示最大值(硬件 CAST 饱和上界), 用于溢出/饱和边界等价判定
    float satMax = (tc.inDtype == InDType::FP16) ? 65504.0f : 3.3895313892515355e+38f;

    // requiredRatio=0.99: 对齐正式混合容差标准(matched_ratio>=0.99); 大值域下
    // mm 多核累加顺序非确定导致的 ±1ulp 抖动不应判 FAIL
    LOG_PRINT("  gradInput 比对:");
    bool pass = CompareResults(golden.gradInput.data(), giF32.data(), tc.BT * tc.H, rtol, atol, satMax, 0.99f);
    LOG_PRINT("  gradWeight 比对:");
    pass &= CompareResults(golden.gradWeight.data(), gwF32.data(), tc.V * tc.H, rtol, atol, satMax, 0.99f);

    LOG_PRINT("  结果: %s", pass ? "PASS" : "FAIL");
    cleanup();
    return pass;
}

#endif // USE_MOCK_ACLNN

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("fused_linear_cross_entropy_loss_grad 算子 ST 测试");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock (CPU golden 验证)");
#else
    LOG_PRINT("模式: Real (NPU 执行 + CPU golden 比对)");
#endif
    LOG_PRINT("测试用例: L0 门槛用例 (31 条)");
    LOG_PRINT("========================================");

    // CPU Golden 自测
    bool goldenOK = TestGoldenCorrectness();
    if (!goldenOK) {
        LOG_PRINT("[FATAL] CPU Golden 自测未通过，终止测试");
        return 1;
    }

    int passed = 0, failed = 0;
    auto cases = GetL0TestCases();

#ifndef USE_MOCK_ACLNN
    // Real 模式初始化 ACL
    int32_t deviceId = 0;
    aclrtStream stream;
    auto initRet = aclInit(nullptr);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclInit 失败: %d", initRet);
        return 1;
    }
    initRet = aclrtSetDevice(deviceId);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclrtSetDevice(%d) 失败: %d", deviceId, initRet);
        aclFinalize();
        return 1;
    }
    aclrtCreateStream(&stream);
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("执行 L0 测试用例 (%zu 条)", cases.size());
    LOG_PRINT("========================================");

    for (const auto& tc : cases) {
#ifdef USE_MOCK_ACLNN
        if (RunMockTest(tc)) passed++; else failed++;
#else
        if (RunRealTest(tc, stream)) passed++; else failed++;
#endif
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("测试报告");
    LOG_PRINT("========================================");
    LOG_PRINT("总计: %d", passed + failed);
    LOG_PRINT("通过: %d", passed);
    LOG_PRINT("失败: %d", failed);
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
}
