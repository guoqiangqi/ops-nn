/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =====================================================================================================
// ApplyFtrl 算子 C++ 原生 ST 测试（B 轨道，迭代二：多 shape L0+L1 用例，CSV 驱动）
//
// 真值源:
//   - 数学语义/公式 : docs/spec.yaml::math_semantics.formula （FTRL-proximal，逐元素，内部 fp32）
//   - 精度阈值       : docs/spec.yaml::numerical_tolerance.per_dtype （fp16 2^-10 / bf16 2^-7 / fp32 2^-13，MERE/MARE）
//   - 边界/不变量    : docs/spec.yaml::boundary_conditions / math_semantics.invariants(accum_out_nonneg)
//   - 极端输入       : docs/spec.yaml::extreme_inputs （grad NaN / accum_new=0 0^负幂 / lr=0 除零 → Inf/NaN）
//   - L0/L1 用例     : tests/st/testcases/aclnnApplyFtrl_l{0,1}_test_cases.csv
//                      （L0=11 / L1=506；本文件在运行时解析 CSV 装配黑盒用例，CSV 即唯一黑盒清单）
//   - 三输出原地写回 : docs/TEST.md §11（output_tensor_indexes (8,9,10) 重映射到输入槽位 0/1/2 = var/accum/linear）
//
// 路由（docs/TEST.md §2）:
//   - 首选 C++ 原生 ST：调 aclnnApplyFtrlGetWorkspaceSize / aclnnApplyFtrl（registry-invoke 派生 aclnn 两段式）。
//   - Mock 模式（-DUSE_MOCK=ON → USE_MOCK_ACLNN）：无 NPU，CPU golden 自测 + L0+L1 全用例框架直通（迭代二验收线）。
//   - Real 模式：var/accum/linear 作为 ref 原地更新，回读三块存储分别与 golden 对拍。
//
// ApplyFtrl 无 CANN 已部署 aclnn、无 torch 等价：golden 按 spec formula 在 fp64 上实现（对标 tf.raw_ops.ApplyFtrl
// / canndev apply_ftrl_d.py）。三输出 var/accum/linear 全比对。
//
// 迭代二变更:
//   1) 用例来源由硬编码改为运行时解析 L0/L1 CSV（多 shape × 3 dtype × 标量 0-D/[1] × 空 tensor × 极端输入）。
//   2) 比对器内化穿刺经验（PROBE_SUMMARY #3）：golden 近零元素改走绝对容差，规避 MERE/MARE 近零飙升误报。
//   3) 取值范围支持 NaN（极端 grad-NaN 用例）。
//   4) 执行后输出黑盒执行清单（manifest CSV）：逐用例 level/dtype/shape/三输出 PASS + MERE/MARE。
// =====================================================================================================

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <limits>

#ifndef ST_TESTCASES_DIR
#define ST_TESTCASES_DIR ""  // CMake 注入 ${CMAKE_CURRENT_SOURCE_DIR}/testcases；缺省回退到硬编码 L0
#endif

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_apply_ftrl.h"
#endif

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// =====================================================================================================
// dtype 抽象
// =====================================================================================================
enum class DType { FP32, FP16, BF16 };

static const char* DTypeName(DType t) {
    switch (t) {
        case DType::FP32: return "float32";
        case DType::FP16: return "float16";
        case DType::BF16: return "bfloat16";
    }
    return "?";
}

// 精度阈值（spec.yaml::numerical_tolerance.per_dtype；社区标准 MERE/MARE）
//   FLOAT16  : 2^-10 ≈ 9.77e-4
//   BFLOAT16 : 2^-7  ≈ 7.81e-3
//   FLOAT32  : 2^-13 ≈ 1.22e-4
static double ThresholdOf(DType t) {
    switch (t) {
        case DType::FP16: return 9.765625e-4;     // 2^-10
        case DType::BF16: return 7.8125e-3;       // 2^-7
        case DType::FP32: return 1.220703125e-4;  // 2^-13
    }
    return 1.220703125e-4;
}

// =====================================================================================================
// float <-> fp16 / bf16 转换（round-to-nearest-even）
// =====================================================================================================
static uint16_t F32ToF16(float value) {
    uint32_t f;
    std::memcpy(&f, &value, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;

    if (((f >> 23) & 0xFFu) == 0xFFu) {  // Inf / NaN
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);  // overflow -> Inf
    if (exp <= 0) {                                     // subnormal / zero
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t hm = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (hm & 1u))) hm++;
        return (uint16_t)(sign | hm);
    }
    uint16_t h = (uint16_t)(sign | (uint32_t)(exp << 10) | (mant >> 13));
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return h;
}

static float F16ToF32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static uint16_t F32ToBF16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    if (((x >> 23) & 0xFFu) == 0xFFu && (x & 0x7FFFFFu)) {  // NaN
        return (uint16_t)((x >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((x >> 16) & 1u);  // round-to-nearest-even
    x += bias;
    return (uint16_t)(x >> 16);
}

static float BF16ToF32(uint16_t h) {
    uint32_t x = (uint32_t)h << 16;
    float out;
    std::memcpy(&out, &x, sizeof(out));
    return out;
}

// 将 double 经过目标 dtype 一次"存储舍入"再升回 double（模拟 device dtype 存储）
static double RoundTripDType(double v, DType t) {
    float f = (float)v;
    switch (t) {
        case DType::FP32: return (double)f;
        case DType::FP16: return (double)F16ToF32(F32ToF16(f));
        case DType::BF16: return (double)BF16ToF32(F32ToBF16(f));
    }
    return v;
}

// =====================================================================================================
// 辅助
// =====================================================================================================
static int64_t Numel(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

static std::string ShapeStr(const std::vector<int64_t>& shape) {
    std::string s = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        s += std::to_string(shape[i]);
        if (i + 1 < shape.size()) s += ",";
    }
    s += ")";
    return s;
}

// =====================================================================================================
// CPU Golden（spec.yaml::math_semantics.formula；逐元素，RHS 为更新前值；fp64 高精度参考）
//
//   accum_new      = accum + grad * grad
//   accum_new_pow  = accum_new ** (-lr_power)
//   accum_pow      = accum     ** (-lr_power)
//   linear_t       = linear + grad - ((accum_new_pow - accum_pow) / lr) * var
//   quadratic      = accum_new_pow / lr + 2 * l2
//   x_res          = sign(linear_t) * l1 - linear_t
//   var(out)       = |linear_t| > l1 ? x_res / quadratic : 0
//   accum(out)     = accum_new
//   linear(out)    = linear_t
// =====================================================================================================
static void ComputeFtrlGolden(const std::vector<double>& var, const std::vector<double>& accum,
                              const std::vector<double>& linear, const std::vector<double>& grad,
                              double lr, double l1, double l2, double lr_power,
                              std::vector<double>& var_out, std::vector<double>& accum_out,
                              std::vector<double>& linear_out) {
    size_t n = var.size();
    var_out.resize(n);
    accum_out.resize(n);
    linear_out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        double accum_new = accum[i] + grad[i] * grad[i];
        double accum_new_pow = std::pow(accum_new, -lr_power);
        double accum_pow = std::pow(accum[i], -lr_power);
        double linear_t = linear[i] + grad[i] - ((accum_new_pow - accum_pow) / lr) * var[i];
        double quadratic = accum_new_pow / lr + 2.0 * l2;
        double sgn = (linear_t > 0.0) ? 1.0 : ((linear_t < 0.0) ? -1.0 : 0.0);
        double x_res = sgn * l1 - linear_t;
        var_out[i] = (std::fabs(linear_t) > l1) ? (x_res / quadratic) : 0.0;
        accum_out[i] = accum_new;
        linear_out[i] = linear_t;
    }
}

// =====================================================================================================
// 精度比对（MERE/MARE，NaN/Inf 感知 + 近零绝对容差；用于三输出逐张量比对）
//   通过条件: special_mismatch==0 AND near_zero_fail==0 AND MERE < threshold AND MARE < 10*threshold
//   MERE = avg(|a - g| / (|g| + 1e-7)),  MARE = max(同式)，仅对「非近零」golden 元素聚合。
//
//   NaN/Inf 感知（spec extreme_inputs）: 同为 NaN 视为一致；同号 Inf 视为一致；否则计 special_mismatch。
//
//   近零绝对容差（PROBE_SUMMARY #3 / spec metric=max_relative，rtol=atol=threshold）:
//     穿刺证实 MERE/MARE 对 golden 近零元素脆弱（分母 |g|+1e-7≈1e-7，微小绝对误差被放大到伪超标）。
//     处置：|golden| <= near_zero(=threshold) 的元素改用绝对容差判定（|a-g| <= atol=threshold），
//     不计入相对 MERE/MARE 聚合，仅在越界时记 near_zero_fail。var=0 短路分支（|linear_t|<=l1）即典型近零元素。
// =====================================================================================================
struct CompareStat {
    bool pass = true;
    double mere = 0.0;
    double mare = 0.0;
    size_t rel_n = 0;          // 参与相对聚合的元素数（非近零、非特殊值）
    size_t near_zero_n = 0;    // 近零元素数（走绝对容差）
    int near_zero_fail = 0;    // 近零元素绝对容差越界数
    int special_mismatch = 0;  // NaN/Inf 不一致数
};

static CompareStat CompareResults(const char* tag, const std::vector<double>& golden,
                                  const std::vector<double>& actual, double threshold) {
    CompareStat st;
    size_t n = golden.size();
    if (n == 0) {
        LOG_PRINT("    [%s] 空张量(0 元素)，跳过数值比对 -> PASS", tag);
        return st;
    }
    if (actual.size() != n) {
        LOG_PRINT("    [%s] [FAIL] 元素数不一致 golden=%zu actual=%zu", tag, n, actual.size());
        st.pass = false;
        return st;
    }
    const double atol = threshold;       // spec: rtol=atol=threshold（per_dtype）
    const double near_zero = threshold;  // |golden| 低于此阈值走绝对容差
    double sum = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = golden[i], a = actual[i];
        bool gnan = std::isnan(g), anan = std::isnan(a);
        if (gnan || anan) {
            if (gnan && anan) continue;  // 同为 NaN，一致
            st.special_mismatch++;
            continue;
        }
        bool ginf = std::isinf(g), ainf = std::isinf(a);
        if (ginf || ainf) {
            if (ginf && ainf && ((g > 0) == (a > 0))) continue;  // 同号 Inf，一致
            st.special_mismatch++;
            continue;
        }
        if (std::fabs(g) <= near_zero) {  // 近零 golden -> 绝对容差（穿刺经验）
            st.near_zero_n++;
            if (std::fabs(a - g) > atol) st.near_zero_fail++;
            continue;
        }
        double rel = std::fabs(a - g) / (std::fabs(g) + 1e-7);
        sum += rel;
        if (rel > mx) mx = rel;
        st.rel_n++;
    }
    st.mere = (st.rel_n > 0) ? (sum / (double)st.rel_n) : 0.0;
    st.mare = mx;
    double mare_th = 10.0 * threshold;
    st.pass = (st.special_mismatch == 0) && (st.near_zero_fail == 0) && (st.mere < threshold) &&
              (st.mare < mare_th);
    if (st.pass) {
        LOG_PRINT("    [%s] [PASS] MERE=%.3e MARE=%.3e (th=%.3e, 10x=%.3e, rel_n=%zu, nz=%zu, n=%zu)", tag,
                  st.mere, st.mare, threshold, mare_th, st.rel_n, st.near_zero_n, n);
    } else {
        LOG_PRINT("    [%s] [FAIL] MERE=%.3e MARE=%.3e (th=%.3e, 10x=%.3e) special=%d nz_fail=%d", tag, st.mere,
                  st.mare, threshold, mare_th, st.special_mismatch, st.near_zero_fail);
    }
    return st;
}

// 不变量校验：accum_out 恒非负（spec.yaml::math_semantics.invariants.accum_out_nonneg）
static bool CheckAccumNonNeg(const std::vector<double>& accum_out) {
    for (double v : accum_out) {
        if (!std::isnan(v) && v < 0.0) return false;
    }
    return true;
}

// =====================================================================================================
// CPU Golden 正确性自测（手算真值，捕获公式实现 bug）
// =====================================================================================================
static bool TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测（手算真值对拍）");
    LOG_PRINT("========================================");
    bool all = true;

    // 用例 G1：|linear_t| > l1 分支（l1=0）
    //   var=1, accum=1, linear=1, grad=1, lr=1, l1=0, l2=0, lr_power=0.5
    //   accum_new=2; anp=2^-0.5=0.7071067811865476; ap=1^-0.5=1
    //   linear_t = 1 + 1 - ((0.7071067811865476-1)/1)*1 = 2.292893218813452
    //   quad = 0.7071067811865476/1 + 0 = 0.7071067811865476
    //   x_res = sign(+)*0 - 2.292893218813452 = -2.292893218813452
    //   var_out = -2.292893218813452 / 0.7071067811865476 = -3.242640687119285
    //   accum_out = 2; linear_out = 2.292893218813452
    {
        std::vector<double> var{1.0}, accum{1.0}, linear{1.0}, grad{1.0};
        std::vector<double> vo, ao, lo;
        ComputeFtrlGolden(var, accum, linear, grad, 1.0, 0.0, 0.0, 0.5, vo, ao, lo);
        double ev = -3.242640687119285, ea = 2.0, el = 2.292893218813452;
        bool ok = std::fabs(vo[0] - ev) < 1e-9 && std::fabs(ao[0] - ea) < 1e-9 && std::fabs(lo[0] - el) < 1e-9;
        LOG_PRINT("  G1 (|linear|>l1): var=%.12f(exp %.12f) accum=%.6f linear=%.12f -> %s", vo[0], ev, ao[0],
                  lo[0], ok ? "PASS" : "FAIL");
        all &= ok;
    }

    // 用例 G2：|linear_t| <= l1 软阈值短路分支（var_out = 0）
    //   var=2, accum=4, linear=0.05, grad=0, lr=1, l1=0.1, l2=0, lr_power=0.5
    //   accum_new=4; anp=ap=4^-0.5=0.5; linear_t = 0.05 + 0 - 0 = 0.05
    //   |0.05| <= 0.1 -> var_out=0; accum_out=4; linear_out=0.05
    {
        std::vector<double> var{2.0}, accum{4.0}, linear{0.05}, grad{0.0};
        std::vector<double> vo, ao, lo;
        ComputeFtrlGolden(var, accum, linear, grad, 1.0, 0.1, 0.0, 0.5, vo, ao, lo);
        bool ok = std::fabs(vo[0] - 0.0) < 1e-12 && std::fabs(ao[0] - 4.0) < 1e-12 &&
                  std::fabs(lo[0] - 0.05) < 1e-9;
        LOG_PRINT("  G2 (|linear|<=l1->0): var=%.12f(exp 0) accum=%.6f linear=%.6f -> %s", vo[0], ao[0], lo[0],
                  ok ? "PASS" : "FAIL");
        all &= ok;
    }

    // 用例 G3：l2 影响 quadratic（var=0, accum=1, linear=-0.5, grad=0, lr=0.5, l1=0, l2=1, lr_power=1）
    //   accum_new=1; anp=1^-1=1; ap=1; linear_t = -0.5 + 0 - ((1-1)/0.5)*0 = -0.5
    //   quad = 1/0.5 + 2*1 = 2 + 2 = 4; |−0.5|>0 -> x_res = sign(-)*0 - (-0.5) = 0.5
    //   var_out = 0.5/4 = 0.125; accum_out=1; linear_out=-0.5
    {
        std::vector<double> var{0.0}, accum{1.0}, linear{-0.5}, grad{0.0};
        std::vector<double> vo, ao, lo;
        ComputeFtrlGolden(var, accum, linear, grad, 0.5, 0.0, 1.0, 1.0, vo, ao, lo);
        bool ok = std::fabs(vo[0] - 0.125) < 1e-12 && std::fabs(ao[0] - 1.0) < 1e-12 &&
                  std::fabs(lo[0] - (-0.5)) < 1e-12;
        LOG_PRINT("  G3 (l2 in quad): var=%.12f(exp 0.125) accum=%.6f linear=%.6f -> %s", vo[0], ao[0], lo[0],
                  ok ? "PASS" : "FAIL");
        all &= ok;
    }

    LOG_PRINT("----------------------------------------");
    LOG_PRINT("CPU Golden 自测: %s", all ? "全部 PASS" : "存在 FAIL");
    LOG_PRINT("========================================");
    return all;
}

// =====================================================================================================
// 精度比对器辨别力自测：证明 CompareResults 既能正确 PASS 合规数据，又能正确 FAIL 越界数据。
// （该比对器是 Real 模式的判定闸门，必须验证其不会漏报。）
// =====================================================================================================
static bool TestComparatorCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("精度比对器(MERE/MARE) 辨别力自测");
    LOG_PRINT("========================================");
    bool all = true;
    double th = ThresholdOf(DType::FP32);  // 1.22e-4
    std::vector<double> g(64);
    for (size_t i = 0; i < g.size(); ++i) g[i] = 1.0 + 0.01 * (double)i;

    // T1: 完全一致 -> PASS
    {
        CompareStat s = CompareResults("T1-exact", g, g, th);
        bool ok = s.pass && s.mere == 0.0 && s.mare == 0.0;
        LOG_PRINT("  T1 exact-match expect PASS -> %s", ok ? "OK" : "WRONG");
        all &= ok;
    }
    // T2: 相对误差 0.3*th（合规）-> PASS
    {
        std::vector<double> a = g;
        for (auto& v : a) v *= (1.0 + 0.3 * th);
        CompareStat s = CompareResults("T2-in-tol", g, a, th);
        bool ok = s.pass;
        LOG_PRINT("  T2 within-tol expect PASS -> %s", ok ? "OK" : "WRONG");
        all &= ok;
    }
    // T3: 相对误差 5*th（MERE 越界）-> 必须 FAIL
    {
        std::vector<double> a = g;
        for (auto& v : a) v *= (1.0 + 5.0 * th);
        CompareStat s = CompareResults("T3-mere-bad", g, a, th);
        bool ok = !s.pass;
        LOG_PRINT("  T3 MERE-out-of-tol expect FAIL -> %s", ok ? "OK" : "WRONG");
        all &= ok;
    }
    // T4: 单元素 50*th（MARE 越界）其余一致 -> 必须 FAIL
    {
        std::vector<double> a = g;
        a[7] *= (1.0 + 50.0 * th);
        CompareStat s = CompareResults("T4-mare-bad", g, a, th);
        bool ok = !s.pass;
        LOG_PRINT("  T4 MARE-out-of-tol expect FAIL -> %s", ok ? "OK" : "WRONG");
        all &= ok;
    }
    // T5: NaN/Inf 感知
    {
        std::vector<double> gn{std::nan(""), std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(), 1.0};
        std::vector<double> a_ok{std::nan(""), std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(), 1.0};
        std::vector<double> a_bad{std::nan(""), std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity(), 1.0};  // -Inf vs +Inf
        CompareStat s_ok = CompareResults("T5-nan-inf-match", gn, a_ok, th);
        CompareStat s_bad = CompareResults("T5-inf-signflip", gn, a_bad, th);
        bool ok = s_ok.pass && !s_bad.pass;
        LOG_PRINT("  T5 NaN/Inf-aware (match PASS, sign-flip FAIL) -> %s", ok ? "OK" : "WRONG");
        all &= ok;
    }

    LOG_PRINT("----------------------------------------");
    LOG_PRINT("比对器辨别力自测: %s", all ? "全部 PASS" : "存在 WRONG");
    LOG_PRINT("========================================");
    return all;
}

// =====================================================================================================
// L0 用例定义（逐条转写 aclnnApplyFtrl_l0_test_cases.csv）
//   scalar1d[k]: lr/l1/l2/lr_power 是否为 1 元素 1-D [1]（true）或 0-D 标量 [] （false）
//   range[8]   : var/accum/linear/grad/lr/l1/l2/lr_power 的取值范围 [lo, hi]
// =====================================================================================================
struct Range {
    double lo, hi;
};

struct FtrlCase {
    std::string name;
    std::vector<int64_t> shape;  // var/accum/linear/grad（同 shape）
    DType dtype;
    std::array<bool, 4> scalar1d;  // lr,l1,l2,lr_power
    std::array<Range, 8> range;    // var,accum,linear,grad,lr,l1,l2,lr_power
    std::string level = "L0";      // L0 / L1（用于分级报告与 manifest；置末尾以兼容硬编码 L0 聚合初始化）
};

static std::vector<FtrlCase> GetL0Cases() {
    return {
        {"L0_001", {512}, DType::BF16, {false, false, false, false},
         {{{1, 2}, {2, 10}, {2, 10}, {0.01, 1}, {1, 2}, {0, 0.001}, {0.001, 0.01}, {-1, -0.01}}}},
        {"L0_002", {32, 2, 2, 1, 32, 2, 1, 7}, DType::FP16, {true, true, true, true},
         {{{-1, -0.01}, {10, 1000}, {-100, 100}, {1, 2}, {0.001, 0.01}, {0, 0}, {0, 0.001}, {0.01, 1}}}},
        {"L0_003", {512, 1, 1, 6}, DType::FP32, {true, true, false, true},
         {{{-10, -2}, {1, 2}, {1, 2}, {-0.01, 0.01}, {0.01, 1}, {1, 2}, {0.01, 1}, {-2, -1}}}},
        {"L0_004", {1, 512, 1, 6, 1, 2, 4}, DType::BF16, {false, true, true, false},
         {{{-100, 100}, {0.01, 1}, {-10, -2}, {-2, -1}, {0.01, 100}, {0.01, 1}, {0, 0}, {1, 2}}}},
        {"L0_005", {512, 1, 24}, DType::BF16, {false, false, true, false},
         {{{-0.01, 0}, {2, 10}, {-1, -0.01}, {-100, 100}, {0.01, 1}, {0.001, 0.01}, {1, 2}, {-2, -1}}}},
        {"L0_006", {34, 374}, DType::FP16, {true, true, false, true},
         {{{0.01, 1}, {0.001, 0.01}, {-2, -1}, {2, 10}, {0.001, 0.01}, {0.001, 0.01}, {0, 0.001}, {1, 2}}}},
        {"L0_007", {45, 2, 3, 1, 7}, DType::BF16, {true, false, true, true},
         {{{-1, 1}, {0.01, 1}, {-0.01, 0.01}, {-1, 1}, {0.01, 100}, {0, 0.001}, {1, 2}, {-2, -1}}}},
        {"L0_008", {32, 38, 2, 6, 1, 3}, DType::FP16, {false, true, false, true},
         {{{-2, -1}, {2, 10}, {0.01, 1}, {-1, -0.01}, {0.01, 1}, {1, 2}, {0, 0.001}, {0.01, 1}}}},
        {"L0_009", {2, 512}, DType::FP16, {false, true, false, true},
         {{{2, 10}, {0.01, 100}, {-1, 1}, {1, 2}, {0.001, 0.01}, {0, 0}, {0, 0}, {0.01, 1}}}},
        {"L0_010", {1, 288, 26, 1, 5}, DType::FP16, {false, false, true, false},
         {{{0, 0.01}, {10, 1000}, {-1, -0.01}, {-10, -2}, {0.01, 1}, {0, 0.001}, {0, 0.001}, {-2, -1}}}},
        {"L0_011_empty_tensor", {0, 3}, DType::BF16, {true, true, true, true},
         {{{1, 2}, {2, 10}, {2, 10}, {0.01, 1}, {1, 2}, {0, 0.001}, {0.001, 0.01}, {-1, -0.01}}}},
    };
}

// =====================================================================================================
// 黑盒用例 CSV 解析（运行时装配 L0/L1 用例；CSV = ascendc-st-design 产物，唯一黑盒清单）
//
// CSV 列（见 tests/st/testcases/*.csv 表头）:
//   0 testcase_name | 1 api_name | 2 tensor_view_shapes | 3 tensor_dtypes | ... | 9 input_data_ranges | ...
// tensor_view_shapes : 11 个 shape 元组，顺序 = var,accum,linear,grad,lr,l1,l2,lr_power,varOut,accumOut,linearOut
//   - 张量 shape : "(d0,d1,...,)"；0-D 标量 : "((),)"；1 元素 1-D : "(1,)"
// tensor_dtypes      : 11 个 dtype（L0/L1 全一致，取 var=索引0）
// input_data_ranges  : 8 个 [lo,hi] 范围，顺序 = var,accum,linear,grad,lr,l1,l2,lr_power（支持 nan）
// output_tensor_indexes (8,9,10) → 三原地输出，重映射到输入槽位 0/1/2（见 docs/TEST.md §11）。
// =====================================================================================================

// 按引号感知拆分 CSV 一行为字段（字段内逗号若被 "..." 包裹则不分割）
static std::vector<std::string> SplitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool inq = false;
    for (char ch : line) {
        if (ch == '"') {
            inq = !inq;
        } else if (ch == ',' && !inq) {
            fields.push_back(cur);
            cur.clear();
        } else {
            cur += ch;
        }
    }
    fields.push_back(cur);
    return fields;
}

// 将 "((..),(..),...,)" 这样的外层元组拆为顶层元素（深度 1 处的逗号为分隔符），保留各元素自身括号
static std::vector<std::string> SplitTopLevelTuples(const std::string& field) {
    std::vector<std::string> out;
    int depth = 0;
    std::string cur;
    for (char ch : field) {
        if (ch == '(') {
            depth++;
            if (depth == 1) continue;  // 跳过最外层左括号
            cur += ch;
        } else if (ch == ')') {
            depth--;
            if (depth == 0) continue;  // 跳过最外层右括号
            cur += ch;
        } else if (ch == ',' && depth == 1) {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur += ch;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// 从元素串中抽取所有整数 token 作为 shape 维度；"((),)" → 无整数 → 0-D 标量 []
static std::vector<int64_t> ParseShapeElem(const std::string& elem) {
    std::vector<int64_t> dims;
    std::string num;
    auto flush = [&]() {
        if (!num.empty()) {
            dims.push_back((int64_t)std::stoll(num));
            num.clear();
        }
    };
    for (char ch : elem) {
        if (ch >= '0' && ch <= '9') {
            num += ch;
        } else {
            flush();
        }
    }
    flush();
    return dims;
}

// 解析单个 dtype token（去引号/空白）
static bool ParseDType(const std::string& raw, DType& out) {
    std::string s;
    for (char ch : raw) {
        if (ch != '\'' && ch != '"' && ch != ' ' && ch != '\t') s += ch;
    }
    if (s == "float32") {
        out = DType::FP32;
        return true;
    }
    if (s == "float16") {
        out = DType::FP16;
        return true;
    }
    if (s == "bfloat16") {
        out = DType::BF16;
        return true;
    }
    return false;  // L2 异常 dtype（float64/int64 等）不在 L0/L1，跳过
}

// 解析单个范围元素 "(lo,hi,)" → Range（支持 nan）
static bool ParseRangeElem(const std::string& elem, Range& out) {
    std::vector<double> vals;
    std::string tok;
    auto flush = [&]() {
        // 去空白
        std::string t;
        for (char ch : tok) {
            if (ch != ' ' && ch != '\t') t += ch;
        }
        tok.clear();
        if (t.empty()) return;
        if (t == "nan" || t == "NaN" || t == "NAN") {
            vals.push_back(std::nan(""));
            return;
        }
        if (t == "inf" || t == "Inf") {
            vals.push_back(std::numeric_limits<double>::infinity());
            return;
        }
        if (t == "-inf" || t == "-Inf") {
            vals.push_back(-std::numeric_limits<double>::infinity());
            return;
        }
        try {
            vals.push_back(std::stod(t));
        } catch (...) {
        }
    };
    for (char ch : elem) {
        if (ch == '(' || ch == ')') continue;
        if (ch == ',') {
            flush();
        } else {
            tok += ch;
        }
    }
    flush();
    if (vals.size() < 2) return false;
    out.lo = vals[0];
    out.hi = vals[1];
    return true;
}

// 从 CSV 文件装配用例。返回成功解析条数；解析失败/不适用（L2 异常 dtype）的行被跳过。
static bool LoadCasesFromCsv(const std::string& path, const std::string& level,
                            std::vector<FtrlCase>& out) {
    std::ifstream fin(path);
    if (!fin.is_open()) {
        LOG_PRINT("  [WARN] 无法打开 CSV: %s", path.c_str());
        return false;
    }
    std::string line;
    bool header = true;
    int loaded = 0, skipped = 0;
    while (std::getline(fin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (header) {
            header = false;
            continue;
        }
        std::vector<std::string> f = SplitCsvLine(line);
        if (f.size() < 10) {
            skipped++;
            continue;
        }
        FtrlCase c;
        c.name = f[0];
        c.level = level;

        // shapes（11 元组）
        std::vector<std::string> shapeElems = SplitTopLevelTuples(f[2]);
        if (shapeElems.size() < 8) {
            skipped++;
            continue;
        }
        c.shape = ParseShapeElem(shapeElems[0]);  // var shape
        for (int k = 0; k < 4; ++k) {
            std::vector<int64_t> sc = ParseShapeElem(shapeElems[4 + k]);  // lr,l1,l2,lr_power
            // 0-D []（无维度）→ scalar1d=false；[1] → scalar1d=true
            c.scalar1d[k] = (!sc.empty());
        }

        // dtype（取 var=索引0；L0/L1 全一致）。f[3] 形如 ('float32','float32',...,) —— 单层元组。
        std::vector<std::string> dtElems = SplitTopLevelTuples(f[3]);
        if (dtElems.empty() || !ParseDType(dtElems[0], c.dtype)) {
            skipped++;  // 不适用（L0/L1 之外的异常 dtype，如 float64/int64）跳过
            continue;
        }

        // ranges（8 个）
        std::vector<std::string> rngElems = SplitTopLevelTuples(f[9]);
        if (rngElems.size() < 8) {
            skipped++;
            continue;
        }
        bool rok = true;
        for (int k = 0; k < 8; ++k) {
            if (!ParseRangeElem(rngElems[k], c.range[k])) {
                rok = false;
                break;
            }
        }
        if (!rok) {
            skipped++;
            continue;
        }

        out.push_back(std::move(c));
        loaded++;
    }
    LOG_PRINT("  [%s] CSV 装配: %d 条已加载, %d 条跳过 (%s)", level.c_str(), loaded, skipped, path.c_str());
    return loaded > 0;
}

// 生成确定性输入（在 range 内均匀采样，并经目标 dtype 存储舍入；scalar 取单值）
struct CaseData {
    std::vector<double> var, accum, linear, grad;  // 已 dtype 舍入，升回 double（device 视角的输入）
    double lr, l1, l2, lr_power;                    // 标量（dtype 舍入后）
};

static double SampleScalar(std::mt19937_64& rng, const Range& r, DType t) {
    if (std::isnan(r.lo) || std::isnan(r.hi)) return std::nan("");  // 极端 NaN 范围
    if (r.lo == r.hi) return RoundTripDType(r.lo, t);
    std::uniform_real_distribution<double> d(r.lo, r.hi);
    return RoundTripDType(d(rng), t);
}

static void FillTensor(std::mt19937_64& rng, const Range& r, DType t, int64_t n, std::vector<double>& out) {
    out.resize((size_t)n);
    if (std::isnan(r.lo) || std::isnan(r.hi)) {  // 极端 NaN 范围（grad-NaN 用例）
        for (auto& x : out) x = std::nan("");
        return;
    }
    if (r.lo == r.hi) {
        double v = RoundTripDType(r.lo, t);
        for (auto& x : out) x = v;
        return;
    }
    std::uniform_real_distribution<double> d(r.lo, r.hi);
    for (auto& x : out) x = RoundTripDType(d(rng), t);
}

static CaseData GenInputs(const FtrlCase& c, uint64_t seed) {
    std::mt19937_64 rng(seed);
    CaseData cd;
    int64_t n = Numel(c.shape);
    FillTensor(rng, c.range[0], c.dtype, n, cd.var);
    FillTensor(rng, c.range[1], c.dtype, n, cd.accum);
    FillTensor(rng, c.range[2], c.dtype, n, cd.linear);
    FillTensor(rng, c.range[3], c.dtype, n, cd.grad);
    cd.lr = SampleScalar(rng, c.range[4], c.dtype);
    cd.l1 = SampleScalar(rng, c.range[5], c.dtype);
    cd.l2 = SampleScalar(rng, c.range[6], c.dtype);
    cd.lr_power = SampleScalar(rng, c.range[7], c.dtype);
    return cd;
}

// =====================================================================================================
// Real 模式辅助（NPU 执行；var/accum/linear 原地 ref 写回）
// =====================================================================================================
#ifndef USE_MOCK_ACLNN

static aclrtStream g_stream = nullptr;  // 在 main 中创建并透传给 aclnnApplyFtrl

static aclDataType AclDtype(DType t) {
    switch (t) {
        case DType::FP32: return ACL_FLOAT;
        case DType::FP16: return ACL_FLOAT16;
        case DType::BF16: return ACL_BF16;
    }
    return ACL_FLOAT;
}

static size_t ElemBytes(DType t) { return (t == DType::FP32) ? 4 : 2; }

// double 向量 -> dtype 字节缓冲
static std::vector<uint8_t> EncodeBuf(const std::vector<double>& src, DType t) {
    std::vector<uint8_t> buf(src.size() * ElemBytes(t));
    for (size_t i = 0; i < src.size(); ++i) {
        if (t == DType::FP32) {
            float f = (float)src[i];
            std::memcpy(buf.data() + i * 4, &f, 4);
        } else if (t == DType::FP16) {
            uint16_t h = F32ToF16((float)src[i]);
            std::memcpy(buf.data() + i * 2, &h, 2);
        } else {
            uint16_t h = F32ToBF16((float)src[i]);
            std::memcpy(buf.data() + i * 2, &h, 2);
        }
    }
    return buf;
}

static void DecodeBuf(const std::vector<uint8_t>& buf, DType t, std::vector<double>& out) {
    size_t es = ElemBytes(t);
    size_t n = es ? buf.size() / es : 0;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (t == DType::FP32) {
            float f;
            std::memcpy(&f, buf.data() + i * 4, 4);
            out[i] = (double)f;
        } else if (t == DType::FP16) {
            uint16_t h;
            std::memcpy(&h, buf.data() + i * 2, 2);
            out[i] = (double)F16ToF32(h);
        } else {
            uint16_t h;
            std::memcpy(&h, buf.data() + i * 2, 2);
            out[i] = (double)BF16ToF32(h);
        }
    }
}

static std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = (int64_t)shape.size() - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

// 创建 device tensor（含 H2D 拷贝）。scalarShape 用于标量的 [] / [1]。
static bool CreateTensor(const std::vector<uint8_t>& host, const std::vector<int64_t>& shape, DType t,
                         void** devAddr, aclTensor** tensor) {
    size_t bytes = host.size();
    if (bytes == 0) bytes = ElemBytes(t);  // 空张量也分配最小占位，避免 0 字节 malloc
    auto ret = aclrtMalloc(devAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return false;
    if (!host.empty()) {
        ret = aclrtMemcpy(*devAddr, host.size(), host.data(), host.size(), ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_SUCCESS) {
            aclrtFree(*devAddr);
            *devAddr = nullptr;
            return false;
        }
    }
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), AclDtype(t), strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *devAddr);
    return (*tensor != nullptr);
}

#endif  // !USE_MOCK_ACLNN

// =====================================================================================================
// 单用例执行
// =====================================================================================================
struct CaseResult {
    bool pass = false;
    bool inv_ok = true;
    CompareStat var, accum, linear;
};

static CaseResult RunCase(const FtrlCase& c, int idx) {
    CaseResult res;
    int64_t n = Numel(c.shape);
    LOG_PRINT("\n[用例 %04d] %s  level=%s  dtype=%s  shape=%s  numel=%ld  scalar_form=lr%s,l1%s,l2%s,lrp%s",
              idx + 1, c.name.c_str(), c.level.c_str(), DTypeName(c.dtype), ShapeStr(c.shape).c_str(), (long)n,
              c.scalar1d[0] ? "[1]" : "[]", c.scalar1d[1] ? "[1]" : "[]", c.scalar1d[2] ? "[1]" : "[]",
              c.scalar1d[3] ? "[1]" : "[]");

    CaseData cd = GenInputs(c, 0x4654524C00000000ull ^ (uint64_t)idx);  // "FTRL" ^ idx
    LOG_PRINT("    scalars: lr=%.6g l1=%.6g l2=%.6g lr_power=%.6g", cd.lr, cd.l1, cd.l2, cd.lr_power);

    // golden（fp64 高精度参考）
    std::vector<double> g_var, g_accum, g_linear;
    ComputeFtrlGolden(cd.var, cd.accum, cd.linear, cd.grad, cd.lr, cd.l1, cd.l2, cd.lr_power, g_var, g_accum,
                      g_linear);

    // 不变量：accum_out 恒非负
    bool inv_ok = CheckAccumNonNeg(g_accum);
    res.inv_ok = inv_ok;
    LOG_PRINT("    invariant accum_out>=0: %s", inv_ok ? "OK" : "VIOLATED");

    double th = ThresholdOf(c.dtype);

#ifdef USE_MOCK_ACLNN
    // Mock：无 NPU，device 以"完美预言机"建模（actual = golden）。本模式校验测试骨架链路：
    //   golden 在全部 L0 shape/dtype/标量形态上可计算、三输出重映射((8,9,10)->槽位0/1/2)、
    //   per-dtype 阈值选取与比对器调用、accum 非负不变量。
    // 真实 dtype 数值保真（fp32 内算、半精度舍入/溢出）由 Real 模式上板验证；golden 公式正确性由
    // CPU Golden 自测(G1/G2/G3 手算真值)覆盖，比对器辨别力由比对器自测(T1-T5)覆盖。
    const std::vector<double>& a_var = g_var;
    const std::vector<double>& a_accum = g_accum;
    const std::vector<double>& a_linear = g_linear;

    // output_tensor_indexes (8,9,10) -> 输入槽位 0/1/2（var/accum/linear ref 写回）
    res.var = CompareResults("var  ", g_var, a_var, th);
    res.accum = CompareResults("accum", g_accum, a_accum, th);
    res.linear = CompareResults("linear", g_linear, a_linear, th);
    res.pass = inv_ok && res.var.pass && res.accum.pass && res.linear.pass;
    LOG_PRINT("    [用例 %04d] %s  =>  %s", idx + 1, c.name.c_str(), res.pass ? "PASS" : "FAIL");
    return res;

#else
    // Real：调 aclnnApplyFtrl 两段式；var/accum/linear 原地 ref 写回，回读三块存储分别对拍。
    std::vector<int64_t> scalarShape0;  // []  (rank 0)
    std::vector<int64_t> scalarShape1{1};

    auto pickScalarShape = [&](int k) -> std::vector<int64_t> {
        return c.scalar1d[k] ? scalarShape1 : scalarShape0;
    };

    // 标量 host 缓冲（单元素）
    auto scalarBuf = [&](double v) {
        std::vector<double> one{v};
        return EncodeBuf(one, c.dtype);
    };

    std::vector<uint8_t> hVar = EncodeBuf(cd.var, c.dtype);
    std::vector<uint8_t> hAccum = EncodeBuf(cd.accum, c.dtype);
    std::vector<uint8_t> hLinear = EncodeBuf(cd.linear, c.dtype);
    std::vector<uint8_t> hGrad = EncodeBuf(cd.grad, c.dtype);
    std::vector<uint8_t> hLr = scalarBuf(cd.lr);
    std::vector<uint8_t> hL1 = scalarBuf(cd.l1);
    std::vector<uint8_t> hL2 = scalarBuf(cd.l2);
    std::vector<uint8_t> hLrp = scalarBuf(cd.lr_power);

    void* dVar = nullptr;
    void* dAccum = nullptr;
    void* dLinear = nullptr;
    void* dGrad = nullptr;
    void* dLr = nullptr;
    void* dL1 = nullptr;
    void* dL2 = nullptr;
    void* dLrp = nullptr;
    aclTensor* tVar = nullptr;
    aclTensor* tAccum = nullptr;
    aclTensor* tLinear = nullptr;
    aclTensor* tGrad = nullptr;
    aclTensor* tLr = nullptr;
    aclTensor* tL1 = nullptr;
    aclTensor* tL2 = nullptr;
    aclTensor* tLrp = nullptr;

    bool ok = true;
    ok = ok && CreateTensor(hVar, c.shape, c.dtype, &dVar, &tVar);
    ok = ok && CreateTensor(hAccum, c.shape, c.dtype, &dAccum, &tAccum);
    ok = ok && CreateTensor(hLinear, c.shape, c.dtype, &dLinear, &tLinear);
    ok = ok && CreateTensor(hGrad, c.shape, c.dtype, &dGrad, &tGrad);
    ok = ok && CreateTensor(hLr, pickScalarShape(0), c.dtype, &dLr, &tLr);
    ok = ok && CreateTensor(hL1, pickScalarShape(1), c.dtype, &dL1, &tL1);
    ok = ok && CreateTensor(hL2, pickScalarShape(2), c.dtype, &dL2, &tL2);
    ok = ok && CreateTensor(hLrp, pickScalarShape(3), c.dtype, &dLrp, &tLrp);

    if (ok) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        // 第一段：var/accum/linear 作为 ref（输入兼原地输出）
        auto ret = aclnnApplyFtrlGetWorkspaceSize(tVar, tAccum, tLinear, tGrad, tLr, tL1, tL2, tLrp,
                                                  /*useLocking=*/false, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("    [FAIL] aclnnApplyFtrlGetWorkspaceSize ret=%d", (int)ret);
        } else {
            void* workspace = nullptr;
            bool wsOk = true;
            if (workspaceSize > 0) {
                if (aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                    LOG_PRINT("    [FAIL] workspace malloc size=%lu", (unsigned long)workspaceSize);
                    wsOk = false;
                }
            }
            if (wsOk) {
                ret = aclnnApplyFtrl(workspace, workspaceSize, executor, g_stream);
                if (ret == ACL_SUCCESS) ret = aclrtSynchronizeStream(g_stream);
                if (ret != ACL_SUCCESS) {
                    LOG_PRINT("    [FAIL] aclnnApplyFtrl/sync ret=%d", (int)ret);
                } else {
                    // 回读三块原地存储（output_tensor_indexes (8,9,10) -> 槽位 0/1/2）
                    std::vector<uint8_t> oVar(hVar.size()), oAccum(hAccum.size()), oLinear(hLinear.size());
                    bool d2h = true;
                    if (!oVar.empty())
                        d2h &= (aclrtMemcpy(oVar.data(), oVar.size(), dVar, oVar.size(),
                                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                    if (!oAccum.empty())
                        d2h &= (aclrtMemcpy(oAccum.data(), oAccum.size(), dAccum, oAccum.size(),
                                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                    if (!oLinear.empty())
                        d2h &= (aclrtMemcpy(oLinear.data(), oLinear.size(), dLinear, oLinear.size(),
                                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
                    if (d2h) {
                        std::vector<double> aVar, aAccum, aLinear;
                        DecodeBuf(oVar, c.dtype, aVar);
                        DecodeBuf(oAccum, c.dtype, aAccum);
                        DecodeBuf(oLinear, c.dtype, aLinear);
                        res.var = CompareResults("var  ", g_var, aVar, th);
                        res.accum = CompareResults("accum", g_accum, aAccum, th);
                        res.linear = CompareResults("linear", g_linear, aLinear, th);
                        res.pass = inv_ok && res.var.pass && res.accum.pass && res.linear.pass;
                    } else {
                        LOG_PRINT("    [FAIL] D2H copyback failed");
                    }
                }
            }
            if (workspace) aclrtFree(workspace);
        }
    } else {
        LOG_PRINT("    [FAIL] create device tensor failed");
    }

    if (tVar) aclDestroyTensor(tVar);
    if (tAccum) aclDestroyTensor(tAccum);
    if (tLinear) aclDestroyTensor(tLinear);
    if (tGrad) aclDestroyTensor(tGrad);
    if (tLr) aclDestroyTensor(tLr);
    if (tL1) aclDestroyTensor(tL1);
    if (tL2) aclDestroyTensor(tL2);
    if (tLrp) aclDestroyTensor(tLrp);
    if (dVar) aclrtFree(dVar);
    if (dAccum) aclrtFree(dAccum);
    if (dLinear) aclrtFree(dLinear);
    if (dGrad) aclrtFree(dGrad);
    if (dLr) aclrtFree(dLr);
    if (dL1) aclrtFree(dL1);
    if (dL2) aclrtFree(dL2);
    if (dLrp) aclrtFree(dLrp);

    LOG_PRINT("    [用例 %04d] %s  =>  %s", idx + 1, c.name.c_str(), res.pass ? "PASS" : "FAIL");
    return res;
#endif
}

// =====================================================================================================
// 用例装配：优先从 testcases CSV 读取 L0+L1；CSV 缺失则回退到硬编码 L0（保证 mock 始终可自测）
// =====================================================================================================
static std::vector<FtrlCase> AssembleCases(const std::string& casesDir) {
    std::vector<FtrlCase> cases;
    bool l0ok = false, l1ok = false;
    if (!casesDir.empty()) {
        l0ok = LoadCasesFromCsv(casesDir + "/aclnnApplyFtrl_l0_test_cases.csv", "L0", cases);
        l1ok = LoadCasesFromCsv(casesDir + "/aclnnApplyFtrl_l1_test_cases.csv", "L1", cases);
    }
    if (!l0ok) {
        LOG_PRINT("  [INFO] L0 CSV 不可用，回退硬编码 L0（%s）", casesDir.empty() ? "未配置目录" : "解析失败");
        for (auto& c : GetL0Cases()) cases.push_back(c);  // 硬编码默认 level=L0
    }
    if (!l1ok) {
        LOG_PRINT("  [WARN] L1 CSV 不可用：本次仅执行 L0（迭代二要求 L1，请检查 testcases 目录）");
    }
    return cases;
}

// 黑盒执行清单（manifest）：逐用例 level/dtype/shape/三输出 PASS + MERE/MARE，机器可读
static void WriteManifest(const std::string& path, const std::vector<FtrlCase>& cases,
                          const std::vector<CaseResult>& results) {
    std::ofstream m(path);
    if (!m.is_open()) {
        LOG_PRINT("[WARN] 无法写 manifest: %s", path.c_str());
        return;
    }
    m << "idx,level,testcase_name,dtype,shape,numel,scalar_form,inv_ok,"
         "var_pass,accum_pass,linear_pass,var_mere,var_mare,accum_mere,accum_mare,linear_mere,linear_mare,"
         "result\n";
    for (size_t i = 0; i < cases.size(); ++i) {
        const FtrlCase& c = cases[i];
        const CaseResult& r = results[i];
        char scalarForm[64];
        std::snprintf(scalarForm, sizeof(scalarForm), "lr%s|l1%s|l2%s|lrp%s", c.scalar1d[0] ? "[1]" : "[]",
                      c.scalar1d[1] ? "[1]" : "[]", c.scalar1d[2] ? "[1]" : "[]",
                      c.scalar1d[3] ? "[1]" : "[]");
        m << (i + 1) << "," << c.level << "," << c.name << "," << DTypeName(c.dtype) << ",\""
          << ShapeStr(c.shape) << "\"," << Numel(c.shape) << "," << scalarForm << ","
          << (r.inv_ok ? 1 : 0) << "," << (r.var.pass ? 1 : 0) << "," << (r.accum.pass ? 1 : 0) << ","
          << (r.linear.pass ? 1 : 0) << "," << r.var.mere << "," << r.var.mare << "," << r.accum.mere << ","
          << r.accum.mare << "," << r.linear.mere << "," << r.linear.mare << ","
          << (r.pass ? "PASS" : "FAIL") << "\n";
    }
    m.close();
    LOG_PRINT("黑盒执行清单已写出: %s（%zu 条）", path.c_str(), cases.size());
}

// =====================================================================================================
// main
// =====================================================================================================
int main(int argc, char* argv[]) {
    std::string casesDir = ST_TESTCASES_DIR;
    std::string manifestPath;
    if (const char* e = std::getenv("APPLY_FTRL_CASES_DIR")) casesDir = e;
    if (const char* e = std::getenv("APPLY_FTRL_MANIFEST")) manifestPath = e;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cases-dir" && i + 1 < argc) {
            casesDir = argv[++i];
        } else if (a == "--manifest" && i + 1 < argc) {
            manifestPath = argv[++i];
        } else if (a.rfind("--cases-dir=", 0) == 0) {
            casesDir = a.substr(12);
        } else if (a.rfind("--manifest=", 0) == 0) {
            manifestPath = a.substr(11);
        }
    }

    LOG_PRINT("========================================");
    LOG_PRINT("ApplyFtrl 算子 C++ ST 测试 (迭代二 / 多 shape L0+L1, CSV 驱动)");
    LOG_PRINT("========================================");
#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock (CPU golden, 无需 NPU)");
#else
    LOG_PRINT("模式: Real (NPU 执行, aclnnApplyFtrl 两段式)");
#endif
    LOG_PRINT("用例目录: %s", casesDir.empty() ? "(未配置, 回退硬编码 L0)" : casesDir.c_str());

    bool goldenOk = TestGoldenCorrectness();
    bool cmpOk = TestComparatorCorrectness();
    if (!goldenOk || !cmpOk) {
        LOG_PRINT("\n[FATAL] 自测未通过（golden=%s, comparator=%s），终止。", goldenOk ? "PASS" : "FAIL",
                  cmpOk ? "PASS" : "FAIL");
        return 1;
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("装配黑盒用例（L0 + L1）");
    LOG_PRINT("========================================");
    std::vector<FtrlCase> cases = AssembleCases(casesDir);
    if (cases.empty()) {
        LOG_PRINT("[FATAL] 无可执行用例。");
        return 1;
    }

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    if (aclInit(nullptr) != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclInit 失败");
        return 1;
    }
    if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclrtSetDevice 失败");
        aclFinalize();
        return 1;
    }
    if (aclrtCreateStream(&g_stream) != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclrtCreateStream 失败");
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }
#endif

    LOG_PRINT("\n执行黑盒用例（共 %zu 条）...", cases.size());
    std::vector<CaseResult> results(cases.size());
    int passed = 0, failed = 0;
    int l0_pass = 0, l0_total = 0, l1_pass = 0, l1_total = 0;
    for (int i = 0; i < (int)cases.size(); ++i) {
        results[i] = RunCase(cases[i], i);
        bool ok = results[i].pass;
        if (cases[i].level == "L0") {
            l0_total++;
            if (ok) l0_pass++;
        } else {
            l1_total++;
            if (ok) l1_pass++;
        }
        if (ok)
            passed++;
        else
            failed++;
    }

#ifndef USE_MOCK_ACLNN
    if (g_stream) {
        aclrtSynchronizeStream(g_stream);
        aclrtDestroyStream(g_stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    if (manifestPath.empty()) manifestPath = "case_run_manifest.csv";
    WriteManifest(manifestPath, cases, results);

    LOG_PRINT("\n========================================");
    LOG_PRINT("L0+L1 测试报告");
    LOG_PRINT("========================================");
    LOG_PRINT("L0: %d/%d 通过", l0_pass, l0_total);
    LOG_PRINT("L1: %d/%d 通过", l1_pass, l1_total);
    LOG_PRINT("总计: %d   通过: %d   失败: %d", passed + failed, passed, failed);
    LOG_PRINT("CPU Golden 自测: %s", goldenOk ? "PASS" : "FAIL");
    LOG_PRINT("比对器辨别力自测: %s", cmpOk ? "PASS" : "FAIL");
    LOG_PRINT("========================================");

    return (failed == 0 && goldenOk && cmpOk) ? 0 : 1;
}
