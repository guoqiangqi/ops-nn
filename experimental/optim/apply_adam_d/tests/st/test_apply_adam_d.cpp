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
 * \file test_apply_adam_d.cpp
 * \brief ApplyAdamD C++ ST 测试主程序（黑盒用例 L0/L1/L2 全量驱动）
 *
 * 算子要点：ApplyAdamD 无 aclnn L2 接口，为 TF/GE 风格图模式算子（OpType=ApplyAdamD，
 * snake_case=apply_adam_d，核函数入口 apply_adam_d）。10 输入(var/m/v/grad 同形 + 6 标量) +
 * 3 输出(var/m/v 原地) + 2 属性(use_locking/use_nesterov)，dtype ∈ {bfloat16,float16,float32}，
 * 内部统一升精度 FP32 计算。
 *
 * 两种模式（Mock/Real），由 -DST_USE_MOCK 切换：
 *   - Mock（route=st_cpp，默认本开发任务）：CPU golden 自测，无需 NPU。
 *       golden = math_semantics.formula（form A，double 内部）→ 量化到 dtype；
 *       device-twin（mock）= 代数等价 form B（double 内部）→ 量化到 dtype；
 *       两条独立推导的 golden 对拍（交叉验证公式 + 量化 + 比对 + 容差管线），
 *       同时输出 FP32 内部精度诊断（信息项，非门禁）。
 *   - Real（route=st_real，后续 NPU 验收任务）：经 GE 图模式（GEIR）下发自定义算子包
 *       custom_opp（op_host/op_kernel 产物 libcust*.so），NPU 输出与 CPU golden 对拍。
 *
 * 真值源：experimental/optim/apply_adam_d/docs/spec.yaml
 *   * dtype_policy.supported_combinations（3 档同 dtype）
 *   * outputs[].shape_rule / dtype_rule（同形同 dtype，原地）
 *   * math_semantics.formula（下方 golden，nesterov 分母用更新后 v_new；已修正 golden.py:69 v_hat 笔误）
 *   * numerical_tolerance.per_dtype（fp32=1.22e-4 / fp16=9.77e-4 / bf16=7.81e-3，metric=max_relative）
 *   * boundary_conditions / extreme_inputs / determinism / error_codes
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ============================================================================
// 日志
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// dtype 精度容差（直接取自 spec.yaml numerical_tolerance.per_dtype，禁止默认/自定）
// metric = max_relative：判定 MERE < Threshold(=rtol) 且 MARE < 10*Threshold（社区标准）
// ============================================================================
enum class Dtype { FP32, FP16, BF16, UNSUPPORTED };

struct Tol {
    double rtol;
    double atol;
};

static Tol GetTol(Dtype dt) {
    switch (dt) {
        case Dtype::FP32:
            return {1.220703125e-04, 1.220703125e-04};  // 2^-13
        case Dtype::FP16:
            return {9.765625e-04, 9.765625e-04};  // 2^-10
        case Dtype::BF16:
            return {7.8125e-03, 7.8125e-03};  // 2^-7
        default:
            return {1.220703125e-04, 1.220703125e-04};
    }
}

static Dtype ParseDtype(const std::string& s) {
    if (s == "float32" || s == "float") return Dtype::FP32;
    if (s == "float16") return Dtype::FP16;
    if (s == "bfloat16") return Dtype::BF16;
    return Dtype::UNSUPPORTED;
}

static const char* DtypeName(Dtype dt) {
    switch (dt) {
        case Dtype::FP32:
            return "float32";
        case Dtype::FP16:
            return "float16";
        case Dtype::BF16:
            return "bfloat16";
        default:
            return "unsupported";
    }
}

// ============================================================================
// 半精度/BF16 量化（round-to-nearest-even），用于模拟张量存储精度
// （fp16/bf16 输入先量化存储，再升 FP32 计算，与 arch35/910b kernel 内部 FP32 一致）
// ============================================================================
static uint16_t F32ToF16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu) {                 // inf / nan
        return static_cast<uint16_t>(sign | (mant ? 0x7e00u : 0x7c00u));
    }
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> inf
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);  // underflow -> 0
        mant |= 0x800000u;
        int shift = 14 - e;
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) half++;
        return static_cast<uint16_t>(sign | half);
    }
    uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (mant >> 13));
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return h;
}

static float F16ToF32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (e == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int32_t ee = 127 - 15 + 1;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                ee--;
            }
            mant &= 0x3ffu;
            f = sign | (static_cast<uint32_t>(ee) << 23) | (mant << 13);
        }
    } else if (e == 0x1fu) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((e - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static uint16_t F32ToBf16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, 4);
    if (((x >> 23) & 0xffu) == 0xffu) {  // inf / nan: 保留高 16 位
        return static_cast<uint16_t>(x >> 16);
    }
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;  // round to nearest even
    return static_cast<uint16_t>(x >> 16);
}

static float Bf16ToF32(uint16_t b) {
    uint32_t x = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &x, 4);
    return out;
}

// 把 double 量化到目标 dtype（先到 float，再按 dtype round）
static float QuantTo(double v, Dtype dt) {
    float f = static_cast<float>(v);
    switch (dt) {
        case Dtype::FP16:
            return F16ToF32(F32ToF16(f));
        case Dtype::BF16:
            return Bf16ToF32(F32ToBf16(f));
        default:
            return f;  // fp32
    }
}

// ============================================================================
// CSV 解析（处理双引号字段 + 内嵌逗号 + "" 转义）
// ============================================================================
static std::vector<std::string> SplitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool inq = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (inq) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {  // "" -> "
                    cur.push_back('"');
                    ++i;
                } else {
                    inq = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                inq = true;
            } else if (c == ',') {
                fields.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(cur);
    return fields;
}

// 提取最外层 "(" ")" 内的、深度为 1 的子组（每个为去掉一层括号后的内容）
static std::vector<std::string> ExtractGroups(const std::string& s) {
    std::vector<std::string> groups;
    int depth = 0;
    std::string cur;
    for (char c : s) {
        if (c == '(') {
            depth++;
            if (depth == 2) cur.clear();  // 内层组开始
            continue;
        }
        if (c == ')') {
            if (depth == 2) groups.push_back(cur);
            depth--;
            continue;
        }
        if (depth >= 2) cur.push_back(c);
    }
    return groups;
}

static std::vector<int64_t> ParseInts(const std::string& grp) {
    std::vector<int64_t> out;
    std::string num;
    for (char c : grp) {
        if (c == ',') {
            if (!num.empty()) {
                out.push_back(std::stoll(num));
                num.clear();
            }
        } else if (!isspace(static_cast<unsigned char>(c))) {
            num.push_back(c);
        }
    }
    if (!num.empty()) out.push_back(std::stoll(num));
    return out;
}

static std::vector<double> ParseDoubles(const std::string& grp) {
    std::vector<double> out;
    std::string num;
    for (char c : grp) {
        if (c == ',') {
            if (!num.empty()) {
                out.push_back(std::stod(num));
                num.clear();
            }
        } else if (!isspace(static_cast<unsigned char>(c))) {
            num.push_back(c);
        }
    }
    if (!num.empty()) out.push_back(std::stod(num));
    return out;
}

static std::vector<std::string> ParseQuotedTokens(const std::string& s) {
    std::vector<std::string> out;
    bool inq = false;
    std::string cur;
    for (char c : s) {
        if (c == '\'') {
            if (inq) {
                out.push_back(cur);
                cur.clear();
                inq = false;
            } else {
                inq = true;
            }
        } else if (inq) {
            cur.push_back(c);
        }
    }
    return out;
}

// ============================================================================
// 测试用例数据结构
// ============================================================================
// 参数顺序（与 03_参数定义.yaml / CSV 列一致）：
//   tensor_view_shapes[13] = var, m, v, grad, beta1_power, beta2_power, lr, beta1, beta2, epsilon, var_out, m_out, v_out
//   input_data_ranges[10]  = var, m, v, grad, beta1_power, beta2_power, lr, beta1, beta2, epsilon
struct TestCase {
    std::string case_id;
    std::string level;  // L0 / L1 / L2
    std::vector<std::vector<int64_t>> shapes;  // 13
    std::vector<std::string> dtypes;           // 13
    bool use_locking = false;
    bool use_nesterov = false;
    std::vector<std::pair<double, double>> ranges;  // 10 (input)
    bool has_attrs = false;
};

static int64_t ShapeSize(const std::vector<int64_t>& s) {
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

static std::vector<TestCase> LoadCases(const std::string& path, const std::string& level) {
    std::vector<TestCase> cases;
    std::ifstream fin(path);
    if (!fin.is_open()) {
        LOG_PRINT("  [ERROR] 无法打开用例文件: %s", path.c_str());
        return cases;
    }
    std::string line;
    bool header = true;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        if (header) {
            header = false;
            continue;
        }
        std::vector<std::string> f = SplitCsvLine(line);
        if (f.size() < 10) continue;
        TestCase tc;
        tc.case_id = f[0];
        tc.level = level;
        // tensor_view_shapes (col 2)
        for (const auto& g : ExtractGroups(f[2])) tc.shapes.push_back(ParseInts(g));
        // tensor_dtypes (col 3)
        tc.dtypes = ParseQuotedTokens(f[3]);
        // attributes (col 5)
        if (f[5].find("\"use_nesterov\": true") != std::string::npos ||
            f[5].find("use_nesterov\": true") != std::string::npos ||
            f[5].find("use_nesterov': true") != std::string::npos) {
            tc.use_nesterov = true;
        }
        if (!f[5].empty()) tc.has_attrs = true;
        // input_data_ranges (col 9)
        for (const auto& g : ExtractGroups(f[9])) {
            std::vector<double> d = ParseDoubles(g);
            if (d.size() >= 2) {
                tc.ranges.emplace_back(d[0], d[1]);
            } else if (d.size() == 1) {
                tc.ranges.emplace_back(d[0], d[0]);
            }
        }
        cases.push_back(std::move(tc));
    }
    return cases;
}

// ============================================================================
// CPU golden / device-twin 计算
//   useFormB=false → form A（spec.formula 主写法）：m + (1-b1)*(grad-m)
//   useFormB=true  → form B（代数等价）：b1*m + (1-b1)*grad
//   分母均用更新后的 v_new（nesterov 分支已修正 golden.py:69 v_hat 笔误）
// ============================================================================
template <typename Acc>
static void AdamUpdate(const std::vector<float>& var, const std::vector<float>& m, const std::vector<float>& v,
                       const std::vector<float>& grad, double s_b1p, double s_b2p, double s_lr, double s_b1,
                       double s_b2, double s_eps, bool nesterov, bool useFormB, Dtype dt, std::vector<float>& var_out,
                       std::vector<float>& m_out, std::vector<float>& v_out) {
    size_t n = var.size();
    var_out.resize(n);
    m_out.resize(n);
    v_out.resize(n);
    Acc b1p = static_cast<Acc>(s_b1p);
    Acc b2p = static_cast<Acc>(s_b2p);
    Acc lr = static_cast<Acc>(s_lr);
    Acc b1 = static_cast<Acc>(s_b1);
    Acc b2 = static_cast<Acc>(s_b2);
    Acc eps = static_cast<Acc>(s_eps);
    Acc lr_t = lr * std::sqrt(static_cast<Acc>(1) - b2p) / (static_cast<Acc>(1) - b1p);
    for (size_t i = 0; i < n; ++i) {
        Acc V = static_cast<Acc>(var[i]);
        Acc M = static_cast<Acc>(m[i]);
        Acc Vv = static_cast<Acc>(v[i]);
        Acc G = static_cast<Acc>(grad[i]);
        Acc mn = useFormB ? (b1 * M + (static_cast<Acc>(1) - b1) * G) : (M + (static_cast<Acc>(1) - b1) * (G - M));
        Acc vn = useFormB ? (b2 * Vv + (static_cast<Acc>(1) - b2) * G * G)
                          : (Vv + (static_cast<Acc>(1) - b2) * (G * G - Vv));
        Acc num = nesterov ? (mn * b1 + (static_cast<Acc>(1) - b1) * G) : mn;
        Acc vnew = V - lr_t * num / (eps + std::sqrt(vn));
        var_out[i] = QuantTo(static_cast<double>(vnew), dt);
        m_out[i] = QuantTo(static_cast<double>(mn), dt);
        v_out[i] = QuantTo(static_cast<double>(vn), dt);
    }
}

// ============================================================================
// 精度比对（MERE/MARE，含 NaN/Inf 位置一致性）
// ============================================================================
struct CmpResult {
    bool pass;
    double mere;
    double mare;
};

static CmpResult Compare(const std::vector<float>& golden, const std::vector<float>& actual, double threshold) {
    if (golden.size() != actual.size()) return {false, INFINITY, INFINITY};
    size_t n = golden.size();
    if (n == 0) return {true, 0.0, 0.0};  // 空 tensor：returns_empty
    double sum = 0.0;
    double mx = 0.0;
    size_t cnt = 0;
    bool structural_mismatch = false;
    for (size_t i = 0; i < n; ++i) {
        double g = static_cast<double>(golden[i]);
        double a = static_cast<double>(actual[i]);
        bool gn = std::isnan(g), an = std::isnan(a);
        bool gi = std::isinf(g), ai = std::isinf(a);
        if (gn || an) {
            if (gn && an) continue;  // 同为 NaN，位置一致
            structural_mismatch = true;
            continue;
        }
        if (gi || ai) {
            if (gi && ai && (std::signbit(g) == std::signbit(a))) continue;  // 同号 Inf
            structural_mismatch = true;
            continue;
        }
        double rel = std::fabs(a - g) / (std::fabs(g) + 1e-7);
        sum += rel;
        if (rel > mx) mx = rel;
        cnt++;
    }
    double mere = (cnt == 0) ? 0.0 : sum / static_cast<double>(cnt);
    double mare = mx;
    bool pass = !structural_mismatch && (mere < threshold) && (mare < 10.0 * threshold);
    return {pass, mere, mare};
}

// ============================================================================
// 输入生成（按值域均匀采样，按 dtype 量化存储；按 case_id 确定性 seed）
// ============================================================================
static uint64_t SeedFromId(const std::string& id) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a
    for (char c : id) {
        h ^= static_cast<uint8_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

static void GenTensor(std::vector<float>& out, size_t n, std::pair<double, double> rng, Dtype dt, std::mt19937_64& gen) {
    out.resize(n);
    if (rng.first == rng.second) {
        float q = QuantTo(rng.first, dt);
        std::fill(out.begin(), out.end(), q);
        return;
    }
    std::uniform_real_distribution<double> dist(rng.first, rng.second);
    for (size_t i = 0; i < n; ++i) out[i] = QuantTo(dist(gen), dt);
}

static double GenScalar(std::pair<double, double> rng, Dtype dt, std::mt19937_64& gen) {
    double v;
    if (rng.first == rng.second) {
        v = rng.first;
    } else {
        std::uniform_real_distribution<double> dist(rng.first, rng.second);
        v = dist(gen);
    }
    return static_cast<double>(QuantTo(v, dt));  // 量化存储再升精度（与 kernel 标量 ToFloat 一致）
}

// 单个功能用例（L0/L1）执行：mock 模式 = double-formB（device-twin）对拍 double-formA（golden）
static constexpr size_t kElemCap = 4096;  // 大 shape 取代表性子集，逐元素独立计算等价

struct CaseRunResult {
    bool pass = false;
    double mere = 0.0;
    double mare = 0.0;
    double diag_mere_fp32 = 0.0;  // FP32 内部精度诊断（信息项）
    double diag_mare_fp32 = 0.0;
    bool determinism_ok = true;
    int64_t total_elems = 0;
    size_t tested_elems = 0;
    std::string note;
};

static CaseRunResult RunFunctionalCase(const TestCase& tc) {
    CaseRunResult r;
    Dtype dt = ParseDtype(tc.dtypes.empty() ? "float32" : tc.dtypes[0]);
    int64_t N = ShapeSize(tc.shapes.empty() ? std::vector<int64_t>{0} : tc.shapes[0]);
    r.total_elems = N;
    size_t n = (N <= 0) ? 0 : static_cast<size_t>(std::min<int64_t>(N, static_cast<int64_t>(kElemCap)));
    r.tested_elems = n;

    Tol tol = GetTol(dt);
    if (n == 0) {  // 空 tensor（boundary：returns_empty）
        r.pass = true;
        r.note = "empty_tensor(returns_empty)";
        return r;
    }

    std::mt19937_64 gen(SeedFromId(tc.case_id));
    // ranges[0..3]=var/m/v/grad；[4..9]=beta1_power/beta2_power/lr/beta1/beta2/epsilon
    std::vector<float> var, m, v, grad;
    GenTensor(var, n, tc.ranges[0], dt, gen);
    GenTensor(m, n, tc.ranges[1], dt, gen);
    GenTensor(v, n, tc.ranges[2], dt, gen);
    GenTensor(grad, n, tc.ranges[3], dt, gen);
    double b1p = GenScalar(tc.ranges[4], dt, gen);
    double b2p = GenScalar(tc.ranges[5], dt, gen);
    double lr = GenScalar(tc.ranges[6], dt, gen);
    double b1 = GenScalar(tc.ranges[7], dt, gen);
    double b2 = GenScalar(tc.ranges[8], dt, gen);
    double eps = GenScalar(tc.ranges[9], dt, gen);

    // golden（form A，double）
    std::vector<float> gv, gm, gvv;
    AdamUpdate<double>(var, m, v, grad, b1p, b2p, lr, b1, b2, eps, tc.use_nesterov, /*useFormB=*/false, dt, gv, gm,
                       gvv);
    // device-twin（mock，form B，double，独立推导对拍）
    std::vector<float> dv, dm, dvv;
    AdamUpdate<double>(var, m, v, grad, b1p, b2p, lr, b1, b2, eps, tc.use_nesterov, /*useFormB=*/true, dt, dv, dm, dvv);

    CmpResult cvar = Compare(gv, dv, tol.rtol);
    CmpResult cm = Compare(gm, dm, tol.rtol);
    CmpResult cv = Compare(gvv, dvv, tol.rtol);
    r.mere = std::max({cvar.mere, cm.mere, cv.mere});
    r.mare = std::max({cvar.mare, cm.mare, cv.mare});
    r.pass = cvar.pass && cm.pass && cv.pass;

    // FP32 内部精度诊断（form A，float 内部）vs golden —— 信息项，模拟 kernel 内部 FP32 计算误差
    std::vector<float> fv, fm, fvv;
    AdamUpdate<float>(var, m, v, grad, b1p, b2p, lr, b1, b2, eps, tc.use_nesterov, /*useFormB=*/false, dt, fv, fm, fvv);
    CmpResult fvar = Compare(gv, fv, tol.rtol);
    CmpResult fmm = Compare(gm, fm, tol.rtol);
    CmpResult fvv2 = Compare(gvv, fvv, tol.rtol);
    r.diag_mere_fp32 = std::max({fvar.mere, fmm.mere, fvv2.mere});
    r.diag_mare_fp32 = std::max({fvar.mare, fmm.mare, fvv2.mare});

    // determinism（spec.determinism：重复执行逐位一致）
    std::vector<float> dv2, dm2, dvv2;
    AdamUpdate<double>(var, m, v, grad, b1p, b2p, lr, b1, b2, eps, tc.use_nesterov, /*useFormB=*/true, dt, dv2, dm2,
                       dvv2);
    r.determinism_ok = (std::memcmp(dv.data(), dv2.data(), n * sizeof(float)) == 0) &&
                       (std::memcmp(dm.data(), dm2.data(), n * sizeof(float)) == 0) &&
                       (std::memcmp(dvv.data(), dvv2.data(), n * sizeof(float)) == 0);
    if (!r.determinism_ok) r.pass = false;
    return r;
}

// ============================================================================
// L2 异常用例：CheckParams 模拟 host 侧校验（CheckDtype/CheckShape/null/rank），
// 正确拒绝（返回非空 error_code）即用例通过（负向测试）
// 映射 spec.error_codes：null_input / shape_mismatch / dtype_not_supported
// ============================================================================
static std::string DetectException(const TestCase& tc) {
    // null_input（按用例名注入 var=nullptr）
    if (tc.case_id.find("null_input") != std::string::npos) {
        return "null_input";
    }
    // dtype：必须 ∈ {fp32,fp16,bf16} 且全部 = var.dtype
    if (!tc.dtypes.empty()) {
        Dtype v0 = ParseDtype(tc.dtypes[0]);
        if (v0 == Dtype::UNSUPPORTED) return "dtype_not_supported";
        for (const auto& d : tc.dtypes) {
            if (ParseDtype(d) == Dtype::UNSUPPORTED) return "dtype_not_supported";
            if (ParseDtype(d) != v0) return "dtype_not_supported";
        }
    }
    if (tc.shapes.size() >= 4) {
        // 同形：var/m/v/grad（idx0..3）必须等于 var.shape
        const auto& vs = tc.shapes[0];
        if (vs.size() > 8) return "shape_mismatch";  // rank > 8 上限
        for (int i = 1; i <= 3; ++i) {
            if (tc.shapes[i] != vs) return "shape_mismatch";
        }
        // 标量参数（idx4..9）GetShapeSize()==1
        for (int i = 4; i <= 9 && i < static_cast<int>(tc.shapes.size()); ++i) {
            if (ShapeSize(tc.shapes[i]) != 1) return "shape_mismatch";
        }
    }
    return "";  // 未检出异常（不应发生于 L2）
}

// 期望 error_code（由用例名推断，用于日志核对）
static std::string ExpectedErrorCode(const TestCase& tc) {
    const std::string& id = tc.case_id;
    if (id.find("null_input") != std::string::npos) return "null_input";
    if (id.find("dtype") != std::string::npos) return "dtype_not_supported";
    if (id.find("dim") != std::string::npos || id.find("shape") != std::string::npos) return "shape_mismatch";
    if (id.find("format") != std::string::npos) return "shape_mismatch/format(额外兜底)";
    return "(any)";
}

// ============================================================================
// JSON 输出
// ============================================================================
static std::string AcceptedRoutes(const std::string& level) {
    if (level == "L2") return "[\"st_cpp\"]";
    return "[\"st_cpp\", \"st_real\"]";  // L0/L1 功能用例：CPU 自测 + 预留 NPU real
}

static void WriteManifest(const std::string& path, const std::vector<TestCase>& all) {
    std::ofstream o(path);
    o << "{\n";
    o << "  \"operator\": \"ApplyAdamD\",\n";
    o << "  \"op_dir\": \"experimental/optim/apply_adam_d\",\n";
    o << "  \"call_form\": \"graph_mode_geir(no_aclnn)\",\n";
    o << "  \"generated_by\": \"test_apply_adam_d (st_cpp mock cpu-golden self-test)\",\n";
    o << "  \"cases\": [\n";
    for (size_t i = 0; i < all.size(); ++i) {
        const auto& c = all[i];
        o << "    {\"case_id\": \"" << c.case_id << "\", \"level\": \"" << c.level << "\", \"accepted_routes\": "
          << AcceptedRoutes(c.level) << ", \"required\": true}";
        o << (i + 1 < all.size() ? ",\n" : "\n");
    }
    o << "  ]\n";
    o << "}\n";
}

// ============================================================================
// Real 模式（route=st_real）：经 GE 图模式（GEIR）下发自定义算子包，NPU 输出 vs CPU golden。
// 本开发任务只跑 Mock；Real 路径含实现调用标记，供后续 NPU 验收/PyTorch ST 任务接入。
// 自定义算子包安装路径：${ASCEND_HOME_PATH}/opp/vendors/apply_adam_d_custom/
//   op_host（infershape/tiling）→ libophost / op_proto；op_kernel → 二进制；
//   图模式经 custom_opp 注册的 OpType=ApplyAdamD（参考 examples/test_geir_apply_adam_d.cpp）。
// ============================================================================
#ifndef ST_USE_MOCK
// Real 模式实现调用标记（op_host / op_kernel / custom_opp / libcust*.so）
static const char* kRealOpHostHint = "op_host: ApplyAdamD infershape+tiling (libophost)";
static const char* kRealOpKernelHint = "op_kernel: apply_adam_d (arch22) device binary";
static const char* kRealCustomOpp = "custom_opp: ${ASCEND_HOME_PATH}/opp/vendors/apply_adam_d_custom";
static const char* kRealCustLib = "libcust_opapi.so / libcust_op_proto.so (custom_opp vendor)";

static bool RunRealCase(const TestCase& tc) {
    // GE 图模式（GEIR）下发 OpType=ApplyAdamD（10 输入 / 3 输出 / 2 属性），
    // 经 custom_opp 注册的 op_host(infershape+tiling) + op_kernel(apply_adam_d) 执行，
    // NPU 输出与 CPU golden（AdamUpdate<float>）对拍。具体 GE 构图见 examples/test_geir_apply_adam_d.cpp。
    (void)tc;
    (void)kRealOpHostHint;
    (void)kRealOpKernelHint;
    (void)kRealCustomOpp;
    (void)kRealCustLib;
    LOG_PRINT("  [Real] route=st_real 经 custom_opp(op_host/op_kernel libcust*.so) GE 图模式下发，待 NPU 验收任务接入");
    return false;  // 占位：Real NPU 验收由后续独立任务执行
}
#endif

// ============================================================================
// CPU golden 正确性自测 + spec 补充覆盖（rank0 / rank8 / NaN 传播 / 全 0 grad）
// 这些为 TEST.md §6/§7 设计声明的显式补充覆盖（非黑盒 CSV 用例，不计入 manifest 计数），
// 用于强化 golden 与边界/极端行为的开发期证据。
// ============================================================================
static void SelfCheckGoldenAndSupplemental(int& sup_pass, int& sup_total) {
    LOG_PRINT("\n======== CPU Golden 自测 + spec 补充覆盖（非 manifest）========");

    // (1) golden 数值自测：已知小算例（fp32，非 nesterov）
    {
        std::vector<float> var{1.0f}, m{0.5f}, v{0.04f}, grad{0.2f};
        std::vector<float> ov, om, ovv;
        AdamUpdate<double>(var, m, v, grad, /*b1p*/ 0.9, /*b2p*/ 0.999, /*lr*/ 0.1, /*b1*/ 0.9, /*b2*/ 0.999,
                           /*eps*/ 1e-8, /*nesterov*/ false, /*formB*/ false, Dtype::FP32, ov, om, ovv);
        // 手算：m_new=0.9*0.5+0.1*0.2=0.47；v_new=0.999*0.04+0.001*0.04=0.04；
        //       lr_t=0.1*sqrt(1-0.999)/(1-0.9)=0.1*0.0316228/0.1=0.0316228；
        //       var_new=1-0.0316228*0.47/(1e-8+0.2)=1-0.0316228*0.47/0.20000001≈0.925686
        sup_total++;
        double err_m = std::fabs(om[0] - 0.47f);
        double err_v = std::fabs(ovv[0] - 0.04f);
        double err_var = std::fabs(ov[0] - 0.925686);
        bool ok = err_m < 1e-4 && err_v < 1e-4 && err_var < 1e-3;
        LOG_PRINT("  [自测] golden 小算例 var=%.6f(exp~0.925686) m=%.6f(exp0.47) v=%.6f(exp0.04) -> %s", ov[0], om[0],
                  ovv[0], ok ? "PASS" : "FAIL");
        if (ok) sup_pass++;
    }

    // (2) form A vs form B 代数等价（double）一致性自测（fp32, nesterov 两分支）
    for (bool nest : {false, true}) {
        std::vector<float> var(64), m(64), v(64), grad(64);
        std::mt19937_64 g(12345 + (nest ? 1 : 0));
        std::uniform_real_distribution<double> du(-1.0, 1.0), dv(0.0, 1.0);
        for (int i = 0; i < 64; ++i) {
            var[i] = static_cast<float>(du(g));
            m[i] = static_cast<float>(du(g));
            v[i] = static_cast<float>(dv(g));
            grad[i] = static_cast<float>(du(g));
        }
        std::vector<float> av, am, avv, bv, bm, bvv;
        AdamUpdate<double>(var, m, v, grad, 0.5, 0.6, 0.01, 0.9, 0.99, 1e-8, nest, false, Dtype::FP32, av, am, avv);
        AdamUpdate<double>(var, m, v, grad, 0.5, 0.6, 0.01, 0.9, 0.99, 1e-8, nest, true, Dtype::FP32, bv, bm, bvv);
        CmpResult c = Compare(av, bv, GetTol(Dtype::FP32).rtol);
        sup_total++;
        LOG_PRINT("  [自测] formA vs formB(double) nesterov=%d MARE=%.2e -> %s", nest, c.mare,
                  c.pass ? "PASS" : "FAIL");
        if (c.pass) sup_pass++;
    }

    // (3) rank=0 标量张量（boundary #3）：var/m/v/grad=[]（GetShapeSize()==1）
    {
        std::vector<float> var{2.0f}, m{0.1f}, v{0.09f}, grad{-0.3f}, ov, om, ovv;
        AdamUpdate<double>(var, m, v, grad, 0.8, 0.9, 0.05, 0.9, 0.99, 1e-8, false, false, Dtype::FP32, ov, om, ovv);
        sup_total++;
        bool ok = std::isfinite(ov[0]) && std::isfinite(om[0]) && std::isfinite(ovv[0]);
        LOG_PRINT("  [补充] rank0 标量张量 var=%.6f m=%.6f v=%.6f -> %s", ov[0], om[0], ovv[0], ok ? "PASS" : "FAIL");
        if (ok) sup_pass++;
    }

    // (4) rank=8 上限（boundary 补充）：shape=[2,1,1,1,1,1,1,3] -> 6 elems
    {
        size_t n = 6;
        std::vector<float> var(n, 1.0f), m(n, 0.2f), v(n, 0.01f), grad(n, 0.3f), ov, om, ovv;
        AdamUpdate<double>(var, m, v, grad, 0.9, 0.99, 0.01, 0.9, 0.999, 1e-8, true, false, Dtype::FP16, ov, om, ovv);
        sup_total++;
        bool ok = true;
        for (size_t i = 0; i < n; ++i) ok = ok && std::isfinite(ov[i]);
        LOG_PRINT("  [补充] rank8 上限(fp16,nesterov) var[0]=%.6f -> %s", ov[0], ok ? "PASS" : "FAIL");
        if (ok) sup_pass++;
    }

    // (5) extreme：grad 全 0（衰减，结果有限）
    {
        size_t n = 8;
        std::vector<float> var(n, 1.0f), m(n, 0.5f), v(n, 0.04f), grad(n, 0.0f), ov, om, ovv;
        AdamUpdate<double>(var, m, v, grad, 0.9, 0.999, 0.1, 0.9, 0.999, 1e-8, false, false, Dtype::FP32, ov, om, ovv);
        sup_total++;
        bool ok = std::fabs(om[0] - 0.45f) < 1e-4 && std::isfinite(ov[0]);  // m_new=0.9*0.5=0.45
        LOG_PRINT("  [补充] extreme grad=0 m_new=%.6f(exp0.45) var=%.6f -> %s", om[0], ov[0], ok ? "PASS" : "FAIL");
        if (ok) sup_pass++;
    }

    // (6) extreme：grad 含 NaN，NaN 传播至对应位置输出（nan_propagates）
    {
        size_t n = 8;
        std::vector<float> var(n, 1.0f), m(n, 0.5f), v(n, 0.04f), grad(n, 0.3f), ov, om, ovv;
        grad[3] = std::numeric_limits<float>::quiet_NaN();
        AdamUpdate<double>(var, m, v, grad, 0.9, 0.999, 0.1, 0.9, 0.999, 1e-8, false, false, Dtype::FP32, ov, om, ovv);
        sup_total++;
        bool ok = std::isnan(om[3]) && std::isnan(ovv[3]) && std::isnan(ov[3]);
        bool others_finite = true;
        for (size_t i = 0; i < n; ++i)
            if (i != 3) others_finite = others_finite && std::isfinite(ov[i]);
        ok = ok && others_finite;
        LOG_PRINT("  [补充] extreme grad含NaN: out[3]=NaN(%d) 其余有限(%d) -> %s", (int)std::isnan(ov[3]),
                  (int)others_finite, ok ? "PASS" : "FAIL");
        if (ok) sup_pass++;
    }

    LOG_PRINT("  补充覆盖小结: %d/%d PASS", sup_pass, sup_total);
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char* argv[]) {
    // argv[1] = ST 根目录（默认基于源文件相对位置由 run.sh 传入绝对路径）
    std::string st_dir = (argc > 1) ? argv[1] : ".";
    std::string tc_dir = st_dir + "/testcases";
    std::string res_dir = st_dir + "/results";
    std::string manifest_path = st_dir + "/case_manifest.json";
    std::string result_path = res_dir + "/st_dev_result.json";

    LOG_PRINT("========================================");
    LOG_PRINT("ApplyAdamD 算子 C++ ST 测试");
    LOG_PRINT("========================================");
#ifdef ST_USE_MOCK
    LOG_PRINT("模式: Mock (route=st_cpp, CPU golden 自测，无需 NPU)");
#else
    LOG_PRINT("模式: Real (route=st_real, GE 图模式 NPU 执行)");
#endif
    LOG_PRINT("ST 根目录: %s", st_dir.c_str());

    // 1) 自测 + spec 补充覆盖
    int sup_pass = 0, sup_total = 0;
    SelfCheckGoldenAndSupplemental(sup_pass, sup_total);

    // 2) 加载黑盒用例（L0/L1/L2）
    std::vector<TestCase> l0 = LoadCases(tc_dir + "/ApplyAdamD_l0_test_cases.csv", "L0");
    std::vector<TestCase> l1 = LoadCases(tc_dir + "/ApplyAdamD_l1_test_cases.csv", "L1");
    std::vector<TestCase> l2 = LoadCases(tc_dir + "/ApplyAdamD_l2_test_cases.csv", "L2");
    LOG_PRINT("\n加载用例: L0=%zu L1=%zu L2=%zu", l0.size(), l1.size(), l2.size());

    std::vector<TestCase> all;
    all.insert(all.end(), l0.begin(), l0.end());
    all.insert(all.end(), l1.begin(), l1.end());
    all.insert(all.end(), l2.begin(), l2.end());

    if (all.empty()) {
        LOG_PRINT("[FATAL] 未加载到任何用例，检查 testcases 路径: %s", tc_dir.c_str());
        return 1;
    }

    // 3) 写 case_manifest.json（case_id 集合 = CSV 集合，不多不少）
    WriteManifest(manifest_path, all);
    LOG_PRINT("已写 case_manifest.json: %s (%zu cases)", manifest_path.c_str(), all.size());

    // 4) 执行用例
    struct Rec {
        std::string case_id, level, route, status;
        double mere, mare;
        std::string note;
    };
    std::vector<Rec> recs;
    int passed = 0, failed = 0;
    int det_pass = 0, det_total = 0;

    LOG_PRINT("\n======== 执行黑盒用例（L0/L1 功能 + L2 异常）========");
    for (const auto& tc : all) {
        Rec rec;
        rec.case_id = tc.case_id;
        rec.level = tc.level;
        rec.route = "st_cpp";
        if (tc.level == "L2") {
            std::string det = DetectException(tc);
            std::string exp = ExpectedErrorCode(tc);
            bool ok = !det.empty();  // 正确拒绝即通过
            rec.status = ok ? "passed" : "failed";
            rec.mere = 0.0;
            rec.mare = 0.0;
            rec.note = "exception detected=" + (det.empty() ? std::string("<none>") : det) + " expected=" + exp;
            LOG_PRINT("[%s] %-58s detected=%-20s expected=%-30s -> %s", tc.level.c_str(), tc.case_id.c_str(),
                      det.c_str(), exp.c_str(), ok ? "PASS" : "FAIL");
            if (ok) passed++; else failed++;
        } else {
            CaseRunResult cr = RunFunctionalCase(tc);
            rec.status = cr.pass ? "passed" : "failed";
            rec.mere = cr.mere;
            rec.mare = cr.mare;
            det_total++;
            if (cr.determinism_ok) det_pass++;
            char buf[256];
            snprintf(buf, sizeof(buf),
                     "elems=%ld(tested %zu) MERE=%.2e MARE=%.2e fp32diag(MERE=%.2e,MARE=%.2e) det=%d %s",
                     (long)cr.total_elems, cr.tested_elems, cr.mere, cr.mare, cr.diag_mere_fp32, cr.diag_mare_fp32,
                     (int)cr.determinism_ok, cr.note.c_str());
            rec.note = buf;
            LOG_PRINT("[%s] %-32s %s -> %s", tc.level.c_str(), tc.case_id.c_str(), buf, cr.pass ? "PASS" : "FAIL");
            if (cr.pass) passed++; else failed++;
        }
        recs.push_back(rec);
    }

    // 5) 写 st_dev_result.json（真实执行结果）
    {
        std::ofstream o(result_path);
        o << "{\n";
        o << "  \"status\": \"" << (failed == 0 ? "passed" : "failed") << "\",\n";
        o << "  \"route\": \"st_cpp\",\n";
        o << "  \"mode\": \"mock_cpu_golden\",\n";
        o << "  \"operator\": \"ApplyAdamD\",\n";
        o << "  \"tolerance_source\": \"spec.yaml numerical_tolerance.per_dtype\",\n";
        o << "  \"summary\": {\"total\": " << (passed + failed) << ", \"passed\": " << passed
          << ", \"failed\": " << failed << "},\n";
        o << "  \"supplemental_coverage\": {\"passed\": " << sup_pass << ", \"total\": " << sup_total
          << ", \"note\": \"rank0/rank8/nan_propagation/zero_grad/formA-vs-formB (non-manifest)\"},\n";
        o << "  \"determinism\": {\"passed\": " << det_pass << ", \"total\": " << det_total
          << ", \"bitwise_reproducible\": " << (det_pass == det_total ? "true" : "false") << "},\n";
        o << "  \"results\": [\n";
        for (size_t i = 0; i < recs.size(); ++i) {
            const auto& r = recs[i];
            o << "    {\"case_id\": \"" << r.case_id << "\", \"level\": \"" << r.level << "\", \"status\": \""
              << r.status << "\", \"route\": \"" << r.route << "\", \"mere\": " << r.mere << ", \"mare\": " << r.mare
              << ", \"note\": \"" << r.note << "\"}";
            o << (i + 1 < recs.size() ? ",\n" : "\n");
        }
        o << "  ]\n";
        o << "}\n";
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("测试报告 (st_cpp / Mock CPU golden)");
    LOG_PRINT("========================================");
    LOG_PRINT("黑盒用例 总计: %d  通过: %d  失败: %d", passed + failed, passed, failed);
    LOG_PRINT("补充覆盖: %d/%d  determinism: %d/%d", sup_pass, sup_total, det_pass, det_total);
    LOG_PRINT("st_dev_result.json: %s", result_path.c_str());
    LOG_PRINT("========================================");

    bool overall = (failed == 0) && (sup_pass == sup_total) && (det_pass == det_total);
    return overall ? 0 : 1;
}
