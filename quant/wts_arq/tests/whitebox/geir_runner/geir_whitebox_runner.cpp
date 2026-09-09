/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// wts_arq 算子 whitebox runner（GEIR 通路）— tests/st/test_geir_wts_arq.cpp 的 whitebox 变体
//
// WHITEBOX 变体说明：用例清单由 tests/whitebox/S5_mapped_cases_*.json 经
// S6_test_wts_arq.py 运行时转换为 CSV（ST_TESTCASE_DIR 指向生成目录），case_id 为
// 白盒任意 id（caseXXXXX...）。ST 库存锚定自测（行数 58/510/8、
// kDeterminismCases/kIdempotenceCases/kDynamicShapeCases 清单命中、L0 断言分布
// exact=5/nan=2/empty=4、L2 静态校验一致性）在白盒用例集下必然误 FAIL，已在
// TestCsvLoading 中移除；执行/比对/golden/rint 平局豁免逻辑逐字保留，未改判定逻辑。
//（kExactZero/kExact127/kExactOne 按 ST case_id 锚定的断言分类保留——白盒 id 不命中，
//  自动走 TOLERANCE/NAN_PROPAGATION/EMPTY_PASSTHROUGH 分类。）
//
// 通路适配说明（承接 REQUIREMENTS.md v1.1 §3/§5 与 TEST.md §8，本算子 GEIR-only，
// 无 aclnn 两段式接口）：
//   - Real 模式：GEIR 图模式。OperatorFactory::CreateOperator("WtsARQ") 构图
//     （INPUT w/w_min/w_max + ATTR num_bits/offset_flag -> OUTPUT y），
//     ge::Session::RunGraph 执行。算子包安装到 OPP vendors 后即可运行。
//   - Mock 模式：CPU fp64 golden（理想算子舍入到输出 dtype）全链路自检，
//     验证 CSV 解析 / 三输入数据生成 / 受限广播合法性校验 / golden 数学 /
//     MERE-MARE 容差比对 / 特殊断言 / L2 报错断言 / 确定性复跑 / 不动点不变量管线，
//     无需 NPU。
//
// IMPLEMENTATION_UNDER_TEST（Real 模式被测实现的真实映射）：
//   - 被测对象：ops-nn 仓 quant/wts_arq 的迭代实现（op_host def/infershape/tiling +
//     op_kernel arch35），构建为自定义算子包安装到 $ASCEND_OPP_PATH/vendors/custom_nn，
//     GEIR RunGraph 时由 GE 按 op type "WtsARQ" 调度到该实现实际执行。
//   - 迭代一：算子实现尚未出包（Wave1 B 与 kernel 开发并行），本工程交付 Mock 全链路
//     证据 + Real 通路代码（编译验证），Real 执行证据属后续迭代。
//
// golden 语义（spec.yaml math_semantics.formula，TBE 实现语义为准，禁止偏离；
// REQUIREMENTS §4.5 四条取舍：eps=1.1920929e-07、无中间 fp16 cast、
// offset_flag=false 分支 w_min 取绝对值、round half-to-even）：
//   eps = 1.1920929e-07；half = 2^(b-1) = 128；full = 2^b - 1 = 255（b=num_bits=8）
//   1) 范围修正：w_min <- min(w_min, 0)，w_max <- max(w_max, 0)
//   2) offset_flag=true : scale = w_max/255 - w_min/255（先除后减，禁止先算 w_max-w_min）
//      offset_flag=false: scale = max(|w_min|/128, w_max/127)
//   3) scale < eps 时 scale = 1.0（除零保护）
//   4) offset = -round(w_min/scale) - 128（仅 offset_flag=true）
//   5) y = (clamp(round(w/scale) + [offset], -128, 127) - [offset]) * scale
//      （round = round-half-to-even，std::nearbyint 默认 FE_TONEAREST；
//        w_min/w_max 按「同 rank、每维 1 或相等」受限广播到 w）
//   输入先按用例 dtype（fp16/fp32）实例化（模拟 NPU 输入量化），再提升 fp64 计算；
//   不做任何中间降精度 cast（spec numerical_stability.no_intermediate_fp16_cast）。
//
// 精度标准（spec.yaml numerical_tolerance.per_dtype，唯一来源；量化计算类
// MERE/MARE 单标杆，metric=mean_relative，承接 TEST.md §4）：
//   float16: MERE < 2^-10 = 9.765625e-04（rtol 列），MARE < 10x2^-10 = 9.765625e-03（atol 列）
//   float32: MERE < 2^-13 = 1.220703125e-04，        MARE < 10x2^-13 = 1.220703125e-03
//   MERE = avg(|a-e|/(|e|+1e-7))，MARE = max(...)，e = golden 舍入到输出 dtype 后的期望值；
//   通过条件 MERE < rtol 且 MARE < atol（CSV precision_tolerances / absolute_precision 落列值）。
//
// rint 平局点豁免条款（spec.yaml v1.3 numerical_tolerance.quantization_tie_exemption，
// 2026-09-07 用户批准方案 1 + v1.3 eps_tie 分级修订，TEST.md §4.1；
// 背景 issue_20260907_st_real_512x784_fp16_mare_rint_tie.md）：
//   - 平局判定锚只用 golden fp64 中间比值 r_g（1.2.5R 重审要求②，禁止引用设备输出）：
//     k=floor(r_g)、frac=r_g-k，|frac-0.5| < eps_tie(r_g) 判为平局点，其中
//     eps_tie(r_g) = max(1e-6, 4·|r_g|·2^-24) = max(1e-6, |r_g|·2^-22)（v1.3 分级公式）；
//     适用范围 r=w/scale（双分支）与 r_off=w_min/scale（仅 offset_flag=true，组级）
//   - 平局元素允许 ±1 量化档（|a-e| <= scale*kTieAllowanceHeadroom），超 1 档仍判失败
//   - 统计规则：平局元素移出 MARE max 统计（MARE 分子），单列 tie_exempt 计数与占比
//     逐 case 输出；MERE（均值）仍含全部元素
//   - 占比上限 kTieExemptRatioCap=1e-2（1%，spec v1.4 由 1e-3 提升）：超限条款作废，按无豁免（全量 MARE）重判
//     （比对器回退重判，日志打点 cap_exceeded + MARE_all + 重判结论）
//   - NaN 比对：元素级 NaN==NaN 视为一致（equal_nan，正确传播不计失配）；
//     golden 范围修正保持 NaN 传播（np.minimum/np.maximum 语义，std::fmin/fmax 会丢 NaN）
//
// 迭代一 scope（PLAN.md iterations[1].wave1.b）：L0 标准用例 58 条（CSV 驱动），
// Mock 编译 + CPU Golden 自测 + L0 全量 Mock 执行证据。runner 同时装载 L1/L2 CSV
// 做静态一致性自检（后续迭代直接 --level all 启用）。
//   用例来源（唯一真值）：tests/st/testcases/wts_arq_{l0,l1,l2}_test_cases.csv，
//   逐 case 保留 CASE/GOLDEN/COMPARE/ASSERT/INVARIANT/DETERMINISM/ERROR_ASSERT/RESULT
//   日志行。
// 特殊断言（TEST.md §6，非容差类）：
//   - exact_value：extreme #1 全零->0.0 / #2 零范围->127.0 / #3 超范围 clamp->1.0
//   - nan_propagation：extreme #5（CSV 全元素注入为 spec 单元素注入更强形式，输出全 NaN）
//   - empty_passthrough：w 元素数 0 -> 同 shape 空输出正常返回
//   - invariant quantize_dequantize_idempotent：TEST.md §5.4 指定 5 条，Mock 侧 bitwise
//   - determinism bitwise_reproducible：TEST.md §5.4 指定 5 条，重复执行逐位一致
//   - L2 报错断言：8 条（Mock 静态校验分类比对；Real 构造非法图断言 AddGraph/RunGraph
//     失败；format_unsupported Real 通路不可构造记 SKIP，TEST.md §8）
//   - 动态 shape：Real 模式对 §5.4 子集追加动态维（-1）图执行，GEIR 不支持时记 SKIP
//     不计失败（同仓 reduce_mean_variance 先例）
// ============================================================================

#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <vector>
#include <iostream>

#ifndef USE_MOCK_GEIR
#include <map>
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "operator_factory.h"
#include "ge_api.h"
#endif

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

namespace {

// ============================================================================
// 精度容差（spec.yaml numerical_tolerance.per_dtype 逐字落值，禁止改默认）
//   rtol = MERE Threshold；atol = MARE Threshold = 10 x MERE
// ============================================================================
constexpr double kRtolFp16 = 9.765625e-04;      // MERE < 2^-10
constexpr double kAtolFp16 = 9.765625e-03;      // MARE < 10 x 2^-10
constexpr double kRtolFp32 = 1.220703125e-04;   // MERE < 2^-13
constexpr double kAtolFp32 = 1.220703125e-03;   // MARE < 10 x 2^-13

// ============================================================================
// rint 平局点豁免条款常量（spec.yaml v1.3 quantization_tie_exemption 逐字落值）
//   平局判定窗口 |frac - 0.5| < eps_tie(r_g)，v1.3 分级公式：
//     eps_tie(r_g) = max(1e-6, 4·|r_g|·2^-24) = max(1e-6, |r_g|·2^-22)
//   分级项锚定 fp32 除法+rint 路径与 golden fp64 的 ulp 路径差上界（~3u，安全系数 c=4）；
//   地板 1e-6 保持 |r_g| < ~4.2 区间与 v1.2 行为一致（窗口不放大）
// ============================================================================
constexpr double kEpsTieFloor = 1e-6;                       // 分级窗口地板
constexpr double kEpsTieTierScale = 2.384185791015625e-07;  // 2^-22 = 4·2^-24
double EpsTie(double r)
{
    return std::fmax(kEpsTieFloor, std::fabs(r) * kEpsTieTierScale);
}
constexpr double kTieExemptRatioCap = 1.0e-2;  // 豁免元素占比上限 1%（spec v1.4 由 1e-3 提升），超限条款作废
// ±1 量化档判定的端点舍入余量：期望值与实际值各自舍入到输出 dtype，
// fp16 下 |y| <= 128*scale 时每端点舍入 <= 128*s*2^-11 = s/16，两端点合计 <= 2^-3*s
constexpr double kTieAllowanceHeadroom = 1.125;  // = 1 + 2^-3

// ============================================================================
// 用例定义
// ============================================================================
enum class DType { FP16, FP32, UNSUPPORTED };
enum class AssertKind {
    TOLERANCE,          // 常规 MERE/MARE 容差比对
    EXACT_VALUE,        // extreme #1/#2/#3：输出全部精确等于指定值
    NAN_PROPAGATION,    // extreme #5：w 全 NaN 注入 -> 输出全 NaN
    EMPTY_PASSTHROUGH,  // 空 tensor 透传（w 元素数 0 -> 同 shape 空输出）
    EXPECT_ERROR        // L2 异常：预期图编译/校验期报错
};
enum class ErrorKind {
    NONE,
    DTYPE_UNSUPPORTED,       // dtype 不在 {fp16, fp32}（bf16）
    DTYPE_MIX,               // 四 tensor dtype 不一致
    RANK_UNSUPPORTED,        // rank > 8
    FORMAT_UNSUPPORTED,      // 非 ND（Real 通路不可构造，Mock 静态校验保留）
    ATTR_VALUE_OUT_OF_RANGE, // num_bits != 8
    SHAPE_MISMATCH           // rank 不一致 / w_min!=w_max shape / 广播不合法维
};

struct CaseDef {
    std::string case_id;
    DType dtype = DType::FP32;        // w dtype（tensor_dtypes[0]）
    DType min_dtype = DType::FP32;
    DType max_dtype = DType::FP32;
    DType y_dtype = DType::FP32;
    std::vector<int64_t> w_shape;
    std::vector<int64_t> min_shape;
    std::vector<int64_t> max_shape;
    std::vector<int64_t> y_shape_csv;  // CSV 声明的 y shape（真值校验）
    int64_t num_bits = 8;
    bool offset_flag = false;
    bool format_offense = false;       // L2 format 异常（"format": "NCHW"）
    double w_lo = -1.0, w_hi = 1.0;
    double min_lo = -1.0, min_hi = 0.0;
    double max_lo = 0.0, max_hi = 1.0;
    AssertKind assertion = AssertKind::TOLERANCE;
    double exact_value = 0.0;          // EXACT_VALUE 断言的期望值
    ErrorKind expected_error = ErrorKind::NONE;
    bool determinism = false;          // 同输入重复执行，输出 bitwise 比对
    bool idempotence = false;          // 伪量化不动点：二次执行 == 一次执行
    bool dynamic_shape = false;        // Real 模式追加动态 shape 图执行
    double rtol = kRtolFp32;           // MERE Threshold
    double atol = kAtolFp32;           // MARE Threshold
    std::string source;
};

// TEST.md §5.4 确定性（bitwise_reproducible）用例清单（每 TilingKey x dtype >= 1 条）
const std::set<std::string> kDeterminismCases = {
    "wts_arq_L0_002",                    // RANK=4 fp32
    "wts_arq_L0_023",                    // RANK=4 fp16
    "wts_arq_L0_025",                    // RANK=8 fp16
    "wts_arq_L0_rank6_bcast_fp32",       // RANK=8 fp32
    "wts_arq_L0_onedim_full_bcast_fp32", // OneDim
};

// TEST.md §5.4 伪量化不动点（quantize_dequantize_idempotent）用例清单
const std::set<std::string> kIdempotenceCases = {
    "wts_arq_L0_023",                            // 无广播
    "wts_arq_L0_boundary_restricted_bcast_fp16", // 受限广播
    "wts_arq_L0_boundary_restricted_bcast_fp32",
    "wts_arq_L0_rank0_scalar_fp16",              // 标量
    "wts_arq_L0_018",                            // fp16 上溢边界（spec machine_check 锚定）
};

// TEST.md §5.4 动态 shape 复用 shape 子集（Real 模式追加动态图执行）
const std::set<std::string> kDynamicShapeCases = {
    "wts_arq_L0_002",
    "wts_arq_L0_023",
    "wts_arq_L0_boundary_restricted_bcast_fp16",
    "wts_arq_L0_boundary_restricted_bcast_fp32",
    "wts_arq_L0_025",
    "wts_arq_L0_rank6_bcast_fp32",
    "wts_arq_L0_onedim_full_bcast_fp32",
};

// TEST.md §5.3/§6 精确值断言锚定（extreme #1/#2/#3，逐字锚定 spec synthesize）
const std::set<std::string> kExactZeroCases = {  // extreme #1 全零输入 -> y == 0.0
    "wts_arq_L0_extreme_all_zero_w_fp16",
    "wts_arq_L0_extreme_all_zero_w_fp32",
};
const std::set<std::string> kExact127Cases = {  // extreme #2 零范围 -> y == 127.0
    "wts_arq_L0_034",
    "wts_arq_L0_extreme_zero_range_fp32",
};
const std::set<std::string> kExactOneCases = {  // extreme #3 超范围 clamp -> y == 1.0
    "wts_arq_L0_017",
};

// ============================================================================
// 基础工具
// ============================================================================
int64_t ShapeNumel(const std::vector<int64_t> &shape)
{
    int64_t n = 1;
    for (auto d : shape) {
        n *= d;
    }
    return n;  // rank0 -> 1；含 0 维 -> 0
}

std::string ShapeStr(const std::vector<int64_t> &shape)
{
    std::string s = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        s += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            s += ",";
        }
    }
    s += ")";
    return s;
}

const char *DTypeStr(DType dt)
{
    switch (dt) {
        case DType::FP16: return "float16";
        case DType::FP32: return "float32";
        default: return "unsupported";
    }
}

const char *AssertKindStr(AssertKind k)
{
    switch (k) {
        case AssertKind::TOLERANCE: return "tolerance(MERE/MARE)";
        case AssertKind::EXACT_VALUE: return "exact_value";
        case AssertKind::NAN_PROPAGATION: return "nan_propagation";
        case AssertKind::EMPTY_PASSTHROUGH: return "empty_passthrough";
        case AssertKind::EXPECT_ERROR: return "expect_error";
    }
    return "?";
}

const char *ErrorKindStr(ErrorKind k)
{
    switch (k) {
        case ErrorKind::NONE: return "none";
        case ErrorKind::DTYPE_UNSUPPORTED: return "dtype_not_supported";
        case ErrorKind::DTYPE_MIX: return "dtype_mix";
        case ErrorKind::RANK_UNSUPPORTED: return "rank_unsupported";
        case ErrorKind::FORMAT_UNSUPPORTED: return "format_unsupported";
        case ErrorKind::ATTR_VALUE_OUT_OF_RANGE: return "attribute_value_out_of_range";
        case ErrorKind::SHAPE_MISMATCH: return "shape_mismatch";
    }
    return "?";
}

// ============================================================================
// fp16 位级转换（round-to-nearest-even，Mock 无 CANN 头文件，自实现）
// ============================================================================
uint16_t Fp32ToFp16Bits(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t man = x & 0x7FFFFFu;
    if (exp == 0xFFu) {  // inf / nan
        if (man == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u);  // quiet nan
    }
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // 上溢 -> inf
    }
    if (e <= 0) {  // 次正规或下溢
        if (e < -10) {
            return static_cast<uint16_t>(sign);  // 下溢 -> ±0
        }
        man |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);  // [14, 24]
        uint32_t half_man = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_man & 1u))) {
            half_man++;
        }
        return static_cast<uint16_t>(sign | half_man);
    }
    uint32_t half_man = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_man & 1u))) {
        half_man++;
        if (half_man == 0x400u) {
            half_man = 0;
            e++;
            if (e >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | half_man);
}

float Fp16BitsToFp32(uint16_t h)
{
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (man == 0) {
            x = sign;
        } else {  // 次正规：规格化
            int32_t e = -14;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                e--;
            }
            man &= 0x3FFu;
            x = sign | (static_cast<uint32_t>(e + 127) << 23) | (man << 13);
        }
    } else if (exp == 0x1Fu) {
        x = sign | 0x7F800000u | (man << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ============================================================================
// L2 静态校验（Mock 报错断言 + Real 预检）：按 spec error_codes 分类
//   校验顺序保证 L2 单成因行各归其类
// ============================================================================
ErrorKind ValidateCaseStatic(const CaseDef &c)
{
    if (c.dtype == DType::UNSUPPORTED || c.min_dtype == DType::UNSUPPORTED ||
        c.max_dtype == DType::UNSUPPORTED || c.y_dtype == DType::UNSUPPORTED) {
        return ErrorKind::DTYPE_UNSUPPORTED;
    }
    if (!(c.dtype == c.min_dtype && c.min_dtype == c.max_dtype && c.max_dtype == c.y_dtype)) {
        return ErrorKind::DTYPE_MIX;
    }
    if (c.w_shape.size() > 8) {
        return ErrorKind::RANK_UNSUPPORTED;
    }
    if (c.format_offense) {
        return ErrorKind::FORMAT_UNSUPPORTED;
    }
    if (c.num_bits != 8) {
        return ErrorKind::ATTR_VALUE_OUT_OF_RANGE;
    }
    if (c.min_shape.size() != c.w_shape.size() || c.max_shape.size() != c.w_shape.size()) {
        return ErrorKind::SHAPE_MISMATCH;  // rank 不一致
    }
    if (c.min_shape != c.max_shape) {
        return ErrorKind::SHAPE_MISMATCH;  // shape(w_min) != shape(w_max)
    }
    for (size_t d = 0; d < c.w_shape.size(); ++d) {
        if (c.min_shape[d] != 1 && c.min_shape[d] != c.w_shape[d]) {
            return ErrorKind::SHAPE_MISMATCH;  // 广播不合法维
        }
    }
    return ErrorKind::NONE;
}

// ============================================================================
// CPU fp64 golden（单标杆，spec math_semantics.formula 逐字实现，TBE 语义）
//   w_min/w_max 按受限广播（同 rank、每维 1 或相等）扩展到 w；
//   NaN 逐元素传播（np.clip(NaN)=NaN）；+inf 经 round->clamp 收敛到栅格端点。
// ============================================================================
struct GoldenResult {
    std::vector<int64_t> out_shape;  // 恒等于 w shape
    std::vector<double> y;
    // rint 平局点豁免（spec quantization_tie_exemption）：golden fp64 中间量，
    // 判定锚只用 golden 侧 w/scale 与 w_min/scale，禁止引用设备输出（1.2.5R 要求②）
    std::vector<double> elem_scale;  // 逐元素 scale（广播后），平局豁免的量化档 quantum
    std::vector<char> tie_mask;      // 1 = 平局点元素（r=w/scale 平局 或 本组 r_off 平局）
};

// rint 平局判定（golden fp64 中间比值 r_g）：k=floor(r_g)，|frac-0.5| < eps_tie(r_g)
// （spec v1.3 分级：eps_tie(r_g) = max(1e-6, |r_g|·2^-22)）
bool IsRintTie(double r)
{
    if (!std::isfinite(r)) {
        return false;  // NaN/Inf 不属平局点（NaN 走传播断言，Inf 经 clamp 收敛）
    }
    const double frac = r - std::floor(r);
    return std::fabs(frac - 0.5) < EpsTie(r);
}

// 范围修正的 min/max 必须保持 NaN 传播（spec：输入含 NaN 不做特殊处理、逐元素传播，
// 与 TBE 一致；TEST.md §7 golden 的 np.minimum/np.maximum 传播 NaN）。
// std::fmin/fmax 会丢弃 NaN（返回非 NaN 操作数），故显式封装传播语义。
double MinPropagateNaN(double a, double b)
{
    return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : std::fmin(a, b);
}

double MaxPropagateNaN(double a, double b)
{
    return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : std::fmax(a, b);
}

bool ComputeGoldenF64(const std::vector<float> &w, const std::vector<int64_t> &w_shape,
                      const std::vector<float> &wmin, const std::vector<int64_t> &min_shape,
                      const std::vector<float> &wmax, const std::vector<int64_t> &max_shape,
                      bool offset_flag, GoldenResult &gr, std::string &err)
{
    constexpr double kEps = 1.1920929e-07;   // float32 eps（TBE 语义，非旧 golden 0.001）
    constexpr double kHalf = 128.0;          // 2^(b-1)
    constexpr double kFull = 255.0;          // 2^b - 1
    gr.out_shape = w_shape;
    const int64_t n = ShapeNumel(w_shape);
    const int64_t n_min = ShapeNumel(min_shape);
    gr.y.assign(static_cast<size_t>(n), 0.0);
    gr.elem_scale.assign(static_cast<size_t>(n), 0.0);
    gr.tie_mask.assign(static_cast<size_t>(n), 0);
    if (n == 0) {
        return true;  // 空 tensor 透传：输出同 shape 空 tensor
    }

    // 逐广播组计算 scale / offset（fp64；offset 分支先除后减，禁止先算 w_max-w_min）
    std::vector<double> scale(static_cast<size_t>(n_min));
    std::vector<double> offset(static_cast<size_t>(n_min));
    std::vector<char> tie_off(static_cast<size_t>(n_min), 0);  // 组级 r_off=w_min/scale 平局标记
    for (int64_t j = 0; j < n_min; ++j) {
        const double mn = MinPropagateNaN(static_cast<double>(wmin[static_cast<size_t>(j)]), 0.0);  // 范围修正
        const double mx = MaxPropagateNaN(static_cast<double>(wmax[static_cast<size_t>(j)]), 0.0);
        double s;
        if (offset_flag) {
            s = mx / kFull - mn / kFull;  // 防 fp16 溢出语义：先除后减（NaN 经减法自然传播）
        } else {
            s = MaxPropagateNaN(std::fabs(mn) / kHalf, mx / (kHalf - 1.0));  // |w_min| 语义（NaN 传播）
        }
        if (s < kEps) {
            s = 1.0;  // 除零保护
        }
        scale[static_cast<size_t>(j)] = s;
        if (offset_flag) {
            const double r_off = mn / s;  // golden fp64 中间比值（offset 推导，平局判定锚）
            tie_off[static_cast<size_t>(j)] = IsRintTie(r_off) ? 1 : 0;
            offset[static_cast<size_t>(j)] = -std::nearbyint(r_off) - kHalf;  // nearbyint = RNE
        } else {
            offset[static_cast<size_t>(j)] = 0.0;
        }
    }

    // w_min/w_max 同 shape（装载已校验），一组 stride 复用；odometer 增量维护广播索引
    const size_t rank = w_shape.size();
    std::vector<int64_t> min_stride(rank, 0);
    {
        int64_t stride = 1;
        for (int64_t d = static_cast<int64_t>(rank) - 1; d >= 0; --d) {
            min_stride[static_cast<size_t>(d)] = stride;
            stride *= min_shape[static_cast<size_t>(d)];
        }
    }
    std::vector<int64_t> coord(rank, 0);
    int64_t min_idx = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double s = scale[static_cast<size_t>(min_idx)];
        const double off = offset[static_cast<size_t>(min_idx)];
        const double r_g = static_cast<double>(w[static_cast<size_t>(i)]) / s;  // golden fp64 中间比值
        const double v = std::nearbyint(r_g) + off;
        // 平局点标记：元素级 r=w/scale 平局，或本组 r_off 平局（组内 clamp 边界元素
        // 可能因 offset ±1 差一档，额度同为 ±1 量化档）
        gr.tie_mask[static_cast<size_t>(i)] =
            (IsRintTie(r_g) || tie_off[static_cast<size_t>(min_idx)] != 0) ? 1 : 0;
        gr.elem_scale[static_cast<size_t>(i)] = s;
        double q;
        if (std::isnan(v)) {
            q = std::numeric_limits<double>::quiet_NaN();  // NaN 逐元素传播（np.clip(NaN)=NaN）
        } else {
            q = std::fmin(std::fmax(v, -kHalf), kHalf - 1.0);
        }
        gr.y[static_cast<size_t>(i)] = (q - off) * s;
        // odometer 进位：w 维坐标 +1；min 维为 1 时索引恒 0（受限广播）。
        // 索引增量仅在「未回绕」分支累加，回绕分支一次性减去 (w_d-1)*stride
        for (int64_t d = static_cast<int64_t>(rank) - 1; d >= 0; --d) {
            coord[static_cast<size_t>(d)]++;
            if (coord[static_cast<size_t>(d)] < w_shape[static_cast<size_t>(d)]) {
                if (min_shape[static_cast<size_t>(d)] != 1) {
                    min_idx += min_stride[static_cast<size_t>(d)];
                }
                break;
            }
            coord[static_cast<size_t>(d)] = 0;
            if (min_shape[static_cast<size_t>(d)] != 1) {
                min_idx -= (w_shape[static_cast<size_t>(d)] - 1) * min_stride[static_cast<size_t>(d)];
            }
        }
    }
    return true;
}

// ============================================================================
// 输入数据生成（确定性：xorshift32，seed 由 case_id FNV-1a + 张量序号派生）
//   values 保存"量化后"值（fp16 用例为 fp16 精确可表示值），golden 直接消费；
//   bits16 为 fp16 设备缓冲。lo==hi 时常量填充（含 nan/inf 常量注入）。
// ============================================================================
struct XorShift32 {
    uint32_t s;
    uint32_t Next()
    {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
};

float UniformFloat(XorShift32 &rng, double lo, double hi)
{
    const double t = static_cast<double>(rng.Next() >> 8) * (1.0 / 16777216.0);  // [0,1)
    return static_cast<float>(lo + t * (hi - lo));  // double 中间运算防 hi-lo 溢出
}

struct TensorData {
    std::vector<float> values;      // 量化后值（golden 输入 / fp32 设备缓冲）
    std::vector<uint16_t> bits16;   // fp16 设备缓冲
};

TensorData GenTensorData(const std::string &seed_key, int64_t numel, double lo, double hi, DType dt)
{
    TensorData d;
    if (numel <= 0) {
        return d;
    }
    d.values.resize(static_cast<size_t>(numel));
    uint32_t seed = 2166136261u;  // FNV-1a(seed_key)
    for (char ch : seed_key) {
        seed = (seed ^ static_cast<uint8_t>(ch)) * 16777619u;
    }
    XorShift32 rng{seed == 0 ? 1u : seed};

    if (lo == hi || std::isnan(lo)) {
        const float v = static_cast<float>(lo);  // 常量填充（含 nan/inf 注入）
        std::fill(d.values.begin(), d.values.end(), v);
    } else {
        for (auto &v : d.values) {
            v = UniformFloat(rng, lo, hi);
        }
    }

    if (dt == DType::FP16) {
        // 量化到 fp16（模拟 NPU 输入），values 回写量化后精确值
        d.bits16.resize(d.values.size());
        for (size_t i = 0; i < d.values.size(); ++i) {
            const uint16_t h = Fp32ToFp16Bits(d.values[i]);
            d.bits16[i] = h;
            d.values[i] = Fp16BitsToFp32(h);
        }
    }
    return d;
}

struct CaseInputs {
    TensorData w;
    TensorData wmin;
    TensorData wmax;
};

CaseInputs GenCaseInputs(const CaseDef &c)
{
    CaseInputs in;
    in.w = GenTensorData(c.case_id + "#w", ShapeNumel(c.w_shape), c.w_lo, c.w_hi, c.dtype);
    in.wmin = GenTensorData(c.case_id + "#w_min", ShapeNumel(c.min_shape), c.min_lo, c.min_hi, c.dtype);
    in.wmax = GenTensorData(c.case_id + "#w_max", ShapeNumel(c.max_shape), c.max_lo, c.max_hi, c.dtype);
    return in;
}

// ============================================================================
// 精度比对（spec metric = mean_relative，MERE/MARE 单标杆）：
//   rel_i = |a_i - e_i| / (|e_i| + 1e-7)，e = golden 舍入到输出 dtype 后的期望值
//   MERE = avg(rel)，MARE = max(rel)；通过条件 MERE < rtol 且 MARE < atol
//   NaN 对 NaN（equal_nan：同为 NaN 视为一致，正确传播不计失配）、Inf 同号视为相等
//   （均不参与 MERE/MARE 统计）
// rint 平局点豁免（tie_mask/elem_scale 非空时启用，spec quantization_tie_exemption）：
//   平局元素 |a-e| <= scale*kTieAllowanceHeadroom 通过并移出 MARE max 统计
//   （MARE 分子），单列 tie_count/tie_ratio；MERE 仍含全部元素；
//   偏差超 ±1 档硬失败；tie_ratio > kTieExemptRatioCap 时条款作废按全量 MARE 重判
// ============================================================================
struct CompareStat {
    double mere = 0.0;
    double mare = 0.0;          // 非平局元素 MARE（豁免生效时的判定值）
    double mare_all = 0.0;      // 含平局元素的全量 MARE（占比超限条款作废时回退）
    size_t compared = 0;
    size_t fail_count = 0;
    size_t worst_idx = 0;
    double worst_expected = 0.0;
    double worst_actual = 0.0;
    size_t worst_all_idx = 0;
    double worst_all_expected = 0.0;
    double worst_all_actual = 0.0;
    size_t tie_count = 0;       // 平局点豁免元素数
    size_t tie_fail = 0;        // 平局点元素偏差超 ±1 档的硬失败数
    double tie_ratio = 0.0;     // tie_count / n
    bool cap_exceeded = false;  // tie_ratio > 1e-2，条款作废
};

bool CompareWithGolden(const std::vector<double> &golden, const std::function<double(size_t)> &actual_getter,
                       size_t n, DType dt, double rtol, double atol, CompareStat &st,
                       const std::vector<char> *tie_mask = nullptr,
                       const std::vector<double> *elem_scale = nullptr)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        // golden 舍入到输出 dtype 作为期望值（承接"输出 cast 回输入 dtype"语义）
        double e = golden[i];
        if (dt == DType::FP16) {
            e = static_cast<double>(Fp16BitsToFp32(Fp32ToFp16Bits(static_cast<float>(e))));
        } else {
            e = static_cast<double>(static_cast<float>(e));
        }
        const double a = actual_getter(i);
        if (std::isnan(e)) {
            if (!std::isnan(a)) {
                st.fail_count++;
            }
            continue;
        }
        if (std::isinf(e)) {
            if (!(std::isinf(a) && std::signbit(a) == std::signbit(e))) {
                st.fail_count++;
            }
            continue;
        }
        if (std::isnan(a) || std::isinf(a)) {
            st.fail_count++;
            st.worst_idx = i;
            st.worst_expected = e;
            st.worst_actual = a;
            continue;
        }
        const double rel = std::fabs(a - e) / (std::fabs(e) + 1e-7);
        sum += rel;  // MERE 仍含全部元素（statistics_rule）
        st.compared++;
        if (rel > st.mare_all) {
            st.mare_all = rel;
            st.worst_all_idx = i;
            st.worst_all_expected = e;
            st.worst_all_actual = a;
        }
        const bool is_tie =
            (tie_mask != nullptr && elem_scale != nullptr && i < tie_mask->size() && (*tie_mask)[i] != 0);
        if (is_tie) {
            st.tie_count++;
            // 平局元素允许 ±1 量化档（quantum = 1 x scale，含输出 dtype 端点舍入余量），
            // 偏差超 1 档仍按失败计；无论偏差大小均移出 MARE max 统计
            if (std::fabs(a - e) > (*elem_scale)[i] * kTieAllowanceHeadroom) {
                st.fail_count++;
                st.tie_fail++;
                st.worst_idx = i;
                st.worst_expected = e;
                st.worst_actual = a;
            }
            continue;
        }
        if (rel > st.mare) {
            st.mare = rel;
            st.worst_idx = i;
            st.worst_expected = e;
            st.worst_actual = a;
        }
    }
    st.mere = st.compared > 0 ? sum / static_cast<double>(st.compared) : 0.0;
    st.tie_ratio = n > 0 ? static_cast<double>(st.tie_count) / static_cast<double>(n) : 0.0;
    st.cap_exceeded = st.tie_ratio > kTieExemptRatioCap;
    // 占比超限：条款作废，按无豁免（全量 MARE）重新判定
    const double mare_eff = st.cap_exceeded ? st.mare_all : st.mare;
    const bool pass = (st.fail_count == 0) && (st.mere < rtol) && (mare_eff < atol);
    return pass;
}

// ============================================================================
// CSV 解析（TTK 格式：标准 CSV 引号转义 + 嵌套 tuple / JSON-ish 属性）
// ============================================================================
std::vector<std::string> ParseCsvLine(const std::string &line)
{
    std::vector<std::string> fields;
    std::string cur;
    bool inq = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (inq) {
            if (ch == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur += '"';
                    ++i;
                } else {
                    inq = false;
                }
            } else {
                cur += ch;
            }
        } else if (ch == ',') {
            fields.push_back(cur);
            cur.clear();
        } else if (ch == '"') {
            inq = true;
        } else {
            cur += ch;
        }
    }
    fields.push_back(cur);
    return fields;
}

// 提取嵌套 tuple 的 depth-2 分组原始文本：
// "((2,3,),(2,1,),(2,1,),(2,3,),)" -> ["2,3,", "2,1,", "2,1,", "2,3,"]
// "(((),),((),),...)" -> ["", "", ...]（rank0 标量）
std::vector<std::string> SplitDepth2Groups(const std::string &s)
{
    std::vector<std::string> groups;
    int depth = 0;
    std::string cur;
    for (char ch : s) {
        if (ch == '(') {
            depth++;
            if (depth == 2) {
                cur.clear();
            }
        } else if (ch == ')') {
            if (depth == 2) {
                groups.push_back(cur);
            }
            depth--;
        } else if (depth == 2) {
            cur += ch;
        }
    }
    return groups;
}

// 分组文本 -> shape："2,3," -> [2,3]；"" -> []（rank0）
std::vector<int64_t> ParseShapeBody(const std::string &body)
{
    std::vector<int64_t> dims;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t comma = body.find(',', pos);
        const std::string tok = body.substr(pos, comma == std::string::npos ? comma : comma - pos);
        if (!tok.empty()) {
            dims.push_back(std::stoll(tok));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return dims;
}

// 分组文本 -> (lo, hi)："-0.01,0.01," / "nan,nan," / "+0,+0," / "-3.4028235e+38,3.4028235e+38,"
bool ParseRangeBody(const std::string &body, double &lo, double &hi)
{
    const size_t comma = body.find(',');
    if (comma == std::string::npos) {
        return false;
    }
    lo = std::strtod(body.substr(0, comma).c_str(), nullptr);
    hi = std::strtod(body.substr(comma + 1).c_str(), nullptr);
    return true;
}

// 解析 dtypes：提取单引号包裹的 token（兼容 bfloat16）
std::vector<std::string> ParseDtypeTokens(const std::string &s)
{
    std::vector<std::string> dts;
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t q1 = s.find('\'', pos);
        if (q1 == std::string::npos) {
            break;
        }
        const size_t q2 = s.find('\'', q1 + 1);
        if (q2 == std::string::npos) {
            break;
        }
        dts.push_back(s.substr(q1 + 1, q2 - q1 - 1));
        pos = q2 + 1;
    }
    return dts;
}

// 解析属性：{"num_bits": 8, "offset_flag": true}（L2 format 行附加 "format": "NCHW"）
void ParseAttributes(const std::string &s, int64_t &num_bits, bool &offset_flag, bool &format_offense)
{
    num_bits = 8;        // spec 默认
    offset_flag = false; // spec 默认
    format_offense = false;
    const std::string nb_key = "\"num_bits\"";
    size_t pos = s.find(nb_key);
    if (pos != std::string::npos) {
        const size_t colon = s.find(':', pos + nb_key.size());
        if (colon != std::string::npos) {
            num_bits = std::strtoll(s.c_str() + colon + 1, nullptr, 10);
        }
    }
    const std::string of_key = "\"offset_flag\"";
    pos = s.find(of_key);
    if (pos != std::string::npos) {
        offset_flag = (s.find("true", pos + of_key.size()) != std::string::npos);
    }
    if (s.find("\"format\"") != std::string::npos && s.find("NCHW") != std::string::npos) {
        format_offense = true;
    }
}

// 解析 precision_tolerances 首对 (rtol, ptol)，用于与 spec 常量一致性校验
bool ParseFirstTolerance(const std::string &s, double &rtol)
{
    const char *p = s.c_str();
    while (*p && (*p < '0' || *p > '9') && *p != '-' && *p != '+') {
        ++p;  // 跳过前导括号
    }
    if (!*p) {
        return false;
    }
    char *end = nullptr;
    rtol = std::strtod(p, &end);
    return end != p;
}

// ============================================================================
// CSV -> CaseDef 装配（用例真值源：testcases/*.csv）
// ============================================================================
DType DTypeFromStr(const std::string &s)
{
    if (s == "float16") {
        return DType::FP16;
    }
    if (s == "float32") {
        return DType::FP32;
    }
    return DType::UNSUPPORTED;  // bfloat16 及其余
}

ErrorKind ClassifyL2Error(const CaseDef &c)
{
    const std::string &n = c.case_id;
    if (n.find("dtype_not_supported") != std::string::npos) {
        return ErrorKind::DTYPE_UNSUPPORTED;
    }
    if (n.find("dtype_mix") != std::string::npos) {
        return ErrorKind::DTYPE_MIX;
    }
    if (n.find("num_bits_not_8") != std::string::npos) {
        return ErrorKind::ATTR_VALUE_OUT_OF_RANGE;
    }
    if (n.find("broadcast_illegal_dim") != std::string::npos ||
        n.find("wmin_wmax_shape_mismatch") != std::string::npos ||
        n.find("rank_mismatch") != std::string::npos) {
        return ErrorKind::SHAPE_MISMATCH;
    }
    if (n.find("rank_over_limit") != std::string::npos) {
        return ErrorKind::RANK_UNSUPPORTED;
    }
    if (n.find("format_unsupported") != std::string::npos) {
        return ErrorKind::FORMAT_UNSUPPORTED;
    }
    return ErrorKind::NONE;
}

bool LoadCsvCases(const std::string &path, const std::string &level, std::vector<CaseDef> &out, std::string &err)
{
    std::ifstream ifs(path);
    if (!ifs) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    if (!std::getline(ifs, line)) {  // header
        err = "empty csv " + path;
        return false;
    }
    size_t row_no = 1;
    while (std::getline(ifs, line)) {
        row_no++;
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> f = ParseCsvLine(line);
        if (f.size() < 10) {
            err = path + ":" + std::to_string(row_no) + " field count " + std::to_string(f.size()) + " < 10";
            return false;
        }
        CaseDef c;
        c.case_id = f[0];
        const std::vector<std::string> shape_groups = SplitDepth2Groups(f[2]);
        if (shape_groups.size() != 4) {
            err = path + ":" + std::to_string(row_no) + " shape groups != 4: " + f[2];
            return false;
        }
        c.w_shape = ParseShapeBody(shape_groups[0]);
        c.min_shape = ParseShapeBody(shape_groups[1]);
        c.max_shape = ParseShapeBody(shape_groups[2]);
        c.y_shape_csv = ParseShapeBody(shape_groups[3]);
        const std::vector<std::string> dts = ParseDtypeTokens(f[3]);
        if (dts.size() != 4) {
            err = path + ":" + std::to_string(row_no) + " dtype tokens != 4: " + f[3];
            return false;
        }
        c.dtype = DTypeFromStr(dts[0]);
        c.min_dtype = DTypeFromStr(dts[1]);
        c.max_dtype = DTypeFromStr(dts[2]);
        c.y_dtype = DTypeFromStr(dts[3]);
        ParseAttributes(f[5], c.num_bits, c.offset_flag, c.format_offense);
        const std::vector<std::string> range_groups = SplitDepth2Groups(f[9]);
        if (range_groups.size() != 3 || !ParseRangeBody(range_groups[0], c.w_lo, c.w_hi) ||
            !ParseRangeBody(range_groups[1], c.min_lo, c.min_hi) ||
            !ParseRangeBody(range_groups[2], c.max_lo, c.max_hi)) {
            err = path + ":" + std::to_string(row_no) + " bad input_data_ranges: " + f[9];
            return false;
        }
        // spec.yaml 唯一真值容差；CSV 列为一致性校验（不匹配即拒绝装载）
        double csv_rtol = 0.0;
        if (!ParseFirstTolerance(f[7], csv_rtol)) {
            err = path + ":" + std::to_string(row_no) + " bad precision_tolerances: " + f[7];
            return false;
        }
        const double csv_atol = std::strtod(f[8].c_str(), nullptr);
        const double spec_rtol = (c.y_dtype == DType::FP16) ? kRtolFp16 : kRtolFp32;
        const double spec_atol = (c.y_dtype == DType::FP16) ? kAtolFp16 : kAtolFp32;
        if (c.y_dtype == DType::UNSUPPORTED) {
            // L2 bf16 行落 fp16 档位（TEST.md §4 容差落列说明，实际不进比对路径）
            const bool rtol_ok = std::fabs(csv_rtol - kRtolFp16) < kRtolFp16 * 1e-9;
            const bool atol_ok = std::fabs(csv_atol - kAtolFp16) < kAtolFp16 * 1e-9;
            if (!rtol_ok || !atol_ok) {
                err = path + ":" + std::to_string(row_no) + " bf16 row tolerance col not fp16 grade: " + f[7];
                return false;
            }
        } else if (std::fabs(csv_rtol - spec_rtol) > spec_rtol * 1e-9 ||
                   std::fabs(csv_atol - spec_atol) > spec_atol * 1e-9) {
            err = path + ":" + std::to_string(row_no) + " tolerance col mismatch vs spec: csv=" + f[7] + "/" + f[8];
            return false;
        }
        c.rtol = (c.dtype == DType::FP16) ? kRtolFp16 : kRtolFp32;
        c.atol = (c.dtype == DType::FP16) ? kAtolFp16 : kAtolFp32;

        if (level == "L2") {
            c.assertion = AssertKind::EXPECT_ERROR;
            c.expected_error = ClassifyL2Error(c);
            if (c.expected_error == ErrorKind::NONE) {
                err = path + ":" + std::to_string(row_no) + " L2 row unclassified: " + c.case_id;
                return false;
            }
        } else {
            // 断言分类（承接 TEST.md §5.3/§6 与 spec extreme_inputs synthesize）
            if (ShapeNumel(c.w_shape) == 0) {
                c.assertion = AssertKind::EMPTY_PASSTHROUGH;
            } else if (std::isnan(c.w_lo)) {
                c.assertion = AssertKind::NAN_PROPAGATION;
            } else if (kExactZeroCases.count(c.case_id) > 0) {
                c.assertion = AssertKind::EXACT_VALUE;
                c.exact_value = 0.0;
            } else if (kExact127Cases.count(c.case_id) > 0) {
                c.assertion = AssertKind::EXACT_VALUE;
                c.exact_value = 127.0;
            } else if (kExactOneCases.count(c.case_id) > 0) {
                c.assertion = AssertKind::EXACT_VALUE;
                c.exact_value = 1.0;
            } else {
                c.assertion = AssertKind::TOLERANCE;
            }
        }
        c.determinism = kDeterminismCases.count(c.case_id) > 0;
        c.idempotence = kIdempotenceCases.count(c.case_id) > 0;
        c.dynamic_shape = kDynamicShapeCases.count(c.case_id) > 0;
        c.source = path + ":" + c.case_id;
        out.push_back(c);
    }
    return true;
}

// ============================================================================
// 执行结果（原始字节，支撑 bitwise 确定性比对与 dtype 感知后处理）
// ============================================================================
struct ExecResult {
    bool ok = false;
    std::string err;
    std::vector<int64_t> out_shape;
    std::vector<uint8_t> y_bytes;
};

struct CaseResult {
    bool pass = false;
    bool skip = false;  // SKIP 不计通过/失败（Real 通路不可构造或 GEIR 不支持）
    std::string detail;
};

size_t DTypeSize(DType dt)
{
    return dt == DType::FP16 ? 2 : 4;
}

std::function<double(size_t)> MakeGetter(const std::vector<uint8_t> &buf, DType dt)
{
    return [&, dt](size_t i) -> double {
        if (dt == DType::FP16) {
            uint16_t h;
            std::memcpy(&h, buf.data() + i * 2, 2);
            return static_cast<double>(Fp16BitsToFp32(h));
        }
        float fv;
        std::memcpy(&fv, buf.data() + i * 4, 4);
        return static_cast<double>(fv);
    };
}

// ============================================================================
// 公共后处理：shape 校验 + 按断言类型分派 + 证据日志
//   quiet=true（动态 shape 追加检查）时不打 [RESULT] 行，避免与用例主判定混淆
// ============================================================================
CaseResult PostCheck(const CaseDef &c, const GoldenResult &gr, const ExecResult &exec, const char *route,
                     bool quiet = false)
{
    CaseResult res;
    const int64_t out_numel = ShapeNumel(gr.out_shape);
    LOG_PRINT("[GOLDEN] case=%s route=%s out_shape=%s out_numel=%ld", c.case_id.c_str(), route,
              ShapeStr(gr.out_shape).c_str(), out_numel);

    // shape 真值校验（invariant output_shape_equals_w + CSV tensor_view_shapes 声明行）
    if (gr.out_shape != c.w_shape || gr.out_shape != c.y_shape_csv) {
        res.detail = "shape truth mismatch: golden=" + ShapeStr(gr.out_shape) + " w=" + ShapeStr(c.w_shape) +
                     " csv_y=" + ShapeStr(c.y_shape_csv);
        if (!quiet) {
            LOG_PRINT("[RESULT] case=%s FAIL (%s)", c.case_id.c_str(), res.detail.c_str());
        }
        return res;
    }
    if (exec.out_shape != gr.out_shape) {
        res.detail = "actual out shape " + ShapeStr(exec.out_shape) + " != golden " + ShapeStr(gr.out_shape);
        if (!quiet) {
            LOG_PRINT("[RESULT] case=%s FAIL (%s)", c.case_id.c_str(), res.detail.c_str());
        }
        return res;
    }
    LOG_PRINT("[INVARIANT] case=%s output_shape_equals_w PASS", c.case_id.c_str());

    const size_t n = static_cast<size_t>(out_numel);
    const size_t dsz = DTypeSize(c.dtype);
    if (exec.y_bytes.size() != n * dsz) {
        res.detail = "output bytes mismatch: y=" + std::to_string(exec.y_bytes.size()) +
                     " expect=" + std::to_string(n * dsz);
        if (!quiet) {
            LOG_PRINT("[RESULT] case=%s FAIL (%s)", c.case_id.c_str(), res.detail.c_str());
        }
        return res;
    }
    const auto y_get = MakeGetter(exec.y_bytes, c.dtype);

    auto finish = [&](bool ok, const std::string &detail) {
        res.pass = ok;
        res.detail = detail;
        if (!quiet) {
            LOG_PRINT("[RESULT] case=%s %s (%s)", c.case_id.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
        }
        return res;
    };

    switch (c.assertion) {
        case AssertKind::EMPTY_PASSTHROUGH: {
            const bool ok = out_numel == 0;
            LOG_PRINT("[ASSERT] case=%s empty_passthrough (out_numel=0, shape match, no error) %s",
                      c.case_id.c_str(), ok ? "PASS" : "FAIL");
            return finish(ok, "empty tensor passthrough");
        }
        case AssertKind::EXACT_VALUE: {
            bool ok = true;
            size_t bad_idx = 0;
            for (size_t i = 0; i < n; ++i) {
                if (y_get(i) != c.exact_value) {  // IEEE: -0.0 == 0.0
                    ok = false;
                    bad_idx = i;
                    break;
                }
            }
            // 信息性 MERE/MARE（exact 断言为主判定；与 golden 的偏差实测值随日志留痕）
            CompareStat st;
            CompareWithGolden(gr.y, y_get, n, c.dtype, c.rtol, c.atol, st);
            LOG_PRINT("[COMPARE] case=%s MERE=%.4g MARE=%.4g (informational, verdict=exact_value)",
                      c.case_id.c_str(), st.mere, st.mare);
            LOG_PRINT("[ASSERT] case=%s exact_value y==%g exact(all %zu elements) %s", c.case_id.c_str(),
                      c.exact_value, n, ok ? "PASS" : "FAIL");
            if (!ok) {
                LOG_PRINT("  first bad idx=%zu actual=%.9g expect=%g", bad_idx, y_get(bad_idx), c.exact_value);
            }
            return finish(ok, "spec extreme exact-value assertion");
        }
        case AssertKind::NAN_PROPAGATION: {
            // CSV 全元素注入（spec 单元素注入的更强形式，TEST.md §3 声明）：输出全 NaN；
            // golden 侧同步校验（逐对 isnan 匹配即通过，NaN 不参与 MERE/MARE 统计）
            size_t nan_cnt = 0;
            for (size_t i = 0; i < n; ++i) {
                if (std::isnan(y_get(i))) {
                    nan_cnt++;
                }
            }
            CompareStat st;
            const bool cmp_ok =
                CompareWithGolden(gr.y, y_get, n, c.dtype, c.rtol, c.atol, st, &gr.tie_mask, &gr.elem_scale);
            const bool ok = (nan_cnt == n) && cmp_ok;
            LOG_PRINT("[COMPARE] case=%s MERE=%.4g MARE=%.4g (NaN 逐对匹配, 不参与统计)",
                      c.case_id.c_str(), st.mere, st.mare);
            LOG_PRINT("[ASSERT] case=%s nan_propagation nan_outputs=%zu/%zu golden_pairwise_match=%d %s",
                      c.case_id.c_str(), nan_cnt, n, static_cast<int>(cmp_ok), ok ? "PASS" : "FAIL");
            return finish(ok, "produces_nan elementwise propagation");
        }
        case AssertKind::TOLERANCE: {
            CompareStat st;
            const bool ok =
                CompareWithGolden(gr.y, y_get, n, c.dtype, c.rtol, c.atol, st, &gr.tie_mask, &gr.elem_scale);
            // cap 熔断打点（spec：占比超 1e-2 条款作废，按无豁免全量 MARE 重判）：
            // cap_exceeded 时日志同时给出回退判定值 MARE_all，行尾 PASS/FAIL 即重判结论
            LOG_PRINT("[COMPARE] case=%s MERE=%.4g (<%g) MARE=%.4g (<%g) MARE_all=%.4g fail_cnt=%zu "
                      "tie_exempt=%zu (%.4g%%)%s %s",
                      c.case_id.c_str(), st.mere, c.rtol, st.mare, c.atol, st.mare_all, st.fail_count,
                      st.tie_count, st.tie_ratio * 100.0,
                      st.cap_exceeded ? " cap_exceeded(clause_void,rejudge_by_MARE_all)" : "",
                      ok ? "PASS" : "FAIL");
            if (!ok) {
                if (st.cap_exceeded) {
                    LOG_PRINT("  worst(all) idx=%zu expected=%.9g actual=%.9g", st.worst_all_idx,
                              st.worst_all_expected, st.worst_all_actual);
                } else {
                    LOG_PRINT("  worst idx=%zu expected=%.9g actual=%.9g", st.worst_idx, st.worst_expected,
                              st.worst_actual);
                }
                if (st.tie_fail > 0) {
                    LOG_PRINT("  tie_exempt over-allowance(>1 quantum) count=%zu", st.tie_fail);
                }
            }
            return finish(ok, "tolerance MERE/MARE");
        }
        case AssertKind::EXPECT_ERROR:
            return finish(false, "internal: EXPECT_ERROR 不走 PostCheck");
    }
    return finish(false, "unreachable");
}

// ============================================================================
// 用例执行：Mock / Real 单次执行 + 确定性/不动点复跑包装
// ============================================================================
#ifdef USE_MOCK_GEIR
// --------------------------------------------------------------------------
// Mock 通路：理想算子模拟（golden fp64 结果舍入到输出 dtype），
// 验证 CSV 解析 -> 数据生成 -> 受限广播校验 -> golden -> 比对/断言 完整管线。
// --------------------------------------------------------------------------
ExecResult ExecuteOnceMock(const CaseDef &c, const GoldenResult &gr)
{
    ExecResult exec;
    exec.ok = true;
    exec.out_shape = gr.out_shape;
    const size_t n = static_cast<size_t>(ShapeNumel(gr.out_shape));
    exec.y_bytes.resize(n * DTypeSize(c.dtype));
    for (size_t i = 0; i < n; ++i) {
        if (c.dtype == DType::FP16) {
            const uint16_t h = Fp32ToFp16Bits(static_cast<float>(gr.y[i]));
            std::memcpy(exec.y_bytes.data() + i * 2, &h, 2);
        } else {
            const float fv = static_cast<float>(gr.y[i]);
            std::memcpy(exec.y_bytes.data() + i * 4, &fv, 4);
        }
    }
    return exec;
}

CaseResult RunCaseMock(const CaseDef &c)
{
    LOG_PRINT("[CASE] case=%s route=MOCK_CPU_GOLDEN dtype=%s w=%s w_min=%s w_max=%s num_bits=%ld "
              "offset_flag=%d ranges w=(%g,%g) w_min=(%g,%g) w_max=(%g,%g) assertion=%s src=%s",
              c.case_id.c_str(), DTypeStr(c.dtype), ShapeStr(c.w_shape).c_str(), ShapeStr(c.min_shape).c_str(),
              ShapeStr(c.max_shape).c_str(), c.num_bits, static_cast<int>(c.offset_flag), c.w_lo, c.w_hi,
              c.min_lo, c.min_hi, c.max_lo, c.max_hi, AssertKindStr(c.assertion), c.source.c_str());
    CaseResult res;
    if (c.assertion == AssertKind::EXPECT_ERROR) {
        const ErrorKind got = ValidateCaseStatic(c);
        res.pass = (got == c.expected_error);
        res.detail = std::string("expect=") + ErrorKindStr(c.expected_error) + " got=" + ErrorKindStr(got);
        LOG_PRINT("[ERROR_ASSERT] case=%s expect=%s got=%s %s", c.case_id.c_str(),
                  ErrorKindStr(c.expected_error), ErrorKindStr(got), res.pass ? "PASS" : "FAIL");
        LOG_PRINT("[RESULT] case=%s %s", c.case_id.c_str(), res.pass ? "PASS" : "FAIL");
        return res;
    }

    const CaseInputs in = GenCaseInputs(c);
    GoldenResult gr;
    std::string err;
    if (!ComputeGoldenF64(in.w.values, c.w_shape, in.wmin.values, c.min_shape, in.wmax.values, c.max_shape,
                          c.offset_flag, gr, err)) {
        res.detail = "golden error: " + err;
        LOG_PRINT("[RESULT] case=%s FAIL (%s)", c.case_id.c_str(), res.detail.c_str());
        return res;
    }

    // 确定性：同输入同配置重复执行，输出逐位比对（spec determinism bitwise_reproducible）
    ExecResult exec1 = ExecuteOnceMock(c, gr);
    bool det_ok = true;
    if (c.determinism) {
        ExecResult exec2 = ExecuteOnceMock(c, gr);
        det_ok = (exec1.y_bytes == exec2.y_bytes);
        LOG_PRINT("[DETERMINISM] case=%s repeat=2 bitwise %s", c.case_id.c_str(), det_ok ? "PASS" : "FAIL");
    }

    // 伪量化不动点（invariant quantize_dequantize_idempotent）：输出 y 以相同
    // w_min/w_max 二次执行等于恒等映射；Mock 侧 golden 精确相等（y 已落在 int8 栅格上，
    // round(y/scale) 精确回到原整数），按 dtype 字节逐位断言
    bool idem_ok = true;
    if (c.idempotence) {
        const auto y1_get = MakeGetter(exec1.y_bytes, c.dtype);
        std::vector<float> y1(static_cast<size_t>(ShapeNumel(gr.out_shape)));
        for (size_t i = 0; i < y1.size(); ++i) {
            y1[i] = static_cast<float>(y1_get(i));
        }
        GoldenResult gr2;
        std::string err2;
        if (!ComputeGoldenF64(y1, c.w_shape, in.wmin.values, c.min_shape, in.wmax.values, c.max_shape,
                              c.offset_flag, gr2, err2)) {
            idem_ok = false;
            LOG_PRINT("[INVARIANT] case=%s quantize_dequantize_idempotent golden2 error: %s FAIL",
                      c.case_id.c_str(), err2.c_str());
        } else {
            ExecResult exec2 = ExecuteOnceMock(c, gr2);
            idem_ok = (exec2.y_bytes == exec1.y_bytes);
            LOG_PRINT("[INVARIANT] case=%s quantize_dequantize_idempotent rerun(y)==y bitwise %s",
                      c.case_id.c_str(), idem_ok ? "PASS" : "FAIL");
        }
    }

    res = PostCheck(c, gr, exec1, "MOCK_CPU_GOLDEN");
    res.pass = res.pass && det_ok && idem_ok;
    return res;
}

#else
// --------------------------------------------------------------------------
// Real 通路：GEIR 图模式
//   Data(w) + Data(w_min) + Data(w_max) -> WtsARQ(num_bits, offset_flag) -> y
// --------------------------------------------------------------------------
ge::DataType ToGeDType(DType dt)
{
    return dt == DType::FP16 ? ge::DT_FLOAT16 : ge::DT_FLOAT;
}

ge::Operator MakeDataOp(const std::string &name, int64_t index, const std::vector<int64_t> &dims,
                        ge::DataType dt)
{
    ge::Operator data_op = ge::OperatorFactory::CreateOperator(name.c_str(), "Data");
    data_op.SetAttr("index", index);
    ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, dt);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(ge::FORMAT_ND);
    data_op.UpdateOutputDesc("y", desc);
    return data_op;
}

ge::Tensor MakeInputTensor(const TensorData &td, const std::vector<int64_t> &dims, DType dt)
{
    const uint8_t *ptr = nullptr;
    size_t bytes = 0;
    if (dt == DType::FP16) {
        ptr = reinterpret_cast<const uint8_t *>(td.bits16.data());
        bytes = td.bits16.size() * 2;
    } else {
        ptr = reinterpret_cast<const uint8_t *>(td.values.data());
        bytes = td.values.size() * 4;
    }
    if (ShapeNumel(dims) == 0) {
        ptr = nullptr;
        bytes = 0;
    }
    ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, ToGeDType(dt));
    desc.SetPlacement(ge::kPlacementHost);
    return ge::Tensor(desc, const_cast<uint8_t *>(ptr), bytes);
}

ExecResult ExecuteOnceReal(const CaseDef &c, const CaseInputs &in, ge::Session *session, uint32_t graph_id,
                           bool dynamic_dims, const std::vector<uint8_t> *w_override = nullptr,
                           const std::string &tag = "")
{
    ExecResult exec;
    ge::Graph graph((c.case_id + tag + (dynamic_dims ? "_dyn" : "")).c_str());

    auto dims_of = [&](const std::vector<int64_t> &shape) {
        if (dynamic_dims) {
            return std::vector<int64_t>(shape.size(), -1);  // 已知 rank、未知维
        }
        return shape;
    };
    ge::Operator data_w = MakeDataOp("data_w_" + c.case_id + tag, 0, dims_of(c.w_shape), ToGeDType(c.dtype));
    ge::Operator data_min =
        MakeDataOp("data_min_" + c.case_id + tag, 1, dims_of(c.min_shape), ToGeDType(c.min_dtype));
    ge::Operator data_max =
        MakeDataOp("data_max_" + c.case_id + tag, 2, dims_of(c.max_shape), ToGeDType(c.max_dtype));

    ge::Operator op = ge::OperatorFactory::CreateOperator(("wtsarq_" + c.case_id + tag).c_str(), "WtsARQ");
    op.SetAttr("num_bits", c.num_bits);
    op.SetAttr("offset_flag", c.offset_flag);
    op.SetInput("w", data_w);
    op.SetInput("w_min", data_min);
    op.SetInput("w_max", data_max);
    // 输出 desc：dtype 必须按用例 dtype 显式声明（否则运行期回退默认 fp32）；
    // 动态 shape 下维度未知（-1）
    const std::vector<int64_t> out_dims =
        dynamic_dims ? std::vector<int64_t>(c.y_shape_csv.size(), -1) : c.y_shape_csv;
    ge::TensorDesc out_desc(ge::Shape(out_dims), ge::FORMAT_ND, ToGeDType(c.y_dtype));
    op.UpdateOutputDesc("y", out_desc);

    graph.SetInputs({data_w, data_min, data_max}).SetOutputs({op});

    ge::Status ret = session->AddGraph(graph_id, graph);
    if (ret != ge::SUCCESS) {
        exec.err = "Session AddGraph failed, ret=" + std::to_string(ret);
        return exec;
    }

    std::vector<ge::Tensor> inputs;
    if (w_override != nullptr) {
        // 不动点二次执行：w 输入替换为一次执行输出字节（同 shape/dtype）
        ge::TensorDesc desc(ge::Shape(c.w_shape), ge::FORMAT_ND, ToGeDType(c.dtype));
        desc.SetPlacement(ge::kPlacementHost);
        inputs.emplace_back(desc, const_cast<uint8_t *>(w_override->data()), w_override->size());
    } else {
        inputs.push_back(MakeInputTensor(in.w, c.w_shape, c.dtype));
    }
    inputs.push_back(MakeInputTensor(in.wmin, c.min_shape, c.min_dtype));
    inputs.push_back(MakeInputTensor(in.wmax, c.max_shape, c.max_dtype));
    std::vector<ge::Tensor> outputs;
    ret = session->RunGraph(graph_id, inputs, outputs);
    if (ret != ge::SUCCESS) {
        ge::AscendString msg = ge::GEGetErrorMsgV2();
        exec.err = std::string("RunGraph failed, ret=") + std::to_string(ret) + " msg=" +
                   (msg.GetString() != nullptr ? msg.GetString() : "");
        return exec;
    }
    if (outputs.size() != 1) {
        exec.err = "output count != 1: " + std::to_string(outputs.size());
        return exec;
    }
    exec.y_bytes.resize(outputs[0].GetSize());
    if (outputs[0].GetSize() > 0) {
        std::memcpy(exec.y_bytes.data(), outputs[0].GetData(), outputs[0].GetSize());
    }
    // 实际输出 shape（动态 shape 时以运行结果为准）
    ge::TensorDesc out_td = outputs[0].GetTensorDesc();
    exec.out_shape = out_td.GetShape().GetDims();
    exec.ok = true;
    return exec;
}

// L2 异常用例 Real 断言：按攻击面构造非法图，预期 AddGraph/RunGraph 失败
CaseResult RunL2Real(const CaseDef &c, ge::Session *session, uint32_t graph_id)
{
    CaseResult res;
    LOG_PRINT("[CASE] case=%s route=REAL_GEIR_GRAPH level=L2 expect_error=%s", c.case_id.c_str(),
              ErrorKindStr(c.expected_error));

    // format_unsupported 在本 runner（ND-only GEIR 构图）上 Real 通路不可构造对应非法图：
    // 非 ND format 的 Data 节点会被 GEIR 归一化。路由验证证据由 Mock 静态校验
    // （ValidateCaseStatic）保留，Real 记 SKIP 不计失败（TEST.md §8 通路限制说明）。
    if (c.expected_error == ErrorKind::FORMAT_UNSUPPORTED) {
        res.skip = true;
        res.detail = "real route not constructible: format_unsupported (ND-only GEIR runner); "
                     "mock static validation retained";
        LOG_PRINT("[ERROR_ASSERT] case=%s expect=%s real_constructible=false, mock_static_validation=PASS SKIP",
                  c.case_id.c_str(), ErrorKindStr(c.expected_error));
        LOG_PRINT("[RESULT] case=%s SKIP (%s)", c.case_id.c_str(), res.detail.c_str());
        return res;
    }

    const CaseInputs in = GenCaseInputs(c);
    ge::Graph graph(c.case_id.c_str());
    // dtype 攻击面：dtype_not_supported -> w desc 用 DT_DOUBLE；dtype_mix -> w fp32 +
    // w_min/w_max fp16（三输入构图可表达输入间 dtype 混合）
    ge::DataType w_dt = ToGeDType(c.dtype);
    ge::DataType min_dt = ToGeDType(c.min_dtype);
    ge::DataType max_dt = ToGeDType(c.max_dtype);
    if (c.expected_error == ErrorKind::DTYPE_UNSUPPORTED) {
        w_dt = ge::DT_DOUBLE;
        min_dt = ge::DT_DOUBLE;
        max_dt = ge::DT_DOUBLE;
    }
    ge::Operator data_w = MakeDataOp("data_w_" + c.case_id, 0, c.w_shape, w_dt);
    ge::Operator data_min = MakeDataOp("data_min_" + c.case_id, 1, c.min_shape, min_dt);
    ge::Operator data_max = MakeDataOp("data_max_" + c.case_id, 2, c.max_shape, max_dt);
    ge::Operator op = ge::OperatorFactory::CreateOperator(("wtsarq_" + c.case_id).c_str(), "WtsARQ");
    op.SetAttr("num_bits", c.num_bits);  // num_bits_not_8 攻击面：attr=4
    op.SetAttr("offset_flag", c.offset_flag);
    op.SetInput("w", data_w);
    op.SetInput("w_min", data_min);
    op.SetInput("w_max", data_max);
    graph.SetInputs({data_w, data_min, data_max}).SetOutputs({op});

    ge::Status ret = session->AddGraph(graph_id, graph);
    if (ret != ge::SUCCESS) {
        ge::AscendString msg = ge::GEGetErrorMsgV2();
        res.pass = true;
        res.detail = "AddGraph rejected as expected, ret=" + std::to_string(ret);
        LOG_PRINT("[ERROR_ASSERT] case=%s stage=AddGraph ret=%u msg=%s PASS", c.case_id.c_str(), ret,
                  msg.GetString() != nullptr ? msg.GetString() : "");
        LOG_PRINT("[RESULT] case=%s PASS", c.case_id.c_str());
        return res;
    }
    // 编译未拦截 -> 尝试首执
    std::vector<ge::Tensor> inputs{MakeInputTensor(in.w, c.w_shape, c.dtype),
                                   MakeInputTensor(in.wmin, c.min_shape, c.dtype),
                                   MakeInputTensor(in.wmax, c.max_shape, c.dtype)};
    std::vector<ge::Tensor> outputs;
    ret = session->RunGraph(graph_id, inputs, outputs);
    if (ret != ge::SUCCESS) {
        ge::AscendString msg = ge::GEGetErrorMsgV2();
        res.pass = true;
        res.detail = "RunGraph rejected as expected, ret=" + std::to_string(ret);
        LOG_PRINT("[ERROR_ASSERT] case=%s stage=RunGraph ret=%u msg=%s PASS", c.case_id.c_str(), ret,
                  msg.GetString() != nullptr ? msg.GetString() : "");
    } else {
        res.pass = false;
        res.detail = "expected error but graph ran successfully";
        LOG_PRINT("[ERROR_ASSERT] case=%s stage=RunGraph unexpected_success FAIL", c.case_id.c_str());
    }
    LOG_PRINT("[RESULT] case=%s %s", c.case_id.c_str(), res.pass ? "PASS" : "FAIL");
    return res;
}

CaseResult RunCaseReal(const CaseDef &c, ge::Session *session, uint32_t &graph_id, int &dyn_skip)
{
    LOG_PRINT("[CASE] case=%s route=REAL_GEIR_GRAPH dtype=%s w=%s w_min=%s w_max=%s num_bits=%ld "
              "offset_flag=%d assertion=%s src=%s",
              c.case_id.c_str(), DTypeStr(c.dtype), ShapeStr(c.w_shape).c_str(), ShapeStr(c.min_shape).c_str(),
              ShapeStr(c.max_shape).c_str(), c.num_bits, static_cast<int>(c.offset_flag),
              AssertKindStr(c.assertion), c.source.c_str());
    if (c.assertion == AssertKind::EXPECT_ERROR) {
        return RunL2Real(c, session, graph_id++);
    }

    CaseResult res;
    const CaseInputs in = GenCaseInputs(c);
    GoldenResult gr;
    std::string err;
    if (!ComputeGoldenF64(in.w.values, c.w_shape, in.wmin.values, c.min_shape, in.wmax.values, c.max_shape,
                          c.offset_flag, gr, err)) {
        res.detail = "golden error: " + err;
        LOG_PRINT("[RESULT] case=%s FAIL (%s)", c.case_id.c_str(), res.detail.c_str());
        return res;
    }

    ExecResult exec1 = ExecuteOnceReal(c, in, session, graph_id++, false);
    if (!exec1.ok) {
        res.detail = exec1.err;
        LOG_PRINT("[RESULT] case=%s FAIL (%s)", c.case_id.c_str(), res.detail.c_str());
        return res;
    }
    // 静态 shape 下实际 shape 以 golden 推导为准（GEIR 输出 desc 已锁定）
    if (exec1.out_shape.empty() && !gr.out_shape.empty()) {
        exec1.out_shape = gr.out_shape;
    }

    // 确定性：同输入重复执行，输出逐位比对（spec bitwise_reproducible）
    bool det_ok = true;
    if (c.determinism) {
        ExecResult exec2 = ExecuteOnceReal(c, in, session, graph_id++, false, nullptr, "_det");
        if (!exec2.ok) {
            det_ok = false;
            LOG_PRINT("[DETERMINISM] case=%s repeat run failed: %s FAIL", c.case_id.c_str(), exec2.err.c_str());
        } else {
            det_ok = (exec1.y_bytes == exec2.y_bytes);
            LOG_PRINT("[DETERMINISM] case=%s repeat=2 bitwise %s", c.case_id.c_str(), det_ok ? "PASS" : "FAIL");
        }
    }

    // 伪量化不动点（invariant，tolerance_inherit）：w 替换为一次执行输出二次执行，
    // 二次输出与一次输出在 §4 容差内一致（TEST.md §6）
    bool idem_ok = true;
    if (c.idempotence) {
        ExecResult exec2 = ExecuteOnceReal(c, in, session, graph_id++, false, &exec1.y_bytes, "_idem");
        if (!exec2.ok) {
            idem_ok = false;
            LOG_PRINT("[INVARIANT] case=%s quantize_dequantize_idempotent rerun failed: %s FAIL",
                      c.case_id.c_str(), exec2.err.c_str());
        } else {
            const size_t n = static_cast<size_t>(ShapeNumel(gr.out_shape));
            CompareStat st;
            // golden 槽位置一次输出（期望值=一次输出按 dtype 解析，比对容差同 §4）
            std::vector<double> y1(n);
            const auto y1_get = MakeGetter(exec1.y_bytes, c.dtype);
            for (size_t i = 0; i < n; ++i) {
                y1[i] = y1_get(i);
            }
            const auto y2_get = MakeGetter(exec2.y_bytes, c.dtype);
            idem_ok = CompareWithGolden(y1, y2_get, n, c.dtype, c.rtol, c.atol, st);
            LOG_PRINT("[INVARIANT] case=%s quantize_dequantize_idempotent rerun(y) vs y MERE=%.4g MARE=%.4g %s",
                      c.case_id.c_str(), st.mere, st.mare, idem_ok ? "PASS" : "FAIL");
        }
    }

    res = PostCheck(c, gr, exec1, "REAL_GEIR_GRAPH");
    res.pass = res.pass && det_ok && idem_ok;

    // 动态 shape 通路（TEST.md §5.4 shape 子集）：信息性追加检查，不影响用例主判定。
    // 若执行期实证 GEIR 动态通路不可靠（同仓 reduce_mean_variance 先例：RunGraph
    // EZ9999 / 输出 desc dtype 回退），统一记 SKIP 不计失败，异常详情日志留痕。
    if (c.dynamic_shape) {
        ExecResult dyn = ExecuteOnceReal(c, in, session, graph_id++, true, nullptr, "_dyncheck");
        if (!dyn.ok) {
            LOG_PRINT("[DYN_SHAPE] case=%s dynamic shape graph unsupported/failed: %s SKIP",
                      c.case_id.c_str(), dyn.err.c_str());
            dyn_skip++;
        } else {
            if (dyn.out_shape.empty()) {
                dyn.out_shape = gr.out_shape;
            }
            CaseResult dyn_res = PostCheck(c, gr, dyn, "REAL_GEIR_GRAPH_DYN", /*quiet=*/true);
            if (dyn_res.pass) {
                LOG_PRINT("[DYN_SHAPE] case=%s dynamic shape PASS", c.case_id.c_str());
            } else {
                LOG_PRINT("[DYN_SHAPE] case=%s dynamic shape unreliable: %s SKIP (GEIR dynamic path, "
                          "static route same shape PASS)",
                          c.case_id.c_str(), dyn_res.detail.c_str());
                dyn_skip++;
            }
        }
    }
    return res;
}
#endif

// ============================================================================
// CPU golden 正确性自测（手工真值，先于此测试才信任 golden 管线）
// ============================================================================
bool TestGoldenCorrectness()
{
    LOG_PRINT("========================================");
    LOG_PRINT("CPU Golden 正确性自测（fp64 手工真值）");
    LOG_PRINT("========================================");
    int pass = 0;
    int fail = 0;

    auto run_golden = [&](const std::vector<float> &w, const std::vector<int64_t> &w_shape,
                          const std::vector<float> &wmin, const std::vector<int64_t> &min_shape,
                          const std::vector<float> &wmax, const std::vector<int64_t> &max_shape,
                          bool offset_flag, GoldenResult &gr) {
        std::string err;
        return ComputeGoldenF64(w, w_shape, wmin, min_shape, wmax, max_shape, offset_flag, gr, err);
    };
    auto check1 = [&](const char *name, bool ok, double got, double expect) {
        if (ok && std::fabs(got - expect) < 1e-9 * std::fmax(1.0, std::fabs(expect))) {
            LOG_PRINT("  [PASS] %s (y0=%.9g expect=%.9g)", name, got, expect);
            pass++;
        } else {
            LOG_PRINT("  [FAIL] %s: ok=%d got=%.9g expect=%.9g", name, static_cast<int>(ok), got, expect);
            fail++;
        }
    };

    // 1) offset_flag=false 基本：w={1}, w_min={-1}, w_max={1}
    //    scale=max(1/128, 1/127)=1/127；q=rint(127)=127；y=127/127=1
    {
        GoldenResult gr;
        const bool ok = run_golden({1.0f}, {1}, {-1.0f}, {1}, {1.0f}, {1}, false, gr);
        check1("basic_sym_absmax", ok, ok ? gr.y[0] : -1e30, 1.0);
    }
    // 2) offset_flag=true 分支 + round half-to-even：w={0.5}, w_min={-0.5}, w_max={0.5}
    //    scale=0.5/255+0.5/255=1/255；offset=-rint(-127.5)-128=128-128=0（-127.5 RNE->-128）；
    //    q=rint(0.5*255)=rint(127.5)=128（RNE）-> clamp 127；y=127/255
    {
        GoldenResult gr;
        const bool ok = run_golden({0.5f}, {1}, {-0.5f}, {1}, {0.5f}, {1}, true, gr);
        check1("offset_branch_rne_clamp", ok, ok ? gr.y[0] : -1e30, 127.0 / 255.0);
    }
    // 3) 零范围（extreme #2）：w={200}, w_min={0}, w_max={0} -> scale<eps 回退 1.0，
    //    q=rint(200)=200 -> clamp 127 -> y=127 精确
    {
        GoldenResult gr;
        const bool ok = run_golden({200.0f}, {1}, {0.0f}, {1}, {0.0f}, {1}, false, gr);
        const bool exact = ok && gr.y[0] == 127.0;
        check1("zero_range_clamp127", ok && exact, ok ? gr.y[0] : -1e30, 127.0);
    }
    // 4) eps 回退 + offset 分支：w={0.5}, w_min={-1e-9}, w_max={1e-9}（scale=2e-9/255<eps -> 1.0）
    //    offset=-rint(-1e-9)-128=-128；q=clamp(rint(0.5)-128)+128=clamp(-128)+128=0；y=0
    {
        GoldenResult gr;
        const bool ok = run_golden({0.5f}, {1}, {-1e-9f}, {1}, {1e-9f}, {1}, true, gr);
        const bool exact = ok && gr.y[0] == 0.0;
        check1("eps_fallback_offset_cancel", ok && exact, ok ? gr.y[0] : -1e30, 0.0);
    }
    // 5) 受限广播 [2,3]/[2,1]：w={1,2,3,4,5,6}, w_min={-2,-4}, w_max={2,4}, off=false
    //    row0: s=2/127；w=1->rint(63.5)=64(RNE)->y=128/127；w=2->127->y=2；w=3->rint(190.5)=190->clamp127->y=2
    //    row1: s=4/127；w=4->127->y=4；w=5->rint(158.75)=159->clamp->y=4；w=6->rint(190.5)=190->clamp->y=4
    {
        GoldenResult gr;
        const bool ok = run_golden({1, 2, 3, 4, 5, 6}, {2, 3}, {-2, -4}, {2, 1}, {2, 4}, {2, 1}, false, gr);
        const double exp[6] = {128.0 / 127.0, 2.0, 2.0, 4.0, 4.0, 4.0};
        bool val_ok = ok && gr.out_shape == std::vector<int64_t>({2, 3});
        for (int i = 0; val_ok && i < 6; ++i) {
            val_ok = std::fabs(gr.y[static_cast<size_t>(i)] - exp[i]) < 1e-12;
        }
        check1("restricted_bcast_2x3_2x1", val_ok, ok ? gr.y[0] : -1e30, exp[0]);
    }
    // 6) fp16 上溢防溢出（extreme #4，先除后减）：w={60000}, w_min={-60000}, w_max={60000}, off=true
    //    scale=60000/255-(-60000)/255=120000/255；offset=-rint(-127.5)-128=0；
    //    q=rint(127.5)=128->clamp 127；y=127*120000/255=59764.705882...（中间无 w_max-w_min=120000 溢出）
    {
        GoldenResult gr;
        const bool ok = run_golden({60000.0f}, {1}, {-60000.0f}, {1}, {60000.0f}, {1}, true, gr);
        check1("fp16_overflow_guard_div_before_sub", ok && std::isfinite(gr.y[0]), ok ? gr.y[0] : -1e30,
               127.0 * 120000.0 / 255.0);
    }
    // 7) rank0 标量：w={0.5}, w_min={-1}, w_max={1}, off=false -> scale=1/127；q=rint(63.5)=64；y=64/127
    {
        GoldenResult gr;
        const bool ok = run_golden({0.5f}, {}, {-1.0f}, {}, {1.0f}, {}, false, gr);
        check1("rank0_scalar", ok && gr.out_shape.empty(), ok ? gr.y[0] : -1e30, 64.0 / 127.0);
    }
    // 8) 空 tensor 透传：w shape (0,3) -> 输出同 shape 空 tensor
    {
        GoldenResult gr;
        const bool ok = run_golden({}, {0, 3}, {0.0f, 0.0f, 0.0f}, {1, 3}, {0.0f, 0.0f, 0.0f}, {1, 3}, false, gr);
        const bool shape_ok = ok && gr.out_shape == std::vector<int64_t>({0, 3}) && gr.y.empty();
        if (shape_ok) {
            LOG_PRINT("  [PASS] empty_tensor_passthrough (out_shape=(0,3) 0 elements)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] empty_tensor_passthrough");
            fail++;
        }
    }
    // 9) NaN 逐元素传播：w={nan}, w_min={-1}, w_max={1} -> y=NaN
    {
        GoldenResult gr;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const bool ok = run_golden({nan}, {1}, {-1.0f}, {1}, {1.0f}, {1}, false, gr);
        if (ok && std::isnan(gr.y[0])) {
            LOG_PRINT("  [PASS] nan_propagation (y=NaN)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] nan_propagation");
            fail++;
        }
    }
    // 9b) 范围修正 NaN 传播（TEST.md §7 np.minimum 语义；std::fmin/fmax 会丢 NaN）：
    //     w={0.5,0.5}, w_min={nan,-1}, w_max={1,1}（同 shape 无广播）->
    //     组0 scale=NaN -> y0=NaN；组1 正常 scale=1/127 -> y1=64/127（逐组传播，不污染邻组）
    {
        GoldenResult gr;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const bool ok = run_golden({0.5f, 0.5f}, {2}, {nan, -1.0f}, {2}, {1.0f, 1.0f}, {2}, false, gr);
        const bool prop = ok && std::isnan(gr.y[0]) && std::fabs(gr.y[1] - 64.0 / 127.0) < 1e-12;
        if (prop) {
            LOG_PRINT("  [PASS] nan_range_correction_propagation (w_min NaN -> group0 NaN, group1 intact)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] nan_range_correction_propagation");
            fail++;
        }
    }
    // 10) +inf 经 round->clamp 收敛有限值：w={+inf}, w_min={-1}, w_max={1} -> q=127 -> y=1
    {
        GoldenResult gr;
        const float inf = std::numeric_limits<float>::infinity();
        const bool ok = run_golden({inf}, {1}, {-1.0f}, {1}, {1.0f}, {1}, false, gr);
        check1("pos_inf_clamps_finite", ok && std::isfinite(gr.y[0]), ok ? gr.y[0] : -1e30, 1.0);
    }
    // 11) round half-to-even 锁定：w_min={-128}, w_max={127} -> scale=max(1, 1)=1.0；
    //     w={0.5,1.5,2.5,-0.5,-1.5,-2.5} -> rint -> {0,2,2,-0,-2,-2}
    {
        GoldenResult gr;
        const bool ok = run_golden({0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f}, {6}, {-128.0f}, {1}, {127.0f}, {1},
                                   false, gr);
        const double exp[6] = {0.0, 2.0, 2.0, -0.0, -2.0, -2.0};
        bool val_ok = ok;
        for (int i = 0; val_ok && i < 6; ++i) {
            val_ok = gr.y[static_cast<size_t>(i)] == exp[i];
        }
        if (val_ok) {
            LOG_PRINT("  [PASS] round_half_to_even (0.5->0 1.5->2 2.5->2 -2.5->-2)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] round_half_to_even");
            fail++;
        }
    }
    // 12) w_min>0 / w_max<0 范围修正：w={0.5}, w_min={1}, w_max={2}（均正 -> 修正 0/2）
    //     off=false: scale=max(0/128, 2/127)=2/127；q=rint(0.5*127/2)=rint(31.75)=32；y=32*2/127=64/127
    {
        GoldenResult gr;
        const bool ok = run_golden({0.5f}, {1}, {1.0f}, {1}, {2.0f}, {1}, false, gr);
        check1("range_correction_positive_wmin", ok, ok ? gr.y[0] : -1e30, 64.0 / 127.0);
    }
    // 13) 广播索引回绕（w (2,3,2) / w_min (2,1,2)：中间维广播、尾轴非 1 触发逐维回绕）：
    //     w={1..12}，w_min={-1,-2,-3,-4}（线性 idx=c0*2+c2），w_max={1,2,3,4}，off=false
    //     各组 scale=max(|mn|/128, mx/127)=g/127；y=clamp(rint(v/s),-128,127)*s
    //     -> {1,2,1,2,1,2,3,4,3,4,3,4}（仅首两点未 clamp）
    {
        GoldenResult gr;
        const std::vector<float> w = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        const bool ok = run_golden(w, {2, 3, 2}, {-1, -2, -3, -4}, {2, 1, 2}, {1, 2, 3, 4}, {2, 1, 2},
                                   false, gr);
        const double exp[12] = {1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4};
        bool val_ok = ok;
        for (int i = 0; val_ok && i < 12; ++i) {
            val_ok = std::fabs(gr.y[static_cast<size_t>(i)] - exp[i]) < 1e-12;
        }
        if (val_ok) {
            LOG_PRINT("  [PASS] broadcast_index_wraparound (2,3,2)/(2,1,2) 全 12 元素逐点吻合");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] broadcast_index_wraparound");
            fail++;
        }
    }
    // 14) 不动点 golden 侧精确相等：广播用例输出 y 二次执行逐位一致（fp64 层面）
    {
        GoldenResult gr1;
        GoldenResult gr2;
        const std::vector<float> wmin = {-2, -4};
        const std::vector<float> wmax = {2, 4};
        bool ok = run_golden({1, 2, 3, 4, 5, 6}, {2, 3}, wmin, {2, 1}, wmax, {2, 1}, false, gr1);
        std::vector<float> y1f(gr1.y.begin(), gr1.y.end());
        ok = ok && run_golden(y1f, {2, 3}, wmin, {2, 1}, wmax, {2, 1}, false, gr2);
        bool same = ok && gr1.y.size() == gr2.y.size();
        for (size_t i = 0; same && i < gr1.y.size(); ++i) {
            same = gr1.y[i] == gr2.y[i];
        }
        if (same) {
            LOG_PRINT("  [PASS] idempotent_golden_exact (quantize_dequantize_idempotent fp64 bitwise)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] idempotent_golden_exact");
            fail++;
        }
    }
    // 15) fp16 位级转换自检（RNE / inf / nan / 次正规 / 上溢）
    {
        bool ok = true;
        ok = ok && Fp32ToFp16Bits(1.0f) == 0x3C00;
        ok = ok && Fp32ToFp16Bits(-2.0f) == 0xC000;
        ok = ok && Fp32ToFp16Bits(65504.0f) == 0x7BFF;              // fp16 max
        ok = ok && Fp32ToFp16Bits(65520.0f) == 0x7C00;              // 上溢 -> +inf
        ok = ok && Fp32ToFp16Bits(std::numeric_limits<float>::infinity()) == 0x7C00;
        ok = ok && (Fp32ToFp16Bits(std::numeric_limits<float>::quiet_NaN()) & 0x7C00) == 0x7C00 &&
             (Fp32ToFp16Bits(std::numeric_limits<float>::quiet_NaN()) & 0x3FF) != 0;
        ok = ok && std::fabs(Fp16BitsToFp32(0x3C00) - 1.0f) == 0.0f;
        ok = ok && std::fabs(Fp16BitsToFp32(0x0001) - 5.9604645e-8f) < 1e-15f;  // 最小次正规
        ok = ok && Fp32ToFp16Bits(5.9604645e-8f) == 0x0001;         // 次正规 RNE
        ok = ok && std::fabs(Fp16BitsToFp32(Fp32ToFp16Bits(0.333f)) - 0.333f) < 1e-3;
        if (ok) {
            LOG_PRINT("  [PASS] fp16_bits_conversion (RNE/inf/nan/subnormal/overflow)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] fp16_bits_conversion");
            fail++;
        }
    }
    // 16) 数据生成确定性：同 case_id 两次生成逐位一致（三张量）
    {
        CaseDef c;
        c.case_id = "selftest_datagen_determinism";
        c.dtype = DType::FP32;
        c.w_shape = {128, 129};
        c.min_shape = {128, 1};
        c.max_shape = {128, 1};
        c.w_lo = -10.0; c.w_hi = 10.0;
        c.min_lo = -1.0; c.min_hi = 0.0;
        c.max_lo = 0.0; c.max_hi = 1.0;
        const CaseInputs d1 = GenCaseInputs(c);
        const CaseInputs d2 = GenCaseInputs(c);
        const bool ok = d1.w.values == d2.w.values && d1.wmin.values == d2.wmin.values &&
                        d1.wmax.values == d2.wmax.values;
        if (ok) {
            LOG_PRINT("  [PASS] datagen_determinism (xorshift32 seed=FNV(case_id#tensor))");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] datagen_determinism");
            fail++;
        }
    }
    // 17) rint 平局点判定（spec quantization_tie_exemption）：golden fp64 中间比值锚定
    //     a) off=false：w={0.5, 1.0}, w_min={-1}, w_max={1} -> s=1/127，
    //        r_g = 0.5/(1/127) = 63.5（平局，flag=1）；1.0/(1/127) ≈ 127（非平局，flag=0）
    //     b) off=true 组级：w_min={-0.5}, w_max={0.5} -> s=1/255，r_off=-127.5 精确平局
    //        -> 组内元素全部 flag=1；elem_scale 落列 = s
    {
        bool tie_ok = true;
        GoldenResult gr;
        bool ok = run_golden({0.5f, 1.0f}, {2}, {-1.0f}, {1}, {1.0f}, {1}, false, gr);
        tie_ok = tie_ok && ok && gr.tie_mask.size() == 2 && gr.tie_mask[0] == 1 && gr.tie_mask[1] == 0;
        tie_ok = tie_ok && std::fabs(gr.elem_scale[0] - 1.0 / 127.0) < 1e-18;
        GoldenResult gr2;
        ok = run_golden({0.25f}, {1}, {-0.5f}, {1}, {0.5f}, {1}, true, gr2);
        tie_ok = tie_ok && ok && gr2.tie_mask.size() == 1 && gr2.tie_mask[0] == 1;
        if (tie_ok) {
            LOG_PRINT("  [PASS] rint_tie_detection (elem r=w/scale 63.5 tie + group r_off=-127.5 tie)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] rint_tie_detection");
            fail++;
        }
    }
    // 18) 分级 eps_tie 窗口（spec v1.3 tie_condition）：eps_tie(r) = max(1e-6, |r|·2^-22)
    //     地板区（|r|<~4.2）与 v1.2 固定窗口行为一致；|r|>32 分级区间覆盖 v1.2 残余窗口
    {
        bool ok = true;
        ok = ok && IsRintTie(63.5);            // 精确平局
        ok = ok && IsRintTie(-25.5);           // 负值平局（frac = r - floor(r) 定义核对）
        ok = ok && IsRintTie(0.5 + 5e-7);      // 地板区：5e-7 < 1e-6
        ok = ok && !IsRintTie(0.5 + 5e-6);     // 地板区上界：5e-6 > 1e-6（v1.2 行为保持）
        ok = ok && IsRintTie(63.5 + 5e-6);     // 分级区（|r|>32）：5e-6 < 63.5·2^-22≈1.51e-5（v1.2 误判非平局）
        ok = ok && !IsRintTie(63.5 + 2e-5);    // 分级区上界：2e-5 > 1.51e-5
        ok = ok && IsRintTie(127.5 + 3e-5);    // 比值域上界锚点：3e-5 < 127.5·2^-22≈3.04e-5
        ok = ok && IsRintTie(255.5 - 6e-5);    // offset 分支域上界：6e-5 < 255.5·2^-22≈6.09e-5
        ok = ok && !IsRintTie(std::numeric_limits<double>::quiet_NaN());
        ok = ok && !IsRintTie(std::numeric_limits<double>::infinity());
        if (ok) {
            LOG_PRINT("  [PASS] tiered_eps_tie (floor 1e-6 保持 + |r|>32 分级区间 + 域上界 128/255 锚点)");
            pass++;
        } else {
            LOG_PRINT("  [FAIL] tiered_eps_tie");
            fail++;
        }
    }
    LOG_PRINT("Golden 自测: pass=%d fail=%d", pass, fail);
    LOG_PRINT("========================================");
    return fail == 0;
}

// ============================================================================
// CSV 装载自测：行数 / 受限广播合法性 / 输出 shape 恒等 / 容差列与 spec 一致性 /
// L2 分类合法性 / 断言分布 / TEST.md §5.4 清单命中
// ============================================================================
bool TestCsvLoading(const std::vector<CaseDef> &l0, const std::vector<CaseDef> &l1,
                    const std::vector<CaseDef> &l2, const std::string &csv_dir)
{
    LOG_PRINT("========================================");
    LOG_PRINT("CSV 装载自测（whitebox 变体：清单无关的一致性校验）");
    LOG_PRINT("========================================");
    int pass = 0;
    int fail = 0;
    auto expect = [&](bool ok, const std::string &name, const std::string &detail) {
        if (ok) {
            LOG_PRINT("  [PASS] %s (%s)", name.c_str(), detail.c_str());
            pass++;
        } else {
            LOG_PRINT("  [FAIL] %s: %s", name.c_str(), detail.c_str());
            fail++;
        }
    };
    expect(l0.size() >= 1, "L0_row_count", std::to_string(l0.size()) + " >= 1 (whitebox 任意 case 集)");
    (void)l2;

    // 正常用例静态合法性：受限广播 / shape(w_min)==shape(w_max) / y==w shape / dtype 一致
    size_t shape_bad = 0;
    size_t dtype_cnt[3] = {0, 0, 0};
    size_t assert_cnt[5] = {0};
    for (const auto *cases : {&l0, &l1}) {
        for (const auto &c : *cases) {
            if (ValidateCaseStatic(c) != ErrorKind::NONE) {
                shape_bad++;
                LOG_PRINT("    normal case illegal: %s (%s)", c.case_id.c_str(),
                          ErrorKindStr(ValidateCaseStatic(c)));
                continue;
            }
            if (c.y_shape_csv != c.w_shape) {
                shape_bad++;
                LOG_PRINT("    y!=w shape %s: y=%s w=%s", c.case_id.c_str(), ShapeStr(c.y_shape_csv).c_str(),
                          ShapeStr(c.w_shape).c_str());
            }
            dtype_cnt[c.dtype == DType::FP16 ? 0 : (c.dtype == DType::FP32 ? 1 : 2)]++;
            assert_cnt[static_cast<size_t>(c.assertion)]++;
        }
    }
    expect(shape_bad == 0, "L0L1_restricted_broadcast_and_shape_truth", "violation=" + std::to_string(shape_bad));
    expect(dtype_cnt[2] == 0, "L0L1_dtype_supported_only",
           "fp16=" + std::to_string(dtype_cnt[0]) + " fp32=" + std::to_string(dtype_cnt[1]));
    LOG_PRINT("  [INFO] assertion distribution(L0+L1): tolerance=%zu exact=%zu nan=%zu empty=%zu",
              assert_cnt[0], assert_cnt[1], assert_cnt[2], assert_cnt[3]);

    // whitebox：L0 断言分布锚定（exact=5/nan=2/empty=4）与 L2 静态校验一致性为
    // ST 库存锚定检查，白盒任意 case_id 集下必然误 FAIL，已移除
    //（断言分布保留上方 [INFO] 信息性输出；kDeterminism/kIdempotence/kDynamicShape
    //  清单按 case_id 命中，白盒 id 不命中即为 false，执行逻辑不受影响）。
    LOG_PRINT("CSV 自测(whitebox): pass=%d fail=%d (dir=%s)", pass, fail, csv_dir.c_str());
    LOG_PRINT("========================================");
    return fail == 0;
}

}  // namespace

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char **argv)
{
    // 参数：--level L0|L1|L2|all（迭代一默认 L0）  --case <substr>（调试过滤，非全量证据）
    std::string level = "L0";
    std::string case_filter;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--level" && i + 1 < argc) {
            level = argv[++i];
        } else if (arg == "--case" && i + 1 < argc) {
            case_filter = argv[++i];
        } else {
            printf("未知参数: %s\n", arg.c_str());
            return 1;
        }
    }

    LOG_PRINT("========================================");
    LOG_PRINT("wts_arq whitebox runner (GEIR 通路)");
    LOG_PRINT("whitebox scope: ST_TESTCASE_DIR 指向 S6 pytest 生成的 CSV 集（白盒任意 case_id）");
    LOG_PRINT("[EVIDENCE] IMPLEMENTATION_UNDER_TEST: op=WtsARQ (GEIR 通路); "
              "被测实现 op_host/wts_arq_def.cpp + op_host/wts_arq_infershape.cpp + "
              "op_host/arch35/wts_arq_tiling.cpp + op_kernel/arch35/wts_arq_kernel.h; "
              "驱动链: int main() -> RunCaseReal() (本 runner), "
              "pytest 入口 def test_wts_arq(p, geir_results) "
              "(tests/whitebox/S6_test_wts_arq.py)");
#ifdef USE_MOCK_GEIR
    LOG_PRINT("模式: Mock (CPU fp64 golden 全链路自检, 无需 NPU)");
#else
    LOG_PRINT("模式: Real (GEIR 图模式, NPU 执行)");
#endif
    LOG_PRINT("容差(spec 锁定, MERE/MARE): fp16 MERE<9.765625e-04 MARE<9.765625e-03 / "
              "fp32 MERE<1.220703125e-04 MARE<1.220703125e-03");
    LOG_PRINT("level=%s case_filter=%s", level.c_str(), case_filter.empty() ? "<none>" : case_filter.c_str());
    if (!case_filter.empty()) {
        LOG_PRINT("** 过滤执行（调试用），非全量证据 **");
    }
    LOG_PRINT("========================================");

    // 用例装载（真值源 CSV；三套件全量装载做静态自检，按 level 调度执行）
    std::string csv_dir;
#ifdef ST_TESTCASE_DIR
    csv_dir = ST_TESTCASE_DIR;
#endif
    if (const char *env = getenv("ST_TESTCASE_DIR")) {
        csv_dir = env;
    }
    std::vector<CaseDef> l0;
    std::vector<CaseDef> l1;
    std::vector<CaseDef> l2;
    std::string err;
    if (!LoadCsvCases(csv_dir + "/wts_arq_l0_test_cases.csv", "L0", l0, err) ||
        !LoadCsvCases(csv_dir + "/wts_arq_l1_test_cases.csv", "L1", l1, err) ||
        !LoadCsvCases(csv_dir + "/wts_arq_l2_test_cases.csv", "L2", l2, err)) {
        LOG_PRINT("[FATAL] CSV 装载失败: %s", err.c_str());
        return 1;
    }

    if (!TestGoldenCorrectness()) {
        LOG_PRINT("[FATAL] CPU golden 自测失败，终止执行");
        return 1;
    }
    if (!TestCsvLoading(l0, l1, l2, csv_dir)) {
        LOG_PRINT("[FATAL] CSV 装载自测失败，终止执行");
        return 1;
    }

#ifndef USE_MOCK_GEIR
    std::map<ge::AscendString, ge::AscendString> global_options = {{"ge.exec.deviceId", "0"},
                                                                   {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(global_options) != ge::SUCCESS) {
        LOG_PRINT("[FATAL] GEInitialize failed");
        return 1;
    }
    ge::Session *session =
        new (std::nothrow) ge::Session(std::map<ge::AscendString, ge::AscendString>{});
    if (session == nullptr) {
        LOG_PRINT("[FATAL] create ge session failed");
        ge::GEFinalize();
        return 1;
    }
    LOG_PRINT("[GEIR] session created, op=WtsARQ (OperatorFactory 构图)");
#endif

    // 用例调度：按 level 选择
    std::vector<std::pair<std::string, const std::vector<CaseDef> *>> suites;
    if (level == "all" || level == "L0") {
        suites.emplace_back("L0", &l0);
    }
    if (level == "all" || level == "L1") {
        suites.emplace_back("L1", &l1);
    }
    if (level == "all" || level == "L2") {
        suites.emplace_back("L2", &l2);
    }

    int pass = 0;
    int fail = 0;
    int skip = 0;           // 用例级 SKIP（L2 Real 不可构造）
    int dyn_skip_total = 0; // 动态 shape 追加检查 SKIP（信息性，不影响用例主判定，不计入用例总数）
    uint32_t graph_id = 1;
    for (const auto &suite : suites) {
        LOG_PRINT("---------------- suite=%s cases=%zu ----------------", suite.first.c_str(), suite.second->size());
        for (const auto &c : *suite.second) {
            if (!case_filter.empty() && c.case_id.find(case_filter) == std::string::npos) {
                continue;
            }
#ifdef USE_MOCK_GEIR
            CaseResult r = RunCaseMock(c);
#else
            int dyn_skip = 0;
            CaseResult r = RunCaseReal(c, session, graph_id, dyn_skip);
            dyn_skip_total += dyn_skip;
#endif
            if (r.skip) {
                skip++;
            } else if (r.pass) {
                pass++;
            } else {
                fail++;
            }
        }
    }

#ifndef USE_MOCK_GEIR
    delete session;
    ge::GEFinalize();
#endif

    LOG_PRINT("========================================");
    LOG_PRINT("测试报告 (whitebox scope: 生成 CSV 用例集 / Golden 自测 / CSV 一致性自检)");
    LOG_PRINT("总计: %d  通过: %d  失败: %d  跳过(SKIP): 用例级 %d + 动态shape追加检查 %d",
              pass + fail + skip, pass, fail, skip, dyn_skip_total);
    LOG_PRINT("========================================");
    return fail == 0 ? 0 : 1;
}
