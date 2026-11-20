/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * ============================================================================
 * fused_linear_cross_entropy_loss_grad — C++ ST 黑盒测试（aclnn 两段式）
 * ============================================================================
 * 迭代 1 范围（PLAN.md iterations[1].wave1.b）：
 *   L0 基础用例：高性能模式 fp16 × int64 正常 shape + 边界
 *   （BT=0 空 tensor、BT=1、V=128 下界、BT=13 位图尾块）
 *
 * 迭代 2 范围（PLAN.md iterations[2].wave1.b）——本文件新增 GetIteration2Cases()：
 *   省显存模式全链 + 4 组 dtype 组合（fp16/bf16 × int64/int32，两模式）
 *   + BT=13 位图尾块 / V=128 下界（-MS 变体）+ 两模式数学等价性：
 *   - SPC-BND-001~004 -MS 变体（BT=0/BT=1/V=128/BT=13 的省显存半边；
 *     SPC-BND-003-MS 采用 CSV 锚定 dtype=bf16+int64，同时补齐迭代一遗留的 bf16 锚定变体）
 *   - ITER2-MS-NORMAL-001：正常 shape（L0_001 行 BT=8/H=512/V=512）-MS 变体
 *   - ITER2-MS-BT1-004：L0_004 原生省显存锚定形态（9-tensor，softmax 省略=nullptr；
 *     迭代一验收报告 LOW 建议补记，与 ITER1-HP-BT1-002 构成同 shape 两模式配对）
 *   - SPC-DTYPE-001~008：dtype_policy.supported_combinations 4 组合 × 2 模式逐格直通
 *     （偶数行=MS 锚定，shapes 按 TEST.md §10 编码约定省略 softmax = 传 nullptr）
 *   - SPC-ADD-003：两模式数学等价（一致链 D-1 同批数据，HP 与 MS 输出容差内等价；
 *     HP 侧 P=softmaxOptional 直通，MS 侧 P=exp(logits−给定max)/给定sum 数值自洽）
 *
 * 用例来源（tests/st/testcases/，禁止使用 tests/cases/）：
 *   - aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv（L0 自动用例：迭代 1 消费
 *     L0_001/L0_004 的 -HP 形态；迭代 2 消费 L0_001 -MS 变体 + L0_004 原生 MS 形态）
 *   - fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv（spec 锚定：
 *     迭代 1 消费 SPC-BND-001~004 -HP 变体；迭代 2 消费 SPC-BND-001~004 -MS 变体）
 *   - fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv（spec 锚定：
 *     迭代 2 消费 SPC-DTYPE-001~008 + SPC-ADD-003）
 *   - 迭代 3 扩展（预留）：SPC-EXT-001~007、SPC-ERR-001~010、SPC-ADD-001/002/004/005/006、
 *     SPC-BND-005（大 BT=8192）、L1/L2 CSV（check_kind 分发、空指针注入槽位已就绪）
 *
 * CPU golden 构造（TEST.md §5 / spec.yaml math_semantics，FP64 计算）：
 *   统一语义：
 *     U[i,j] = P[i,j]*grad[i] - 1{j == maskedTarget[i]} * (1 - targetMask_bit[i])
 *     inputGradOut[i,h]  = Σ_j U[i,j] * weight[j,h]
 *     weightGradOut[j,h] = Σ_i U[i,j] * input[i,h]
 *   P 来源（两模式分别构造，SPEC_REVIEW 附加提示①承接）：
 *     高性能模式（softmaxOptional 非空）：P = softmaxOptional 按值直通，不再归一化/再稳定化
 *     省显存模式（softmaxOptional 为空）：P = exp((input·weight^T)[i,j] - logitsMaxOptional[i])
 *                                          / sumExpLogitsOptional[i]
 *       —— 严格使用给定的全局 max/sum（all-reduce 结果），禁止本地重算行 max/sum（AP-004）
 *   maskedTarget 越界下标按 spec formula np.clip 语义截断到 [0, V)；
 *   bit=1（越出本卡分片范围）→ softmax_update = 0，不做 one-hot 减法（D-5 极性）。
 *
 * 精度断言（spec.yaml numerical_tolerance.per_dtype，浮点计算类混合容差，不得放宽）：
 *   逐元素 |actual - golden| <= atol + rtol * |golden|；
 *   整体 matched_ratio >= 0.99 且 max_abs_error <= max_abs_error_limit（两输出均须满足）
 *     fp16 : atol = rtol = 2^-9 = 1.953125e-3，max_abs_error_limit = 0.1
 *     bf16 : atol = rtol = 2^-6 = 1.5625e-2，max_abs_error_limit = 1.0
 *   NaN-aware 比对（TEST.md §4）：同位 NaN 视为匹配（后续迭代 SPC-EXT 用例消费）。
 *
 * 数据构造（TEST.md §5.2 D 规则；TTK input_data_ranges 与上游契约冲突时以 D 规则为准）：
 *   D-1 一致链：CPU 重算 logits = input·weight^T → 行 max / 行 exp 和 → 同源产出
 *        logitsMaxOptional / sumExpLogitsOptional / softmaxOptional（模拟上游 all-reduce 与前向链路）
 *   D-3 maskedTarget：范围内样本 ∈ [0,V) 随机；越界样本（bit=1）填 0
 *   D-4 位图 LSB-first：字节 k 打包 bit 8k..8k+7（bit0 为最低位）；
 *        padding bit（BT <= p < maskBytes*8）置 1（越界语义），算子仅读前 BT 个 bit
 *   D-5 掩码极性：bit=0 ⟺ 在本卡分片范围内（update=1，在 maskedTarget 位置减 1）；
 *        bit=1 ⟺ 越出范围（update=0，不减）
 *   D-6 BT 非 8 倍数：位图尾块 padding bit 置 1，不参与计算
 *   D-7 空 tensor（BT=0）：grad/input/maskedTarget/logitsMax/sumExp/softmax 均 numel=0 的合法
 *        空 tensor（targetMask 可 [0]），weight/weightGradOut 正常 [V,H]；
 *        断言 inputGradOut 空、weightGradOut 逐元素全 0（SPEC_REVIEW 附加提示②承接）
 *   D-9 grad 幅度 O(1)（[-1,1] 为主）
 *
 * Mock/Real 模式（CMake -DUSE_MOCK 切换，宏 USE_MOCK_ACLNN）：
 *   Mock：无 NPU/无算子包可编译运行 —— 执行 golden 自测（T1~T7）+ 迭代 1 用例
 *         数据生成→golden→比对 全链路管线自检（actual := golden，验证管线本身）
 *   Real ：NPU 上 aclnn 两段式（GetWorkspaceSize → workspace 分配 → Run → Sync → 回读 → 比对）
 *
 * golden 双精度自测覆盖（Mock 与 Real 均执行）：
 *   T1 手工小算例（HP 公式逐元素核对）
 *   T2 一致链下 HP/MS 两模式 golden 交叉等价（D-1；HP=直通 vs MS=重算链）
 *   T3 BT=0 空 tensor（inputGrad 空 + weightGrad 全 0）
 *   T4 省显存模式解析解（SPC-EXT-004 语义：inputGradOut 恒 1.0、weightGradOut 恒 3750）
 *   T5 掩码全 0 极性解析解（SPC-EXT-005 语义：one-hot 减 1）
 *   T6 fp16/bf16 软件转换往返（x86 无 _Float16，软件编解码正确性）
 *   T7 位图 LSB-first 解码 + padding bit 置 1（D-4/D-6）
 * ============================================================================
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_fused_linear_cross_entropy_loss_grad.h"
#endif

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// [2] FP16 / BF16 软件转换（x86_64 主机无 _Float16，设备侧数据以位模式 uint16_t 承载）
// ============================================================================

static inline float Fp16ToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t man = h & 0x3FFU;
    uint32_t bits;
    if (exp == 0U) {                    // 次正规数或零
        if (man == 0U) {
            bits = sign;
        } else {
            exp = 127U - 14U;           // fp16 次正规指数为 -14
            while ((man & 0x400U) == 0U) {
                man <<= 1;
                exp--;
            }
            man &= 0x3FFU;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31U) {            // Inf / NaN
        bits = sign | 0x7F800000U | (man << 13);
    } else {
        bits = sign | ((exp - 15U + 127U) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// round-to-nearest-even；超出范围溢出到 Inf（65520+ -> Inf）
static inline uint16_t FloatToFp16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    const int32_t exp32 = static_cast<int32_t>((x >> 23) & 0xFFU) - 127;
    uint32_t man = x & 0x7FFFFFU;
    if (((x >> 23) & 0xFFU) == 0xFFU) { // Inf / NaN
        return static_cast<uint16_t>(sign | 0x7C00U | (man != 0U ? (0x200U | (man >> 13)) : 0U));
    }
    if (exp32 > 15) {                   // 溢出
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp32 >= -14) {                 // 正规数
        uint32_t e = static_cast<uint32_t>(exp32 + 15);
        uint32_t m = man >> 13;
        const uint32_t rem = man & 0x1FFFU;
        if (rem > 0x1000U || (rem == 0x1000U && (m & 1U) != 0U)) {
            m++;
        }
        if (m == 0x400U) {
            m = 0U;
            e++;
        }
        if (e >= 0x1FU) {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
        return static_cast<uint16_t>(sign | (e << 10) | m);
    }
    if (exp32 < -25) {                  // 过小 -> ±0
        return static_cast<uint16_t>(sign);
    }
    // 次正规数：M = round_even(m24 * 2^(exp32+1))，shift = -exp32-1 ∈ [14, 24]
    const uint32_t m24 = man | 0x800000U;
    const int shift = -exp32 - 1;
    uint32_t m = m24 >> shift;
    const uint32_t rem = m24 & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1);
    if (rem > half || (rem == half && (m & 1U) != 0U)) {
        m++;
    }
    if (m >= 0x400U) {                  // 进位到最小正规数 2^-14
        return static_cast<uint16_t>(sign | 0x0400U);
    }
    return static_cast<uint16_t>(sign | m);
}

static inline float Bf16ToFloat(uint16_t h)
{
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t FloatToBf16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    if (((x >> 23) & 0xFFU) == 0xFFU && (x & 0x7FFFFFU) != 0U) { // NaN：保 NaN 语义（静默化）
        return static_cast<uint16_t>(((x & 0x80000000U) >> 16) | 0x7FC0U);
    }
    const uint32_t lsb = (x >> 16) & 1U;
    const uint32_t rounded = x + 0x7FFFU + lsb;  // round-to-nearest-even
    return static_cast<uint16_t>(rounded >> 16);
}

static inline double BitsToDouble(uint16_t bits, bool isBf16)
{
    return static_cast<double>(isBf16 ? Bf16ToFloat(bits) : Fp16ToFloat(bits));
}

static inline uint16_t DoubleToBits(double v, bool isBf16)
{
    const float f = static_cast<float>(v);
    return isBf16 ? FloatToBf16(f) : FloatToFp16(f);
}

// ============================================================================
// [3] 位图解码（D-4：LSB-first；算子/golden 仅读前 BT 个 bit，padding bit 不参与计算）
// ============================================================================

static inline bool GetMaskBit(const uint8_t *maskBytes, int64_t i)
{
    return ((maskBytes[i >> 3] >> (i & 7)) & 1U) != 0U;
}

// ============================================================================
// [4] 精度容差表（spec.yaml numerical_tolerance.per_dtype —— 唯一验收口径，禁止放宽）
// ============================================================================

struct TolSpec {
    double atol;
    double rtol;
    double requiredMatchedRatio;
    double maxAbsErrLimit;
};

static TolSpec GetTol(bool isBf16)
{
    if (isBf16) {
        // bfloat16: atol=rtol=2^-6=1.5625e-2, matched_ratio>=0.99, max_abs_error<=1.0
        return {1.5625e-2, 1.5625e-2, 0.99, 1.0};
    }
    // float16: atol=rtol=2^-9=1.953125e-3, matched_ratio>=0.99, max_abs_error<=0.1
    return {1.953125e-3, 1.953125e-3, 0.99, 0.1};
}

// ACLNN 错误码（REQUIREMENTS §5.3 错误码表）
static constexpr int64_t ACLNN_ERR_PARAM_NULLPTR_CODE = 161001;
static constexpr int64_t ACLNN_ERR_PARAM_INVALID_CODE = 161002;

// ============================================================================
// [5] 用例定义（用例驱动结构：迭代 2/3 在用例表追加即可扩展 L1/L2 全量）
// ============================================================================

enum class OpMode { HIGH_PERF, MEM_SAVE };
enum class InDtype { FP16, BF16, FP32_ERR };  // FP32_ERR：dtype_not_supported 报错用例（SPC-ERR-010）
enum class IdxDtype { INT64, INT32 };
enum class CheckKind {
    MATCHES_ORACLE,         // 混合容差对拍（matches_oracle）
    EMPTY_WITH_ZERO_WGRAD,  // BT=0：inputGradOut 空 [0,H] + weightGradOut [V,H] 逐元素全 0
    RAISES_ERROR,           // 参数校验报错（161001/161002 精确断言）
    EQUALS_ZERO,            // 两输出逐元素 == 0（SPC-EXT-007）
    MODE_EQUIVALENCE,       // 两模式数学等价（SPC-ADD-003）
    BITWISE_DUAL_RUN,       // 确定性双跑 bitwise 一致（SPC-ADD-004）
    NAN_PROPAGATES          // NaN 传播语义（SPC-EXT-001~003）
};

// tensor 槽位编号（RAISES_ERROR 空指针注入用，SPC-ERR-006/007/008a~e）
enum TensorSlot : int {
    SLOT_NONE = -1,
    SLOT_GRAD = 0,
    SLOT_INPUT = 1,
    SLOT_WEIGHT = 2,
    SLOT_TARGET_MASK = 3,
    SLOT_MASKED_TARGET = 4,
    SLOT_LOGITS_MAX = 5,
    SLOT_SUM_EXP = 6,
    SLOT_SOFTMAX = 7
};

struct CaseSpec {
    std::string caseId;        // 执行证据主键（-HP/-MS 变体后缀遵循 TEST.md §10 约定）
    std::string source;        // 用例来源标注（CSV#行）
    std::string desc;
    OpMode mode;
    InDtype inDtype;
    IdxDtype idxDtype;
    int64_t BT;
    int64_t V;
    int64_t H;
    int64_t maskBytes;         // targetMask 字节数（CSV shapes；MASK_BYTES*8 >= BT）
    CheckKind check;
    int64_t expectErr;         // RAISES_ERROR 期望错误码；0 = 不适用
    TensorSlot nullSlot;       // 空指针注入槽位（SLOT_NONE = 全部有效）
    float labelSmoothing;      // 属性（仅支持 0；SPC-ERR-009 用 0.1）
    double outOfRangeProb;     // D-4/D-5：样本越界（bit=1）概率
    double gradLo, gradHi;     // D-9
    double inLo, inHi;         // input 温和幅度
    double wLo, wHi;           // weight 温和幅度
    uint32_t seed;             // 每用例固定种子（数据可复现）
};

static std::string ModeTag(OpMode m)
{
    return m == OpMode::HIGH_PERF ? "highPerf" : "memSave";
}

static std::string CheckTag(CheckKind c)
{
    switch (c) {
        case CheckKind::MATCHES_ORACLE:        return "matches_oracle";
        case CheckKind::EMPTY_WITH_ZERO_WGRAD: return "returns_empty_with_zero_wgrad";
        case CheckKind::RAISES_ERROR:          return "raises_error";
        case CheckKind::EQUALS_ZERO:           return "equals_0.0";
        case CheckKind::MODE_EQUIVALENCE:      return "mode_equivalence";
        case CheckKind::BITWISE_DUAL_RUN:      return "bitwise_reproducible";
        case CheckKind::NAN_PROPAGATES:        return "nan_propagates";
    }
    return "unknown";
}

// ----------------------------------------------------------------------------
// 迭代 1 用例表：高性能模式 fp16 × int64（L0 基础用例）
// 来源：tests/st/testcases/ 下 L0 TTK CSV + spec boundary 锚定 CSV
// ----------------------------------------------------------------------------
static std::vector<CaseSpec> GetIteration1Cases()
{
    std::vector<CaseSpec> cases;

    // 正常 shape（L0 CSV fp16×int64 行：BT=8, H=512, V=512）
    // 数据幅度：input (-0.1,0.1)、weight (-1,1)、grad 恒 1、掩码全 0（全部样本在本卡分片范围内）
    // maskedTarget 按 D-3 随机 ∈ [0,V)（CSV 行内 (-1,1) 值域与上游契约 [0,V) 冲突，
    // 按 TEST.md §10 以 §5 D 规则为准）
    cases.push_back({"ITER1-HP-NORMAL-001",
                     "aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_001",
                     "高性能模式 fp16×int64 正常 shape BT=8 H=512 V=512（L0 自动用例）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 512, 512, 2,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.0, 1.0, 1.0, -0.1, 0.1, -1.0, 1.0, 100001U});

    // BT=1（L0 CSV fp16×int64 行：BT=1, H=4096, V=512；grad 恒 -1、掩码全 255=全部越界）
    cases.push_back({"ITER1-HP-BT1-002",
                     "aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_004",
                     "高性能模式 fp16×int64 BT=1 单 token H=4096 V=512（L0 自动用例，全越界掩码）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     1, 512, 4096, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     1.0, -1.0, -1.0, -0.1, 0.1, -1.0, 1.0, 100002U});

    // SPC-BND-001 -HP 变体：BT=0 空 tensor
    // spec boundary_conditions[1]：inputGradOut 空 [0,4]；weightGradOut [128,4] 全 0（显式断言）
    // 数据构造 D-7：全部输入 numel=0（targetMask [0]），weight/weightGradOut 正常
    cases.push_back({"SPC-BND-001-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-001",
                     "空 tensor BT=0：inputGradOut 空 [0,H]、weightGradOut [V,H] 全 0（-HP 变体）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     0, 128, 4, 0,
                     CheckKind::EMPTY_WITH_ZERO_WGRAD, 0, SLOT_NONE, 0.0f,
                     0.0, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 100003U});

    // SPC-BND-002 -HP 变体：BT=1 单 token（列广播退化）
    // targetMask 1 字节 8 bit：bit0 为样本位、bit1~7 padding 置 1（D-4/CSV note）
    cases.push_back({"SPC-BND-002-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-002",
                     "BT=1 单 token（batch 维 size-1，列广播退化）（-HP 变体）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     1, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 100004U});

    // SPC-BND-003 -HP 变体：V=128 下界
    // 注：CSV 锚定 dtype_combo=bf16+int64；本迭代按 PLAN.md 迭代 1 scope 执行 fp16+int64
    // 子集变体，bf16 锚定变体留待迭代 2（4 组 dtype 组合）补齐
    cases.push_back({"SPC-BND-003-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-003",
                     "V=128 最小词汇表分片（V >= 128 下界）（-HP 变体，迭代 1 fp16 子集）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 100005U});

    // SPC-BND-004 -HP 变体：BT=13 位图尾块
    // 位图 LSB-first 2 字节 16 bit：bit0~12 有效样本（0/1 混合）、bit13~15 padding=1（D-6）；
    // padding 位不参与计算（读取越界 padding 导致输出差异即缺陷）
    cases.push_back({"SPC-BND-004-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-004",
                     "BT 非 8 的倍数（BT=13）位图尾块：仅读前 13 个 bit（-HP 变体）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     13, 128, 4, 2,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.5, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 100006U});

    return cases;
}

// ----------------------------------------------------------------------------
// 迭代 2 用例表（PLAN.md iterations[2].wave1.b）：省显存模式全链 + 4 组 dtype 组合
// （fp16/bf16 × int64/int32，两模式）+ BT=13 位图尾块/V=128 下界 -MS 变体 + 两模式数学等价
// 来源：tests/st/testcases/ 下 L0 TTK CSV + spec boundary/supplement 锚定 CSV
// TTK 行模式适配口径（迭代一验收 LOW 建议承接，见 EXECUTION_LIST §3）：
//   L0 CSV 为 10-tensor 高性能形态（含 softmax）/ 9-tensor 省显存形态（softmax 省略）编码；
//   跨模式消费同一行时保持 shape/dtype/flavor 不变，softmax 按 D-1 一致链构造（→高性能）
//   或置 nullptr（→省显存），logitsMax/sumExp 恒按 D-1 一致链同源提供。
// ----------------------------------------------------------------------------
static std::vector<CaseSpec> GetIteration2Cases()
{
    std::vector<CaseSpec> cases;

    // ---- 省显存模式正常 shape / L0 TTK 行 ----

    // 正常 shape 省显存用例：L0_001 行（BT=8, H=512, V=512）-MS 变体
    // flavor 保持 L0_001：grad 恒 1、掩码全 0（全部样本在本卡分片范围内）；
    // 与 ITER1-HP-NORMAL-001 构成同 shape 两模式配对
    cases.push_back({"ITER2-MS-NORMAL-001",
                     "aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_001(-MS 变体)",
                     "省显存模式 fp16×int64 正常 shape BT=8 H=512 V=512（L0 自动用例 -MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 512, 512, 2,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.0, 1.0, 1.0, -0.1, 0.1, -1.0, 1.0, 200001U});

    // L0_004 原生省显存锚定形态（9-tensor MS 形态行，softmax 省略=nullptr）：
    // 迭代一 ITER1-HP-BT1-002 复用其 shape/flavor 执行高性能半边（已验收通过），
    // 本用例补齐原锚定形态（迭代一验收报告 LOW 建议承接）；
    // flavor 保持 L0_004：grad 恒 -1、掩码全 255（全部越界，update=0 不减 1）
    cases.push_back({"ITER2-MS-BT1-004",
                     "aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv#L0_004",
                     "省显存模式 fp16×int64 BT=1 单 token H=4096 V=512（L0 原生 MS 形态，全越界掩码）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     1, 512, 4096, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     1.0, -1.0, -1.0, -0.1, 0.1, -1.0, 1.0, 200002U});

    // ---- SPC-BND-001~004 -MS 变体（spec boundary 锚定，mode=both 行的省显存半边）----

    // SPC-BND-001 -MS 变体：BT=0 空 tensor
    // D-7：全部输入 numel=0（targetMask [0]），weight/weightGradOut 正常 [V,H]；
    // 断言① inputGradOut 空 [0,H]、断言② weightGradOut 逐元素全 0
    cases.push_back({"SPC-BND-001-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-001",
                     "空 tensor BT=0：inputGradOut 空 [0,H]、weightGradOut [V,H] 全 0（-MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     0, 128, 4, 0,
                     CheckKind::EMPTY_WITH_ZERO_WGRAD, 0, SLOT_NONE, 0.0f,
                     0.0, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200003U});

    // SPC-BND-002 -MS 变体：BT=1 单 token（列广播退化）
    // targetMask 1 字节 8 bit：bit0 为样本位、bit1~7 padding 置 1（D-4/D-6）
    cases.push_back({"SPC-BND-002-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-002",
                     "BT=1 单 token（batch 维 size-1，列广播退化）（-MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     1, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200004U});

    // SPC-BND-003 -MS 变体：V=128 下界
    // dtype 采用 CSV 锚定 dtype_combo=bf16+int64（同时补齐迭代一验收遗留的 bf16
    // 锚定子集变体——迭代一 -HP 侧按当时 scope 执行了 fp16+int64）
    cases.push_back({"SPC-BND-003-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-003",
                     "V=128 最小词汇表分片（V >= 128 下界）（-MS 变体，CSV 锚定 bf16+int64）",
                     OpMode::MEM_SAVE, InDtype::BF16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200005U});

    // SPC-BND-004 -MS 变体：BT=13 位图尾块
    // 位图 LSB-first 2 字节 16 bit：bit0~12 有效样本（0/1 混合）、bit13~15 padding=1（D-6）；
    // padding 位不参与计算（读取越界 padding 导致输出差异即缺陷）
    cases.push_back({"SPC-BND-004-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-004",
                     "BT 非 8 的倍数（BT=13）位图尾块：仅读前 13 个 bit（-MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     13, 128, 4, 2,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.5, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200006U});

    // ---- SPC-DTYPE-001~008：dtype_policy.supported_combinations 4 组合 × 2 模式逐格直通
    //      （supplement CSV 锚定 shape BT=64, V=256, H=64, maskBytes=8；
    //       偶数行=MS：shapes 省略 softmax = 传 nullptr，logitsMax/sumExp 按 D-1 同源）----

    cases.push_back({"SPC-DTYPE-001",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-001",
                     "dtype 组合直通：fp16+int64 × 高性能模式（BT=64 V=256 H=64）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200101U});

    cases.push_back({"SPC-DTYPE-002",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-002",
                     "dtype 组合直通：fp16+int64 × 省显存模式（BT=64 V=256 H=64，softmax=nullptr）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200102U});

    cases.push_back({"SPC-DTYPE-003",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-003",
                     "dtype 组合直通：fp16+int32 × 高性能模式（BT=64 V=256 H=64）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT32,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200103U});

    cases.push_back({"SPC-DTYPE-004",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-004",
                     "dtype 组合直通：fp16+int32 × 省显存模式（BT=64 V=256 H=64，softmax=nullptr）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT32,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200104U});

    cases.push_back({"SPC-DTYPE-005",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-005",
                     "dtype 组合直通：bf16+int64 × 高性能模式（BT=64 V=256 H=64）",
                     OpMode::HIGH_PERF, InDtype::BF16, IdxDtype::INT64,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200105U});

    cases.push_back({"SPC-DTYPE-006",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-006",
                     "dtype 组合直通：bf16+int64 × 省显存模式（BT=64 V=256 H=64，softmax=nullptr）",
                     OpMode::MEM_SAVE, InDtype::BF16, IdxDtype::INT64,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200106U});

    cases.push_back({"SPC-DTYPE-007",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-007",
                     "dtype 组合直通：bf16+int32 × 高性能模式（BT=64 V=256 H=64）",
                     OpMode::HIGH_PERF, InDtype::BF16, IdxDtype::INT32,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200107U});

    cases.push_back({"SPC-DTYPE-008",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-DTYPE-008",
                     "dtype 组合直通：bf16+int32 × 省显存模式（BT=64 V=256 H=64，softmax=nullptr）",
                     OpMode::MEM_SAVE, InDtype::BF16, IdxDtype::INT32,
                     64, 256, 64, 8,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200108U});

    // ---- SPC-ADD-003：两模式数学等价（spec semantic_cases / REQUIREMENTS §4.1）----
    // 一致链 D-1 同批数据：HP 侧 P=softmaxOptional 直通（与 MS 重算 P 数值自洽——
    // 同一 CPU 重算链产出 softmax 与给定 max/sum）；MS 侧 P=exp(重算 logits−给定max)/给定sum。
    // Mock：golden 侧两模式交叉等价比对；Real：算子输出 vs 各自 golden + 6 项互拍
    // （spec.mode 字段由 MODE_EQUIVALENCE 检查内部分派两模式，初值 HIGH_PERF 仅占位）
    cases.push_back({"SPC-ADD-003",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-ADD-003",
                     "两模式数学等价：一致链 D-1 同批数据下 HP 与 MS 输出容差内等价（BT=256 V=512 H=128）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     256, 512, 128, 32,
                     CheckKind::MODE_EQUIVALENCE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 200201U});

    return cases;
}

// 迭代 3 用例组在此追加（GetIteration3Cases）：
//   SPC-EXT-001~007（NaN×3/上溢/极性×2/全零）、SPC-ERR-001~010（161001/161002 错误码）、
//   SPC-ADD-001/002/004/005/006（非连续/被忽略/确定性/直通/给定 max 偏置 D-2）、
//   SPC-BND-005（大 BT=8192 精度）、L1 CSV 多 shape、L2 CSV

static std::vector<CaseSpec> GetAllCases()
{
    std::vector<CaseSpec> cases = GetIteration1Cases();
    const std::vector<CaseSpec> iter2 = GetIteration2Cases();
    cases.insert(cases.end(), iter2.begin(), iter2.end());
    return cases;
}

// ============================================================================
// [6] 数据构造（TEST.md §5.2 D 规则）
// ============================================================================

struct HostData {
    int64_t BT = 0;
    int64_t V = 0;
    int64_t H = 0;
    bool isBf16 = false;
    bool idxIsInt32 = false;
    std::vector<float> grad;           // [BT] FP32
    std::vector<uint16_t> input;       // [BT*H] 位模式
    std::vector<uint16_t> weight;      // [V*H] 位模式
    std::vector<uint8_t> targetMask;   // [maskBytes] LSB-first 位图
    std::vector<int64_t> maskedTarget; // [BT]
    std::vector<float> logitsMax;      // [BT] FP32（给定全局行最大，all-reduce 结果）
    std::vector<float> sumExp;         // [BT] FP32（给定全局 exp 行和）
    std::vector<float> softmax;        // [BT*V] FP32（高性能模式非空；省显存模式为空 -> nullptr）
    std::vector<double> inputD;        // 量化值反解（golden 与一致链共用，保证与设备可见值一致）
    std::vector<double> weightD;
};

static HostData GenHostData(const CaseSpec &spec)
{
    HostData d;
    d.BT = spec.BT;
    d.V = spec.V;
    d.H = spec.H;
    d.isBf16 = (spec.inDtype == InDtype::BF16);
    d.idxIsInt32 = (spec.idxDtype == IdxDtype::INT32);

    std::mt19937_64 rng(spec.seed);
    auto uniform = [&rng](double lo, double hi) {
        return std::uniform_real_distribution<double>(lo, hi)(rng);
    };

    const int64_t BT = spec.BT, V = spec.V, H = spec.H;

    // input / weight：随机生成后量化到目标 dtype；golden 使用量化后的值（与设备可见值一致）
    d.input.assign(static_cast<size_t>(BT * H), 0U);
    d.weight.assign(static_cast<size_t>(V * H), 0U);
    for (int64_t i = 0; i < BT * H; ++i) {
        d.input[static_cast<size_t>(i)] = DoubleToBits(uniform(spec.inLo, spec.inHi), d.isBf16);
    }
    for (int64_t i = 0; i < V * H; ++i) {
        d.weight[static_cast<size_t>(i)] = DoubleToBits(uniform(spec.wLo, spec.wHi), d.isBf16);
    }
    d.inputD.resize(static_cast<size_t>(BT * H));
    d.weightD.resize(static_cast<size_t>(V * H));
    for (int64_t i = 0; i < BT * H; ++i) {
        d.inputD[static_cast<size_t>(i)] = BitsToDouble(d.input[static_cast<size_t>(i)], d.isBf16);
    }
    for (int64_t i = 0; i < V * H; ++i) {
        d.weightD[static_cast<size_t>(i)] = BitsToDouble(d.weight[static_cast<size_t>(i)], d.isBf16);
    }

    // grad：D-9 温和幅度（FP32）
    d.grad.resize(static_cast<size_t>(BT));
    for (int64_t i = 0; i < BT; ++i) {
        d.grad[static_cast<size_t>(i)] = static_cast<float>(uniform(spec.gradLo, spec.gradHi));
    }

    // targetMask / maskedTarget：D-3/D-4/D-5
    d.targetMask.assign(static_cast<size_t>(spec.maskBytes), 0U);
    d.maskedTarget.assign(static_cast<size_t>(BT), 0);
    for (int64_t i = 0; i < BT; ++i) {
        if (uniform(0.0, 1.0) < spec.outOfRangeProb) {
            // bit=1（越出本卡分片范围）-> update=0 不减；maskedTarget 填 0（上游契约，减 0 无副作用）
            d.targetMask[static_cast<size_t>(i >> 3)] |= static_cast<uint8_t>(1U << (i & 7));
            d.maskedTarget[static_cast<size_t>(i)] = 0;
        } else {
            // bit=0（范围内）-> update=1 在 maskedTarget 位置减 1；maskedTarget ∈ [0,V) 随机（D-3）
            const int64_t mt = static_cast<int64_t>(uniform(0.0, 1.0) * static_cast<double>(V));
            d.maskedTarget[static_cast<size_t>(i)] = std::min(std::max<int64_t>(mt, 0), V - 1);
        }
    }
    // padding bit（BT <= p < maskBytes*8）置 1（越界语义，D-4/D-6）
    for (int64_t p = BT; p < spec.maskBytes * 8; ++p) {
        d.targetMask[static_cast<size_t>(p >> 3)] |= static_cast<uint8_t>(1U << (p & 7));
    }

    // D-1 一致链：CPU FP64 重算 logits = input·weight^T -> 行 max / 行 exp 和
    //   -> 同源产出 logitsMax / sumExp / softmax（模拟上游 all-reduce 与前向链路）
    //   高性能模式：softmaxOptional = 该归一化 softmax（非空）
    //   省显存模式：softmaxOptional = 空（nullptr），仅提供 logitsMax / sumExp
    d.logitsMax.assign(static_cast<size_t>(BT), 0.0f);
    d.sumExp.assign(static_cast<size_t>(BT), 0.0f);
    d.softmax.assign(static_cast<size_t>(spec.mode == OpMode::HIGH_PERF ? BT * V : 0), 0.0f);
    std::vector<double> logitsRow(static_cast<size_t>(V));
    for (int64_t i = 0; i < BT; ++i) {
        double rowMax = -std::numeric_limits<double>::infinity();
        for (int64_t j = 0; j < V; ++j) {
            double s = 0.0;
            for (int64_t h = 0; h < H; ++h) {
                s += d.inputD[static_cast<size_t>(i * H + h)] *
                     d.weightD[static_cast<size_t>(j * H + h)];
            }
            logitsRow[static_cast<size_t>(j)] = s;
            rowMax = std::max(rowMax, s);
        }
        double se = 0.0;
        for (int64_t j = 0; j < V; ++j) {
            se += std::exp(logitsRow[static_cast<size_t>(j)] - rowMax);
        }
        d.logitsMax[static_cast<size_t>(i)] = static_cast<float>(rowMax);
        d.sumExp[static_cast<size_t>(i)] = static_cast<float>(se);
        if (spec.mode == OpMode::HIGH_PERF) {
            for (int64_t j = 0; j < V; ++j) {
                d.softmax[static_cast<size_t>(i * V + j)] =
                    static_cast<float>(std::exp(logitsRow[static_cast<size_t>(j)] - rowMax) / se);
            }
        }
    }
    return d;
}

// ============================================================================
// [7] CPU golden（FP64；两模式 P 构造按 TEST.md §5.1/§5.3）
// ============================================================================

struct GoldenD {
    std::vector<double> inputGrad;   // [BT*H]
    std::vector<double> weightGrad;  // [V*H]
};

struct GoldenOut {
    std::vector<uint16_t> inputGradBits;
    std::vector<uint16_t> weightGradBits;
};

static GoldenD ComputeGoldenDouble(const CaseSpec &spec, const HostData &d)
{
    const int64_t BT = d.BT, V = d.V, H = d.H;
    GoldenD g;
    g.inputGrad.assign(static_cast<size_t>(BT * H), 0.0);
    g.weightGrad.assign(static_cast<size_t>(V * H), 0.0);
    if (BT == 0) {
        return g;  // 空 tensor：weightGrad 全 0（对 0 行求和）
    }

    // ---- P 构造（两模式分别取来源，SPEC_REVIEW 附加提示①承接）----
    std::vector<double> P(static_cast<size_t>(BT * V), 0.0);
    if (spec.mode == OpMode::HIGH_PERF) {
        // 高性能模式：P = softmaxOptional 按值直通（不再归一化/再稳定化，D-8/SPC-ADD-005）
        for (int64_t k = 0; k < BT * V; ++k) {
            P[static_cast<size_t>(k)] = static_cast<double>(d.softmax[static_cast<size_t>(k)]);
        }
    } else {
        // 省显存模式：P = exp(重算 logits - 给定 logitsMax[i]) / 给定 sumExp[i]
        // 严格使用给定全局 max/sum（all-reduce 结果），禁止本地重算行 max/sum（AP-004）
        for (int64_t i = 0; i < BT; ++i) {
            const double givenMax = static_cast<double>(d.logitsMax[static_cast<size_t>(i)]);
            const double givenSum = static_cast<double>(d.sumExp[static_cast<size_t>(i)]);
            for (int64_t j = 0; j < V; ++j) {
                double logitsIJ = 0.0;
                for (int64_t h = 0; h < H; ++h) {
                    logitsIJ += d.inputD[static_cast<size_t>(i * H + h)] *
                                d.weightD[static_cast<size_t>(j * H + h)];
                }
                P[static_cast<size_t>(i * V + j)] = std::exp(logitsIJ - givenMax) / givenSum;
            }
        }
    }

    // ---- 统一核心：U 更新 + 双 GEMM（FP64 累加）----
    for (int64_t i = 0; i < BT; ++i) {
        const double gradI = static_cast<double>(d.grad[static_cast<size_t>(i)]);
        const bool outOfRange = GetMaskBit(d.targetMask.data(), i);  // bit=1 -> 不减 1（D-5）
        int64_t jHit = -1;
        if (!outOfRange) {
            const int64_t mt = d.maskedTarget[static_cast<size_t>(i)];
            jHit = std::min(std::max<int64_t>(mt, 0), V - 1);  // spec formula np.clip 语义
        }
        for (int64_t j = 0; j < V; ++j) {
            const double u = P[static_cast<size_t>(i * V + j)] * gradI - (j == jHit ? 1.0 : 0.0);
            if (u == 0.0) {
                continue;
            }
            const double *wRow = &d.weightD[static_cast<size_t>(j * H)];
            double *igRow = &g.inputGrad[static_cast<size_t>(i * H)];
            double *wgRow = &g.weightGrad[static_cast<size_t>(j * H)];
            const double *inRow = &d.inputD[static_cast<size_t>(i * H)];
            for (int64_t h = 0; h < H; ++h) {
                igRow[h] += u * wRow[h];
                wgRow[h] += u * inRow[h];
            }
        }
    }
    return g;
}

static GoldenOut RoundGolden(const GoldenD &g, InDtype dt)
{
    const bool isBf16 = (dt == InDtype::BF16);
    GoldenOut out;
    out.inputGradBits.resize(g.inputGrad.size());
    out.weightGradBits.resize(g.weightGrad.size());
    for (size_t k = 0; k < g.inputGrad.size(); ++k) {
        out.inputGradBits[k] = DoubleToBits(g.inputGrad[k], isBf16);
    }
    for (size_t k = 0; k < g.weightGrad.size(); ++k) {
        out.weightGradBits[k] = DoubleToBits(g.weightGrad[k], isBf16);
    }
    return out;
}

// ============================================================================
// [8] 精度比对（混合容差 + NaN-aware；BT=0 全 0 断言）
// ============================================================================

struct CmpStat {
    bool pass = false;
    size_t total = 0;
    size_t matched = 0;
    double maxAbsErr = 0.0;
    double ratio = 0.0;
};

// 逐元素：|actual - golden| <= atol + rtol*|golden|；同位 NaN 视为匹配（TEST.md §4）
// 整体：matched_ratio >= required 且 max_abs_error <= limit
static CmpStat CompareTolerance(const std::vector<uint16_t> &goldenBits,
                                const std::vector<uint16_t> &actualBits,
                                InDtype dt)
{
    CmpStat st;
    const bool isBf16 = (dt == InDtype::BF16);
    const TolSpec tol = GetTol(isBf16);
    if (goldenBits.size() != actualBits.size()) {
        LOG_PRINT("  [FAIL] 元素数不一致: golden=%zu, actual=%zu", goldenBits.size(), actualBits.size());
        return st;
    }
    st.total = goldenBits.size();
    if (st.total == 0) {
        st.ratio = 1.0;
        st.pass = true;
        return st;  // 空输出（BT=0 的 inputGradOut）：无元素，平凡通过
    }
    for (size_t k = 0; k < st.total; ++k) {
        const double g = BitsToDouble(goldenBits[k], isBf16);
        const double a = BitsToDouble(actualBits[k], isBf16);
        const bool gNan = std::isnan(g);
        const bool aNan = std::isnan(a);
        if (gNan && aNan) {
            st.matched++;            // 同位 NaN 匹配
            continue;
        }
        if (gNan != aNan) {
            continue;                // NaN vs 数值：不匹配
        }
        const double err = std::fabs(a - g);
        st.maxAbsErr = std::max(st.maxAbsErr, err);
        if (err <= tol.atol + tol.rtol * std::fabs(g)) {
            st.matched++;
        }
    }
    st.ratio = st.total > 0 ? static_cast<double>(st.matched) / static_cast<double>(st.total) : 1.0;
    st.pass = (st.ratio >= tol.requiredMatchedRatio) && (st.maxAbsErr <= tol.maxAbsErrLimit);
    return st;
}

// BT=0 断言②：weightGradOut 逐元素全 0（对 0 行求和的数学结果；±0 均按 0 接受）
static bool AllZeroBits(const std::vector<uint16_t> &bits, InDtype dt)
{
    const bool isBf16 = (dt == InDtype::BF16);
    for (uint16_t b : bits) {
        const double v = BitsToDouble(b, isBf16);
        if (std::isnan(v)) {
            LOG_PRINT("  [FAIL] NaN 元素: bits=0x%04x", b);
            return false;
        }
        if (v != 0.0) {
            LOG_PRINT("  [FAIL] 非零元素: bits=0x%04x, value=%.6f", b, v);
            return false;
        }
    }
    return true;
}

static bool HasNaNBits(const std::vector<uint16_t> &bits, InDtype dt)
{
    const bool isBf16 = (dt == InDtype::BF16);
    for (uint16_t b : bits) {
        if (std::isnan(BitsToDouble(b, isBf16))) {
            return true;
        }
    }
    return false;
}

static void ReportCmp(const char *name, const CmpStat &st)
{
    LOG_PRINT("  [%s] %s: matched=%zu/%zu (ratio=%.4f), max_abs_err=%.6e",
              st.pass ? "PASS" : "FAIL", name, st.matched, st.total, st.ratio, st.maxAbsErr);
}

// ============================================================================
// [9] CPU Golden 自测（T1~T7，Mock/Real 均执行）
// ============================================================================

static int g_selfFail = 0;

static void SelfCheck(const char *name, bool ok, const char *detail = "")
{
    LOG_PRINT("  [%s] %s%s%s", ok ? "PASS" : "FAIL", name, detail[0] != '\0' ? " -- " : "", detail);
    if (!ok) {
        g_selfFail++;
    }
}

static bool VecClose(const std::vector<double> &a, const std::vector<double> &b,
                     double atol, double rtol)
{
    if (a.size() != b.size()) {
        LOG_PRINT("    尺寸不一致: %zu vs %zu", a.size(), b.size());
        return false;
    }
    for (size_t k = 0; k < a.size(); ++k) {
        const double g = b[k];
        if (std::isnan(g) != std::isnan(a[k])) {
            LOG_PRINT("    NaN 不一致 [%zu]", k);
            return false;
        }
        if (std::isnan(g)) {
            continue;
        }
        if (std::fabs(a[k] - g) > atol + rtol * std::fabs(g)) {
            LOG_PRINT("    不匹配 [%zu]: actual=%.9f, expect=%.9f", k, a[k], g);
            return false;
        }
    }
    return true;
}

// T1：手工小算例（高性能模式公式逐元素人工核对）
//   input=[[1,0],[0,1]], weight(V=4,H=2)=[[1,0],[0,1],[1,1],[0,0]], grad=[1,1],
//   targetMask=0x00（全部范围内）, maskedTarget=[0,1],
//   softmax=[[1/2,1/4,1/8,1/8],[1/8,1/8,1/4,1/2]]（2 的幂次，FP32 精确可表示，每行和=1）
//   U0=[-1/2,1/4,1/8,1/8], U1=[1/8,-7/8,1/4,1/2]
//   inputGrad = [[-0.375,0.375],[0.375,-0.625]]
//   weightGrad = [[-0.5,0.125],[0.25,-0.875],[0.125,0.25],[0.125,0.5]]
static void SelfT1HandComputed()
{
    LOG_PRINT("T1 手工小算例（高性能模式，FP64 公式核对）");
    CaseSpec spec = {"SELF-T1", "自测", "手工核对", OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     2, 4, 2, 1, CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0U};
    HostData d;
    d.BT = 2;
    d.V = 4;
    d.H = 2;
    d.isBf16 = false;
    d.idxIsInt32 = false;
    d.input = {FloatToFp16(1.0f), FloatToFp16(0.0f), FloatToFp16(0.0f), FloatToFp16(1.0f)};
    d.weight = {FloatToFp16(1.0f), FloatToFp16(0.0f),
                FloatToFp16(0.0f), FloatToFp16(1.0f),
                FloatToFp16(1.0f), FloatToFp16(1.0f),
                FloatToFp16(0.0f), FloatToFp16(0.0f)};
    d.inputD = {1.0, 0.0, 0.0, 1.0};
    d.weightD = {1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0};
    d.grad = {1.0f, 1.0f};
    d.targetMask = {0x00};               // bit0=bit1=0：两个样本均在范围内
    d.maskedTarget = {0, 1};
    d.softmax = {0.5f, 0.25f, 0.125f, 0.125f, 0.125f, 0.125f, 0.25f, 0.5f};
    d.logitsMax = {0.0f, 0.0f};
    d.sumExp = {1.0f, 1.0f};

    GoldenD g = ComputeGoldenDouble(spec, d);
    const std::vector<double> expectIG = {-0.375, 0.375, 0.375, -0.625};
    const std::vector<double> expectWG = {-0.5, 0.125, 0.25, -0.875, 0.125, 0.25, 0.125, 0.5};
    SelfCheck("inputGrad 与手算一致", VecClose(g.inputGrad, expectIG, 1e-12, 1e-12));
    SelfCheck("weightGrad 与手算一致", VecClose(g.weightGrad, expectWG, 1e-12, 1e-12));
}

// T2：一致链下两模式 golden 交叉等价（D-1）
//   HP golden 用 FP32 存储的 softmax 直通；MS golden 用给定 max/sum + FP64 重算链。
//   两者来源同链，差异仅为 FP32 存储舍入（~1e-7 相对），公式级错误将导致 O(1) 偏差被捕获。
static void SelfT2ModeEquivalence()
{
    LOG_PRINT("T2 一致链下 HP/MS 两模式 golden 交叉等价（D-1）");
    CaseSpec hpSpec = {"SELF-T2-HP", "自测", "一致链 HP", OpMode::HIGH_PERF, InDtype::FP16,
                       IdxDtype::INT64, 8, 128, 4, 1, CheckKind::MATCHES_ORACLE, 0, SLOT_NONE,
                       0.0f, 0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 424242U};
    const HostData dHP = GenHostData(hpSpec);

    // 省显存模式复用同批数据（softmax 弃用，logitsMax/sumExp 即一致链同源给定值）
    HostData dMS = dHP;
    dMS.softmax.clear();

    const GoldenD gHP = ComputeGoldenDouble(hpSpec, dHP);
    CaseSpec msSpec = hpSpec;
    msSpec.mode = OpMode::MEM_SAVE;
    const GoldenD gMS = ComputeGoldenDouble(msSpec, dMS);

    SelfCheck("HP 直通 golden 与 MS 重算 golden inputGrad 一致",
              VecClose(gHP.inputGrad, gMS.inputGrad, 1e-6, 1e-5));
    SelfCheck("HP 直通 golden 与 MS 重算 golden weightGrad 一致",
              VecClose(gHP.weightGrad, gMS.weightGrad, 1e-6, 1e-5));
}

// T3：BT=0 空 tensor golden（inputGrad 空 + weightGrad 全 0）
static void SelfT3EmptyTensor()
{
    LOG_PRINT("T3 BT=0 空 tensor golden");
    const CaseSpec spec = {"SELF-T3", "自测", "BT=0", OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                           0, 128, 4, 0, CheckKind::EMPTY_WITH_ZERO_WGRAD, 0, SLOT_NONE, 0.0f,
                           0.0, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 7U};
    const HostData d = GenHostData(spec);
    SelfCheck("BT=0 数据生成为全空输入",
              d.grad.empty() && d.input.empty() && d.maskedTarget.empty() &&
              d.logitsMax.empty() && d.sumExp.empty() && d.softmax.empty() &&
              d.targetMask.empty() && !d.weight.empty());
    const GoldenD g = ComputeGoldenDouble(spec, d);
    SelfCheck("BT=0 inputGrad 为空 [0,H]", g.inputGrad.empty());
    const GoldenOut out = RoundGolden(g, spec.inDtype);
    SelfCheck("BT=0 weightGradOut [V,H] 逐元素全 0", AllZeroBits(out.weightGradBits, spec.inDtype));
}

// T4：省显存模式解析解（SPC-EXT-004 语义，验证给定 max 减法链与 AP-004 数值稳定）
//   input 全 60000（H=4 列全 1 使 logits=240000），weight 全 1，给定 logitsMax=240000，
//   给定 sumExp=128，grad=1，targetMask=0xFF（全越界，不减 1）-> P=1/128 均匀
//   inputGradOut 恒 1.0；weightGradOut = 8*60000/128 = 3750
static void SelfT4MemSaveAnalytic()
{
    LOG_PRINT("T4 省显存模式解析解（给定 max/sum 重算链，AP-004）");
    const CaseSpec spec = {"SELF-T4", "自测", "MS 解析", OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                           8, 128, 4, 1, CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                           1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0U};
    HostData d;
    d.BT = 8;
    d.V = 128;
    d.H = 4;
    d.isBf16 = false;
    d.idxIsInt32 = false;
    d.input.assign(static_cast<size_t>(d.BT * d.H), FloatToFp16(60000.0f));
    d.weight.assign(static_cast<size_t>(d.V * d.H), FloatToFp16(1.0f));
    d.inputD.assign(static_cast<size_t>(d.BT * d.H), 60000.0);
    d.weightD.assign(static_cast<size_t>(d.V * d.H), 1.0);
    d.grad.assign(static_cast<size_t>(d.BT), 1.0f);
    d.targetMask = {0xFF};                                    // 全部越界：update=0
    d.maskedTarget.assign(static_cast<size_t>(d.BT), 0);
    d.logitsMax.assign(static_cast<size_t>(d.BT), 240000.0f); // 给定全局 max（非本地重算）
    d.sumExp.assign(static_cast<size_t>(d.BT), 128.0f);        // 给定全局 exp 和
    d.softmax.clear();                                        // 省显存模式：nullptr

    const GoldenD g = ComputeGoldenDouble(spec, d);
    const std::vector<double> expectIG(static_cast<size_t>(d.BT * d.H), 1.0);
    const std::vector<double> expectWG(static_cast<size_t>(d.V * d.H), 3750.0);
    SelfCheck("MS 解析 inputGradOut 恒 1.0", VecClose(g.inputGrad, expectIG, 1e-9, 1e-9));
    SelfCheck("MS 解析 weightGradOut 恒 3750 (=BT*60000/128)",
              VecClose(g.weightGrad, expectWG, 1e-9, 1e-9));
}

// T5：掩码全 0 极性解析解（SPC-EXT-005 语义：one-hot 减 1）
//   softmax 均匀 1/128（FP32 精确 2^-7），grad=1，weight 全 1（H=4），targetMask=0（全范围内），
//   maskedTarget=3 -> 每行在列 3 减 1
//   inputGrad[i,h] = Σ_j U[i,j] = 1 - 1 = 0；weightGrad[3,h] = 8*(1/128-1) = -7.9375，其余 = 0.0625
static void SelfT5MaskPolarityAllIn()
{
    LOG_PRINT("T5 掩码全 0（全部范围内）one-hot 减 1 解析解");
    const CaseSpec spec = {"SELF-T5", "自测", "极性全 0", OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                           8, 128, 4, 1, CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                           0.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0U};
    HostData d;
    d.BT = 8;
    d.V = 128;
    d.H = 4;
    d.isBf16 = false;
    d.idxIsInt32 = false;
    d.input.assign(static_cast<size_t>(d.BT * d.H), FloatToFp16(1.0f));
    d.weight.assign(static_cast<size_t>(d.V * d.H), FloatToFp16(1.0f));
    d.inputD.assign(static_cast<size_t>(d.BT * d.H), 1.0);
    d.weightD.assign(static_cast<size_t>(d.V * d.H), 1.0);
    d.grad.assign(static_cast<size_t>(d.BT), 1.0f);
    d.targetMask = {0x00};                          // bit0~7=0：全范围内（8 样本恰用满 1 字节）
    d.maskedTarget.assign(static_cast<size_t>(d.BT), 3);
    d.logitsMax.assign(static_cast<size_t>(d.BT), 0.0f);
    d.sumExp.assign(static_cast<size_t>(d.BT), 1.0f);
    d.softmax.assign(static_cast<size_t>(d.BT * d.V), 1.0f / 128.0f);  // 2^-7 精确

    const GoldenD g = ComputeGoldenDouble(spec, d);
    const std::vector<double> expectIG(static_cast<size_t>(d.BT * d.H), 0.0);
    SelfCheck("极性全 0 inputGrad 全 0（ΣP-1=0）", VecClose(g.inputGrad, expectIG, 1e-12, 1e-12));
    bool wgOk = true;
    for (int64_t j = 0; j < d.V && wgOk; ++j) {
        const double expect = (j == 3) ? (8.0 * (1.0 / 128.0 - 1.0)) : 8.0 / 128.0;
        for (int64_t h = 0; h < d.H; ++h) {
            if (std::fabs(g.weightGrad[static_cast<size_t>(j * d.H + h)] - expect) > 1e-12) {
                LOG_PRINT("    weightGrad[%ld,%ld]=%.9f, expect=%.9f", j, h,
                          g.weightGrad[static_cast<size_t>(j * d.H + h)], expect);
                wgOk = false;
                break;
            }
        }
    }
    SelfCheck("极性全 0 weightGrad：列 3 = 8*(1/128-1)，其余 = 8/128", wgOk);
}

// T6：fp16/bf16 软件转换正确性（已知位模式 + 往返幂等）
static void SelfT6FloatConvert()
{
    LOG_PRINT("T6 fp16/bf16 软件转换正确性");
    SelfCheck("Fp16ToFloat(0x3C00) == 1.0", Fp16ToFloat(0x3C00) == 1.0f);
    SelfCheck("Fp16ToFloat(0xC000) == -2.0", Fp16ToFloat(0xC000) == -2.0f);
    SelfCheck("Fp16ToFloat(0x7BFF) ~= 65504", std::fabs(Fp16ToFloat(0x7BFF) - 65504.0f) < 1e-3f);
    SelfCheck("FloatToFp16(1.0) == 0x3C00", FloatToFp16(1.0f) == 0x3C00);
    SelfCheck("FloatToFp16(-2.0) == 0xC000", FloatToFp16(-2.0f) == 0xC000);
    SelfCheck("FloatToFp16(65504) == 0x7BFF", FloatToFp16(65504.0f) == 0x7BFF);
    SelfCheck("FloatToFp16(65520) == +Inf(0x7C00)", FloatToFp16(65520.0f) == 0x7C00);
    SelfCheck("FloatToFp16(0.0/-0.0) 位模式保持",
              FloatToFp16(0.0f) == 0x0000 && FloatToFp16(-0.0f) == 0x8000);
    SelfCheck("Fp16ToFloat(0x0001) ~= 5.96e-8(2^-24)",
              std::fabs(Fp16ToFloat(0x0001) - 5.9604645e-8f) < 1e-14f);
    SelfCheck("FloatToFp16(2^-25) == 0（RNE tie->even）", FloatToFp16(2.9802322e-8f) == 0x0000);
    SelfCheck("FloatToFp16(1.5*2^-25) == 0x0001", FloatToFp16(4.4703484e-8f) == 0x0001);
    SelfCheck("FloatToFp16(Inf) == 0x7C00",
              FloatToFp16(std::numeric_limits<float>::infinity()) == 0x7C00);
    SelfCheck("FloatToFp16(NaN) 为 NaN 位模式",
              ((FloatToFp16(std::numeric_limits<float>::quiet_NaN()) >> 10) & 0x1F) == 0x1F);
    const uint16_t fp16Patterns[] = {0x0000, 0x8000, 0x3C00, 0xC000, 0x7BFF, 0x0400, 0x0001,
                                    0x3555, 0x7C00};
    bool rt = true;
    for (uint16_t h : fp16Patterns) {
        const uint16_t h2 = FloatToFp16(Fp16ToFloat(h));
        if (h2 != h) {
            LOG_PRINT("    fp16 往返不一致: 0x%04x -> 0x%04x", h, h2);
            rt = false;
        }
    }
    SelfCheck("fp16 往返幂等（9 个代表位模式）", rt);

    SelfCheck("Bf16ToFloat(0x3F80) == 1.0", Bf16ToFloat(0x3F80) == 1.0f);
    SelfCheck("Bf16ToFloat(0x4000) == 2.0", Bf16ToFloat(0x4000) == 2.0f);
    SelfCheck("Bf16ToFloat(0xBF80) == -1.0", Bf16ToFloat(0xBF80) == -1.0f);
    SelfCheck("FloatToBf16(1.0) == 0x3F80", FloatToBf16(1.0f) == 0x3F80);
    SelfCheck("FloatToBf16(2.0) == 0x4000", FloatToBf16(2.0f) == 0x4000);
    SelfCheck("FloatToBf16(NaN) 为 NaN 位模式",
              ((FloatToBf16(std::numeric_limits<float>::quiet_NaN()) >> 7) & 0xFF) == 0xFF);
    const uint16_t bf16Patterns[] = {0x0000, 0x8000, 0x3F80, 0x4000, 0xBF80, 0x7F80, 0x7FC0};
    bool rt2 = true;
    for (uint16_t h : bf16Patterns) {
        const uint16_t h2 = FloatToBf16(Bf16ToFloat(h));
        if (h2 != h) {
            LOG_PRINT("    bf16 往返不一致: 0x%04x -> 0x%04x", h, h2);
            rt2 = false;
        }
    }
    SelfCheck("bf16 往返幂等（7 个代表位模式）", rt2);
}

// T7：位图 LSB-first 解码 + padding bit 置 1（D-4/D-6；SPC-BND-004 语义）
static void SelfT7BitmapDecode()
{
    LOG_PRINT("T7 位图 LSB-first 解码与 padding bit");
    const uint8_t buf[2] = {0xA5, 0x00};  // 0xA5 = 1010_0101b
    const bool expect[8] = {true, false, true, false, false, true, false, true};
    bool ok = true;
    for (int i = 0; i < 8; ++i) {
        if (GetMaskBit(buf, i) != expect[i]) {
            LOG_PRINT("    bit%d 解码错误", i);
            ok = false;
        }
    }
    SelfCheck("LSB-first 位序（0xA5 -> 1,0,1,0,0,1,0,1）", ok);

    // BT=13 生成数据：bit0~12 为样本位（0/1 混合）、bit13~15 padding=1
    const CaseSpec spec = {"SELF-T7", "自测", "BT=13 尾块", OpMode::HIGH_PERF, InDtype::FP16,
                           IdxDtype::INT64, 13, 128, 4, 2, CheckKind::MATCHES_ORACLE, 0, SLOT_NONE,
                           0.0f, 0.5, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 100006U};
    const HostData d = GenHostData(spec);
    bool padOk = true;
    for (int64_t p = 13; p < 16; ++p) {
        if (!GetMaskBit(d.targetMask.data(), p)) {
            LOG_PRINT("    padding bit %ld 未置 1", static_cast<long>(p));
            padOk = false;
        }
    }
    bool pairOk = true;
    for (int64_t i = 0; i < 13; ++i) {
        const bool bit = GetMaskBit(d.targetMask.data(), i);
        const int64_t mt = d.maskedTarget[static_cast<size_t>(i)];
        if (bit && mt != 0) {
            LOG_PRINT("    样本 %ld 越界但 maskedTarget=%ld != 0", static_cast<long>(i),
                      static_cast<long>(mt));
            pairOk = false;   // D-3：越界样本 maskedTarget 应为 0
        }
        if (!bit && (mt < 0 || mt >= spec.V)) {
            LOG_PRINT("    样本 %ld 范围内但 maskedTarget=%ld 越出 [0,V)",
                      static_cast<long>(i), static_cast<long>(mt));
            pairOk = false;
        }
    }
    SelfCheck("BT=13 尾块 padding bit（13~15）置 1", padOk);
    SelfCheck("掩码/目标配对遵循 D-3（越界->0，范围内->[0,V)）", pairOk);
}

static void RunGoldenSelfTests()
{
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测（T1~T7）");
    LOG_PRINT("========================================");
    SelfT1HandComputed();
    SelfT2ModeEquivalence();
    SelfT3EmptyTensor();
    SelfT4MemSaveAnalytic();
    SelfT5MaskPolarityAllIn();
    SelfT6FloatConvert();
    SelfT7BitmapDecode();
    LOG_PRINT("----------------------------------------");
    LOG_PRINT("Golden 自测汇总: %s（失败 %d 项）", g_selfFail == 0 ? "全部通过" : "存在失败", g_selfFail);
}

// ============================================================================
// [10] Mock 模式用例执行（数据生成 -> golden -> 比对 全链路管线自检）
// ============================================================================

#ifdef USE_MOCK_ACLNN
static bool RunCaseMock(const CaseSpec &spec)
{
    LOG_PRINT("\n[Mock] %s | 来源=%s", spec.caseId.c_str(), spec.source.c_str());
    LOG_PRINT("  desc: %s", spec.desc.c_str());
    LOG_PRINT("  mode=%s, dtype=%s+%s, BT=%ld, V=%ld, H=%ld, maskBytes=%ld, check=%s",
              ModeTag(spec.mode).c_str(),
              spec.inDtype == InDtype::BF16 ? "bf16" : (spec.inDtype == InDtype::FP16 ? "fp16" : "fp32"),
              spec.idxDtype == IdxDtype::INT32 ? "int32" : "int64",
              static_cast<long>(spec.BT), static_cast<long>(spec.V), static_cast<long>(spec.H),
              static_cast<long>(spec.maskBytes), CheckTag(spec.check).c_str());

    switch (spec.check) {
        case CheckKind::MATCHES_ORACLE:
        case CheckKind::NAN_PROPAGATES:
        case CheckKind::EQUALS_ZERO: {
            const HostData d = GenHostData(spec);
            const GoldenD gd = ComputeGoldenDouble(spec, d);
            const GoldenOut golden = RoundGolden(gd, spec.inDtype);
            // 管线自检：actual := golden（Mock 无 NPU，验证数据构造->golden->比对链路本身）
            const CmpStat stIG = CompareTolerance(golden.inputGradBits, golden.inputGradBits, spec.inDtype);
            ReportCmp("inputGradOut(管线自检)", stIG);
            const CmpStat stWG = CompareTolerance(golden.weightGradBits, golden.weightGradBits, spec.inDtype);
            ReportCmp("weightGradOut(管线自检)", stWG);
            bool ok = stIG.pass && stWG.pass;
            if (spec.check == CheckKind::MATCHES_ORACLE) {
                // 正常随机用例 golden 不应含 NaN（NaN 注入 pattern 属后续迭代 SPC-EXT 用例）
                if (HasNaNBits(golden.inputGradBits, spec.inDtype) ||
                    HasNaNBits(golden.weightGradBits, spec.inDtype)) {
                    LOG_PRINT("  [FAIL] 正常随机用例 golden 出现 NaN（数据构造/一致链异常）");
                    ok = false;
                }
            }
            if (spec.check == CheckKind::EQUALS_ZERO) {
                ok = ok && AllZeroBits(golden.inputGradBits, spec.inDtype) &&
                     AllZeroBits(golden.weightGradBits, spec.inDtype);
            }
            return ok;
        }
        case CheckKind::EMPTY_WITH_ZERO_WGRAD: {
            const HostData d = GenHostData(spec);
            const GoldenD gd = ComputeGoldenDouble(spec, d);
            const GoldenOut golden = RoundGolden(gd, spec.inDtype);
            const bool emptyOk = golden.inputGradBits.empty();  // 断言①：inputGradOut 空 [0,H]
            LOG_PRINT("  断言① inputGradOut numel==0: %s", emptyOk ? "PASS" : "FAIL");
            const bool zeroOk = AllZeroBits(golden.weightGradBits, spec.inDtype);  // 断言②：全 0
            LOG_PRINT("  断言② weightGradOut [%ld,%ld] 逐元素全 0: %s",
                      static_cast<long>(spec.V), static_cast<long>(spec.H),
                      zeroOk ? "PASS" : "FAIL");
            return emptyOk && zeroOk;
        }
        case CheckKind::RAISES_ERROR:
            LOG_PRINT("  [SKIP] 参数校验报错用例需真实算子（NPU 执行阶段验证错误码 %ld）",
                      static_cast<long>(spec.expectErr));
            return true;  // Mock 阶段不计失败
        case CheckKind::MODE_EQUIVALENCE: {
            // 迭代 2：Mock 阶段验证 golden 侧两模式等价链（一致链 D-1）——
            // 同批数据下 HP golden（P=softmaxOptional 直通，与重算链同源产出）与
            // MS golden（P=exp(logits−给定max)/给定sum，严格用给定全局 max/sum）
            // 交叉比对容差内等价（两模式数学等价性的 golden 侧证据）；
            // NPU Real 阶段另执行 6 项互拍（见 RunCaseReal 的 MODE_EQUIVALENCE 分支）
            CaseSpec hp = spec;
            hp.mode = OpMode::HIGH_PERF;
            CaseSpec ms = spec;
            ms.mode = OpMode::MEM_SAVE;
            const HostData dHp = GenHostData(hp);   // D-1 一致链：softmax 与给定 max/sum 同源
            HostData dMs = dHp;                      // 同批 input/weight/grad/位图/max/sum
            dMs.softmax.clear();                      // MS：softmaxOptional = nullptr
            const GoldenOut gHp = RoundGolden(ComputeGoldenDouble(hp, dHp), hp.inDtype);
            const GoldenOut gMs = RoundGolden(ComputeGoldenDouble(ms, dMs), ms.inDtype);
            const CmpStat s1 = CompareTolerance(gHp.inputGradBits, gMs.inputGradBits, hp.inDtype);
            const CmpStat s2 = CompareTolerance(gHp.weightGradBits, gMs.weightGradBits, hp.inDtype);
            ReportCmp("HP golden vs MS golden inputGradOut(两模式等价 golden 侧)", s1);
            ReportCmp("HP golden vs MS golden weightGradOut(两模式等价 golden 侧)", s2);
            bool ok = s1.pass && s2.pass;
            if (HasNaNBits(gHp.inputGradBits, spec.inDtype) ||
                HasNaNBits(gHp.weightGradBits, spec.inDtype)) {
                LOG_PRINT("  [FAIL] 一致链 golden 出现 NaN（数据构造/一致链异常）");
                ok = false;
            }
            return ok;
        }
        case CheckKind::BITWISE_DUAL_RUN:
            LOG_PRINT("  [SKIP] 该 check 依赖真实算子执行（NPU 阶段验证）");
            return true;
    }
    return false;
}
#endif  // USE_MOCK_ACLNN

// ============================================================================
// [11] Real 模式：aclnn 两段式调用（GetWorkspaceSize -> workspace 分配 -> Run -> Sync -> 回读）
// ============================================================================
#ifndef USE_MOCK_ACLNN

struct DevBuf {
    void *addr = nullptr;
    aclTensor *tensor = nullptr;
};

static std::vector<int64_t> ContigStrides(const std::vector<int64_t> &shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    return strides;
}

// host/bytes 允许为空（合法空 tensor：分配 32B 哑元避免 0 长度 malloc 语义问题）
static bool CreateDevTensor(const void *host, size_t bytes, const std::vector<int64_t> &shape,
                            aclDataType dt, DevBuf *out)
{
    const size_t alloc = std::max<size_t>(bytes, 32);
    if (aclrtMalloc(&out->addr, alloc, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] aclrtMalloc 失败 (bytes=%zu)", alloc);
        return false;
    }
    if (bytes > 0 && host != nullptr) {
        if (aclrtMemcpy(out->addr, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            LOG_PRINT("  [FAIL] H2D 拷贝失败 (bytes=%zu)", bytes);
            return false;
        }
    }
    const auto strides = ContigStrides(shape);
    out->tensor = aclCreateTensor(shape.data(), static_cast<int32_t>(shape.size()), dt,
                                  strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                  static_cast<int32_t>(shape.size()), out->addr);
    if (out->tensor == nullptr) {
        LOG_PRINT("  [FAIL] aclCreateTensor 失败");
        return false;
    }
    return true;
}

static void DestroyDevBuf(DevBuf *b)
{
    if (b->tensor != nullptr) {
        aclDestroyTensor(b->tensor);
        b->tensor = nullptr;
    }
    if (b->addr != nullptr) {
        aclrtFree(b->addr);
        b->addr = nullptr;
    }
}

static aclDataType InDtypeToAcl(InDtype dt)
{
    switch (dt) {
        case InDtype::FP16:     return ACL_FLOAT16;
        case InDtype::BF16:     return ACL_BF16;
        case InDtype::FP32_ERR: return ACL_FLOAT;  // dtype_not_supported 报错用例（SPC-ERR-010）
    }
    return ACL_FLOAT16;
}

struct RealRunResult {
    bool callOk = false;
    int64_t retCode = 0;
    std::vector<uint16_t> inputGradBits;
    std::vector<uint16_t> weightGradBits;
};

// 两段式调用全流程（含 workspace 分配/释放、同步、输出回读）
static RealRunResult InvokeAclnn(const CaseSpec &spec, const HostData &d, aclrtStream stream)
{
    RealRunResult res;
    const size_t gradBytes = d.grad.size() * sizeof(float);
    const size_t inBytes = d.input.size() * sizeof(uint16_t);
    const size_t wBytes = d.weight.size() * sizeof(uint16_t);
    const size_t maskBytes = d.targetMask.size() * sizeof(uint8_t);
    std::vector<int32_t> maskedTargetI32;
    const void *mtHost = nullptr;
    size_t mtBytes = 0;
    if (!d.idxIsInt32) {
        mtHost = d.maskedTarget.data();
        mtBytes = d.maskedTarget.size() * sizeof(int64_t);
    } else {
        maskedTargetI32.resize(d.maskedTarget.size());
        for (size_t k = 0; k < d.maskedTarget.size(); ++k) {
            maskedTargetI32[k] = static_cast<int32_t>(d.maskedTarget[k]);
        }
        mtHost = maskedTargetI32.data();
        mtBytes = maskedTargetI32.size() * sizeof(int32_t);
    }
    const size_t maxBytes = d.logitsMax.size() * sizeof(float);
    const size_t sumBytes = d.sumExp.size() * sizeof(float);
    const size_t smBytes = d.softmax.size() * sizeof(float);
    const size_t igBytes = static_cast<size_t>(spec.BT * spec.H) * sizeof(uint16_t);
    const size_t wgBytes = static_cast<size_t>(spec.V * spec.H) * sizeof(uint16_t);
    const aclDataType inAclDt = InDtypeToAcl(spec.inDtype);

    DevBuf bGrad, bInput, bWeight, bMask, bMt, bMax, bSum, bSm, bIg, bWg;
    bool created = true;
    // 空指针注入槽位（SPC-ERR-006/007/008a~e）：跳过创建，调用时传 nullptr
    auto ifNot = [&spec](int slot) -> bool { return spec.nullSlot != slot; };
    do {
        if (ifNot(SLOT_GRAD)) {
            created = CreateDevTensor(d.grad.data(), gradBytes, {d.BT}, ACL_FLOAT, &bGrad);
        }
        if (created && ifNot(SLOT_INPUT)) {
            created = CreateDevTensor(d.input.data(), inBytes, {d.BT, d.H}, inAclDt, &bInput);
        }
        if (created && ifNot(SLOT_WEIGHT)) {
            created = CreateDevTensor(d.weight.data(), wBytes, {d.V, d.H}, inAclDt, &bWeight);
        }
        if (created && ifNot(SLOT_TARGET_MASK)) {
            created = CreateDevTensor(d.targetMask.data(), maskBytes, {spec.maskBytes}, ACL_UINT8,
                                      &bMask);
        }
        if (created && ifNot(SLOT_MASKED_TARGET)) {
            created = CreateDevTensor(mtHost, mtBytes, {d.BT},
                                      d.idxIsInt32 ? ACL_INT32 : ACL_INT64, &bMt);
        }
        if (created && ifNot(SLOT_LOGITS_MAX)) {
            created = CreateDevTensor(d.logitsMax.data(), maxBytes, {d.BT}, ACL_FLOAT, &bMax);
        }
        if (created && ifNot(SLOT_SUM_EXP)) {
            created = CreateDevTensor(d.sumExp.data(), sumBytes, {d.BT}, ACL_FLOAT, &bSum);
        }
        // 高性能模式：softmaxOptional 为合法 tensor（BT=0 时为 [0,V] 空 tensor，仍非 nullptr）；
        // 省显存模式：softmaxOptional = nullptr（TEST.md §10 编码约定：mode=MEM_SAVE 即空指针）
        if (created && spec.mode == OpMode::HIGH_PERF && ifNot(SLOT_SOFTMAX)) {
            created = CreateDevTensor(d.softmax.data(), smBytes, {d.BT, d.V}, ACL_FLOAT, &bSm);
        }
        if (created) {
            // 输出缓冲须按实际 shape 字节数分配（BT>0）；bytes=0（BT=0 空 tensor）由
            // CreateDevTensor 的 32B 哑元路径兜底。曾因传 0 导致输出仅 32B、kernel 越界
            // 写破坏 SVM 段 → 回读 memcpy seg break（P2-6 修复）
            created = CreateDevTensor(nullptr, igBytes, {d.BT, d.H}, inAclDt, &bIg);   // 输出
        }
        if (created) {
            created = CreateDevTensor(nullptr, wgBytes, {d.V, d.H}, inAclDt, &bWg);    // 输出
        }
    } while (false);

    if (created) {
        // ---- 第一段：GetWorkspaceSize ----
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        aclnnStatus st = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
            bGrad.tensor, bInput.tensor, bWeight.tensor, bMask.tensor, bMt.tensor,
            spec.labelSmoothing, bMax.tensor, bSum.tensor, bSm.tensor,
            bIg.tensor, bWg.tensor, &workspaceSize, &executor);
        res.retCode = static_cast<int64_t>(st);
        if (st == ACL_SUCCESS) {
            // ---- workspace 分配 ----
            void *workspace = nullptr;
            bool wsOk = true;
            if (workspaceSize > 0) {
                wsOk = (aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
            }
            if (wsOk) {
                // ---- 第二段：Run + 同步 ----
                st = aclnnFusedLinearCrossEntropyLossGrad(workspace, workspaceSize, executor, stream);
                res.retCode = static_cast<int64_t>(st);
                if (st == ACL_SUCCESS && aclrtSynchronizeStream(stream) == ACL_SUCCESS) {
                    // ---- 输出回读 ----
                    if (igBytes > 0) {
                        res.inputGradBits.resize(igBytes / sizeof(uint16_t));
                        if (aclrtMemcpy(res.inputGradBits.data(), igBytes, bIg.addr, igBytes,
                                        ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS && igBytes > 0) {
                            res.callOk = true;
                        }
                    } else {
                        res.callOk = true;  // BT=0：inputGradOut 空
                    }
                    if (res.callOk && wgBytes > 0) {
                        res.weightGradBits.resize(wgBytes / sizeof(uint16_t));
                        if (aclrtMemcpy(res.weightGradBits.data(), wgBytes, bWg.addr, wgBytes,
                                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
                            res.callOk = false;
                        }
                    }
                }
                if (workspace != nullptr) {
                    aclrtFree(workspace);  // 释放 workspace
                }
            }
        }
    }
    DestroyDevBuf(&bGrad);
    DestroyDevBuf(&bInput);
    DestroyDevBuf(&bWeight);
    DestroyDevBuf(&bMask);
    DestroyDevBuf(&bMt);
    DestroyDevBuf(&bMax);
    DestroyDevBuf(&bSum);
    DestroyDevBuf(&bSm);
    DestroyDevBuf(&bIg);
    DestroyDevBuf(&bWg);
    return res;
}

static bool RunCaseReal(const CaseSpec &spec, aclrtStream stream)
{
    LOG_PRINT("\n[Real] %s | 来源=%s", spec.caseId.c_str(), spec.source.c_str());
    LOG_PRINT("  desc: %s", spec.desc.c_str());
    LOG_PRINT("  mode=%s, dtype=%s+%s, BT=%ld, V=%ld, H=%ld, maskBytes=%ld, check=%s",
              ModeTag(spec.mode).c_str(),
              spec.inDtype == InDtype::BF16 ? "bf16" : (spec.inDtype == InDtype::FP16 ? "fp16" : "fp32"),
              spec.idxDtype == IdxDtype::INT32 ? "int32" : "int64",
              static_cast<long>(spec.BT), static_cast<long>(spec.V), static_cast<long>(spec.H),
              static_cast<long>(spec.maskBytes), CheckTag(spec.check).c_str());

    const HostData d = GenHostData(spec);
    switch (spec.check) {
        case CheckKind::RAISES_ERROR: {
            const RealRunResult r = InvokeAclnn(spec, d, stream);
            const bool ok = (r.retCode == spec.expectErr);
            LOG_PRINT("  [%s] 错误码断言: 实际=%ld, 期望=%ld", ok ? "PASS" : "FAIL",
                      static_cast<long>(r.retCode), static_cast<long>(spec.expectErr));
            return ok;
        }
        case CheckKind::BITWISE_DUAL_RUN: {
            const RealRunResult r1 = InvokeAclnn(spec, d, stream);
            const RealRunResult r2 = InvokeAclnn(spec, d, stream);
            if (!r1.callOk || !r2.callOk) {
                LOG_PRINT("  [FAIL] aclnn 调用失败: ret=%ld/%ld",
                          static_cast<long>(r1.retCode), static_cast<long>(r2.retCode));
                return false;
            }
            const bool ok = r1.inputGradBits == r2.inputGradBits &&
                            r1.weightGradBits == r2.weightGradBits;
            LOG_PRINT("  [%s] 确定性双跑 bitwise 一致", ok ? "PASS" : "FAIL");
            return ok;
        }
        case CheckKind::MODE_EQUIVALENCE: {
            // 一致链数据：HP 与 MS 各自执行，均与各自模式 golden 对拍，并交叉互拍
            CaseSpec hp = spec;
            hp.mode = OpMode::HIGH_PERF;
            CaseSpec ms = spec;
            ms.mode = OpMode::MEM_SAVE;
            const HostData dHp = GenHostData(hp);
            HostData dMs = dHp;
            dMs.softmax.clear();
            const RealRunResult rHp = InvokeAclnn(hp, dHp, stream);
            const RealRunResult rMs = InvokeAclnn(ms, dMs, stream);
            if (!rHp.callOk || !rMs.callOk) {
                LOG_PRINT("  [FAIL] aclnn 调用失败: HP ret=%ld, MS ret=%ld",
                          static_cast<long>(rHp.retCode), static_cast<long>(rMs.retCode));
                return false;
            }
            const GoldenOut gHp = RoundGolden(ComputeGoldenDouble(hp, dHp), hp.inDtype);
            const GoldenOut gMs = RoundGolden(ComputeGoldenDouble(ms, dMs), ms.inDtype);
            const CmpStat s1 = CompareTolerance(gHp.inputGradBits, rHp.inputGradBits, hp.inDtype);
            const CmpStat s2 = CompareTolerance(gHp.weightGradBits, rHp.weightGradBits, hp.inDtype);
            const CmpStat s3 = CompareTolerance(gMs.inputGradBits, rMs.inputGradBits, ms.inDtype);
            const CmpStat s4 = CompareTolerance(gMs.weightGradBits, rMs.weightGradBits, ms.inDtype);
            const CmpStat s5 = CompareTolerance(gHp.inputGradBits, rMs.inputGradBits, hp.inDtype);
            const CmpStat s6 = CompareTolerance(gHp.weightGradBits, rMs.weightGradBits, hp.inDtype);
            ReportCmp("HP inputGradOut vs golden", s1);
            ReportCmp("HP weightGradOut vs golden", s2);
            ReportCmp("MS inputGradOut vs golden", s3);
            ReportCmp("MS weightGradOut vs golden", s4);
            ReportCmp("MS 输出 vs HP golden（模式等价交叉）", s5);
            ReportCmp("MS 输出 vs HP golden（模式等价交叉）", s6);
            return s1.pass && s2.pass && s3.pass && s4.pass && s5.pass && s6.pass;
        }
        default: {
            const RealRunResult r = InvokeAclnn(spec, d, stream);
            if (!r.callOk) {
                LOG_PRINT("  [FAIL] aclnn 调用失败: ret=%ld", static_cast<long>(r.retCode));
                return false;
            }
            const GoldenOut golden = RoundGolden(ComputeGoldenDouble(spec, d), spec.inDtype);
            if (spec.check == CheckKind::EMPTY_WITH_ZERO_WGRAD) {
                const bool emptyOk = r.inputGradBits.empty();
                LOG_PRINT("  断言① inputGradOut numel==0: %s", emptyOk ? "PASS" : "FAIL");
                const bool zeroOk = AllZeroBits(r.weightGradBits, spec.inDtype);
                LOG_PRINT("  断言② weightGradOut [%ld,%ld] 逐元素全 0: %s",
                          static_cast<long>(spec.V), static_cast<long>(spec.H),
                          zeroOk ? "PASS" : "FAIL");
                return emptyOk && zeroOk;
            }
            const CmpStat stIG = CompareTolerance(golden.inputGradBits, r.inputGradBits, spec.inDtype);
            ReportCmp("inputGradOut", stIG);
            const CmpStat stWG = CompareTolerance(golden.weightGradBits, r.weightGradBits, spec.inDtype);
            ReportCmp("weightGradOut", stWG);
            bool ok = stIG.pass && stWG.pass;
            if (spec.check == CheckKind::MATCHES_ORACLE) {
                // 正常随机用例 golden 不应含 NaN（数据构造/一致链异常防御，与 Mock 同口径）
                if (HasNaNBits(golden.inputGradBits, spec.inDtype) ||
                    HasNaNBits(golden.weightGradBits, spec.inDtype)) {
                    LOG_PRINT("  [FAIL] 正常随机用例 golden 出现 NaN（数据构造/一致链异常）");
                    ok = false;
                }
            }
            if (spec.check == CheckKind::EQUALS_ZERO) {
                ok = ok && AllZeroBits(r.inputGradBits, spec.inDtype) &&
                     AllZeroBits(r.weightGradBits, spec.inDtype);
            }
            return ok;
        }
    }
}
#endif  // USE_MOCK_ACLNN

// ============================================================================
// [12] main
// ============================================================================

static void PrintUsage(const char *bin)
{
    LOG_PRINT("用法: %s [list | <case_id 子串过滤>...]", bin);
    LOG_PRINT("  list      仅列出注册用例（含来源标注）");
    LOG_PRINT("  其余参数  按子串过滤 case_id（如 SPC-BND-004 仅跑匹配用例）");
}

int main(int argc, char *argv[])
{
    LOG_PRINT("\n========================================");
    LOG_PRINT("fused_linear_cross_entropy_loss_grad ST 测试（C++ aclnn 黑盒）");
    LOG_PRINT("========================================");
#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock（CPU golden 自测 + 管线自检，无 NPU）");
#else
    LOG_PRINT("模式: Real（NPU aclnn 两段式执行 + CPU golden 对拍）");
#endif
    LOG_PRINT("迭代 1 范围: L0 基础用例 —— 高性能模式 fp16×int64 正常 shape + 边界");
    LOG_PRINT("          （BT=0 空 tensor / BT=1 / V=128 下界 / BT=13 位图尾块）");
    LOG_PRINT("迭代 2 范围: 省显存模式全链（SPC-BND -MS 变体 + 正常 shape MS + L0_004 原生 MS 形态）");
    LOG_PRINT("          + 4 组 dtype 组合（fp16/bf16 × int64/int32，两模式）+ 两模式数学等价");

    std::vector<std::string> filters;
    bool listOnly = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "list" || arg == "--list") {
            listOnly = true;
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        } else {
            filters.push_back(arg);
        }
    }

    const std::vector<CaseSpec> allCases = GetAllCases();
    if (listOnly) {
        LOG_PRINT("\n注册用例（%zu 条）：", allCases.size());
        for (const auto &c : allCases) {
            LOG_PRINT("  %-20s | %-8s | %-10s | BT=%-5ld V=%-5ld H=%-5ld | %s | %s",
                      c.caseId.c_str(), ModeTag(c.mode).c_str(),
                      c.inDtype == InDtype::BF16 ? "bf16" :
                      (c.inDtype == InDtype::FP16 ? "fp16" : "fp32"),
                      static_cast<long>(c.BT), static_cast<long>(c.V), static_cast<long>(c.H),
                      CheckTag(c.check).c_str(), c.source.c_str());
        }
        return 0;
    }

    // ---- golden 自测（Mock/Real 均执行）----
    RunGoldenSelfTests();

    // ---- 用例执行 ----
    int passed = 0;
    int failed = 0;
#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto initRet = aclInit(nullptr);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclInit 失败: %d", static_cast<int>(initRet));
        return 1;
    }
    initRet = aclrtSetDevice(deviceId);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclrtSetDevice(%d) 失败: %d", deviceId, static_cast<int>(initRet));
        aclFinalize();
        return 1;
    }
    initRet = aclrtCreateStream(&stream);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclrtCreateStream 失败: %d", static_cast<int>(initRet));
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("执行测试用例（迭代 1+2 累计：%zu 条注册）", allCases.size());
    LOG_PRINT("========================================");
    for (const auto &c : allCases) {
        if (!filters.empty()) {
            bool hit = false;
            for (const auto &f : filters) {
                if (c.caseId.find(f) != std::string::npos) {
                    hit = true;
                    break;
                }
            }
            if (!hit) {
                continue;
            }
        }
#ifdef USE_MOCK_ACLNN
        const bool ok = RunCaseMock(c);
#else
        const bool ok = RunCaseReal(c, stream);
#endif
        if (ok) {
            passed++;
        } else {
            failed++;
        }
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    // ---- 测试报告 ----
    LOG_PRINT("\n========================================");
    LOG_PRINT("测试报告");
    LOG_PRINT("========================================");
    LOG_PRINT("Golden 自测: %s（失败 %d 项）", g_selfFail == 0 ? "PASS" : "FAIL", g_selfFail);
    LOG_PRINT("用例执行:   总计 %d, 通过 %d, 失败 %d", passed + failed, passed, failed);
    LOG_PRINT("========================================");
    if (g_selfFail == 0 && failed == 0) {
        LOG_PRINT("测试结果: PASS");
    } else {
        LOG_PRINT("测试结果: FAIL");
    }
    LOG_PRINT("========================================\n");

    return (g_selfFail == 0 && failed == 0) ? 0 : 1;
}
