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
 * 迭代 3 范围（PLAN.md iterations[3].wave1.b）——本文件新增 GetIteration3Cases()：
 *   C++ 全量用例：boundary 15 条 + extreme 7 条 + 大 BT=8192 精度用例：
 *   - SPC-BND-005-HP/-MS：大 BT=8192（grad_weight 对 BT 维大 K 规约，FP32 累加，
 *     max_abs_error 不得越过 fp16 硬上限 0.1；绑定确定性双跑——SPC-ADD-004 note
 *     "大 BT 变体绑定 SPC-BND-005 双跑"）
 *   - SPC-ERR-001~010：spec 10 条 raises_error case 全量（161001×3 类空指针 +
 *     161002×7 类参数非法；SPC-ERR-008 展开 a~e 5 条子用例逐个空指针注入）
 *   - SPC-EXT-001~007：extreme 7 条全量（NaN 传播×3：grad/logitsMax/input 注入；
 *     fp16 上溢边界 AP-004：input=6e4 → logits=2.4e5 超 65504、max-shift 后 exp(0)=1；
 *     targetMask 全 0/全 1 掩码极性；grad 全零+全越界 → 两输出全零）
 *   - SPC-ADD-002：高性能模式 + logitsMax/sumExp 非空 = 被忽略不报错（正向验证：
 *     logitsMax 注入全 NaN 强化被忽略证据 + 与不传 max/sum 的基线输出一致性对拍）
 *   - SPC-ADD-004-HP/-MS：确定性双跑（同配置连续执行 ≥2 次逐元素 bitwise 一致）
 *   - SPC-ADD-006：省显存模式给定 max 偏置（D-2 落例：logitsMax=本地行 max+2.0、
 *     sumExp=本卡部分和×2，golden 按给定值重建 P；实现误用本地重算 max → 整行
 *     缩放 e²≈7.39、误重算 sum → 整行缩放×2，均超容差即被捕获，AP-004 反模式检测）
 *
 * 用例来源（tests/st/testcases/，禁止使用 tests/cases/）：
 *   - aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv（L0 自动用例：迭代 1 消费
 *     L0_001/L0_004 的 -HP 形态；迭代 2 消费 L0_001 -MS 变体 + L0_004 原生 MS 形态）
 *   - fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv（spec 锚定：
 *     迭代 1 消费 SPC-BND-001~004 -HP 变体；迭代 2 消费 SPC-BND-001~004 -MS 变体）
 *   - fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv（spec 锚定：
 *     迭代 2 消费 SPC-DTYPE-001~008 + SPC-ADD-003；迭代 3 消费 SPC-ADD-002/004/006）
 *   - fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv（spec 锚定：
 *     迭代 3 消费 SPC-EXT-001~007 全量）
 *   - 迭代 3 其余扩展（非本迭代 scope，随主 Agent 排期）：SPC-ADD-001（非连续）、
 *     SPC-ADD-005（非归一化直通，P2）
 *   - CSV 驱动全量（[13] 节，run.sh --csv）：L0/L1 TTK CSV 多 shape（8+500 条）+
 *     L2 CSV 自动行（6 条）按 CSV 逐行驱动执行——黑盒门禁 CSV 全量证据承接，
 *     映射口径见 [13] 节头注释（TEST.md §10 + §5 D 规则 + EXECUTION_LIST §4 既有约定）
 *
 * CPU golden 构造（TEST.md §5 / spec.yaml math_semantics，FP64 计算）：
 *   统一语义（乘序修订 iter-fix-onemul-order：先 one-hot 减法、后整行乘 grad）：
 *     U[i,j] = (P[i,j] - 1{j == maskedTarget[i]} * (1 - targetMask_bit[i])) * grad[i]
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
 *   T8 D-2 给定 max 偏置 golden 自测（SPC-ADD-006/AP-004：P 行和=0.5、
 *      误用本地重算 max/sum 的 golden 偏差超容差可捕获）
 *   T9 NaN 传播 golden 自测（SPC-EXT-001/002/003 语义：grad/logitsMax/input
 *      注入 NaN → inputGrad 对应行全 NaN、weightGrad 全 NaN）
 * ============================================================================
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <filesystem>
#include <map>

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
    NAN_PROPAGATES,         // NaN 传播语义（SPC-EXT-001~003）
    IGNORED_COMBINATION     // 高性能模式 + logitsMax/sumExp 非空 = 被忽略不报错（SPC-ADD-002）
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

// 数据构造 pattern（TEST.md §5.2 D 规则 + spec 锚定 CSV data_pattern 列；
// 迭代三 SPC-EXT/SPC-ADD 消费，默认 NORMAL_RANDOM = D-1 一致链）
enum class DataPattern {
    NORMAL_RANDOM,       // D-1 一致链：CPU 重算 logits → 行 max/行 exp 和 → 同源 max/sum/softmax
    NAN_GRAD,            // SPC-EXT-001：grad[3] 注入 NaN（inject_nan_one_element@grad[3]）
    NAN_LOGITS_MAX,      // SPC-EXT-002：logitsMax[3] 注入 NaN（省显存模式重建路径）
    NAN_INPUT,           // SPC-EXT-003：input[3,1] 注入 NaN（省显存模式 logits 行 NaN）
    ALL_NAN_LOGITS_MAX,  // SPC-ADD-002：logitsMax 全 NaN（高性能模式被忽略证据）
    FP16_OVERFLOW,       // SPC-EXT-004：input=6e4 全量解析数据（fp16 上溢边界，AP-004）
    MASK_ALL_IN_MT3,     // SPC-EXT-005：targetMask 全 0 + maskedTarget 全 3（one-hot 减 1）
    MASK_ALL_OUT,        // SPC-EXT-006：targetMask 全 1（全越界，update=0 不减）
    GRAD_ZERO_MASK_OUT,  // SPC-EXT-007：grad 全零 + 掩码全 1 → U≡0 两输出全零
    GIVEN_MAX_BIAS       // SPC-ADD-006：logitsMax=本地行 max+Δ(2.0)、sumExp=本卡部分和×2（D-2）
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
    // ---- 迭代三扩展字段（带默认值，迭代一/二用例聚合初始化不受影响，数据完全可复现）----
    DataPattern pattern = DataPattern::NORMAL_RANDOM;  // 数据构造 pattern（CSV data_pattern）
    int64_t wH = 0;        // weight 第 2 维覆盖（0=与 H 相同；SPC-ERR-002 H 维不匹配报错）
    int64_t smV = 0;       // softmaxOptional 第 2 维覆盖（0=V；SPC-ERR-003 dgrad K 维不匹配）
    int64_t mtLen = 0;     // maskedTarget 长度覆盖（0=BT；SPC-ERR-004 BT 维对齐破坏）
    uint32_t nullMask = 0; // 附加空指针注入位掩码（bit<<slot；SPC-ADD-002 基线运行不传 max/sum）
    bool dualRun = false;  // 确定性双跑绑定（SPC-BND-005 大 BT 变体，Real 阶段双跑 bitwise 断言）
    bool maskIsBool = false;  // TOPK-6（置于末尾保持既有聚合初始化位序）：targetMask dtype 语义——
                              // false=uint8 位图（maskBytes 字节）；true=bool per-element（BT 字节，
                              // 每元素 1 字节非 0 即越界）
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
        case CheckKind::BITWISE_DUAL_RUN:       return "bitwise_reproducible";
        case CheckKind::NAN_PROPAGATES:         return "nan_propagates";
        case CheckKind::IGNORED_COMBINATION:    return "ignored_combination";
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

// ----------------------------------------------------------------------------
// 迭代 3 用例表（PLAN.md iterations[3].wave1.b）：C++ 全量用例
//   boundary 15 条（SPC-BND-005 大 BT=8192 两模式 + SPC-ERR-001~010 报错 16 条执行项）
//   + extreme 7 条（SPC-EXT-001~007）+ 大 BT 精度 + SPC-ADD-002/004/006
// 来源：tests/st/testcases/ 下 spec boundary/extreme/supplement 锚定 CSV
// 种子段：300001~300031（与迭代一 100001~、迭代二 200001~ 不重叠）
// ----------------------------------------------------------------------------
static std::vector<CaseSpec> GetIteration3Cases()
{
    std::vector<CaseSpec> cases;

    // ==== SPC-BND-005：大 BT=8192（spec boundary[5]，mode=both 两模式各 1 次）====
    // grad_weight 对 BT 维大 K 规约（K=8192）：FP32 累加 + 确定性固定累加顺序，
    // 重点断言 weightGradOut max_abs_error ≤ 0.1（fp16 硬上限，spec 明确 ST 必须覆盖
    // 万级 token 用例）；按 supplement CSV SPC-ADD-004 note "大 BT 变体绑定 SPC-BND-005
    // 双跑" 绑定确定性双跑（dualRun=true）
    cases.push_back({"SPC-BND-005-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-005",
                     "大 BT=8192：grad_weight 大 K 规约精度（FP32 累加，max_abs<=0.1 硬上限；-HP 变体，绑定确定性双跑）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8192, 128, 4, 1024,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300001U,
                     DataPattern::NORMAL_RANDOM, 0, 0, 0, 0, true});

    cases.push_back({"SPC-BND-005-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-BND-005",
                     "大 BT=8192：grad_weight 大 K 规约精度（FP32 累加，max_abs<=0.1 硬上限；-MS 变体，绑定确定性双跑）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8192, 128, 4, 1024,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300002U,
                     DataPattern::NORMAL_RANDOM, 0, 0, 0, 0, true});

    // ==== SPC-ERR-001~010：spec 10 条 raises_error case 全量（错误码精确断言）====
    // 报错用例数据内容不参与计算（GetWorkspaceSize 阶段 host 侧校验即返回），
    // GenHostData 对 RAISES_ERROR 跳过 D-1 一致链（softmax/max/sum 保持 0 填充）

    // SPC-ERR-001：V=127 < 128（weight 第 1 维下界破坏，161002）
    cases.push_back({"SPC-ERR-001",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-001",
                     "V=127 < 128（weight 第 1 维下界破坏）-> 161002",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 127, 4, 1,
                     CheckKind::RAISES_ERROR, 161002, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300101U});

    // SPC-ERR-002：H 维不匹配 input.dim1=4 != weight.dim1=5（wH=5，161002）
    cases.push_back({"SPC-ERR-002",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-002",
                     "H 维不匹配：input[8,4] vs weight[128,5] -> 161002",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161002, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300102U,
                     DataPattern::NORMAL_RANDOM, 5, 0, 0, 0, false});

    // SPC-ERR-003：softmaxOptional 第 2 维 120 != weight 第 1 维 128（smV=120，161002）
    cases.push_back({"SPC-ERR-003",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-003",
                     "softmaxOptional[8,120] 第 2维 != V=128（dgrad K 维不匹配）-> 161002",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161002, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300103U,
                     DataPattern::NORMAL_RANDOM, 0, 120, 0, 0, false});

    // SPC-ERR-004：maskedTarget 长度 6 != BT=8（mtLen=6，161002）
    cases.push_back({"SPC-ERR-004",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-004",
                     "maskedTarget 长度 6 与 grad/BT=8 不一致 -> 161002",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161002, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300104U,
                     DataPattern::NORMAL_RANDOM, 0, 0, 6, 0, false});

    // SPC-ERR-005：targetMask 7 字节 56 bit < BT=64（位图覆盖不足，161002）
    cases.push_back({"SPC-ERR-005",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-005",
                     "targetMask 7 字节 56 bit < BT=64（位图覆盖不足）-> 161002",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     64, 128, 4, 7,
                     CheckKind::RAISES_ERROR, 161002, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300105U});

    // SPC-ERR-006：省显存模式 logitsMaxOptional 空指针（161001）
    cases.push_back({"SPC-ERR-006",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-006",
                     "省显存模式（softmax=nullptr）且 logitsMaxOptional 空指针 -> 161001",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161001, SLOT_LOGITS_MAX, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300106U});

    // SPC-ERR-007：省显存模式 sumExpLogitsOptional 空指针（161001）
    cases.push_back({"SPC-ERR-007",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-007",
                     "省显存模式（softmax=nullptr）且 sumExpLogitsOptional 空指针 -> 161001",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161001, SLOT_SUM_EXP, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300107U});

    // SPC-ERR-008a~e：非可选输入逐个空指针（spec 计 1 条 case、ST 展开 5 条执行；
    // 输出张量仍合法创建；错误于参数校验阶段触发、与模式无关，CSV mode=highPerf）
    cases.push_back({"SPC-ERR-008a",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-008",
                     "非可选输入空指针注入：grad=nullptr -> 161001",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161001, SLOT_GRAD, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300108U});
    cases.push_back({"SPC-ERR-008b",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-008",
                     "非可选输入空指针注入：input=nullptr -> 161001",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161001, SLOT_INPUT, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300109U});
    cases.push_back({"SPC-ERR-008c",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-008",
                     "非可选输入空指针注入：weight=nullptr -> 161001",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161001, SLOT_WEIGHT, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300110U});
    cases.push_back({"SPC-ERR-008d",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-008",
                     "非可选输入空指针注入：targetMask=nullptr -> 161001",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161001, SLOT_TARGET_MASK, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300111U});
    cases.push_back({"SPC-ERR-008e",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-008",
                     "非可选输入空指针注入：maskedTarget=nullptr -> 161001",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161001, SLOT_MASKED_TARGET, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300112U});

    // SPC-ERR-009：labelSmoothing=0.1 != 0（attribute_value_out_of_range，161002）
    cases.push_back({"SPC-ERR-009",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-009",
                     "labelSmoothing=0.1 != 0（attribute_value_out_of_range）-> 161002",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161002, SLOT_NONE, 0.1f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300113U});

    // SPC-ERR-010：input/weight/输出 dtype=FP32 不在 {FP16,BF16}（dtype_not_supported，161002）
    cases.push_back({"SPC-ERR-010",
                     "fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv#SPC-ERR-010",
                     "input/weight/输出 dtype=FP32 不在 {FP16,BF16}（dtype_not_supported）-> 161002",
                     OpMode::HIGH_PERF, InDtype::FP32_ERR, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::RAISES_ERROR, 161002, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300114U});

    // ==== SPC-EXT-001~007：spec extreme_inputs 7 条全量 ====
    // CSV 锚定形态：BT=8, V=128, H=4, maskBytes=1, fp16+int64

    // SPC-EXT-001：grad 单元素 NaN -> 该 token 行梯度 NaN，向两输出传播（两模式各 1 次）
    cases.push_back({"SPC-EXT-001-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-001",
                     "grad[3] NaN 传播：inputGradOut 第 3 行全 NaN、weightGradOut 混入 NaN（-HP 变体）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::NAN_PROPAGATES, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300201U,
                     DataPattern::NAN_GRAD, 0, 0, 0, 0, false});
    cases.push_back({"SPC-EXT-001-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-001",
                     "grad[3] NaN 传播：inputGradOut 第 3 行全 NaN、weightGradOut 混入 NaN（-MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::NAN_PROPAGATES, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300202U,
                     DataPattern::NAN_GRAD, 0, 0, 0, 0, false});

    // SPC-EXT-002：logitsMax 单元素 NaN（省显存模式重建路径，仅 -MS 变体）
    cases.push_back({"SPC-EXT-002-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-002",
                     "logitsMax[3] NaN（省显存模式重建路径）：softmax 重建 NaN，向两输出传播",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::NAN_PROPAGATES, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300203U,
                     DataPattern::NAN_LOGITS_MAX, 0, 0, 0, 0, false});

    // SPC-EXT-003：input 单元素 NaN（省显存模式，仅 -MS 变体；
    // 高性能模式下 input 不参与 P 重建、仅进入 wgradGemm —— 该差异为模式语义，见 CSV notes）
    cases.push_back({"SPC-EXT-003-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-003",
                     "input[3,1] NaN：logits 行 NaN -> softmax 重建 NaN，向两输出传播（省显存模式）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::NAN_PROPAGATES, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300204U,
                     DataPattern::NAN_INPUT, 0, 0, 0, 0, false});

    // SPC-EXT-004：fp16 上溢边界（AP-004）：input=6e4 使 logits=2.4e5 超 fp16 上限 65504，
    // max-shift 后 exp(0)=1 无溢出；期望解析解：P=1/128 均匀、inputGradOut 恒 1.0、
    // weightGradOut 恒 3750（CSV mode=memorySaving；全量解析数据与 T4 自测同款）
    cases.push_back({"SPC-EXT-004-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-004",
                     "fp16 上溢边界：input=6e4 -> logits=2.4e5 超 65504，max-shift 后无溢出（AP-004）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 300205U,
                     DataPattern::FP16_OVERFLOW, 0, 0, 0, 0, false});

    // SPC-EXT-005：targetMask 全 0（全范围内）-> 每行 maskedTarget=3 位置 one-hot 减 1
    cases.push_back({"SPC-EXT-005-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-005",
                     "targetMask 全 0（全部范围内）：每行在 maskedTarget=3 位置减 1（极性正向锚定，-HP 变体）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300206U,
                     DataPattern::MASK_ALL_IN_MT3, 0, 0, 0, 0, false});
    cases.push_back({"SPC-EXT-005-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-005",
                     "targetMask 全 0（全部范围内）：每行在 maskedTarget=3 位置减 1（极性正向锚定，-MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300207U,
                     DataPattern::MASK_ALL_IN_MT3, 0, 0, 0, 0, false});

    // SPC-EXT-006：targetMask 全 1（全越界）-> softmax_update=0 不做 one-hot 减法，U=P*grad
    // （与 SPC-EXT-005 构成极性对拍；对更新项符号/缺失类缺陷敏感）
    cases.push_back({"SPC-EXT-006-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-006",
                     "targetMask 全 1（全部越界）：update=0 不减 1，U=P*grad（极性反向锚定，-HP 变体）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300208U,
                     DataPattern::MASK_ALL_OUT, 0, 0, 0, 0, false});
    cases.push_back({"SPC-EXT-006-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-006",
                     "targetMask 全 1（全部越界）：update=0 不减 1，U=P*grad（极性反向锚定，-MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300209U,
                     DataPattern::MASK_ALL_OUT, 0, 0, 0, 0, false});

    // SPC-EXT-007：grad 全零 + targetMask 全 1 -> U≡0，两输出全零
    // （对掩码极性接反——错做减 1 -> U 非零——与更新项缺失类缺陷敏感；equals 0.0）
    cases.push_back({"SPC-EXT-007-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-007",
                     "grad 全零 + 全越界：U=0，两输出逐元素全 0（-HP 变体）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::EQUALS_ZERO, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300210U,
                     DataPattern::GRAD_ZERO_MASK_OUT, 0, 0, 0, 0, false});
    cases.push_back({"SPC-EXT-007-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv#SPC-EXT-007",
                     "grad 全零 + 全越界：U=0，两输出逐元素全 0（-MS 变体）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::EQUALS_ZERO, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300211U,
                     DataPattern::GRAD_ZERO_MASK_OUT, 0, 0, 0, 0, false});

    // ==== SPC-ADD-002：高性能模式 + logitsMax/sumExp 非空 = 被忽略不报错（正向验证）====
    // logitsMax 注入全 NaN 强化被忽略证据（若实现误用 logitsMax -> 输出 NaN 被捕获）；
    // 同时与"不传 logitsMax/sumExp（nullptr）"的同数据基线对拍：不报错 + 输出一致
    //（SPEC_REVIEW 附加提示③：严禁将该组合生成报错用例）
    cases.push_back({"SPC-ADD-002",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-ADD-002",
                     "高性能 + logitsMax 全 NaN（被忽略）：不报错，输出与不传 max/sum 基线一致",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::IGNORED_COMBINATION, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300301U,
                     DataPattern::ALL_NAN_LOGITS_MAX, 0, 0, 0, 0, false});

    // ==== SPC-ADD-004：确定性双跑（spec determinism.required=true，mode=both 两模式）====
    // 同一用例连续执行 >= 2 次，输出逐元素 bitwise 一致（同 tiling 配置固定累加顺序；
    // CSV shape BT=1024, V=1024, H=256, maskBytes=128）
    cases.push_back({"SPC-ADD-004-HP",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-ADD-004",
                     "确定性双跑：同配置连续执行 bitwise 一致（-HP 变体，BT=1024 V=1024 H=256）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     1024, 1024, 256, 128,
                     CheckKind::BITWISE_DUAL_RUN, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300302U});
    cases.push_back({"SPC-ADD-004-MS",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-ADD-004",
                     "确定性双跑：同配置连续执行 bitwise 一致（-MS 变体，BT=1024 V=1024 H=256）",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     1024, 1024, 256, 128,
                     CheckKind::BITWISE_DUAL_RUN, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300303U});

    // ==== SPC-ADD-006：省显存模式给定 max 偏置（D-2 落例，AP-004 反模式检测）====
    // logitsMax=本地行 max+2.0（模拟跨卡 all-reduce 后全局 max >= 本卡 max）、
    // sumExp=本卡部分和 x2（模拟他卡对全局 sum 的贡献）；golden 按给定值重建 P
    //（本卡行和 0.5<1，词表并行合法形态）；实现误用本地重算 max -> 整行缩放 e^2~=7.39、
    // 误重算 sum -> 整行缩放 x2，均远超 fp16 容差（2^-9）即被捕获
    cases.push_back({"SPC-ADD-006",
                     "fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv#SPC-ADD-006",
                     "省显存给定 max 偏置（D-2）：logitsMax=本地max+2.0、sumExp=部分和x2，golden 按给定值重建 P",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     8, 128, 4, 1,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300304U,
                     DataPattern::GIVEN_MAX_BIAS, 0, 0, 0, 0, false});

    // ==== FIX-TOPK6：bool targetMask per-element 语义（4.2 检视 TOPK-6 修复专项验证）====
    // 950 注册继承 A2/3 的 8 签名同集含 4 个 bool bin（本算子注册面能力保持）；
    // arch35 kernel 此前固定按 uint8 位图解包，bool [BT] 输入被静默误读（样本 0 取
    // bool[0]、样本 1~7 恒取 0）。修复后 tiling 读实际 dtype 下发 maskIsBitmap 运行时
    // 标志（不进 TilingKey），kernel Vector 段按标志分支：位图解包 vs per-element 逐元素
    // 读取（bool 张量 1 字节/元素，非 0 即越界）。本组用例以 bool 掩码 + per-element 语义
    // golden 全链对拍（位图用例的掩码数据镜像对照），HP/MS 各 1 条。
    cases.push_back({"FIX-TOPK6-HP",
                     "op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json#bool-bin",
                     "bool targetMask per-element 语义（高性能模式）：maskIsBitmap=0 逐元素读取，"
                     "BT=13 尾块跨行块逐元素寻址",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     13, 128, 4, 2,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.5, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300401U,
                     DataPattern::NORMAL_RANDOM, 0, 0, 0, 0, false, true /* maskIsBool */});

    cases.push_back({"FIX-TOPK6-MS",
                     "op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json#bool-bin",
                     "bool targetMask per-element 语义（省显存模式）：重建链同样按 maskIsBitmap=0 "
                     "逐元素掩码分支",
                     OpMode::MEM_SAVE, InDtype::FP16, IdxDtype::INT64,
                     13, 128, 4, 2,
                     CheckKind::MATCHES_ORACLE, 0, SLOT_NONE, 0.0f,
                     0.5, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300402U,
                     DataPattern::NORMAL_RANDOM, 0, 0, 0, 0, false, true /* maskIsBool */});

    // ==== FIX-RED7：BT=0 清零路径字节域奇边界形态（4.2 二轮复检 RED-7 修复专项验证）====
    // 原实现按 floor(g×totalBytes/aivStride) 字节域划分 + off/sizeof(TIn) 元素下标（整除
    // 截断回退），totalBytes 非 aivStride 倍数时奇字节边界产生 1 字节重叠（MTE3 并发写）与
    // 1 字节空洞（全 0 契约破坏，输出缓冲为未初始化内存时暴露垃圾值）。本组用例选取
    // totalBytes 与 aivStride（=blockDim×ration，950 设备 blockDim=32、ration=2 → 64）不
    // 整除且商序列含奇数边界的形态：v=130,h=1,fp16 → totalBytes=260（边界 65 等）、
    // v=316,h=1,fp16 → totalBytes=632（边界 9 等）。修复后元素域划分 [elemStart,elemEnd)
    // 严格不重叠且完整覆盖，全 0 断言通过即缺陷闭合证据。输出缓冲走 aclrtMalloc 未初始化
    // 内存（CreateDevTensor host=nullptr），空洞缺陷可被真实暴露。
    cases.push_back({"FIX-RED7-V130",
                     "op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json#bt0-odd-boundary",
                     "BT=0 清零路径奇字节边界（v=130,h=1：totalBytes=260 与 aivStride=64 不整除，"
                     "边界 65 等）：weightGradOut [130,1] 全 0 断言（元素域划分修复验证）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     0, 130, 1, 0,
                     CheckKind::EMPTY_WITH_ZERO_WGRAD, 0, SLOT_NONE, 0.0f,
                     0.0, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300403U});

    cases.push_back({"FIX-RED7-V316",
                     "op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json#bt0-odd-boundary",
                     "BT=0 清零路径奇字节边界（v=316,h=1：totalBytes=632 与 aivStride=64 不整除，"
                     "边界 9 等）：weightGradOut [316,1] 全 0 断言（元素域划分修复验证）",
                     OpMode::HIGH_PERF, InDtype::FP16, IdxDtype::INT64,
                     0, 316, 1, 0,
                     CheckKind::EMPTY_WITH_ZERO_WGRAD, 0, SLOT_NONE, 0.0f,
                     0.0, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 300404U});

    return cases;
}

static std::vector<CaseSpec> GetAllCases()
{
    std::vector<CaseSpec> cases = GetIteration1Cases();
    const std::vector<CaseSpec> iter2 = GetIteration2Cases();
    cases.insert(cases.end(), iter2.begin(), iter2.end());
    const std::vector<CaseSpec> iter3 = GetIteration3Cases();
    cases.insert(cases.end(), iter3.begin(), iter3.end());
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
    int64_t wH = 0;    // weight 第 2 维有效值（0 = 与 H 相同；SPC-ERR-002 覆盖）
    int64_t smV = 0;   // softmaxOptional 第 2 维有效值（0 = V；SPC-ERR-003 覆盖）
    int64_t mtLen = 0; // maskedTarget 长度有效值（0 = BT；SPC-ERR-004 覆盖）
    bool maskIsBool = false;           // TOPK-6：镜像 spec.maskIsBool（golden 语义开关）
    std::vector<float> grad;           // [BT] FP32
    std::vector<uint16_t> input;       // [BT*H] 位模式（FP32_ERR 用例为 2x 元素承载 float 位）
    std::vector<uint16_t> weight;      // [V*wH] 位模式
    std::vector<uint8_t> targetMask;   // [maskBytes] LSB-first 位图
    std::vector<int64_t> maskedTarget; // [mtLen]
    std::vector<float> logitsMax;      // [BT] FP32（给定全局行最大，all-reduce 结果）
    std::vector<float> sumExp;         // [BT] FP32（给定全局 exp 行和）
    std::vector<float> softmax;        // [BT*smV] FP32（高性能模式非空；省显存模式为空 -> nullptr）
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
    d.wH = spec.wH > 0 ? spec.wH : spec.H;
    d.smV = spec.smV > 0 ? spec.smV : spec.V;
    d.mtLen = spec.mtLen > 0 ? spec.mtLen : spec.BT;
    d.maskIsBool = spec.maskIsBool;  // TOPK-6

    const int64_t BT = spec.BT, V = spec.V, H = spec.H;
    const int64_t wH = d.wH;

    // ---- SPC-EXT-004：fp16 上溢边界全量解析数据（AP-004；与 golden 自测 T4 同款）----
    // input 全 60000（fp16 精确可表示）、weight 全 1（H=4 -> logits=240000 超 fp16 上限
    // 65504）、给定 logitsMax=240000、给定 sumExp=128、grad 全 1、targetMask=0xFF（全越界
    // 不减 1）、maskedTarget 全 0。期望解析解：P=exp(0)/128=1/128 均匀、U=P*grad、
    // inputGradOut 逐元素恒 1.0、weightGradOut 逐元素恒 3750（=BT*60000/128，fp16 可表示）
    if (spec.pattern == DataPattern::FP16_OVERFLOW) {
        d.input.assign(static_cast<size_t>(BT * H), FloatToFp16(60000.0f));
        d.weight.assign(static_cast<size_t>(V * wH), FloatToFp16(1.0f));
        d.inputD.assign(static_cast<size_t>(BT * H), 60000.0);
        d.weightD.assign(static_cast<size_t>(V * wH), 1.0);
        d.grad.assign(static_cast<size_t>(BT), 1.0f);
        d.targetMask.assign(static_cast<size_t>(spec.maskBytes), 0xFFU);  // 全越界：update=0
        d.maskedTarget.assign(static_cast<size_t>(d.mtLen), 0);
        d.logitsMax.assign(static_cast<size_t>(BT), 240000.0f);            // 给定全局 max（非本地重算）
        d.sumExp.assign(static_cast<size_t>(BT), 128.0f);                  // 给定全局 exp 和
        d.softmax.assign(static_cast<size_t>(spec.mode == OpMode::HIGH_PERF ? BT * d.smV : 0),
                         1.0f / static_cast<float>(V));                   // 均匀 1/128（HP 变体可选直通）
        return d;
    }

    std::mt19937_64 rng(spec.seed);
    auto uniform = [&rng](double lo, double hi) {
        return std::uniform_real_distribution<double>(lo, hi)(rng);
    };

    // input / weight：随机生成后量化到目标 dtype；golden 使用量化后的值（与设备可见值一致）
    // SPC-ERR-010（FP32_ERR）：dtype_not_supported 报错用例——每 float 元素按 2 个
    // uint16 承载位模式，字节量与 ACL_FLOAT 的 [BT,H]/[V,wH] 一致（错误用例不计算 golden）
    if (spec.inDtype == InDtype::FP32_ERR) {
        auto genFp32Bits = [&uniform](int64_t n, double lo, double hi) {
            std::vector<float> f(static_cast<size_t>(n));
            for (int64_t k = 0; k < n; ++k) {
                f[static_cast<size_t>(k)] = static_cast<float>(uniform(lo, hi));
            }
            std::vector<uint16_t> v(static_cast<size_t>(n * 2));
            if (n > 0) {
                std::memcpy(v.data(), f.data(), static_cast<size_t>(n) * sizeof(float));
            }
            return v;
        };
        d.input = genFp32Bits(BT * H, spec.inLo, spec.inHi);
        d.weight = genFp32Bits(V * wH, spec.wLo, spec.wHi);
        d.inputD.assign(static_cast<size_t>(BT * H), 0.0);   // 占位（错误用例不计算 golden）
        d.weightD.assign(static_cast<size_t>(V * wH), 0.0);
    } else {
        d.input.assign(static_cast<size_t>(BT * H), 0U);
        d.weight.assign(static_cast<size_t>(V * wH), 0U);
        for (int64_t i = 0; i < BT * H; ++i) {
            d.input[static_cast<size_t>(i)] = DoubleToBits(uniform(spec.inLo, spec.inHi), d.isBf16);
        }
        for (int64_t i = 0; i < V * wH; ++i) {
            d.weight[static_cast<size_t>(i)] = DoubleToBits(uniform(spec.wLo, spec.wHi), d.isBf16);
        }
        d.inputD.resize(static_cast<size_t>(BT * H));
        d.weightD.resize(static_cast<size_t>(V * wH));
        for (int64_t i = 0; i < BT * H; ++i) {
            d.inputD[static_cast<size_t>(i)] = BitsToDouble(d.input[static_cast<size_t>(i)], d.isBf16);
        }
        for (int64_t i = 0; i < V * wH; ++i) {
            d.weightD[static_cast<size_t>(i)] = BitsToDouble(d.weight[static_cast<size_t>(i)], d.isBf16);
        }
    }

    // grad：D-9 温和幅度（FP32）
    d.grad.resize(static_cast<size_t>(BT));
    for (int64_t i = 0; i < BT; ++i) {
        d.grad[static_cast<size_t>(i)] = static_cast<float>(uniform(spec.gradLo, spec.gradHi));
    }

    // targetMask / maskedTarget：D-3/D-4/D-5
    // 注：随机数消费次序与迭代一/二完全一致（先越界判定、再 mt 抽样），
    // 保证既有 21 条用例数据逐位可复现；SPC-ERR-005（位图覆盖不足）时仅前
    // min(BT, maskBytes*8) 个 bit 可写、SPC-ERR-004（mt 长度破坏）时仅写前 mtLen 个
    // TOPK-6：位图语义 [maskBytes] LSB-first 打包；bool per-element 语义 [BT] 逐元素 1 字节。
    // 随机数消费次序与既有位图用例完全一致（先越界判定、再 mt 抽样），保证既有数据逐位可复现
    d.targetMask.assign(static_cast<size_t>(d.maskIsBool ? BT : spec.maskBytes), 0U);
    d.maskedTarget.assign(static_cast<size_t>(d.mtLen), 0);
    const int64_t writableBits = d.maskIsBool ? BT : std::min(BT, spec.maskBytes * 8);
    for (int64_t i = 0; i < BT; ++i) {
        const bool outOfRange = (uniform(0.0, 1.0) < spec.outOfRangeProb);
        int64_t mt = 0;
        if (!outOfRange) {
            // bit=0（范围内）-> update=1 在 maskedTarget 位置减 1；maskedTarget ∈ [0,V) 随机（D-3）
            const int64_t m = static_cast<int64_t>(uniform(0.0, 1.0) * static_cast<double>(V));
            mt = std::min(std::max<int64_t>(m, 0), V - 1);
        }
        if (outOfRange && i < writableBits) {
            if (d.maskIsBool) {
                // per-element：bool 张量每元素 1 字节，非 0 ⟺ 越出本卡分片范围
                d.targetMask[static_cast<size_t>(i)] = 1U;
            } else {
                // 位图：bit=1（越出本卡分片范围）-> update=0 不减
                d.targetMask[static_cast<size_t>(i >> 3)] |= static_cast<uint8_t>(1U << (i & 7));
            }
        }
        if (i < d.mtLen) {
            d.maskedTarget[static_cast<size_t>(i)] = outOfRange ? 0 : mt;
        }
    }

    // D-1 一致链：CPU FP64 重算 logits = input·weight^T -> 行 max / 行 exp 和
    //   -> 同源产出 logitsMax / sumExp / softmax（模拟上游 all-reduce 与前向链路）
    //   高性能模式：softmaxOptional = 该归一化 softmax（非空）
    //   省显存模式：softmaxOptional = 空（nullptr），仅提供 logitsMax / sumExp
    //   RAISES_ERROR 用例跳过（报错于 host 侧参数校验，数据内容不参与计算；
    //   softmax/max/sum 保持空容器，tensor 创建按空/哑元路径处理）；
    //   FP32_ERR 跳过（位模式不按目标 dtype 解释，golden 不计算）
    const bool needChain = (spec.check != CheckKind::RAISES_ERROR) &&
                           (spec.inDtype != InDtype::FP32_ERR);
    if (needChain) {
        d.logitsMax.assign(static_cast<size_t>(BT), 0.0f);
        d.sumExp.assign(static_cast<size_t>(BT), 0.0f);
        d.softmax.assign(static_cast<size_t>(spec.mode == OpMode::HIGH_PERF ? BT * d.smV : 0), 0.0f);
        std::vector<double> logitsRow(static_cast<size_t>(V));
        for (int64_t i = 0; i < BT; ++i) {
            double rowMax = -std::numeric_limits<double>::infinity();
            for (int64_t j = 0; j < V; ++j) {
                double s = 0.0;
                for (int64_t h = 0; h < H; ++h) {
                    s += d.inputD[static_cast<size_t>(i * H + h)] *
                         d.weightD[static_cast<size_t>(j * wH + h)];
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
    }

    // ---- spec 锚定 CSV data_pattern 覆写（迭代三 SPC-EXT/SPC-ADD 消费）----
    // 注：置于 D-1 一致链之后 —— NAN_LOGITS_MAX/ALL_NAN_LOGITS_MAX/GIVEN_MAX_BIAS
    // 修改的是链产出的给定 max/sum，须在链填充后覆写；NAN_INPUT 在链后注入使
    // 给定 max/sum 保持与无 NaN 部分一致（golden 与算子消费同批数据，语义不变）
    const float nanF = std::numeric_limits<float>::quiet_NaN();
    switch (spec.pattern) {
        case DataPattern::NAN_GRAD:
            // SPC-EXT-001：grad[3] 注入 NaN -> 该 token 行梯度 NaN，向两输出传播
            d.grad[3] = nanF;
            break;
        case DataPattern::NAN_LOGITS_MAX:
            // SPC-EXT-002：logitsMax[3] 注入 NaN（省显存模式重建路径 P[3,:]=NaN）
            d.logitsMax[3] = nanF;
            break;
        case DataPattern::NAN_INPUT: {
            // SPC-EXT-003：input[3,1] 注入 NaN（MS 模式 logits 行 NaN -> P 行 NaN）
            const size_t idx = static_cast<size_t>(3 * H + 1);
            d.input[idx] = d.isBf16 ? 0x7FC0U : 0x7E00U;
            d.inputD[idx] = std::numeric_limits<double>::quiet_NaN();
            break;
        }
        case DataPattern::ALL_NAN_LOGITS_MAX:
            // SPC-ADD-002：logitsMax 全 NaN（高性能模式被忽略证据；softmax 保持一致链干净值）
            for (auto &v : d.logitsMax) {
                v = nanF;
            }
            break;
        case DataPattern::MASK_ALL_IN_MT3:
            // SPC-EXT-005：掩码极性全 0（全部范围内）+ maskedTarget 全 3（one-hot 减 1 锚定列）
            std::fill(d.targetMask.begin(), d.targetMask.end(), 0x00U);
            std::fill(d.maskedTarget.begin(), d.maskedTarget.end(), 3);
            break;
        case DataPattern::MASK_ALL_OUT:
            // SPC-EXT-006：掩码极性全 1（全部越界，update=0 不减）；maskedTarget 清 0（D-3 配对）
            std::fill(d.targetMask.begin(), d.targetMask.end(), 0xFFU);
            std::fill(d.maskedTarget.begin(), d.maskedTarget.end(), 0);
            break;
        case DataPattern::GRAD_ZERO_MASK_OUT:
            // SPC-EXT-007：grad 全零 + 掩码全 1 -> U = P*0 - 0 = 0，两输出全零
            std::fill(d.grad.begin(), d.grad.end(), 0.0f);
            std::fill(d.targetMask.begin(), d.targetMask.end(), 0xFFU);
            std::fill(d.maskedTarget.begin(), d.maskedTarget.end(), 0);
            break;
        case DataPattern::GIVEN_MAX_BIAS:
            // SPC-ADD-006（D-2）：logitsMax[i]=本地行 max+Δ（Δ=+2.0，模拟跨卡 all-reduce 后
            // 全局 max >= 本卡 max）；sumExp[i]=本卡部分和 x2（Σexp(l-max-Δ)=e^{-Δ}·se，
            // 模拟他卡对全局 sum 的贡献）；golden 按给定值重建 P（本卡行和=0.5<1 合法形态）
            for (int64_t i = 0; i < BT; ++i) {
                d.logitsMax[static_cast<size_t>(i)] =
                    static_cast<float>(static_cast<double>(d.logitsMax[static_cast<size_t>(i)]) + 2.0);
                d.sumExp[static_cast<size_t>(i)] =
                    static_cast<float>(static_cast<double>(d.sumExp[static_cast<size_t>(i)]) *
                                       std::exp(-2.0) * 2.0);
            }
            break;
        case DataPattern::NORMAL_RANDOM:
        case DataPattern::FP16_OVERFLOW:
        default:
            break;
    }

    // padding bit（BT <= p < maskBytes*8）置 1（越界语义，D-4/D-6）；
    // 置于 pattern 覆写之后，保证掩码类 pattern 覆写不破坏 padding 语义
    for (int64_t p = BT; p < spec.maskBytes * 8; ++p) {
        d.targetMask[static_cast<size_t>(p >> 3)] |= static_cast<uint8_t>(1U << (p & 7));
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
    // weight 行 stride：SPC-ERR-002（H 维不匹配）用 wH 覆盖；手工构造的 HostData
    //（golden 自测 T1/T4/T5）未填 wH（=0）时回退 H —— 正常用例 wH == H 行为不变
    const int64_t wH = d.wH > 0 ? d.wH : d.H;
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
                                d.weightD[static_cast<size_t>(j * wH + h)];
                }
                P[static_cast<size_t>(i * V + j)] = std::exp(logitsIJ - givenMax) / givenSum;
            }
        }
    }

    // ---- 统一核心：U 更新（先 one-hot 减、后行乘 grad——库上权威乘序）+ 双 GEMM（FP64 累加）----
    for (int64_t i = 0; i < BT; ++i) {
        const double gradI = static_cast<double>(d.grad[static_cast<size_t>(i)]);
        // TOPK-6：位图语义 LSB-first 解包取 bit i；bool per-element 语义按元素字节非零判真
        const bool outOfRange = d.maskIsBool
            ? (d.targetMask[static_cast<size_t>(i)] != 0U)
            : GetMaskBit(d.targetMask.data(), i);  // bit=1 -> 不减 1（D-5）
        int64_t jHit = -1;
        if (!outOfRange) {
            const int64_t mt = d.maskedTarget[static_cast<size_t>(i)];
            jHit = std::min(std::max<int64_t>(mt, 0), V - 1);  // spec formula np.clip 语义
        }
        for (int64_t j = 0; j < V; ++j) {
            // 先减后乘（iter-fix-onemul-order）：减项随行乘 grad；grad=1 时与旧序等价
            const double u = (P[static_cast<size_t>(i * V + j)] - (j == jHit ? 1.0 : 0.0)) * gradI;
            if (u == 0.0) {
                continue;
            }
            const double *wRow = &d.weightD[static_cast<size_t>(j * wH)];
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

// T8：D-2 给定 max 偏置 golden 自测（SPC-ADD-006 语义 / AP-004 反模式捕获能力）
//   构造 MS 模式 + 全越界掩码（无 one-hot 减法，纯 U=P*grad 路径）+ pattern=GIVEN_MAX_BIAS：
//   (1) 给定 max 偏置生效：logitsMax[i] == 本地行 max + 2.0，sumExp[i] == 2*本卡部分和
//       （Σ exp(l−给定max)），golden P 行和 = 部分/（2*部分）= 0.5（词表并行合法形态）；
//   (2) AP-004 反模式捕获演示：误用"本地重算 max/sum"的 golden 与按给定值重建的真 golden
//       的偏差超出 fp16 混合容差（整行 ~e^{Δ} 缩放），即容差判据可捕获该类缺陷
static void SelfT8GivenMaxBias()
{
    LOG_PRINT("T8 D-2 给定 max 偏置 golden 自测（SPC-ADD-006/AP-004）");
    const CaseSpec spec = {"SELF-T8", "自测", "D-2 偏置", OpMode::MEM_SAVE, InDtype::FP16,
                            IdxDtype::INT64, 4, 128, 4, 1, CheckKind::MATCHES_ORACLE, 0, SLOT_NONE,
                            0.0f, 1.0, 0.5, 1.0, -0.5, 0.5, -0.5, 0.5, 434343U,
                            DataPattern::GIVEN_MAX_BIAS};
    const HostData d = GenHostData(spec);
    const int64_t BT = 4, V = 128, H = 4;

    // (1) 偏置生效核验 + golden P 行和 = 0.5
    bool biasOk = true;
    bool rowSumOk = true;
    std::vector<float> localMax(static_cast<size_t>(BT));
    std::vector<float> localSum(static_cast<size_t>(BT));
    for (int64_t i = 0; i < BT; ++i) {
        double rowMax = -std::numeric_limits<double>::infinity();
        std::vector<double> logits(static_cast<size_t>(V));
        for (int64_t j = 0; j < V; ++j) {
            double s = 0.0;
            for (int64_t h = 0; h < H; ++h) {
                s += d.inputD[static_cast<size_t>(i * H + h)] *
                     d.weightD[static_cast<size_t>(j * H + h)];
            }
            logits[static_cast<size_t>(j)] = s;
            rowMax = std::max(rowMax, s);
        }
        localMax[static_cast<size_t>(i)] = static_cast<float>(rowMax);
        double seLocal = 0.0;
        double rowSumP = 0.0;
        for (int64_t j = 0; j < V; ++j) {
            seLocal += std::exp(logits[static_cast<size_t>(j)] - rowMax);
            rowSumP += std::exp(logits[static_cast<size_t>(j)] -
                                static_cast<double>(d.logitsMax[static_cast<size_t>(i)])) /
                       static_cast<double>(d.sumExp[static_cast<size_t>(i)]);
        }
        localSum[static_cast<size_t>(i)] = static_cast<float>(seLocal);
        // logitsMax = 本地行 max + 2.0
        if (std::fabs(static_cast<double>(d.logitsMax[static_cast<size_t>(i)]) - rowMax - 2.0) > 1e-6) {
            biasOk = false;
        }
        // golden P 行和 = 0.5（本卡部分和 / (2 x 本卡部分和)）
        if (std::fabs(rowSumP - 0.5) > 1e-6) {
            rowSumOk = false;
        }
    }
    SelfCheck("D-2 偏置生效：logitsMax = 本地行 max + 2.0", biasOk);
    SelfCheck("golden 按给定值重建 P，行和 = 0.5（词表并行合法形态）", rowSumOk);

    // (2) AP-004 反模式捕获：误用本地重算 max/sum 的 golden vs 真 golden 超 fp16 容差
    HostData dLocal = d;
    for (int64_t i = 0; i < BT; ++i) {
        dLocal.logitsMax[static_cast<size_t>(i)] = localMax[static_cast<size_t>(i)];
        dLocal.sumExp[static_cast<size_t>(i)] = localSum[static_cast<size_t>(i)];
    }
    const GoldenD gTrue = ComputeGoldenDouble(spec, d);
    const GoldenD gLocal = ComputeGoldenDouble(spec, dLocal);
    SelfCheck("AP-004 反模式捕获：误用本地重算 max/sum 的 golden 超 fp16 容差（可捕获）",
              !VecClose(gTrue.inputGrad, gLocal.inputGrad, 1.953125e-3, 1.953125e-3) ||
              !VecClose(gTrue.weightGrad, gLocal.weightGrad, 1.953125e-3, 1.953125e-3));
}

// T9：NaN 传播 golden 自测（SPC-EXT-001/002/003 语义）
//   (a) grad[3] NaN（HP）：inputGrad 第 3 行全 NaN、其余行有限；weightGrad 全 NaN（BT 维规约混入）
//   (b) logitsMax[3] NaN（MS 重建路径）：inputGrad 第 3 行全 NaN；weightGrad 全 NaN
//   (c) input[3,1] NaN（MS 重算路径）：logits 行 NaN -> P 行 NaN -> 同 (b) 形态
static void SelfT9NanPropagation()
{
    LOG_PRINT("T9 NaN 传播 golden 自测（SPC-EXT-001/002/003）");
    auto rowAllNan = [](const std::vector<double> &m, int64_t row, int64_t H) {
        for (int64_t h = 0; h < H; ++h) {
            if (!std::isnan(m[static_cast<size_t>(row * H + h)])) {
                return false;
            }
        }
        return true;
    };
    auto rowAllFinite = [](const std::vector<double> &m, int64_t row, int64_t H) {
        for (int64_t h = 0; h < H; ++h) {
            if (std::isnan(m[static_cast<size_t>(row * H + h)])) {
                return false;
            }
        }
        return true;
    };
    auto allNan = [](const std::vector<double> &m) {
        for (double v : m) {
            if (!std::isnan(v)) {
                return false;
            }
        }
        return true;
    };

    // (a) grad NaN（HP 变体语义；EXT-001）
    {
        const CaseSpec spec = {"SELF-T9a", "自测", "grad NaN", OpMode::HIGH_PERF, InDtype::FP16,
                                IdxDtype::INT64, 8, 128, 4, 1, CheckKind::NAN_PROPAGATES, 0,
                                SLOT_NONE, 0.0f, 0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 444444U,
                                DataPattern::NAN_GRAD};
        const HostData d = GenHostData(spec);
        const GoldenD g = ComputeGoldenDouble(spec, d);
        SelfCheck("grad[3] NaN：inputGrad 第 3 行全 NaN", rowAllNan(g.inputGrad, 3, 4));
        bool otherFinite = true;
        for (int64_t i = 0; i < 8; ++i) {
            if (i != 3 && !rowAllFinite(g.inputGrad, i, 4)) {
                otherFinite = false;
            }
        }
        SelfCheck("grad[3] NaN：inputGrad 其余行有限（行间独立）", otherFinite);
        SelfCheck("grad[3] NaN：weightGrad 全 NaN（BT 维规约混入）", allNan(g.weightGrad));
    }
    // (b) logitsMax NaN（MS 重建路径；EXT-002）
    {
        const CaseSpec spec = {"SELF-T9b", "自测", "logitsMax NaN", OpMode::MEM_SAVE, InDtype::FP16,
                                IdxDtype::INT64, 8, 128, 4, 1, CheckKind::NAN_PROPAGATES, 0,
                                SLOT_NONE, 0.0f, 0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 444445U,
                                DataPattern::NAN_LOGITS_MAX};
        const HostData d = GenHostData(spec);
        const GoldenD g = ComputeGoldenDouble(spec, d);
        SelfCheck("logitsMax[3] NaN：inputGrad 第 3 行全 NaN（P 重建 NaN）", rowAllNan(g.inputGrad, 3, 4));
        SelfCheck("logitsMax[3] NaN：weightGrad 全 NaN", allNan(g.weightGrad));
    }
    // (c) input NaN（MS 重算路径；EXT-003）
    {
        const CaseSpec spec = {"SELF-T9c", "自测", "input NaN", OpMode::MEM_SAVE, InDtype::FP16,
                                IdxDtype::INT64, 8, 128, 4, 1, CheckKind::NAN_PROPAGATES, 0,
                                SLOT_NONE, 0.0f, 0.3, -1.0, 1.0, -0.5, 0.5, -0.5, 0.5, 444446U,
                                DataPattern::NAN_INPUT};
        const HostData d = GenHostData(spec);
        const GoldenD g = ComputeGoldenDouble(spec, d);
        SelfCheck("input[3,1] NaN：inputGrad 第 3 行全 NaN（logits 行 NaN -> P 行 NaN）",
                  rowAllNan(g.inputGrad, 3, 4));
        SelfCheck("input[3,1] NaN：weightGrad 全 NaN", allNan(g.weightGrad));
    }
}

static void RunGoldenSelfTests()
{
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测（T1~T9）");
    LOG_PRINT("========================================");
    SelfT1HandComputed();
    SelfT2ModeEquivalence();
    SelfT3EmptyTensor();
    SelfT4MemSaveAnalytic();
    SelfT5MaskPolarityAllIn();
    SelfT6FloatConvert();
    SelfT7BitmapDecode();
    SelfT8GivenMaxBias();
    SelfT9NanPropagation();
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
                // 正常随机用例 golden 不应含 NaN（NaN 注入 pattern 属 SPC-EXT 用例）
                if (HasNaNBits(golden.inputGradBits, spec.inDtype) ||
                    HasNaNBits(golden.weightGradBits, spec.inDtype)) {
                    LOG_PRINT("  [FAIL] 正常随机用例 golden 出现 NaN（数据构造/一致链异常）");
                    ok = false;
                }
            }
            if (spec.check == CheckKind::NAN_PROPAGATES) {
                // NaN 传播语义 golden 侧断言（SPC-EXT-001~003）：注入生效且两输出均含 NaN
                //（inputGrad 对应行全 NaN / weightGrad BT 维规约混入 NaN，T9 自测锚定形态）
                const bool nanIG = HasNaNBits(golden.inputGradBits, spec.inDtype);
                const bool nanWG = HasNaNBits(golden.weightGradBits, spec.inDtype);
                LOG_PRINT("  [%s] golden NaN 传播语义断言（两输出均含 NaN）",
                          (nanIG && nanWG) ? "PASS" : "FAIL");
                ok = ok && nanIG && nanWG;
            }
            if (spec.check == CheckKind::EQUALS_ZERO) {
                ok = ok && AllZeroBits(golden.inputGradBits, spec.inDtype) &&
                     AllZeroBits(golden.weightGradBits, spec.inDtype);
            }
            if (spec.dualRun) {
                LOG_PRINT("  [NOTE] dualRun 绑定：确定性双跑断言在 NPU Real 阶段执行（Mock 无算子）");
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
        case CheckKind::IGNORED_COMBINATION: {
            // SPC-ADD-002（Mock：golden 侧被忽略语义自检）
            // (1) 数据构造自检：logitsMax 全 NaN 注入生效（被忽略证据）；
            // (2) HP golden（P=softmaxOptional 直通）不受 logitsMax 影响 —— 不含 NaN；
            // (3) 管线自检（golden vs golden 容差链路）
            const HostData d = GenHostData(spec);
            bool nanInjected = !d.logitsMax.empty();
            for (float v : d.logitsMax) {
                if (!std::isnan(v)) {
                    nanInjected = false;
                }
            }
            LOG_PRINT("  [%s] logitsMax 全 NaN 注入生效（被忽略证据）", nanInjected ? "PASS" : "FAIL");
            const GoldenOut golden = RoundGolden(ComputeGoldenDouble(spec, d), spec.inDtype);
            const bool clean = !HasNaNBits(golden.inputGradBits, spec.inDtype) &&
                               !HasNaNBits(golden.weightGradBits, spec.inDtype);
            LOG_PRINT("  [%s] HP golden（softmax 直通）不受 logitsMax 影响（不含 NaN）",
                      clean ? "PASS" : "FAIL");
            const CmpStat stIG = CompareTolerance(golden.inputGradBits, golden.inputGradBits, spec.inDtype);
            ReportCmp("inputGradOut(管线自检)", stIG);
            const CmpStat stWG = CompareTolerance(golden.weightGradBits, golden.weightGradBits, spec.inDtype);
            ReportCmp("weightGradOut(管线自检)", stWG);
            return nanInjected && clean && stIG.pass && stWG.pass;
        }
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
// spec 形状覆盖字段（wH/smV/mtLen，0=默认与 H/V/BT 相同）承载 SPC-ERR-002/003/004 的
// 破坏形状；nullSlot（单槽位）+ nullMask（位掩码）承载空指针注入（SPC-ERR-006/007/008、
// SPC-ADD-002 基线运行的 max/sum 双空）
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
    // 输出元素字节数：FP32_ERR 用例输出为 FP32（SPC-ERR-010），其余为 FP16/BF16
    const size_t outElemBytes = (spec.inDtype == InDtype::FP32_ERR) ? 4 : 2;
    const size_t igBytes = static_cast<size_t>(spec.BT * spec.H) * outElemBytes;
    const size_t wgBytes = static_cast<size_t>(spec.V * (spec.wH > 0 ? spec.wH : spec.H)) * outElemBytes;
    const aclDataType inAclDt = InDtypeToAcl(spec.inDtype);

    DevBuf bGrad, bInput, bWeight, bMask, bMt, bMax, bSum, bSm, bIg, bWg;
    bool created = true;
    // 空指针注入槽位（SPC-ERR-006/007/008a~e 单槽位；SPC-ADD-002 基线运行 nullMask 双槽位）：
    // 跳过创建，调用时传 nullptr
    auto ifNot = [&spec](int slot) -> bool {
        return spec.nullSlot != slot && (spec.nullMask & (1u << slot)) == 0u;
    };
    do {
        if (ifNot(SLOT_GRAD)) {
            created = CreateDevTensor(d.grad.data(), gradBytes, {d.BT}, ACL_FLOAT, &bGrad);
        }
        if (created && ifNot(SLOT_INPUT)) {
            created = CreateDevTensor(d.input.data(), inBytes, {d.BT, d.H}, inAclDt, &bInput);
        }
        if (created && ifNot(SLOT_WEIGHT)) {
            created = CreateDevTensor(d.weight.data(), wBytes, {d.V, spec.wH > 0 ? spec.wH : d.H},
                                      inAclDt, &bWeight);
        }
        if (created && ifNot(SLOT_TARGET_MASK)) {
            if (spec.maskIsBool) {
                // TOPK-6：bool per-element（每元素 1 字节，shape=[BT]；op_api CheckShapeValid
                // 对 DT_BOOL 要求 numel==BT）
                created = CreateDevTensor(d.targetMask.data(), maskBytes, {d.BT}, ACL_BOOL, &bMask);
            } else {
                created = CreateDevTensor(d.targetMask.data(), maskBytes, {spec.maskBytes}, ACL_UINT8,
                                          &bMask);
            }
        }
        if (created && ifNot(SLOT_MASKED_TARGET)) {
            created = CreateDevTensor(mtHost, mtBytes, {spec.mtLen > 0 ? spec.mtLen : d.BT},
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
            created = CreateDevTensor(d.softmax.data(), smBytes, {d.BT, spec.smV > 0 ? spec.smV : d.V},
                                      ACL_FLOAT, &bSm);
        }
        if (created) {
            // 输出缓冲须按实际 shape 字节数分配（BT>0）；bytes=0（BT=0 空 tensor）由
            // CreateDevTensor 的 32B 哑元路径兜底。曾因传 0 导致输出仅 32B、kernel 越界
            // 写破坏 SVM 段 → 回读 memcpy seg break（P2-6 修复）
            created = CreateDevTensor(nullptr, igBytes, {d.BT, d.H}, inAclDt, &bIg);   // 输出
        }
        if (created) {
            created = CreateDevTensor(nullptr, wgBytes, {d.V, spec.wH > 0 ? spec.wH : d.H},
                                      inAclDt, &bWg);                                  // 输出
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
        case CheckKind::IGNORED_COMBINATION: {
            // SPC-ADD-002：高性能模式 + logitsMax/sumExp 非空（logitsMax 注入全 NaN）= 被忽略不报错
            // 断言 (1) 不报错；(2) 输出与同数据不传 max/sum 的基线一致（容差内，bitwise 加报）
            // —— SPEC_REVIEW 附加提示③：该组合严禁生成报错用例，此处仅正向验证
            const RealRunResult rA = InvokeAclnn(spec, d, stream);   // HP + NaN logitsMax + sumExp
            if (!rA.callOk) {
                LOG_PRINT("  [FAIL] 被忽略组合调用失败（不应报错）: ret=%ld",
                          static_cast<long>(rA.retCode));
                return false;
            }
            LOG_PRINT("  [PASS] 被忽略组合不报错（logitsMax 全 NaN 传入）");
            CaseSpec specB = spec;
            specB.nullMask = (1u << SLOT_LOGITS_MAX) | (1u << SLOT_SUM_EXP);  // 不传 max/sum 基线
            const RealRunResult rB = InvokeAclnn(specB, d, stream);
            if (!rB.callOk) {
                LOG_PRINT("  [FAIL] 基线（max/sum=nullptr）调用失败: ret=%ld",
                          static_cast<long>(rB.retCode));
                return false;
            }
            const GoldenOut golden = RoundGolden(ComputeGoldenDouble(spec, d), spec.inDtype);
            const CmpStat s1 = CompareTolerance(golden.inputGradBits, rA.inputGradBits, spec.inDtype);
            const CmpStat s2 = CompareTolerance(golden.weightGradBits, rA.weightGradBits, spec.inDtype);
            const CmpStat s3 = CompareTolerance(golden.inputGradBits, rB.inputGradBits, spec.inDtype);
            const CmpStat s4 = CompareTolerance(golden.weightGradBits, rB.weightGradBits, spec.inDtype);
            ReportCmp("HP+NaN logitsMax inputGradOut vs golden（被忽略，输出不受影响）", s1);
            ReportCmp("HP+NaN logitsMax weightGradOut vs golden", s2);
            ReportCmp("基线(max/sum=nullptr) inputGradOut vs golden", s3);
            ReportCmp("基线(max/sum=nullptr) weightGradOut vs golden", s4);
            const CmpStat s5 = CompareTolerance(rA.inputGradBits, rB.inputGradBits, spec.inDtype);
            const CmpStat s6 = CompareTolerance(rA.weightGradBits, rB.weightGradBits, spec.inDtype);
            ReportCmp("被忽略组合 vs 基线 inputGradOut 一致（容差内）", s5);
            ReportCmp("被忽略组合 vs 基线 weightGradOut 一致（容差内）", s6);
            const bool bitwise = rA.inputGradBits == rB.inputGradBits &&
                                 rA.weightGradBits == rB.weightGradBits;
            LOG_PRINT("  [%s] 被忽略组合 vs 基线 bitwise 一致（附加证据）", bitwise ? "PASS" : "INFO");
            return s1.pass && s2.pass && s3.pass && s4.pass && s5.pass && s6.pass;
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
            // 确定性双跑绑定（SPC-BND-005 大 BT 变体，supplement CSV SPC-ADD-004 note）：
            // 同配置第二次执行，输出逐元素 bitwise 一致（spec determinism.required）
            if (spec.dualRun) {
                const RealRunResult r2 = InvokeAclnn(spec, d, stream);
                if (!r2.callOk) {
                    LOG_PRINT("  [FAIL] 双跑第二次 aclnn 调用失败: ret=%ld",
                              static_cast<long>(r2.retCode));
                    return false;
                }
                const bool detOk = r.inputGradBits == r2.inputGradBits &&
                                   r.weightGradBits == r2.weightGradBits;
                LOG_PRINT("  [%s] 确定性双跑（大 BT 变体绑定）bitwise 一致", detOk ? "PASS" : "FAIL");
                if (!detOk) {
                    return false;
                }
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
            if (spec.dualRun) {
                // 大 BT 规约重点断言（SPC-BND-005）：max_abs_error 不得越过 dtype 硬上限
                //（fp16 0.1 / bf16 1.0；CompareTolerance 已含整体判定，此处显式报告数值）
                const TolSpec tol = GetTol(spec.inDtype == InDtype::BF16);
                LOG_PRINT("  [NOTE] 大 BT 规约重点：weightGradOut max_abs_err=%.6e（硬上限 %.3f，%s）",
                          stWG.maxAbsErr, tol.maxAbsErrLimit,
                          stWG.maxAbsErr <= tol.maxAbsErrLimit ? "未越过" : "越界");
            }
            bool ok = stIG.pass && stWG.pass;
            if (spec.check == CheckKind::MATCHES_ORACLE) {
                // 正常随机用例 golden 不应含 NaN（数据构造/一致链异常防御，与 Mock 同口径）
                if (HasNaNBits(golden.inputGradBits, spec.inDtype) ||
                    HasNaNBits(golden.weightGradBits, spec.inDtype)) {
                    LOG_PRINT("  [FAIL] 正常随机用例 golden 出现 NaN（数据构造/一致链异常）");
                    ok = false;
                }
            }
            if (spec.check == CheckKind::NAN_PROPAGATES) {
                // NaN 传播语义 golden 侧断言（SPC-EXT-001~003）：注入生效且两输出均含 NaN；
                // 算子输出经 NaN-aware 比对（同位 NaN 匹配、非 NaN 位数值对拍）——
                // 若算子未传播 NaN（如置 0/置 1），NaN 位错配或数值错配即 FAIL
                const bool nanIG = HasNaNBits(golden.inputGradBits, spec.inDtype);
                const bool nanWG = HasNaNBits(golden.weightGradBits, spec.inDtype);
                LOG_PRINT("  [%s] golden NaN 传播语义断言（两输出均含 NaN）",
                          (nanIG && nanWG) ? "PASS" : "FAIL");
                ok = ok && nanIG && nanWG;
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
// [13] CSV 驱动模式（TTK 用例表全量执行 —— 黑盒门禁 CSV 全量证据，run.sh --csv）
// ============================================================================
// 用例来源：tests/st/testcases/aclnnFusedLinearCrossEntropyLossGrad_{l0,l1,l2}_test_cases.csv
//   （共 514 条：L0 8 / L1 500 / L2 6；spec 锚定 CSV 已移至 tests/st/design/）
// CSV -> 执行参数映射口径（TEST.md §10 + §5 D 规则 + EXECUTION_LIST §4 既有约定）：
//   - 张量槽位编码（TEST.md §10）：10-tensor 行=高性能（含 softmax [BT,V]）、
//     9-tensor 行=省显存（softmax 省略 = 传 nullptr）；slot 布局
//     [0]grad [1]input [2]weight [3]targetMask [4]maskedTarget [5]logitsMax [6]sumExp
//     ([7]softmax) [倒数第2]inputGradOut [最后]weightGradOut
//   - grad/input/weight：按 input_data_ranges 字面区间随机（TTK 值域均落 D-9/03 温和幅度池，
//     字面消费无冲突；(0,0)/(-1,-1)/(1,1) 等行级 flavor 原样保留）
//   - targetMask：字节区间字面语义 -> outOfRangeProb：(0,0)=全 0（全范围内，0.0）、
//     (255,255)=全 1（全越界，1.0）、(0,255)=随机混合（0.5，D-4）；padding bit 置 1（D-6）
//   - maskedTarget：按 D-3 随机 ∈ [0,V)、越界样本（bit=1）配对填 0（TTK 值域列与上游
//     契约 [0,V) 冲突时以 D 规则为准——EXECUTION_LIST §4 既有口径；集中值域会令 one-hot
//     减法集中、大 BT/大 V 规约幅度越过 fp16 max_abs_error 硬上限，故统一 D-3 随机 [0,V)）
//   - logitsMax/sumExp/softmax：D-1 一致链同源构造（"恒按 D-1 一致链同源提供"既有口径；
//     TTK 字面区间如 logitsMax∈(-1000,1000) 与 input/weight 实际 logits 幅度失配，
//     直接采样将造成 exp 溢出/softmax 语义坍塌，不属于可执行构造）
//   - L2 自动异常行：按 CSV 逐槽位 shape/dtype 创建 tensor（违规面即被测输入），
//     仅第一段 GetWorkspaceSize，错误码统一断言 161002（TEST.md §6.3 命名口径说明：
//     自动行名称仅表构造违规倾向，实际均以 dtype/rank/shape 校验路径收敛到 161002）
// 执行编排：run.sh --csv 并行分片（--shard k/N），每分片 --results-jsonl 输出 JSONL 片段，
//   --merge-jsonl 汇总为 tests/st/results/st_dev_result.json（case_id 级机器可读证据）
// ============================================================================

constexpr uint32_t CSV_SEED_BASE = 700001U;  // CSV 驱动种子段（与锚定段 100001~300304 不重叠）

struct TtkRange {
    double lo = 0.0;
    double hi = 0.0;
};

struct TtkCsvCase {
    std::string caseId;
    std::string level;    // L0/L1/L2
    std::string source;   // <csv 文件名>#<行号>
    int globalIndex = 0;   // 全局序号（0 起，seed 派生）
    std::vector<std::vector<int64_t>> shapes;
    std::vector<std::string> dtypes;
    std::vector<TtkRange> inRanges;
    float labelSmoothing = 0.0f;
    std::string parseError;
};

// ---- CSV 文件读取（RFC4180 引号/逗号状态机；"" 转义为字面引号）----
static std::vector<std::vector<std::string>> ReadCsvFile(const std::string &path, std::string &err)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        err = "open failed: " + path;
        return {};
    }
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> row;
    std::string field;
    bool inQuotes = false;
    auto endField = [&]() {
        row.push_back(field);
        field.clear();
    };
    auto endRow = [&]() {
        endField();
        rows.push_back(row);
        row.clear();
    };
    int c = 0;
    while ((c = in.get()) != EOF) {
        if (inQuotes) {
            if (c == '"') {
                if (in.peek() == '"') {
                    field.push_back('"');
                    in.get();
                } else {
                    inQuotes = false;
                }
            } else {
                field.push_back(static_cast<char>(c));
            }
        } else {
            if (c == '"') {
                inQuotes = true;
            } else if (c == ',') {
                endField();
            } else if (c == '\n') {
                endRow();
            } else if (c != '\r') {
                field.push_back(static_cast<char>(c));
            }
        }
    }
    if (!field.empty() || !row.empty()) {
        endRow();
    }
    // 丢弃全空行
    std::vector<std::vector<std::string>> out;
    for (auto &r : rows) {
        bool allEmpty = true;
        for (auto &f : r) {
            if (!f.empty()) {
                allEmpty = false;
                break;
            }
        }
        if (!allEmpty) {
            out.push_back(std::move(r));
        }
    }
    return out;
}

// ---- 嵌套整型元组解析：((8,),(8,512,),...) -> [[8],[8,512],...]（容忍负号/空白）----
static bool ParseNestedIntTuples(const std::string &s, std::vector<std::vector<int64_t>> &out,
                                  std::string &err)
{
    size_t i = 0;
    auto skipWs = [&](size_t &k) {
        while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) {
            ++k;
        }
    };
    skipWs(i);
    if (i >= s.size() || s[i] != '(') {
        err = "expect leading '('";
        return false;
    }
    ++i;
    skipWs(i);
    if (i < s.size() && s[i] == ')') {
        return true;  // "()"
    }
    while (true) {
        skipWs(i);
        if (i >= s.size() || s[i] != '(') {
            err = "expect inner '('";
            return false;
        }
        ++i;
        std::vector<int64_t> dims;
        int64_t v = 0;
        bool has = false;
        bool neg = false;
        while (true) {
            skipWs(i);
            if (i >= s.size()) {
                err = "unterminated inner tuple";
                return false;
            }
            const char ch = s[i];
            if (ch == ')') {
                ++i;
                if (has) {
                    dims.push_back(neg ? -v : v);
                }
                break;
            }
            if (ch == ',') {
                if (has) {
                    dims.push_back(neg ? -v : v);
                    v = 0;
                    has = false;
                    neg = false;
                }
                ++i;
                continue;
            }
            if (ch == '-' && !has) {
                neg = true;
                ++i;
                continue;
            }
            if (ch >= '0' && ch <= '9') {
                v = v * 10 + (ch - '0');
                has = true;
                ++i;
                continue;
            }
            err = std::string("unexpected char '") + ch + "' in shape tuple";
            return false;
        }
        out.push_back(std::move(dims));
        skipWs(i);
        if (i < s.size() && s[i] == ',') {
            ++i;
            skipWs(i);  // 容忍尾逗号：(...,) —— 逗号后紧跟外层 ')' 即结束
            if (i < s.size() && s[i] == ')') {
                ++i;
                break;
            }
            continue;
        }
        if (i < s.size() && s[i] == ')') {
            ++i;
            break;
        }
        err = "expect ',' or ')' between tuples";
        return false;
    }
    return true;
}

// ---- 嵌套浮点元组解析：((1,1,),(-0.1,0.1,),...) -> [(1,1),(-0.1,0.1),...] ----
static bool ParseNestedDoubleTuples(const std::string &s, std::vector<TtkRange> &out, std::string &err)
{
    size_t i = 0;
    auto skipWs = [&](size_t &k) {
        while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) {
            ++k;
        }
    };
    skipWs(i);
    if (i >= s.size() || s[i] != '(') {
        err = "expect leading '('";
        return false;
    }
    ++i;
    skipWs(i);
    if (i < s.size() && s[i] == ')') {
        return true;
    }
    while (true) {
        skipWs(i);
        if (i >= s.size() || s[i] != '(') {
            err = "expect inner '('";
            return false;
        }
        ++i;
        std::vector<double> vals;
        while (true) {
            skipWs(i);
            if (i >= s.size()) {
                err = "unterminated inner tuple";
                return false;
            }
            if (s[i] == ')') {
                ++i;
                break;
            }
            if (s[i] == ',') {
                ++i;
                continue;
            }
            const char *begin = s.c_str() + i;
            char *end = nullptr;
            const double v = std::strtod(begin, &end);
            if (end == begin) {
                err = std::string("bad number at '") + s.substr(i, 8) + "'";
                return false;
            }
            vals.push_back(v);
            i += static_cast<size_t>(end - begin);
        }
        if (vals.empty()) {
            err = "empty range tuple";
            return false;
        }
        TtkRange r;
        r.lo = vals[0];
        r.hi = vals.size() > 1 ? vals[1] : vals[0];
        out.push_back(r);
        skipWs(i);
        if (i < s.size() && s[i] == ',') {
            ++i;
            skipWs(i);  // 容忍尾逗号
            if (i < s.size() && s[i] == ')') {
                ++i;
                break;
            }
            continue;
        }
        if (i < s.size() && s[i] == ')') {
            ++i;
            break;
        }
        err = "expect ',' or ')' between tuples";
        return false;
    }
    return true;
}

// ---- 引号字符串元组解析：('float32','float16',) -> ["float32","float16"] ----
static bool ParseQuotedStringList(const std::string &s, std::vector<std::string> &out, std::string &err)
{
    size_t i = 0;
    auto skipWs = [&](size_t &k) {
        while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) {
            ++k;
        }
    };
    skipWs(i);
    if (i >= s.size() || s[i] != '(') {
        err = "expect leading '('";
        return false;
    }
    ++i;
    skipWs(i);
    if (i < s.size() && s[i] == ')') {
        return true;
    }
    while (true) {
        skipWs(i);
        if (i >= s.size() || s[i] != '\'') {
            err = "expect quoted string";
            return false;
        }
        ++i;
        std::string item;
        while (i < s.size() && s[i] != '\'') {
            item.push_back(s[i]);
            ++i;
        }
        if (i >= s.size()) {
            err = "unterminated quoted string";
            return false;
        }
        ++i;  // consume closing '\''
        out.push_back(std::move(item));
        skipWs(i);
        if (i < s.size() && s[i] == ',') {
            ++i;
            skipWs(i);  // 容忍尾逗号
            if (i < s.size() && s[i] == ')') {
                ++i;
                break;
            }
            continue;
        }
        if (i < s.size() && s[i] == ')') {
            ++i;
            break;
        }
        err = "expect ',' or ')' between strings";
        return false;
    }
    return true;
}

// ---- attributes 解析：{"labelSmoothing": 0} -> 0.0f（仅本算子唯一 host 标量）----
static bool ParseLabelSmoothing(const std::string &s, float &value)
{
    const size_t pos = s.find("labelSmoothing");
    if (pos == std::string::npos) {
        return true;  // 空属性列，保持默认 0
    }
    const size_t colon = s.find(':', pos);
    if (colon == std::string::npos) {
        return false;
    }
    value = static_cast<float>(std::strtod(s.c_str() + colon + 1, nullptr));
    return true;
}

// ---- 文件名级别推断（与工作流校验器 infer_level_from_path 口径一致）----
static std::string LevelFromFileName(const std::string &name)
{
    std::string lower;
    lower.reserve(name.size());
    for (char ch : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    const auto has = [&](const char *tok) { return lower.find(tok) != std::string::npos; };
    if (has("_l0_")) {
        return "L0";
    }
    if (has("_l1_")) {
        return "L1";
    }
    if (has("_l2_")) {
        return "L2";
    }
    return "";
}

// ---- CSV 目录解析：--csv-dir 显式 > 自 CWD 上溯查找 testcases ----
static std::string ResolveCsvDir(const std::string &explicitDir)
{
    namespace fs = std::filesystem;
    if (!explicitDir.empty()) {
        return explicitDir;
    }
    std::error_code ec;
    std::string cur = fs::current_path(ec).string();
    for (int up = 0; up < 5; ++up) {
        const std::string cand = cur + "/testcases";
        if (fs::is_directory(cand)) {
            return cand;
        }
        const size_t pos = cur.find_last_of('/');
        if (pos == std::string::npos || pos == 0) {
            break;
        }
        cur = cur.substr(0, pos);
    }
    return "";
}

// ---- 装载全部 TTK CSV 用例（L0/L1/L2 按文件名序，globalIndex 全局连续）----
static std::vector<TtkCsvCase> LoadAllTtkCases(const std::string &csvDir, bool &loadOk)
{
    namespace fs = std::filesystem;
    std::vector<TtkCsvCase> cases;
    loadOk = false;
    if (csvDir.empty()) {
        LOG_PRINT("[FATAL] 未找到 TTK CSV 目录（testcases/；可用 --csv-dir 显式指定）");
        return cases;
    }
    std::vector<std::string> files;
    std::error_code ec;
    for (fs::directory_iterator it(csvDir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file()) {
            continue;
        }
        const std::string name = it->path().filename().string();
        if (name.size() < 4 || name.substr(name.size() - 4) != ".csv") {
            continue;
        }
        if (!LevelFromFileName(name).empty()) {
            files.push_back(it->path().string());
        } else {
            LOG_PRINT("[WARN] 跳过非 L0/L1/L2 TTK CSV: %s", name.c_str());
        }
    }
    std::sort(files.begin(), files.end());
    int globalIndex = 0;
    for (const auto &path : files) {
        std::string err;
        const auto rows = ReadCsvFile(path, err);
        if (!err.empty() || rows.empty()) {
            LOG_PRINT("[FATAL] CSV 读取失败: %s (%s)", path.c_str(), err.c_str());
            return cases;
        }
        std::map<std::string, size_t> col;
        for (size_t k = 0; k < rows[0].size(); ++k) {
            col[rows[0][k]] = k;
        }
        const std::string fname = fs::path(path).filename().string();
        for (size_t r = 1; r < rows.size(); ++r) {
            const auto &row = rows[r];
            auto getCol = [&](const char *name, std::string &out) -> bool {
                const auto it = col.find(name);
                if (it == col.end() || it->second >= row.size()) {
                    return false;
                }
                out = row[it->second];
                return true;
            };
            TtkCsvCase c;
            c.level = LevelFromFileName(fname);
            c.source = fname + "#" + std::to_string(r + 1);
            c.globalIndex = globalIndex++;
            std::string shapesRaw, dtypesRaw, rangesRaw, attrsRaw, idRaw;
            if (!getCol("testcase_name", idRaw) && !getCol("case_id", idRaw)) {
                c.parseError = "missing testcase_name/case_id column";
                cases.push_back(std::move(c));
                continue;
            }
            c.caseId = idRaw;
            if (c.caseId.empty()) {
                c.parseError = "empty case_id";
                cases.push_back(std::move(c));
                continue;
            }
            if (!getCol("tensor_view_shapes", shapesRaw) || !getCol("tensor_dtypes", dtypesRaw) ||
                !getCol("input_data_ranges", rangesRaw)) {
                c.parseError = "missing shape/dtype/range columns";
                cases.push_back(std::move(c));
                continue;
            }
            getCol("attributes", attrsRaw);
            std::string perr;
            if (!ParseNestedIntTuples(shapesRaw, c.shapes, perr) ||
                !ParseQuotedStringList(dtypesRaw, c.dtypes, perr) ||
                !ParseNestedDoubleTuples(rangesRaw, c.inRanges, perr)) {
                c.parseError = "parse error: " + perr;
                cases.push_back(std::move(c));
                continue;
            }
            if (!ParseLabelSmoothing(attrsRaw, c.labelSmoothing)) {
                c.parseError = "bad attributes field";
                cases.push_back(std::move(c));
                continue;
            }
            cases.push_back(std::move(c));
        }
    }
    loadOk = !cases.empty();
    return cases;
}

// ---- TTK 行 -> CaseSpec（L0/L1 正常行；槽位/区间映射见节头注释）----
static bool TtkToCaseSpec(const TtkCsvCase &c, CaseSpec &spec, std::string &err)
{
    const size_t n = c.shapes.size();
    if (n != 9 && n != 10) {
        err = "tensor count != 9/10（TTK 槽位编码仅支持 9/10 tensor 行）";
        return false;
    }
    const bool hp = (n == 10);
    // 形状约束防御校验（TTK 约束求解产物；违反即数据构造问题，如实报错）
    auto expectRank = [&](size_t slot, size_t rank) -> bool {
        if (c.shapes[slot].size() == rank) {
            return true;
        }
        err = "tensor[" + std::to_string(slot) + "] rank=" + std::to_string(c.shapes[slot].size()) +
              " != " + std::to_string(rank);
        return false;
    };
    if (!expectRank(0, 1) || !expectRank(1, 2) || !expectRank(2, 2) || !expectRank(3, 1) ||
        !expectRank(4, 1) || !expectRank(5, 1) || !expectRank(6, 1) ||
        !expectRank(n - 2, 2) || !expectRank(n - 1, 2)) {
        return false;
    }
    if (hp && !expectRank(7, 2)) {
        return false;
    }
    const int64_t BT = c.shapes[0][0];
    const int64_t H = c.shapes[1][1];
    const int64_t V = c.shapes[2][0];
    const int64_t maskBytes = c.shapes[3][0];
    if (BT <= 0 || H <= 0 || V <= 0 || maskBytes <= 0) {
        err = "non-positive dim（CSV 驱动 L0/L1 行不含空 tensor——BT=0 由锚定 SPC-BND-001 承接）";
        return false;
    }
    if (V < 128) {
        err = "V < 128（违反 C-SHAPE-003；L0/L1 正常行不应出现）";
        return false;
    }
    if (maskBytes * 8 < BT) {
        err = "maskBytes*8 < BT（违反 C-SHAPE-007 位图覆盖）";
        return false;
    }
    if (c.dtypes.size() != n) {
        err = "dtypes count != tensors count";
        return false;
    }
    if (c.dtypes[0] != "float32") {
        err = "grad dtype != float32（dtype 违规行走 L2 路径，不应映射为正常用例）";
        return false;
    }
    if (c.dtypes[5] != "float32" || c.dtypes[6] != "float32") {
        err = "logitsMax/sumExp dtype != float32";
        return false;
    }
    if (hp && c.dtypes[7] != "float32") {
        err = "softmax dtype != float32";
        return false;
    }
    const size_t nIn = n - 2;
    if (c.inRanges.size() != nIn) {
        err = "input_data_ranges count " + std::to_string(c.inRanges.size()) + " != 输入张量数 " +
              std::to_string(nIn);
        return false;
    }
    if (std::fabs(static_cast<double>(c.labelSmoothing)) > 0.0f) {
        err = "labelSmoothing != 0（正常行仅支持 0；非 0 由锚定 SPC-ERR-009 承接）";
        return false;
    }
    spec.caseId = c.caseId;
    spec.source = c.source;
    spec.desc = "CSV 驱动自动用例（" + c.level + "）";
    spec.mode = hp ? OpMode::HIGH_PERF : OpMode::MEM_SAVE;
    if (c.dtypes[1] == "float16" && c.dtypes[2] == "float16") {
        spec.inDtype = InDtype::FP16;
    } else if (c.dtypes[1] == "bfloat16" && c.dtypes[2] == "bfloat16") {
        spec.inDtype = InDtype::BF16;
    } else {
        err = "input/weight dtype 不在 {float16,bfloat16}（dtype 组合违规行走 L2 路径）";
        return false;
    }
    if (c.dtypes[4] == "int64") {
        spec.idxDtype = IdxDtype::INT64;
    } else if (c.dtypes[4] == "int32") {
        spec.idxDtype = IdxDtype::INT32;
    } else {
        err = "maskedTarget dtype 不在 {int64,int32}";
        return false;
    }
    spec.BT = BT;
    spec.V = V;
    spec.H = H;
    spec.maskBytes = maskBytes;
    spec.check = CheckKind::MATCHES_ORACLE;
    spec.expectErr = 0;
    spec.nullSlot = SLOT_NONE;
    spec.labelSmoothing = c.labelSmoothing;
    // targetMask 字节区间 -> 越界概率（(0,0)=全范围内 0.0；(255,255)=全越界 1.0；其余=随机混合 0.5）
    const TtkRange &mr = c.inRanges[3];
    spec.outOfRangeProb = (mr.lo >= 254.0) ? 1.0 : ((mr.hi <= 0.0) ? 0.0 : 0.5);
    spec.gradLo = c.inRanges[0].lo;
    spec.gradHi = c.inRanges[0].hi;
    spec.inLo = c.inRanges[1].lo;
    spec.inHi = c.inRanges[1].hi;
    spec.wLo = c.inRanges[2].lo;
    spec.wHi = c.inRanges[2].hi;
    spec.seed = CSV_SEED_BASE + static_cast<uint32_t>(c.globalIndex);
    return true;
}

// ---- 用例级结果记录（JSONL：case_id/status/route 机器可读）----
struct CaseResultRec {
    std::string caseId;
    std::string status;  // passed / failed / skipped
    std::string route;   // st_real（Real 模式）/ st_cpp（Mock 管线自检）
    std::string level;   // CSV 用例级别（锚定用例为空）
};

static void WriteResultsJsonl(const std::string &path, const std::vector<CaseResultRec> &recs)
{
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        LOG_PRINT("[FATAL] 无法写 JSONL 结果文件: %s", path.c_str());
        return;
    }
    for (const auto &rec : recs) {
        out << "{\"case_id\": \"" << rec.caseId << "\", \"status\": \"" << rec.status
            << "\", \"route\": \"" << rec.route << "\"";
        if (!rec.level.empty()) {
            out << ", \"level\": \"" << rec.level << "\"";
        }
        out << "}\n";
    }
    out.flush();
}

// ---- JSONL 片段汇总（--merge-jsonl out.json frag1 [frag2 ...]）----
static int MergeJsonlFiles(const std::string &outPath, const std::vector<std::string> &inputs)
{
    std::vector<std::string> lines;
    size_t passed = 0;
    size_t failed = 0;
    for (const auto &inPath : inputs) {
        std::ifstream in(inPath);
        if (!in.is_open()) {
            LOG_PRINT("[FATAL] merge: 无法读取片段 %s", inPath.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) {
                continue;
            }
            if (line.find("\"case_id\"") == std::string::npos) {
                LOG_PRINT("[FATAL] merge: 片段 %s 存在非法行（缺 case_id）", inPath.c_str());
                return 1;
            }
            if (line.find("\"status\": \"passed\"") != std::string::npos) {
                ++passed;
            } else {
                ++failed;
            }
            lines.push_back(line);
        }
    }
    std::ofstream out(outPath, std::ios::trunc);
    if (!out.is_open()) {
        LOG_PRINT("[FATAL] merge: 无法写输出 %s", outPath.c_str());
        return 1;
    }
    out << "{\n  \"results\": [\n";
    for (size_t k = 0; k < lines.size(); ++k) {
        out << "    " << lines[k] << (k + 1 < lines.size() ? "," : "") << "\n";
    }
    out << "  ],\n  \"summary\": {\"total\": " << lines.size() << ", \"passed\": " << passed
        << ", \"failed\": " << failed << "}\n}\n";
    out.flush();
    LOG_PRINT("merge 完成: %s（total=%zu, passed=%zu, failed=%zu）", outPath.c_str(), lines.size(),
              passed, failed);
    return failed == 0 ? 0 : 1;
}

#ifndef USE_MOCK_ACLNN
// ---- L2 自动异常行执行（Real）：按 CSV 逐槽位创建违规 tensor，仅第一段，断言 161002 ----
static bool RunCsvL2Real(const TtkCsvCase &c, aclrtStream stream)
{
    LOG_PRINT("\n[Real-CSV/L2] %s | 来源=%s", c.caseId.c_str(), c.source.c_str());
    LOG_PRINT("  违规构造断言: 错误码统一期望 161002（TEST.md §6.3 命名口径）");
    const size_t n = c.shapes.size();
    if (n != 9 && n != 10) {
        LOG_PRINT("  [FAIL] tensor count=%zu 非 9/10（数据构造问题）", n);
        return false;
    }
    struct AclDtypeInfo {
        aclDataType dt;
        size_t bytes;
    };
    auto dtypeToAcl = [](const std::string &s, AclDtypeInfo &info) -> bool {
        if (s == "float64") {
            info = {ACL_DOUBLE, 8};
        } else if (s == "float32") {
            info = {ACL_FLOAT, 4};
        } else if (s == "float16") {
            info = {ACL_FLOAT16, 2};
        } else if (s == "bfloat16") {
            info = {ACL_BF16, 2};
        } else if (s == "uint8") {
            info = {ACL_UINT8, 1};
        } else if (s == "int64") {
            info = {ACL_INT64, 8};
        } else if (s == "int32") {
            info = {ACL_INT32, 4};
        } else {
            return false;
        }
        return true;
    };
    if (c.dtypes.size() != n) {
        LOG_PRINT("  [FAIL] dtypes count != tensors count（数据构造问题）");
        return false;
    }
    // 槽位布局：[0]grad [1]input [2]weight [3]targetMask [4]maskedTarget [5]logitsMax
    //           [6]sumExp ([7]softmax) [n-2]inputGradOut [n-1]weightGradOut
    DevBuf bufs[10] = {};
    std::vector<std::vector<uint8_t>> host(n);
    bool created = true;
    for (size_t slot = 0; slot < n && created; ++slot) {
        AclDtypeInfo info;
        if (!dtypeToAcl(c.dtypes[slot], info)) {
            LOG_PRINT("  [FAIL] 未知 dtype: %s（数据构造问题）", c.dtypes[slot].c_str());
            created = false;
            break;
        }
        int64_t numel = 1;
        for (int64_t d : c.shapes[slot]) {
            numel *= d;
        }
        const size_t bytes = static_cast<size_t>(numel) * info.bytes;
        if (bytes > 0) {
            host[slot].assign(bytes, 0x01U);  // 哑元填充（host 校验即返回，数据内容不参与计算）
        }
        created = CreateDevTensor(bytes > 0 ? host[slot].data() : nullptr, bytes, c.shapes[slot],
                                   info.dt, &bufs[slot]);
    }
    int64_t retCode = -1;
    if (created) {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        const bool hp = (n == 10);
        const aclTensor *sm = hp ? bufs[7].tensor : nullptr;
        // softmax 省略（n==9）时输出槽位前移一位
        DevBuf &ig = bufs[hp ? 8 : 7];
        DevBuf &wg = bufs[hp ? 9 : 8];
        const aclnnStatus st = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
            bufs[0].tensor, bufs[1].tensor, bufs[2].tensor, bufs[3].tensor, bufs[4].tensor,
            c.labelSmoothing, bufs[5].tensor, bufs[6].tensor, sm, ig.tensor, wg.tensor,
            &workspaceSize, &executor);
        retCode = static_cast<int64_t>(st);
    }
    for (auto &b : bufs) {
        DestroyDevBuf(&b);
    }
    const bool ok = (created && retCode == ACLNN_ERR_PARAM_INVALID_CODE);
    LOG_PRINT("  [%s] 错误码断言: 实际=%ld, 期望=%ld（161002 参数校验路径）", ok ? "PASS" : "FAIL",
              static_cast<long>(retCode), static_cast<long>(ACLNN_ERR_PARAM_INVALID_CODE));
    return ok;
}
#endif  // USE_MOCK_ACLNN

// ============================================================================
// [12] main
// ============================================================================

static void PrintUsage(const char *bin)
{
    LOG_PRINT("用法: %s [list | <case_id 子串过滤>...] [--csv [选项]]", bin);
    LOG_PRINT("  list                  仅列出注册用例（含来源标注；--csv 下列出 CSV 用例）");
    LOG_PRINT("  <case_id 子串过滤>     按子串过滤 case_id（锚定用例模式）");
    LOG_PRINT("  --csv                 CSV 驱动模式（TTK L0/L1/L2 全量：tests/st/testcases/*.csv）");
    LOG_PRINT("    --csv-dir <dir>       TTK CSV 目录（默认自 CWD 上溯查找 testcases/）");
    LOG_PRINT("    --shard k/N           分片执行第 k 片（0<=k<N；并行编排由 run.sh --csv 承担）");
    LOG_PRINT("  --results-jsonl <path> 用例级结果 JSONL 输出（case_id/status/route，机器可读）");
    LOG_PRINT("  --merge-jsonl <out.json> <frag1.jsonl> [frag2.jsonl ...]");
    LOG_PRINT("                        汇总 JSONL 片段为最终 results JSON（含 summary）");
}

int main(int argc, char *argv[])
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    LOG_PRINT("\n========================================");
    LOG_PRINT("fused_linear_cross_entropy_loss_grad ST 测试（C++ aclnn 黑盒）");
    LOG_PRINT("========================================");
#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock（CPU golden 自测 + 管线自检，无 NPU）");
    const char *kRoute = "st_cpp";
#else
    LOG_PRINT("模式: Real（NPU aclnn 两段式执行 + CPU golden 对拍）");
    const char *kRoute = "st_real";
#endif
    LOG_PRINT("迭代 1 范围: L0 基础用例 —— 高性能模式 fp16×int64 正常 shape + 边界");
    LOG_PRINT("          （BT=0 空 tensor / BT=1 / V=128 下界 / BT=13 位图尾块）");
    LOG_PRINT("迭代 2 范围: 省显存模式全链（SPC-BND -MS 变体 + 正常 shape MS + L0_004 原生 MS 形态）");
    LOG_PRINT("          + 4 组 dtype 组合（fp16/bf16 × int64/int32，两模式）+ 两模式数学等价");
    LOG_PRINT("迭代 3 范围: C++ 全量 —— boundary 15（大 BT=8192 两模式 + SPC-ERR-001~010 错误码）");
    LOG_PRINT("          + extreme 7（NaN 传播×3 / fp16 上溢 / 掩码极性×2 / 全零输出）");
    LOG_PRINT("          + 大 BT 精度（grad_weight 规约硬上限）+ SPC-ADD-002/004/006 + 确定性双跑");
    LOG_PRINT("CSV 驱动: TTK 用例表全量（run.sh --csv；L0/L1/L2 映射口径见源码 [13] 节注释）");

    std::vector<std::string> filters;
    bool listOnly = false;
    bool csvMode = false;
    int shardK = 0;
    int shardN = 1;
    std::string jsonlOut;
    std::string csvDir;
    std::string mergeOut;
    std::vector<std::string> mergeInputs;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "list" || arg == "--list") {
            listOnly = true;
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        } else if (arg == "--csv") {
            csvMode = true;
        } else if (arg == "--csv-dir" && i + 1 < argc) {
            csvDir = argv[++i];
        } else if (arg == "--shard" && i + 1 < argc) {
            const std::string shard = argv[++i];
            const size_t slash = shard.find('/');
            if (slash == std::string::npos) {
                LOG_PRINT("[FATAL] --shard 参数格式应为 k/N（如 0/16），收到: %s", shard.c_str());
                return 1;
            }
            shardK = std::atoi(shard.substr(0, slash).c_str());
            shardN = std::atoi(shard.substr(slash + 1).c_str());
            if (shardN <= 0 || shardK < 0 || shardK >= shardN) {
                LOG_PRINT("[FATAL] --shard k/N 非法: %s", shard.c_str());
                return 1;
            }
        } else if (arg == "--results-jsonl" && i + 1 < argc) {
            jsonlOut = argv[++i];
        } else if (arg == "--merge-jsonl" && i + 1 < argc) {
            mergeOut = argv[++i];
            for (int j = i + 1; j < argc; ++j) {
                mergeInputs.push_back(argv[j]);
            }
            i = argc;
            break;
        } else {
            filters.push_back(arg);
        }
    }

    // ---- JSONL 片段汇总模式（无 ACL 依赖，先于一切初始化）----
    if (!mergeOut.empty()) {
        if (mergeInputs.empty()) {
            LOG_PRINT("[FATAL] --merge-jsonl 需要至少一个片段文件参数");
            return 1;
        }
        return MergeJsonlFiles(mergeOut, mergeInputs);
    }

    // ---- 用例装载 ----
    const std::vector<CaseSpec> allCases = GetAllCases();
    std::vector<TtkCsvCase> csvCases;
    if (csvMode) {
        bool loadOk = false;
        csvCases = LoadAllTtkCases(ResolveCsvDir(csvDir), loadOk);
        if (!loadOk) {
            LOG_PRINT("[FATAL] TTK CSV 用例装载失败");
            return 1;
        }
        int nL0 = 0, nL1 = 0, nL2 = 0;
        for (const auto &c : csvCases) {
            if (c.level == "L0") {
                ++nL0;
            } else if (c.level == "L1") {
                ++nL1;
            } else {
                ++nL2;
            }
        }
        LOG_PRINT("CSV 用例装载: %zu 条（L0 %d / L1 %d / L2 %d），分片 %d/%d（本片 %zu 条）",
                  csvCases.size(), nL0, nL1, nL2, shardK, shardN,
                  [&]() {
                       size_t cnt = 0;
                       for (size_t k = 0; k < csvCases.size(); ++k) {
                           if (static_cast<int>(k % shardN) == shardK) {
                               ++cnt;
                           }
                       }
                       return cnt;
                   }());
        int badParse = 0;
        for (const auto &c : csvCases) {
            if (!c.parseError.empty()) {
                LOG_PRINT("[FAIL] CSV 行解析失败: %s | %s", c.caseId.c_str(), c.parseError.c_str());
                ++badParse;
            }
        }
        if (badParse > 0) {
            LOG_PRINT("[FATAL] CSV 存在 %d 条不可解析行（数据构造问题，先修复再执行）", badParse);
            return 1;
        }
    }

    if (listOnly) {
        if (!csvMode) {
            LOG_PRINT("\n注册锚定用例（%zu 条）：", allCases.size());
            for (const auto &c : allCases) {
                LOG_PRINT("  %-20s | %-8s | %-10s | BT=%-5ld V=%-5ld H=%-5ld | %s | %s",
                          c.caseId.c_str(), ModeTag(c.mode).c_str(),
                          c.inDtype == InDtype::BF16 ? "bf16" :
                          (c.inDtype == InDtype::FP16 ? "fp16" : "fp32"),
                          static_cast<long>(c.BT), static_cast<long>(c.V), static_cast<long>(c.H),
                          CheckTag(c.check).c_str(), c.source.c_str());
            }
        } else {
            LOG_PRINT("\nCSV 驱动用例（%zu 条）：", csvCases.size());
            for (size_t k = 0; k < csvCases.size(); ++k) {
                const auto &c = csvCases[k];
                if (static_cast<int>(k % shardN) != shardK) {
                    continue;
                }
                LOG_PRINT("  %-70s | %s | %s | %s", c.caseId.c_str(), c.level.c_str(),
                          c.shapes.size() == 10 ? "highPerf" : "memSave", c.source.c_str());
            }
        }
        return 0;
    }

    // ---- golden 自测（Mock/Real 均执行）----
    RunGoldenSelfTests();
    if (g_selfFail != 0) {
        LOG_PRINT("[FATAL] Golden 自测失败 %d 项，终止用例执行", g_selfFail);
        return 1;
    }

    // ---- 用例执行 ----
    int passed = 0;
    int failed = 0;
    std::vector<CaseResultRec> recs;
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

    if (csvMode) {
        LOG_PRINT("\n========================================");
        LOG_PRINT("执行 CSV 驱动用例（TTK 全量 %zu 条中本片 %zu 条）", csvCases.size(),
                  [&]() {
                       size_t cnt = 0;
                       for (size_t k = 0; k < csvCases.size(); ++k) {
                           if (static_cast<int>(k % shardN) == shardK) {
                               ++cnt;
                           }
                       }
                       return cnt;
                   }());
        LOG_PRINT("========================================");
        for (size_t k = 0; k < csvCases.size(); ++k) {
            if (static_cast<int>(k % shardN) != shardK) {
                continue;
            }
            const TtkCsvCase &c = csvCases[k];
            bool ok = false;
            std::string status;
            if (c.level == "L2") {
#ifdef USE_MOCK_ACLNN
                LOG_PRINT("\n[Mock-CSV/L2] %s | 来源=%s", c.caseId.c_str(), c.source.c_str());
                LOG_PRINT("  [SKIP] 参数校验报错用例需真实算子（NPU 执行阶段断言 161002）");
                ok = true;
                status = "skipped";
#else
                ok = RunCsvL2Real(c, stream);
                status = ok ? "passed" : "failed";
#endif
            } else {
                CaseSpec spec;
                std::string mapErr;
                if (!TtkToCaseSpec(c, spec, mapErr)) {
                    // 数据构造问题分流：如实记录为 failed（不可执行的行——TTK 违反自身约束）
                    LOG_PRINT("\n[FAIL] %s | TTK->CaseSpec 映射失败: %s", c.caseId.c_str(),
                              mapErr.c_str());
                    ok = false;
                } else {
#ifdef USE_MOCK_ACLNN
                    ok = RunCaseMock(spec);
#else
                    ok = RunCaseReal(spec, stream);
#endif
                }
                status = ok ? "passed" : "failed";
            }
            LOG_PRINT("CSV_CASE | %s | level=%s | %s | route=%s", c.caseId.c_str(), c.level.c_str(),
                      status.c_str(), kRoute);
            recs.push_back({c.caseId, status, kRoute, c.level});
            if (ok) {
                ++passed;
            } else {
                ++failed;
            }
        }
    } else {
        LOG_PRINT("\n========================================");
        LOG_PRINT("执行锚定用例（迭代 1+2+3 累计：%zu 条注册）", allCases.size());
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
            recs.push_back({c.caseId, ok ? "passed" : "failed", kRoute, ""});
            if (ok) {
                ++passed;
            } else {
                ++failed;
            }
        }
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    // ---- JSONL 结果落盘（case_id 级机器可读证据）----
    if (!jsonlOut.empty()) {
        WriteResultsJsonl(jsonlOut, recs);
        LOG_PRINT("JSONL 结果已写入: %s（%zu 条）", jsonlOut.c_str(), recs.size());
    }

    // ---- 测试报告 ----
    LOG_PRINT("\n========================================");
    LOG_PRINT("测试报告%s", csvMode ? "（CSV 驱动模式）" : "（锚定用例模式）");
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
