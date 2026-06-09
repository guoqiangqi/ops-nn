/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file lamb_apply_optimizer_assign_kernel.h
 * \brief LambApplyOptimizerAssignKernel<T, RANK> — broadcast 类合约 Kernel 类
 *        （A5 / Ascend 950PR / arch35 / DAV_3510）
 *
 * 算子：LambApplyOptimizerAssign — LAMB 优化器单步 broadcast 算子
 *   - 12 输入：grad, inputv, inputm, input_param (4 路 F 主张量) +
 *              8 路 scalar (beta_1, beta_2, one_minus_beta_1, one_minus_beta_2,
 *                          epsilon, steps, do_use_weight, weight_decay_rate)
 *   - 3 输出：update, v_out, m_out
 *
 * 计算公式（与 design/01-semantics.md §1 + design/02-physical.md §C 一致）：
 *   square_grad   = grad * grad
 *   next_v        = beta_2 * inputv + one_minus_beta_2 * square_grad        → v_out
 *   next_m        = beta_1 * inputm + one_minus_beta_1 * grad               → m_out
 *   beta1_corr    = 1 - exp(steps * log(beta_1))                           (S 类)
 *   beta2_corr    = 1 - exp(steps * log(beta_2))                           (S 类)
 *   nv_unbiased   = next_v / beta2_corr
 *   nm_unbiased   = next_m / beta1_corr
 *   m_div_term    = nm_unbiased / (sqrt(nv_unbiased) + epsilon)            (VF6)
 *   wd_scalar     = do_use_weight * weight_decay_rate                       (S 类)
 *   update        = m_div_term + wd_scalar * input_param                    → update
 *
 * 设计依据（不可协商，所有数字来自前序阶段已锁定产物）：
 *   - design/01-semantics.md ：12 入 / 3 出；DAG N1..N23；L=4
 *   - design/02-physical.md  ：P_fp32=4 / P_fp16=6；3 处 MulAddDst (VF1/VF2/VF7) +
 *                              3 个自定义 VF (OneMinusBetaStepsVF/SqrtAddEpsVF或RsqrtCoreDivVF/可选)
 *                              14 micro-step opt 计算流
 *   - design/03-budget.md    ：per_buf_bytes=62848(fp32)/41888(fp16)；
 *                              per_buf_elems=15680(fp32)/10432(fp16) safe；
 *                              4F+8S slot 池
 *   - design/04-tiling.md    ：模板分档 RANK ∈ {4, 8} + Tiling 函数（PadAndSqueeze /
 *                              FindSplitAxis / MultiCoreSplit / PrecomputeInputStrides）
 *
 * dtype 路径（Phase 1 §1.1.4 冻结，bf16 禁用）：
 *   - fp32        ：直接走 fp32 主路径，无 Cast；P=4，4 块 F slot + 8 块 S slot
 *   - fp16        ：入侧 Cast 升 fp32（独立 F_castin slot）→ 全链 fp32 →
 *                  出侧 Cast 降回 fp16（独立 F_castout slot）；P=6
 *
 * EventID 风格（trap-001）：**风格 A（串行）**
 *   - 整 Kernel 串行编排 CopyIn → Wait → Compute → Wait → CopyOut
 *   - 同硬件事件类型只取 1 个共享 FetchEventID（4 个总：MTE2_V / V_MTE2 / V_MTE3 / MTE3_MTE2）
 *   - V_MTE2 反向同步：F slot 在 14 micro-step 内多次复用，每次 CopyIn 覆写一个 slot 前
 *     都插 V→MTE2 反向同步对（详见 design/05-hold-law.md 三态表）
 *
 * NDDMA broadcast（trap-002 / H3）：N_IN=12 路全走 MultiCopyParams
 *   - 主张量 (4 F)：行主序 strides，loopSize 来自 normalized shape
 *   - scalar (8 路)：所有维 stride=0 → 硬件随路 broadcast；loopSrcStride=0
 *   - 禁 GetValue+Muls / DataCopyPad+Duplicate / TilingData scalar 三种 quick path
 *
 * GM 偏移单位（trap-014 / H9）：CalcInputOffset / CalcOutputOffset 返回**元素**偏移；
 *   gmIn_[i][off] 直接 element-indexing，**不**乘 sizeof(T)。NDDMA 维度翻转：
 *   nd = RANK - 1 - d（NDDMA[0] = 最内维 vs Tiling[RANK-1] = 最内维）。
 *
 * H10 RegBase VF：3 个核心融合（OneMinusBetaStepsVF / SqrtAddEpsVF / RsqrtCoreDivVF）
 *   均 __simd_vf__ + asc_vf_call；3 个 MulAddDst (VF1/VF2/VF7) 走 references/07 §3 基础
 *   API 表内直用（design/02 §B.1 §B.3 明确许可）。
 */
#pragma once
#include "kernel_operator.h"
#include "lamb_apply_optimizer_assign_tiling_struct.h"

// ============================================================
// [Phase 7c-mpu] Stage 隔离编译开关（默认关闭，发布前删除）
//   未定义 → 走完整 ProcessFP32 路径；
//   定义 LAMB_STAGE_ISO_LEVEL = 1 → 仅 Stage1 (NDDMA load grad + CopyOut grad→3 outputs)
//   定义 LAMB_STAGE_ISO_LEVEL = 2 → Stage1+2 (NDDMA load 12 路 + CopyOut grad→3 outputs)
// ============================================================
// #define LAMB_STAGE_ISO_LEVEL 5   // [Phase 7c-mpu-debug] 调试用，发布前删除整段
// #define LAMB_DEBUG_DUMP_STEP6 1   // [Phase 7c-精度调试] Step6 后立即 CopyOut F[2] → m_out
// #define LAMB_DEBUG_DUMP_AT_STAGE 7   // [Phase 7c-精度调试] N: 在 Step N 后 CopyOut F[2]（N=6..12）— BUG 已定位并修复（VF slot 索引未加 NUM_F_FP16）

// 全文件作用域 using：让 SetFlag<HardEvent::...> / WaitFlag<HardEvent::...> 直接命中
// H14 / trap-015：禁 AscendC:: 前缀冗余声明
using namespace AscendC;

// ============================================================
// Kernel 侧辅助函数（int64_t* 接口；device 端无 std::vector，trap-008）
// 与 host 端 op_host/arch35/lamb_apply_optimizer_assign_tiling_arch35.h 同款 inline，
// 签名一致便于交叉验证
// ============================================================

// GetCoreRange：本核处理的 [start, end) tile 区间
//   tiling 端 MultiCoreSplit 约定：前 cores_tail 个核多 1 tile，其余拿 tiles_main 个
__aicore__ inline void LambGetCoreRange(
    int64_t core_id, int64_t tiles_main, int64_t cores_tail,
    int64_t& start, int64_t& end)
{
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end   = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) +
                (core_id - cores_tail) * tiles_main;
        end   = start + tiles_main;
    }
}

// GetUBSplitRange：本 tile 沿切分轴的实际元素数（主块 a_i 或尾块 a_i_tail）
__aicore__ inline int64_t LambGetUBSplitRange(
    int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

// FlatToEffectiveCoord：flat ∈ [0, total_tiles) → eff_coord[RANK]
//   a_o 是 flatten 的最内维；切分轴 coord 用元素起始下标 = a_o_off × a_i；
//   内侧轴起始坐标全为 0（按整体搬入）
__aicore__ inline void LambFlatToEffectiveCoord(
    int64_t flat, const int64_t* max_bro_shape, int64_t rank,
    int64_t split_axis, int64_t a_i, int64_t a_o, int64_t* eff_coord)
{
    for (int64_t d = 0; d < rank; d++) eff_coord[d] = 0;
    int64_t a_o_off = (a_o == 0) ? 0 : flat % a_o;
    int64_t outer   = (a_o == 0) ? 0 : flat / a_o;
    for (int64_t d = split_axis - 1; d >= 0; d--) {
        eff_coord[d] = outer % max_bro_shape[d];
        outer       /= max_bro_shape[d];
    }
    eff_coord[split_axis] = a_o_off * a_i;
}

// CalcInputOffset / CalcOutputOffset：返回**元素**偏移（trap-014 单位一致性）
//   广播轴在 PrecomputeInputStrides 阶段已置 stride=0
__aicore__ inline int64_t LambCalcInputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++) offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t LambCalcOutputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++) offset += eff_coord[d] * strides[d];
    return offset;
}

// CalcOutputTransferCount：本 tile 输出 GM 搬出元素数
//   切分轴 normal_shape=1（不该出现于 output：lamb 三 output shape 同 max_bro_shape）
//   只搬 1 份；否则搬 a_i_seg；内侧各轴整体搬出（乘 normal_shape）
__aicore__ inline int64_t LambCalcOutputTransferCount(
    const int64_t* normal_shape, int64_t rank, int64_t split_axis, int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++) inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

// ============================================================
// VF 函数前向声明（实现在文件末尾）
//   3 个自定义 VF（VF4/VF5/VF6 in design §B.1），全部以 <float> 实例化
//   （计算永远 fp32，Phase 1 §1.1.4 冻结）
//
//   VF1/VF2/VF7（design/02 §B.1 §B.2.4）走 AscendC::MulAddDst 直用，
//   不需要自定义 VF（design §B.3 明确许可）
// ============================================================

// VF-A：OneMinusBetaStepsVF<T>     dst = 1 - exp(steps · log(beta))   (S 类，4 步链)
//   覆盖 N8/N12 (log) + N9/N13 (mul) + N10/N14 (exp) + N11/N15 (1 - x)
template <typename T>
__simd_vf__ inline void OneMinusBetaStepsVF(
    __ubuf__ T* dstAddr, __ubuf__ T* stepsAddr, __ubuf__ T* betaAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF-B：SqrtAddEpsVF<T>            dst = sqrt(src) + eps              (2 步链)
//   覆盖 N18 (sqrt) + N19 (add eps)；备用回退路径（design §B.1 二选一备用）
template <typename T>
__simd_vf__ inline void SqrtAddEpsVF(
    __ubuf__ T* dstAddr, __ubuf__ T* srcAddr, __ubuf__ T* epsAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF-C：RsqrtCoreDivVF<T>          dst = src0 / (sqrt(src1) + eps)    (3 步链)
//   覆盖 N18 + N19 + N20；Phase 5 默认选 VF6（命中 P=4 下界）
template <typename T>
__simd_vf__ inline void RsqrtCoreDivVF(
    __ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
    __ubuf__ T* epsAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// ============================================================
// LambApplyOptimizerAssignKernel — broadcast 12 入 3 出
//   模板参数：
//     T   ：输入 dtype（fp32 / fp16；bf16 已禁用，design §1.1.4 冻结）
//     RANK：实际 rank 上限（4 / 8 两档，由 TilingKey 编译期分发）
//   编译期常量：
//     ND       = min(RANK, 5)  —— NDDMA 维度上限（CANN API MultiCopyParams dim ≤ 5）
//     NEED_CAST = (sizeof(T) == 2)：入出两侧 Cast 升降精度（路径 A）
//   UB 槽位分配（fp32 路径 P=4，4 块 F slot + 8 块 S slot；
//                fp16 路径 P=6，额外 2 块 F_castin / F_castout）：
//     fp32 (P=4)：
//       slot_F[0..3]：F 类 TBuf，63360 B（设计 §5.5 修正为 62848 B 实际落地）
//       slot_S[0..7]：S 类 TBuf，256 B（NDDMA replicate broadcast）
//     fp16 (P=6)：
//       slot_F[0..5]：F 类 TBuf，41888 B（F[0..3] 主路 + F[4]=castin + F[5]=castout）
//       slot_S[0..7]：S 类 TBuf，256 B
//
// F slot 跨步语义（与 design/05-hold-law.md 三态表对齐；详见末尾 hold-law 文档）：
//   slot_F[0]：grad → nv_unbiased(Step8) → m_div_term(Step10/VF6 dst) → update(Step12/VF7 dst)
//   slot_F[1]：inputv → inputm(Step5) → nm_unbiased(Step9) → input_param(Step11)
//   slot_F[2]：square_grad(Step3) → nm_part_a(Step6) → next_m(Step6/VF2 dst) → CopyOut(m_out)
//   slot_F[3]：nv_part_a(Step3) → next_v(Step4/VF1 dst) → CopyOut(v_out)
//   slot_F[4]（fp16 only）：F_castin（input Cast half→float）
//   slot_F[5]（fp16 only）：F_castout（output Cast float→half）
//
// S slot 语义（NDDMA replicate broadcast）：
//   slot_S[0]：beta_2 / steps / epsilon / do_use_weight 复用池
//   slot_S[1]：one_minus_beta_2 / weight_decay_rate 复用池
//   slot_S[2]：beta_1 → beta1_corr
//   slot_S[3]：one_minus_beta_1
//   slot_S[4]：beta2_corr
//   slot_S[5]：wd_scalar (do_use_weight × weight_decay_rate)
//   slot_S[6]：备用 / VF4 输入临时
//   slot_S[7]：备用
// ============================================================
template <typename T, int64_t RANK>
class LambApplyOptimizerAssignKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    // dtype 编译期分支（与 xlogy 同款判定）
    //   sizeof(T) == 2 → fp16，需 Cast 升 fp32
    //   sizeof(T) == 4 且非整型 → fp32，无 Cast
    static constexpr bool IS_HALF      = (sizeof(T) == 2);
    static constexpr bool NEED_CAST    = IS_HALF;

    // 【Phase 8 trap-022 修复】fp16 路径引入独立 Cast dst TBuf 槽，
    //   仿参考算子 lamb_apply_weight_assign 的 Phase 7D 修复模式。
    //
    // F slot 布局（fp16）：
    //   [0..3]  main half src   (grad/inputv/inputm/input_param)   — F_SLOT_0..3
    //   [4..7]  fp32 castin dst (Cast(half→float) dst, dst≠src TBuf)
    //   [8..10] half castout dst (Cast(float→half) dst for 3 outputs)
    //   总数 = 4 + 4 + 3 = 11
    //
    // S slot 布局（fp16）：
    //   [0..7]  main half src   (8 路 scalar)
    //   [8..15] fp32 castin dst (Cast(half→float) dst)
    //   总数 = 8 + 8 = 16
    //
    // fp32 路径无 Cast，只用 F[0..3] + S[0..7]（仍以最大 NUM_F_FP16/NUM_S_FP16 编译期分配）。
    //
    // 槽位索引规约（GetBufFloat/GetBufT helper 的分界）：
    //   slot < NUM_F_FP16 → buf_F_[slot]
    //   slot ≥ NUM_F_FP16 → buf_S_[slot - NUM_F_FP16]
    // NUM_F_FP16 既是 fp16 路径 F TBuf 总数，也是「调用端 slot 索引」中 F/S 的分界点；
    // 因此所有调用端的 `S_SLOT_X + NUM_F_FP16` 写法自动随 NUM_F_FP16 变化而正确。
    static constexpr int  NUM_F_FP32        = kPhysNodesFp32;       // = 4
    static constexpr int  NUM_F_FP16        = kNumFFp16Total;       // = 11 (4+4+3)
    static constexpr int  NUM_S_FP16        = kNumSFp16Total;       // = 16 (8+8)
    static constexpr int  NUM_F             = NEED_CAST ? NUM_F_FP16 : NUM_F_FP32;
    static constexpr int  NUM_S             = NEED_CAST ? NUM_S_FP16 : 8;

    // S slot 字节数（NDDMA replicate broadcast 一次性填满 a_i × inner 元素，
    // 但 scalar 在 broadcast 后充满 per_buf_elems_safe；为统一管理用 per_buf_bytes 同尺寸）
    // —— 实际 NDDMA replicate 把 1 元素 broadcast 到 tile 大小，每元素填满 slot
    // —— 为简化，S slot 与 F slot 同尺寸（per_buf_bytes），design §5.5 8×256=2048 B 已扣除
    // 注：本实现统一所有 slot 使用 td_->per_buf_bytes（fp32=62848 / fp16=41888），
    //     scalar slot 略浪费但简化调度

    TPipe pipe_;
    const LambApplyOptimizerAssignTilingData<RANK>* td_;
    GlobalTensor<T> gmIn_[kMaxInputSlots];   // 12 路 input（H13 禁魔数）
    GlobalTensor<T> gmOut_[kMaxOutputSlots]; // 3 路 output（H13）

    // F slot：fp32 路径 4 块；fp16 路径 11 块（4 main half + 4 castin fp32 + 3 castout half）
    TBuf<TPosition::VECCALC> buf_F_[NUM_F_FP16];   // 编译期最大尺寸 11，fp32 路径只用前 4 块
    // S slot：fp32 路径 8 块；fp16 路径 16 块（8 main half + 8 castin fp32）
    TBuf<TPosition::VECCALC> buf_S_[NUM_S_FP16];   // 编译期最大尺寸 16，fp32 路径只用前 8 块

    // NDDMA 静态参数：N_IN=12 路独立（trap-002 强制；H3：scalar 也走 NDDMA）
    MultiCopyParams<T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaOuterIters_[kMaxInputSlots];  // RANK > 5 时外层折叠次数
    int64_t nddma_dims_;                        // 实际填的 NDDMA 维度数

    // F slot 语义常量（与 design/05-hold-law.md 三态表一致；非魔数）
    //   fp32 路径只用 F_SLOT_0..3。
    //   fp16 路径用 F_SLOT_0..3 作 half 输入中转，F_CASTIN_0..3 持 fp32 数据流，
    //   F_CASTOUT_UPDATE/V/M 作 3 路输出 half 暂存（dst≠src TBuf，trap-022）。
    //
    // fp16 计算流（参考 ProcessFP32 骨架，但 F 数据流改走 F_CASTIN_*）：
    //   F_CASTIN_0 ：grad_fp32 → nv_unbiased → m_div_term → update_fp32
    //   F_CASTIN_1 ：inputv_fp32 → inputm_fp32(覆写) → nm_unbiased → input_param_fp32
    //   F_CASTIN_2 ：square_grad → nm_part_a → next_m_fp32
    //   F_CASTIN_3 ：nv_part_a → next_v_fp32
    //   F_CASTOUT_UPDATE/V/M：3 路 output half Cast dst（CopyOut 源）
    static constexpr int F_SLOT_0          = 0;   // grad (half, fp16 only) / grad → ... → update (fp32)
    static constexpr int F_SLOT_1          = 1;   // inputv → ...
    static constexpr int F_SLOT_2          = 2;   // square_grad → next_m
    static constexpr int F_SLOT_3          = 3;   // nv_part_a → next_v
    static constexpr int F_CASTIN_0        = 4;   // fp16 only：grad fp32 dst
    static constexpr int F_CASTIN_1        = 5;   // fp16 only：inputv/inputm/input_param fp32 dst（视图复用）
    static constexpr int F_CASTIN_2        = 6;   // fp16 only：inputm fp32 dst（Step5）；后续 next_m fp32
    static constexpr int F_CASTIN_3        = 7;   // fp16 only：input_param fp32 dst（Step11）
    static constexpr int F_CASTOUT_UPDATE  = 8;   // fp16 only：update half dst（CopyOut 源）
    static constexpr int F_CASTOUT_V       = 9;   // fp16 only：v_out half dst
    static constexpr int F_CASTOUT_M       = 10;  // fp16 only：m_out half dst

    // S slot 语义常量（fp32 路径用 0..7；fp16 路径 0..7 为 half src，8..15 为 fp32 castin dst）
    static constexpr int S_SLOT_0   = 0;   // beta_2 / steps / epsilon / do_use_weight 复用池
    static constexpr int S_SLOT_1   = 1;   // one_minus_beta_2 / weight_decay_rate 复用池
    static constexpr int S_SLOT_2   = 2;   // beta_1 → beta1_corr
    static constexpr int S_SLOT_3   = 3;   // one_minus_beta_1
    static constexpr int S_SLOT_4   = 4;   // beta2_corr
    static constexpr int S_SLOT_5   = 5;   // wd_scalar
    static constexpr int S_SLOT_6   = 6;   // 备用 / Step7 重读 beta_2
    static constexpr int S_SLOT_7   = 7;   // 备用
    // 【Phase 8 trap-022 修复】fp16 only：scalar fp32 castin dst（独立 TBuf）
    //   8 路 scalar 的 fp32 dst 与 half src 一一对应：
    //     S_SLOT_0 (half src) → S_CASTIN_0 (fp32 dst)
    //     ...
    //     S_SLOT_7 (half src) → S_CASTIN_7 (fp32 dst)
    static constexpr int S_CASTIN_0 = 8;
    static constexpr int S_CASTIN_1 = 9;
    static constexpr int S_CASTIN_2 = 10;
    static constexpr int S_CASTIN_3 = 11;
    static constexpr int S_CASTIN_4 = 12;
    static constexpr int S_CASTIN_5 = 13;
    static constexpr int S_CASTIN_6 = 14;
    static constexpr int S_CASTIN_7 = 15;

    // Input 通道索引（与 OpDef 顺序对齐）
    //   主张量：grad/inputv/inputm/input_param = 0..3
    //   8 路 scalar：beta_1, beta_2, one_minus_beta_1, one_minus_beta_2,
    //                epsilon, steps, do_use_weight, weight_decay_rate = 4..11
    static constexpr int IN_GRAD              = 0;
    static constexpr int IN_INPUTV            = 1;
    static constexpr int IN_INPUTM            = 2;
    static constexpr int IN_INPUT_PARAM       = 3;
    // OpDef Input 顺序（lamb_apply_optimizer_assign_def.cpp 第 55-67 行）：
    //   4=beta_1, 5=one_minus_beta_1, 6=beta_2, 7=one_minus_beta_2
    // [Phase 7c-mpu-fix-1] 原 IN_BETA_2=5/IN_OM_BETA_1=6 与 def 顺序错位 → next_v 偏差 0.9
    static constexpr int IN_BETA_1            = 4;
    static constexpr int IN_OM_BETA_1         = 5;   // one_minus_beta_1
    static constexpr int IN_BETA_2            = 6;
    static constexpr int IN_OM_BETA_2         = 7;   // one_minus_beta_2
    static constexpr int IN_EPSILON           = 8;
    static constexpr int IN_STEPS             = 9;
    static constexpr int IN_DO_USE_WEIGHT     = 10;
    static constexpr int IN_WEIGHT_DECAY_RATE = 11;

    // Output 通道索引
    //   output0 = update, output1 = v_out, output2 = m_out
    static constexpr int OUT_UPDATE = 0;
    static constexpr int OUT_V_OUT  = 1;
    static constexpr int OUT_M_OUT  = 2;

public:
    // ============================================================
    // Init：注册 GM 通道 + 初始化 UB buffer + 预算 NDDMA 静态参数
    //   - SetGlobalBuffer 标准模式（H8 豁免：跨地址 cast 仅在 SetGlobalBuffer 内合法）
    //   - per_buf_bytes 来自 TilingData（host 端已 32B 对齐，design §5.5）
    //   - NDDMA 静态预算：切分轴 loopSize 占位 0（trap-002，运行时 CopyInOne 内更新）；
    //     非切分轴 loopSize = max_bro_shape[d]；loopSrcStride 直接传 input_strides
    //     （8 路 scalar 全 0 stride，硬件随路 broadcast；trap-014 NDDMA nd = RANK-1-d）
    // ============================================================
    __aicore__ inline void Init(
        GM_ADDR* inputs, GM_ADDR* outputs,
        const LambApplyOptimizerAssignTilingData<RANK>* td)
    {
        td_ = td;
        // SetGlobalBuffer 标准模式（H8 豁免跨地址 cast）
        for (int i = 0; i < kMaxInputSlots; i++) {
            gmIn_[i].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputs[i]));
        }
        for (int i = 0; i < kMaxOutputSlots; i++) {
            gmOut_[i].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputs[i]));
        }
        // F slot 分配：fp32 路径分配 4 块；fp16 路径分配 6 块（NUM_F = NUM_F_FP16）
        for (int i = 0; i < NUM_F; i++) {
            pipe_.InitBuffer(buf_F_[i], td_->per_buf_bytes);
        }
        // S slot 分配：8 块，与 F slot 同 per_buf_bytes（简化调度；design §5.5 已扣 2048 B）
        // 注：实际 scalar broadcast 只占 1 元素，但 NDDMA replicate 后充满 tile，需同 F 尺寸
        for (int i = 0; i < NUM_S; i++) {
            pipe_.InitBuffer(buf_S_[i], td_->per_buf_bytes);
        }

        // 预算 N_IN=12 路 NDDMA 静态参数（trap-002：类成员，非栈变量）
        const int64_t* dstShape = td_->max_bro_shape;
        const int64_t  k = td_->split.axis;
        // NDDMA 覆盖 split 轴及内侧 dim，最多 ND（≤5）维
        nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;

        for (int inp = 0; inp < kMaxInputSlots; inp++) {
            int64_t inner = 1;
            int64_t nd    = 0;
            // 内层：从 RANK-1（最内维）扫到 k（切分轴），最多 ND 维
            // nd = RANK - 1 - d 的维度翻转（trap-014）：
            //   - Tiling/strides 序列 [0..RANK-1]：最外维 ↔ 最内维
            //   - NDDMA loopInfo  序列 [0..ND-1]  ：最内维 ↔ 较外维
            for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
                // 切分轴 loopSize 占位 0（运行时 CopyInOne 内用 a_i_seg 覆盖）
                nddmaParams_[inp].loopInfo.loopSize[nd]      =
                    (d == k) ? 0 : dstShape[d];
                // loopSrcStride 元素单位（8 路 scalar 全 0 → 硬件随路 broadcast）
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] =
                    td_->input_strides[inp][d];
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd]    = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd]    = 0;
                // inner 累乘：切分轴用 a_i 占位（运行时 CopyInOne 用 a_i_seg 重算）
                inner *= (d == k) ? td_->split.a_i : dstShape[d];
                nd++;
            }
            // 余下维度（NDDMA 实际未用到）补 1（NDDMA dim 上限 = ND，必须填满）
            for (; nd < ND; nd++) {
                nddmaParams_[inp].loopInfo.loopSize[nd]      = 1;
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd]    = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd]    = 0;
            }
            // RANK > 5 时：外层折叠次数（split 轴 + 内侧若干维之外的所有维数乘积）
            // CANN MultiCopyParams dim ≤ 5 硬限制（trap-002）
            nddmaOuterIters_[inp] = 1;
            for (int64_t d = k; d < RANK - nddma_dims_; d++) {
                nddmaOuterIters_[inp] *= (d == k) ? td_->split.a_i : dstShape[d];
            }
        }
    }

    // ============================================================
    // Process：主循环（每核 [start, end) flat tile）
    //   - EventID 风格 A（trap-001）：4 个共享 ID，整 Kernel 串行
    //   - 跨迭代环形 barrier MTE3→MTE2（首/末轮跳过）
    //   - dtype 编译期分发：fp32 / fp16 各走独立 ProcessOne 分支（同套 VF 内核）
    //   - V_MTE2 反向同步：F slot 在 14 micro-step 内多次复用
    //     （详见 ProcessFP32 / ProcessHalfCast 同步注释 + design/05-hold-law.md）
    // ============================================================
    __aicore__ inline void Process()
    {
        // EventID 分配（风格 A：同硬件事件类型 1 个共享 ID 即可）
        int32_t evMTE2toV    = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        int32_t evVtoMTE2    = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        int32_t evVtoMTE3    = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        int32_t evMTE3toMTE2 = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

        int64_t start, end;
        LambGetCoreRange(GetBlockIdx(),
                         td_->multicore.tiles_main,
                         td_->multicore.cores_tail,
                         start, end);

        // inner_count = 切分轴内侧所有维元素数（一次 VF 调用的 count 因子）
        int64_t inner_count = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++) {
            inner_count *= td_->max_bro_shape[d];
        }

        int64_t coord[8] = {};  // 栈上定长（RANK ≤ 8，trap-008 device 端无 STL）

        for (int64_t flat = start; flat < end; flat++) {
            int64_t a_i_seg = LambGetUBSplitRange(
                flat % td_->split.a_o, td_->split.a_o,
                td_->split.a_i, td_->split.a_i_tail);
            int64_t count = a_i_seg * inner_count;
            LambFlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                                     td_->split.axis, td_->split.a_i,
                                     td_->split.a_o, coord);

            // 跨迭代环形 barrier（MTE3→MTE2）：上轮 CopyOut 已搬走输出，本轮 CopyIn
            // 才允许覆写共享 slot（首轮跳过）
            if (flat != start) {
                WaitFlag<HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            }

            // dtype 编译期分发（H10：3 个自定义 VF 走 asc_vf_call；3 处 MulAddDst 直用）
            if constexpr (NEED_CAST) {
                ProcessHalfCast(coord, a_i_seg, static_cast<int32_t>(count),
                                evMTE2toV, evVtoMTE2, evVtoMTE3);
            } else {
                ProcessFP32(coord, a_i_seg, static_cast<int32_t>(count),
                            evMTE2toV, evVtoMTE2, evVtoMTE3);
            }

            // 末轮跳过：避免下一轮 Wait 找不到对应 Set
            if (flat != end - 1) {
                SetFlag<HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            }
        }
    }

private:
    // ============================================================
    // ProcessFP32：fp32 主路径（P=4，与 design/02 §C 14 micro-step opt 计算流逐行对齐）
    //
    // 三态表（精简版，完整版见 design/05-hold-law.md §3）：
    //   Step1  CopyIn grad      → F[0]                              alive={F0}
    //          CopyIn inputv    → F[1]                              alive={F0,F1}
    //   Step2  CopyIn beta_2    → S[0]                              alive={F0,F1,S0}
    //          CopyIn omβ2      → S[1]                              alive={F0,F1,S0,S1}
    //   Step3  Mul F[2] ← F[0] × F[0]      // square_grad           alive={F0,F1,F2,...}
    //          Mul F[3] ← S[0] × F[1]      // nv_part_a = β2·inputv
    //   Step4  MulAddDst F[3] ← F[2], S[1]    // VF1: next_v 落 F[3]
    //   Step5  CopyIn inputm    → F[1]      // (V→MTE2 反向 over F[1])
    //          CopyIn beta_1    → S[2]
    //          CopyIn omβ1      → S[3]
    //   Step6  Mul F[2] ← S[2] × F[1]      // nm_part_a = β1·inputm（覆写 F[2] square_grad）
    //          MulAddDst F[2] ← F[0], S[3]  // VF2: next_m 落 F[2]
    //                                       // grad(F[0]) 出度=3 在此完成最后消费
    //   Step7  CopyIn steps     → S[0]      // (V→MTE2 反向 over S[0])
    //          asc_vf_call<OneMinusBetaStepsVF<float>>(S[2], S[0], S[2])
    //            // β1_corr 落 S[2] in-place 覆写 β_1
    //          asc_vf_call<OneMinusBetaStepsVF<float>>(S[4], S[0], β2 from S?)
    //            // 注：β_2 已在 S[0]?? 实际 S[0] 被 steps 覆写——需要重读 β2
    //            // 简化：S[4] 由独立 CopyIn beta_2 → S[6] + VF4 算出
    //   Step8  Div F[0] ← F[3] / S[4]       // nv_unbiased = next_v / β2_corr（覆写 F[0]=grad）
    //   Step9  Div F[1] ← F[2] / S[2]       // nm_unbiased = next_m / β1_corr（覆写 F[1]=inputm）
    //                                       // 此时 alive={F0=nv_u, F1=nm_u, F2=next_m, F3=next_v}, P=4
    //   Step10 CopyIn epsilon   → S[0]      // (V→MTE2 反向 over S[0])
    //          asc_vf_call<RsqrtCoreDivVF<float>>(F[0], F[1], F[0], S[0])
    //            // VF6: m_div_term = nm_u / (sqrt(nv_u) + eps) → F[0] 覆写 nv_unbiased
    //   Step11 CopyIn input_param → F[1]    // (V→MTE2 反向 over F[1])
    //          CopyIn do_use_weight → S[0]
    //          CopyIn weight_decay_rate → S[1]
    //          Mul S[5] ← S[0] × S[1]       // wd_scalar
    //   Step12 MulAddDst F[0] ← F[1], S[5]  // VF7: update = m_div_term + wd_scalar·input_param
    //   Step13 CopyOut F[0] → output0 (update)
    //          CopyOut F[3] → output1 (v_out)
    //          CopyOut F[2] → output2 (m_out)
    //
    // 持有法则：每个"× → ✓"覆写点都对应一次 V→MTE2 反向同步对（Set 在 V 读末，Wait 在
    // 下一次 MTE2 写前），具体配对位置见 design/05-hold-law.md §4 同步推导表
    // ============================================================
    __aicore__ inline void ProcessFP32(
        const int64_t* coord, int64_t a_i_seg, int32_t count,
        int32_t evMTE2toV, int32_t evVtoMTE2, int32_t evVtoMTE3)
    {
#if defined(LAMB_STAGE_ISO_LEVEL) && LAMB_STAGE_ISO_LEVEL >= 1
        // ============================================================
        // [Phase 7c-mpu] Stage 隔离调试：缩范围定位 errcode 271 触发源
        //   LEVEL 1: 仅 NDDMA grad + CopyOut grad→3 outputs   (PASS 7c-mpu-§1)
        //   LEVEL 2: 12 路 NDDMA + CopyOut grad→3 outputs     (PASS 7c-mpu-§2)
        //   LEVEL 3: 12 路 NDDMA + Step3 (2 × Mul)
        //   LEVEL 4: 12 路 NDDMA + Step3 + Step4 (MulAddDst)
        //   LEVEL 5: 12 路 NDDMA + Step3..6 (双 Mul + 双 MulAddDst)
        //   LEVEL 6: 12 路 NDDMA + Step3..7 (+ 两次 OneMinusBetaStepsVF)
        //   LEVEL 7: 12 路 NDDMA + Step3..9 (+ 两次 Div)
        //   LEVEL 8: 12 路 NDDMA + Step3..10 (+ RsqrtCoreDivVF)
        //   LEVEL 9: 12 路 NDDMA + Step3..12 (+ Mul wd_scalar + 最后 MulAddDst)
        //   LEVEL 10: 完整 (默认正常路径)
        // ============================================================
        CopyInOne(coord, IN_GRAD, F_SLOT_0, a_i_seg);
        CopyInOne(coord, IN_INPUTV,  F_SLOT_1, a_i_seg);
        CopyInOne(coord, IN_BETA_2,  S_SLOT_0 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_OM_BETA_2, S_SLOT_1 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_INPUTM,  F_SLOT_2, a_i_seg);
        CopyInOne(coord, IN_BETA_1,  S_SLOT_2 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_OM_BETA_1, S_SLOT_3 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_STEPS,   S_SLOT_4 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_EPSILON, S_SLOT_5 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_INPUT_PARAM, F_SLOT_3, a_i_seg);
        CopyInOne(coord, IN_DO_USE_WEIGHT, S_SLOT_6 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_WEIGHT_DECAY_RATE, S_SLOT_7 + NUM_F_FP16, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);

  #if LAMB_STAGE_ISO_LEVEL >= 3
        // Step3：Mul square_grad / nv_part_a
        Mul(buf_F_[F_SLOT_2].template Get<float>(),
            buf_F_[F_SLOT_0].template Get<float>(),
            buf_F_[F_SLOT_0].template Get<float>(), count);
        Mul(buf_F_[F_SLOT_3].template Get<float>(),
            buf_S_[S_SLOT_0].template Get<float>(),
            buf_F_[F_SLOT_1].template Get<float>(), count);
  #endif
  #if LAMB_STAGE_ISO_LEVEL >= 4
        // Step4：MulAddDst → next_v 落 F[3]
        MulAddDst(buf_F_[F_SLOT_3].template Get<float>(),
                  buf_F_[F_SLOT_2].template Get<float>(),
                  buf_S_[S_SLOT_1].template Get<float>(), count);
  #endif
  #if LAMB_STAGE_ISO_LEVEL >= 5
        // Step6：Mul nm_part_a / MulAddDst → next_m
        //   stage-iso 已 CopyIn IN_INPUTM 到 F_SLOT_2，但 LEVEL>=3 后 Step3 dst F[2]=square_grad 覆写了 INPUTM。
        //   修复：把 stage-iso CopyIn IN_INPUTM 改到 F_SLOT_3，并让 Step3 把 nv_part_a 重定向。
        //   或者忽略 stage-iso LEVEL 5+ 路径（仅 debug 用，不严格 LAMB 语义）。
        //   保持原文：F[1]=inputv（被 Step3b 当 src1 但未覆写），F[2]=square_grad → next_m_part。
        //   这里 dst=F[2]，src=S[2]=β1, F[1]=inputv —— 仅 debug 占位，**非真正 LAMB next_m**！
        Mul(buf_F_[F_SLOT_2].template Get<float>(),
            buf_S_[S_SLOT_2].template Get<float>(),
            buf_F_[F_SLOT_1].template Get<float>(), count);
        MulAddDst(buf_F_[F_SLOT_2].template Get<float>(),
                  buf_F_[F_SLOT_0].template Get<float>(),
                  buf_S_[S_SLOT_3].template Get<float>(), count);
  #endif
  #if LAMB_STAGE_ISO_LEVEL >= 6
        // Step7：两次 OneMinusBetaStepsVF（VF: Ln/Mul/Exp/Dup/Sub 5 步链）
        // [Phase 7c-精度修复] S 类 slot 索引加 NUM_F_FP16
        CallOneMinusBetaStepsVF(S_SLOT_2 + NUM_F_FP16, S_SLOT_4 + NUM_F_FP16, S_SLOT_2 + NUM_F_FP16, count);  // β1_corr in S[2]
        CallOneMinusBetaStepsVF(S_SLOT_4 + NUM_F_FP16, S_SLOT_4 + NUM_F_FP16, S_SLOT_0 + NUM_F_FP16, count);  // β2_corr in S[4]
  #endif
  #if LAMB_STAGE_ISO_LEVEL >= 7
        // Step8-9：两次 Div
        Div(buf_F_[F_SLOT_0].template Get<float>(),
            buf_F_[F_SLOT_3].template Get<float>(),
            buf_S_[S_SLOT_4].template Get<float>(), count);
        Div(buf_F_[F_SLOT_1].template Get<float>(),
            buf_F_[F_SLOT_2].template Get<float>(),
            buf_S_[S_SLOT_2].template Get<float>(), count);
  #endif
  #if LAMB_STAGE_ISO_LEVEL >= 8
        // Step10：RsqrtCoreDivVF
        // [Phase 7c-精度修复] S 类 slot 索引加 NUM_F_FP16
        CallRsqrtCoreDivVF(F_SLOT_0, F_SLOT_1, F_SLOT_0, S_SLOT_5 + NUM_F_FP16, count);
  #endif
  #if LAMB_STAGE_ISO_LEVEL >= 9
        // Step11-12：Mul wd_scalar + final MulAddDst
        Mul(buf_S_[S_SLOT_5].template Get<float>(),
            buf_S_[S_SLOT_6].template Get<float>(),
            buf_S_[S_SLOT_7].template Get<float>(), count);
        MulAddDst(buf_F_[F_SLOT_0].template Get<float>(),
                  buf_F_[F_SLOT_3].template Get<float>(),
                  buf_S_[S_SLOT_5].template Get<float>(), count);
  #endif
  #if LAMB_STAGE_ISO_LEVEL >= 10
        // [Hypothesis test] mid-flow V→MTE2 反向 + 再次 CopyInOne
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_INPUT_PARAM, F_SLOT_1, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
  #endif

        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        // LEVEL 1+2: 全 grad；LEVEL 3+: update=grad (F_SLOT_0), v_out=nv_part_a (F_SLOT_3), m_out=square_grad (F_SLOT_2)
  #if LAMB_STAGE_ISO_LEVEL >= 3
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_0, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
  #else
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_0, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_0, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_0, a_i_seg);
  #endif
        return;
#endif
        // ---------- Step1+2: CopyIn grad/inputv/beta_2/omβ2 ----------
        CopyInOne(coord, IN_GRAD,    F_SLOT_0, a_i_seg);
        CopyInOne(coord, IN_INPUTV,  F_SLOT_1, a_i_seg);
        CopyInOne(coord, IN_BETA_2,  S_SLOT_0 + NUM_F_FP16, a_i_seg);  // S slot 偏移
        CopyInOne(coord, IN_OM_BETA_2, S_SLOT_1 + NUM_F_FP16, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);

        // ---------- Step3: Mul square_grad / nv_part_a ----------
        // F[2] = grad × grad（N1：square_grad；src0==src1 同节点）
        Mul(buf_F_[F_SLOT_2].template Get<float>(),
            buf_F_[F_SLOT_0].template Get<float>(),
            buf_F_[F_SLOT_0].template Get<float>(),
            count);
        // F[3] = β2 × inputv（N2：nv_part_a）
        Mul(buf_F_[F_SLOT_3].template Get<float>(),
            buf_S_[S_SLOT_0].template Get<float>(),
            buf_F_[F_SLOT_1].template Get<float>(),
            count);

        // ---------- Step4: MulAddDst → next_v 落 F[3] ----------
        // VF1: nv_part_a += one_minus_beta_2 × square_grad → next_v
        // dst F[3] in-place 覆写 nv_part_a（design §B.1 / §B.2.4）
        MulAddDst(buf_F_[F_SLOT_3].template Get<float>(),
                  buf_F_[F_SLOT_2].template Get<float>(),     // square_grad
                  buf_S_[S_SLOT_1].template Get<float>(),     // omβ2
                  count);
        // 至此 F[3] = next_v（persistent，等 Step13 CopyOut(v_out)）
        //      F[2] square_grad 已消费；F[0] grad 还要 N6 消费 → 保持 alive

        // ---------- Step5: CopyIn inputm/beta_1/omβ1（V→MTE2 反向 over F[1]/S[2..3]） ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_INPUTM,    F_SLOT_1, a_i_seg);
        CopyInOne(coord, IN_BETA_1,    S_SLOT_2 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_OM_BETA_1, S_SLOT_3 + NUM_F_FP16, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);

        // ---------- Step6: Mul nm_part_a / MulAddDst → next_m 落 F[2] ----------
        // F[2] = β1 × inputm（N5：nm_part_a；覆写 F[2] 旧 square_grad）
        Mul(buf_F_[F_SLOT_2].template Get<float>(),
            buf_S_[S_SLOT_2].template Get<float>(),
            buf_F_[F_SLOT_1].template Get<float>(),
            count);
        // VF2: nm_part_a += one_minus_beta_1 × grad → next_m（覆写 F[2]）
        MulAddDst(buf_F_[F_SLOT_2].template Get<float>(),
                  buf_F_[F_SLOT_0].template Get<float>(),     // grad
                  buf_S_[S_SLOT_3].template Get<float>(),     // omβ1
                  count);
        // 至此 F[2] = next_m（persistent，等 Step13 CopyOut(m_out)）
        //      F[0] grad 出度=3 全消费完，可被 Step8 覆写

#if defined(LAMB_DEBUG_DUMP_STEP6)
        // [DEBUG] Step6 后立刻 CopyOut F[2] → m_out，跳过 Step7-12
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
        return;
#endif
#if defined(LAMB_DEBUG_DUMP_AT_STAGE) && LAMB_DEBUG_DUMP_AT_STAGE == 6
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
        return;
#endif

        // ---------- Step7: bias correction（pow_compute via OneMinusBetaStepsVF） ----------
        // 重新 CopyIn steps (S[0]) + beta_2 (S[6])，beta_1 已在 S[2]，beta_2_corr 落 S[4]
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_STEPS,  S_SLOT_0 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_BETA_2, S_SLOT_6 + NUM_F_FP16, a_i_seg);  // β2 重新载入到 S[6]
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);

        // β1_corr = 1 - exp(steps · log(β1))，dst S[2] in-place 覆写 β_1
        // [Phase 7c-精度修复] VF slot 索引必须加 NUM_F_FP16，否则 GetBufFloat 会取 buf_F_ 而非 buf_S_
        CallOneMinusBetaStepsVF(S_SLOT_2 + NUM_F_FP16, S_SLOT_0 + NUM_F_FP16, S_SLOT_2 + NUM_F_FP16, count);
        // β2_corr = 1 - exp(steps · log(β2))，dst S[4]，src steps=S[0], β2=S[6]
        CallOneMinusBetaStepsVF(S_SLOT_4 + NUM_F_FP16, S_SLOT_0 + NUM_F_FP16, S_SLOT_6 + NUM_F_FP16, count);

#if defined(LAMB_DEBUG_DUMP_AT_STAGE) && LAMB_DEBUG_DUMP_AT_STAGE == 7
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
        return;
#endif

        // ---------- Step8: Div nv_unbiased = next_v / β2_corr ----------
        // F[0] 旧 grad 已消费完，可覆写
        Div(buf_F_[F_SLOT_0].template Get<float>(),
            buf_F_[F_SLOT_3].template Get<float>(),         // next_v
            buf_S_[S_SLOT_4].template Get<float>(),         // β2_corr
            count);

#if defined(LAMB_DEBUG_DUMP_AT_STAGE) && LAMB_DEBUG_DUMP_AT_STAGE == 8
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
        return;
#endif

        // ---------- Step9: Div nm_unbiased = next_m / β1_corr ----------
        // F[1] 旧 inputm 已消费完（Step6 N5 用 inputm），可覆写
        Div(buf_F_[F_SLOT_1].template Get<float>(),
            buf_F_[F_SLOT_2].template Get<float>(),         // next_m
            buf_S_[S_SLOT_2].template Get<float>(),         // β1_corr
            count);
        // 此时 P_fp32=4：F[0]=nv_u, F[1]=nm_u, F[2]=next_m, F[3]=next_v

#if defined(LAMB_DEBUG_DUMP_AT_STAGE) && LAMB_DEBUG_DUMP_AT_STAGE == 9
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
        return;
#endif

        // ---------- Step10: VF6 → m_div_term ----------
        // CopyIn epsilon → S[0]（V→MTE2 反向 over S[0]）
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_EPSILON, S_SLOT_0 + NUM_F_FP16, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
        // VF6: m_div_term = nm_u / (sqrt(nv_u) + eps)；dst F[0] 覆写 nv_unbiased
        // [Phase 7c-精度修复] S 类 slot 索引加 NUM_F_FP16 才能正确映射到 buf_S_
        CallRsqrtCoreDivVF(F_SLOT_0, F_SLOT_1, F_SLOT_0, S_SLOT_0 + NUM_F_FP16, count);

#if defined(LAMB_DEBUG_DUMP_AT_STAGE) && LAMB_DEBUG_DUMP_AT_STAGE == 10
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
        return;
#endif

        // ---------- Step11: CopyIn input_param/do_use_weight/wd_rate + Mul wd_scalar ----------
        // F[1] 旧 nm_unbiased 已消费（Step10 VF6 dst 覆写 F[0] 后 F[1] 用完）
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_INPUT_PARAM,       F_SLOT_1, a_i_seg);
        CopyInOne(coord, IN_DO_USE_WEIGHT,     S_SLOT_0 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_WEIGHT_DECAY_RATE, S_SLOT_1 + NUM_F_FP16, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
        // N21: wd_scalar = do_use_weight × weight_decay_rate（S 类，落 S[5]）
        Mul(buf_S_[S_SLOT_5].template Get<float>(),
            buf_S_[S_SLOT_0].template Get<float>(),
            buf_S_[S_SLOT_1].template Get<float>(),
            count);

#if defined(LAMB_DEBUG_DUMP_AT_STAGE) && LAMB_DEBUG_DUMP_AT_STAGE == 11
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
        return;
#endif

        // ---------- Step12: MulAddDst → update 落 F[0] ----------
        // VF7: m_div_term += wd_scalar × input_param → update（F[0] in-place 覆写 m_div_term）
        MulAddDst(buf_F_[F_SLOT_0].template Get<float>(),
                  buf_F_[F_SLOT_1].template Get<float>(),    // input_param
                  buf_S_[S_SLOT_5].template Get<float>(),    // wd_scalar
                  count);

        // ---------- Step13: CopyOut update / v_out / m_out ----------
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_0, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_3, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_2, a_i_seg);
    }

    // ============================================================
    // ProcessHalfCast：fp16 路径（路径 A：升 fp32 后走与 ProcessFP32 同骨架）
    //
    // 【Phase 8 trap-022 修复】Cast 全部走 dst≠src 独立 TBuf（参考 lamb_apply_weight_assign）：
    //
    //   - 主张量 CopyIn 后 Cast(half→F_CASTIN_*, CAST_NONE)，dst 独立 TBuf
    //   - 8 路 scalar CopyIn 后 Cast(half→S_CASTIN_*, CAST_NONE)，dst 独立 TBuf
    //   - 输出 Cast(float→F_CASTOUT_*, CAST_ROUND)，dst 独立 TBuf
    //
    // fp32 数据流（与 ProcessFP32 同语义，但 F slot 改走 F_CASTIN_*）：
    //   F_CASTIN_0 ：grad → nv_unbiased → m_div_term → update_fp32
    //   F_CASTIN_1 ：inputv → inputm(覆写) → nm_unbiased → input_param(覆写)
    //   F_CASTIN_2 ：square_grad → nm_part_a → next_m_fp32
    //   F_CASTIN_3 ：nv_part_a → next_v_fp32
    //   S_CASTIN_X ：与 S_SLOT_X 一一映射
    //
    // 详细 fp16 sub-table 见 design/05-hold-law.md §3.fp16
    // ============================================================
    __aicore__ inline void ProcessHalfCast(
        const int64_t* coord, int64_t a_i_seg, int32_t count,
        int32_t evMTE2toV, int32_t evVtoMTE2, int32_t evVtoMTE3)
    {
#if defined(LAMB_STAGE_ISO_LEVEL) && LAMB_STAGE_ISO_LEVEL >= 1
        // Stage 隔离：fp16 case 走最简 NDDMA grad → Cast → CopyOut，确保不走 VF
        CopyInOne(coord, IN_GRAD, F_SLOT_0, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_SLOT_0, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_SLOT_0, a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_SLOT_0, a_i_seg);
        return;
#endif
        // ---------- Step1+2: CopyIn grad/inputv/beta_2/omβ2 + Cast 升 fp32 ----------
        //   half → F_SLOT_X / S_SLOT_X， fp32 dst → F_CASTIN_X / S_CASTIN_X（独立 TBuf）
        CopyInWithCast(coord, IN_GRAD,      F_SLOT_0,
                       F_CASTIN_0,                              a_i_seg, count);
        CopyInWithCast(coord, IN_INPUTV,    F_SLOT_1,
                       F_CASTIN_1,                              a_i_seg, count);
        CopyInWithCast(coord, IN_BETA_2,    S_SLOT_0 + NUM_F_FP16,
                       S_CASTIN_0 + NUM_F_FP16,                 a_i_seg, count);
        CopyInWithCast(coord, IN_OM_BETA_2, S_SLOT_1 + NUM_F_FP16,
                       S_CASTIN_1 + NUM_F_FP16,                 a_i_seg, count);

        // ---------- Step3: Mul square_grad / nv_part_a（fp32 计算落 F_CASTIN_2/3） ----------
        // F_CASTIN_2 = grad × grad
        Mul(buf_F_[F_CASTIN_2].template Get<float>(),
            buf_F_[F_CASTIN_0].template Get<float>(),
            buf_F_[F_CASTIN_0].template Get<float>(),
            count);
        // F_CASTIN_3 = beta_2 × inputv
        Mul(buf_F_[F_CASTIN_3].template Get<float>(),
            buf_S_[S_CASTIN_0].template Get<float>(),
            buf_F_[F_CASTIN_1].template Get<float>(),
            count);

        // ---------- Step4: next_v 落 F_CASTIN_3 ----------
        MulAddDst(buf_F_[F_CASTIN_3].template Get<float>(),
                  buf_F_[F_CASTIN_2].template Get<float>(),  // square_grad
                  buf_S_[S_CASTIN_1].template Get<float>(),  // omβ2
                  count);

        // ---------- Step5: CopyIn inputm/beta_1/omβ1（覆写 F_SLOT_1 / S_SLOT_2..3） ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        // inputm half → F_SLOT_1 (覆写 inputv half src)，fp32 → F_CASTIN_1 (覆写 inputv fp32)
        CopyInWithCast(coord, IN_INPUTM,    F_SLOT_1,
                       F_CASTIN_1,                              a_i_seg, count);
        CopyInWithCast(coord, IN_BETA_1,    S_SLOT_2 + NUM_F_FP16,
                       S_CASTIN_2 + NUM_F_FP16,                 a_i_seg, count);
        CopyInWithCast(coord, IN_OM_BETA_1, S_SLOT_3 + NUM_F_FP16,
                       S_CASTIN_3 + NUM_F_FP16,                 a_i_seg, count);

        // ---------- Step6: Mul nm_part_a / MulAddDst → next_m 落 F_CASTIN_2 ----------
        // F_CASTIN_2 = beta_1 × inputm （覆写 square_grad）
        Mul(buf_F_[F_CASTIN_2].template Get<float>(),
            buf_S_[S_CASTIN_2].template Get<float>(),  // beta_1
            buf_F_[F_CASTIN_1].template Get<float>(),  // inputm
            count);
        // F_CASTIN_2 += grad × omβ1 → next_m
        MulAddDst(buf_F_[F_CASTIN_2].template Get<float>(),
                  buf_F_[F_CASTIN_0].template Get<float>(),  // grad
                  buf_S_[S_CASTIN_3].template Get<float>(),  // omβ1
                  count);

        // ---------- Step7: CopyIn steps + beta_2(重载); 两次 OneMinusBetaStepsVF ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        // steps  half → S_SLOT_0 (覆写 beta_2 half)，fp32 → S_CASTIN_0 (覆写 beta_2 fp32)
        CopyInWithCast(coord, IN_STEPS,  S_SLOT_0 + NUM_F_FP16,
                       S_CASTIN_0 + NUM_F_FP16,                 a_i_seg, count);
        // beta_2 重载到 S_SLOT_6，fp32 dst → S_CASTIN_6
        CopyInWithCast(coord, IN_BETA_2, S_SLOT_6 + NUM_F_FP16,
                       S_CASTIN_6 + NUM_F_FP16,                 a_i_seg, count);
        // β1_corr 落 S_CASTIN_2 in-place 覆写 beta_1 fp32
        CallOneMinusBetaStepsVF(S_CASTIN_2 + NUM_F_FP16,
                                S_CASTIN_0 + NUM_F_FP16,
                                S_CASTIN_2 + NUM_F_FP16, count);
        // β2_corr 落 S_CASTIN_4
        CallOneMinusBetaStepsVF(S_CASTIN_4 + NUM_F_FP16,
                                S_CASTIN_0 + NUM_F_FP16,
                                S_CASTIN_6 + NUM_F_FP16, count);

        // ---------- Step8: nv_unbiased = next_v / β2_corr（覆写 F_CASTIN_0=grad） ----------
        Div(buf_F_[F_CASTIN_0].template Get<float>(),
            buf_F_[F_CASTIN_3].template Get<float>(),  // next_v
            buf_S_[S_CASTIN_4].template Get<float>(),  // β2_corr
            count);

        // ---------- Step9: nm_unbiased = next_m / β1_corr（覆写 F_CASTIN_1=inputm） ----------
        Div(buf_F_[F_CASTIN_1].template Get<float>(),
            buf_F_[F_CASTIN_2].template Get<float>(),  // next_m
            buf_S_[S_CASTIN_2].template Get<float>(),  // β1_corr
            count);

        // ---------- Step10: VF6 → m_div_term 落 F_CASTIN_0 ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        // epsilon half → S_SLOT_0 (覆写 steps half)，fp32 → S_CASTIN_0
        CopyInWithCast(coord, IN_EPSILON, S_SLOT_0 + NUM_F_FP16,
                       S_CASTIN_0 + NUM_F_FP16,                 a_i_seg, count);
        // VF6: m_div_term = nm_u / (sqrt(nv_u) + eps)；dst F_CASTIN_0 in-place 覆写 nv_unbiased
        CallRsqrtCoreDivVF(F_CASTIN_0, F_CASTIN_1, F_CASTIN_0,
                           S_CASTIN_0 + NUM_F_FP16, count);

        // ---------- Step11: CopyIn input_param/do_use_weight/wd_rate + Mul wd_scalar ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        // input_param half → F_SLOT_1 (覆写)，fp32 → F_CASTIN_1 (覆写 nm_u, 已消费)
        CopyInWithCast(coord, IN_INPUT_PARAM,       F_SLOT_1,
                       F_CASTIN_1,                              a_i_seg, count);
        // do_use_weight half → S_SLOT_0，fp32 → S_CASTIN_0 (覆写 epsilon)
        CopyInWithCast(coord, IN_DO_USE_WEIGHT,     S_SLOT_0 + NUM_F_FP16,
                       S_CASTIN_0 + NUM_F_FP16,                 a_i_seg, count);
        // weight_decay_rate half → S_SLOT_1，fp32 → S_CASTIN_1 (覆写 omβ2)
        CopyInWithCast(coord, IN_WEIGHT_DECAY_RATE, S_SLOT_1 + NUM_F_FP16,
                       S_CASTIN_1 + NUM_F_FP16,                 a_i_seg, count);
        // N21: wd_scalar = do_use_weight × weight_decay_rate → S_CASTIN_5
        Mul(buf_S_[S_CASTIN_5].template Get<float>(),
            buf_S_[S_CASTIN_0].template Get<float>(),
            buf_S_[S_CASTIN_1].template Get<float>(),
            count);

        // ---------- Step12: update = m_div_term + wd_scalar × input_param → F_CASTIN_0 ----------
        MulAddDst(buf_F_[F_CASTIN_0].template Get<float>(),
                  buf_F_[F_CASTIN_1].template Get<float>(),  // input_param fp32
                  buf_S_[S_CASTIN_5].template Get<float>(),  // wd_scalar
                  count);

        // ---------- Step13: Cast(float→half, CAST_ROUND) → F_CASTOUT_*（dst 独立 TBuf）+ CopyOut ----------
        // 【Phase 8 trap-022 修复】输出 Cast 改用独立 F_CASTOUT_* 槽，
        //   原 in-place（buf_F_[X].Get<T>() ← buf_F_[X].Get<float>()）已证实 NPU 不支持。
        Cast(buf_F_[F_CASTOUT_UPDATE].template Get<T>(),
             buf_F_[F_CASTIN_0].template Get<float>(),
             RoundMode::CAST_ROUND, count);
        Cast(buf_F_[F_CASTOUT_V].template Get<T>(),
             buf_F_[F_CASTIN_3].template Get<float>(),
             RoundMode::CAST_ROUND, count);
        Cast(buf_F_[F_CASTOUT_M].template Get<T>(),
             buf_F_[F_CASTIN_2].template Get<float>(),
             RoundMode::CAST_ROUND, count);
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_UPDATE, F_CASTOUT_UPDATE, a_i_seg);
        CopyOutOne(coord, OUT_V_OUT,  F_CASTOUT_V,      a_i_seg);
        CopyOutOne(coord, OUT_M_OUT,  F_CASTOUT_M,      a_i_seg);
    }

    // ============================================================
    // 槽位访问辅助：slot 编号约定
    //   - slot < NUM_F_FP16：F slot（buf_F_[slot]）
    //   - slot >= NUM_F_FP16：S slot（buf_S_[slot - NUM_F_FP16]）
    //
    // 调用方在 ProcessFP32 / ProcessHalfCast 用 S_SLOT_X + NUM_F_FP16 作为 slot 索引
    // 内部 CopyInOne / CopyInWithCast / CallXxxVF 都通过本辅助函数取到正确 TBuf
    // ============================================================
    __aicore__ inline LocalTensor<T> GetBufT(int slot)
    {
        if (slot < NUM_F_FP16) {
            return buf_F_[slot].template Get<T>();
        } else {
            return buf_S_[slot - NUM_F_FP16].template Get<T>();
        }
    }

    __aicore__ inline LocalTensor<float> GetBufFloat(int slot)
    {
        if (slot < NUM_F_FP16) {
            return buf_F_[slot].template Get<float>();
        } else {
            return buf_S_[slot - NUM_F_FP16].template Get<float>();
        }
    }

    // ============================================================
    // CopyInWithCast：fp16 路径专用 —— CopyIn raw 到 srcSlot，Cast 升 fp32 到 dstSlot
    //
    // 【Phase 8 trap-022 修复】dst≠src TBuf（参考 lamb_apply_weight_assign）：
    //   原 in-place 实现（dst/src 同 buf 不同视图）即便 dst 字节量更大也命中 trap-022
    //   硬件不支持（NPU 实测 100% FAIL，update_err ≈ 2×fp16_max）。
    //
    // 调用规约：
    //   srcSlot：half raw 输入 dst（落到 buf_*[srcSlot] 的 T 视图）
    //   dstSlot：fp32 Cast dst（独立 TBuf，落到 buf_*[dstSlot] 的 float 视图）
    //   两者必须分别位于不同的物理 TBuf（GetBufT/GetBufFloat dispatch 后不同元素）。
    // ============================================================
    __aicore__ inline void CopyInWithCast(
        const int64_t* coord, int inputIdx, int srcSlot, int dstSlot,
        int64_t a_i_seg, int32_t count)
    {
        CopyInOne(coord, inputIdx, srcSlot, a_i_seg);
        // 同步：MTE2 写完 → V 读
        int32_t ev = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE2_V>(ev);
        // Cast 升 fp32：dst (float) ← src (half)，**独立 TBuf**（trap-022 强制）
        LocalTensor<float> dstFp32 = GetBufFloat(dstSlot);
        LocalTensor<T>     srcHalf = GetBufT(srcSlot);
        Cast(dstFp32, srcHalf, RoundMode::CAST_NONE, count);
    }

    // ============================================================
    // CallOneMinusBetaStepsVF：H10 VF 强制调用包装（VF4：S 类 4 步链）
    //   dst = 1 - exp(steps × log(beta))   (S 类，单 element scalar 沿 broadcast 维)
    // ============================================================
    __aicore__ inline void CallOneMinusBetaStepsVF(
        int dstSlot, int stepsSlot, int betaSlot, int32_t count)
    {
        constexpr uint32_t oneRepeatSize = GetVecLen() / sizeof(float);
        uint16_t repeatTimes = CeilDivision(
            static_cast<uint32_t>(count), oneRepeatSize);
        __ubuf__ float* dstAddr   = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(dstSlot).GetPhyAddr());
        __ubuf__ float* stepsAddr = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(stepsSlot).GetPhyAddr());
        __ubuf__ float* betaAddr  = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(betaSlot).GetPhyAddr());
        asc_vf_call<OneMinusBetaStepsVF<float>>(
            dstAddr, stepsAddr, betaAddr,
            static_cast<uint32_t>(count), oneRepeatSize, repeatTimes);
    }

    // ============================================================
    // CallSqrtAddEpsVF：H10 VF 强制调用包装（VF5：2 步链；备用回退路径）
    //   dst = sqrt(src) + eps
    // ============================================================
    __aicore__ inline void CallSqrtAddEpsVF(
        int dstSlot, int srcSlot, int epsSlot, int32_t count)
    {
        constexpr uint32_t oneRepeatSize = GetVecLen() / sizeof(float);
        uint16_t repeatTimes = CeilDivision(
            static_cast<uint32_t>(count), oneRepeatSize);
        __ubuf__ float* dstAddr = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(dstSlot).GetPhyAddr());
        __ubuf__ float* srcAddr = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(srcSlot).GetPhyAddr());
        __ubuf__ float* epsAddr = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(epsSlot).GetPhyAddr());
        asc_vf_call<SqrtAddEpsVF<float>>(
            dstAddr, srcAddr, epsAddr,
            static_cast<uint32_t>(count), oneRepeatSize, repeatTimes);
    }

    // ============================================================
    // CallRsqrtCoreDivVF：H10 VF 强制调用包装（VF6：3 步链，Phase 5 默认选）
    //   dst = src0 / (sqrt(src1) + eps)
    // ============================================================
    __aicore__ inline void CallRsqrtCoreDivVF(
        int dstSlot, int src0Slot, int src1Slot, int epsSlot, int32_t count)
    {
        constexpr uint32_t oneRepeatSize = GetVecLen() / sizeof(float);
        uint16_t repeatTimes = CeilDivision(
            static_cast<uint32_t>(count), oneRepeatSize);
        __ubuf__ float* dstAddr  = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(dstSlot).GetPhyAddr());
        __ubuf__ float* src0Addr = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(src0Slot).GetPhyAddr());
        __ubuf__ float* src1Addr = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(src1Slot).GetPhyAddr());
        __ubuf__ float* epsAddr  = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(epsSlot).GetPhyAddr());
        asc_vf_call<RsqrtCoreDivVF<float>>(
            dstAddr, src0Addr, src1Addr, epsAddr,
            static_cast<uint32_t>(count), oneRepeatSize, repeatTimes);
    }

    // ============================================================
    // CopyInOne：NDDMA 单路 CopyIn（H3 强制：12 路 input 全走 NDDMA）
    //   - params 局部 copy 一份再补切分轴 loopSize 与 dst stride
    //   - GM 偏移 off 元素单位（trap-014），gmIn_[i][off] 直接 element-indexing
    //   - NDDMA Dci 多核安全：每次 DataCopy 前 NdDmaDci 刷新 32KB cache（CANN 强制）
    //   - RANK ≤ 5：单次 NDDMA 调用直接搬完
    //   - RANK > 5：外层 for 折叠最外 (RANK - 5) 轴，每次调一次 5-D NDDMA
    //              （CANN API MultiCopyParams dim ≤ 5 硬限制）
    // ============================================================
    __aicore__ inline void CopyInOne(
        const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
    {
        int64_t k = td_->split.axis;
        // off 元素单位（trap-014）：gmIn_[inputIdx][off] 直接传，不乘 sizeof(T)
        int64_t off = LambCalcInputOffset(coord, td_->input_strides[inputIdx], RANK);
        const int64_t* dstShape = td_->max_bro_shape;

        // 拷贝静态预算 params，再补本 tile 动态字段
        auto params = nddmaParams_[inputIdx];
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            // 切分轴 loopSize：用本 tile 的 a_i_seg 覆盖静态预算的 0 占位
            // nd → d 映射 d = RANK - 1 - nd（trap-014 维度翻转）
            int64_t d = RANK - 1 - nd;
            if (d == k && nd < (RANK - k)) {
                params.loopInfo.loopSize[nd] = a_i_seg;
            }
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        // NDDMA 多核 cache 一致性刷新（CANN 强制约束）
        static constexpr NdDmaConfig cfg = {
            false, NdDmaConfig::unsetPad,
            NdDmaConfig::unsetPad, false };

        LocalTensor<T> dstTensor = GetBufT(slot);

        if constexpr (RANK <= 5) {
            NdDmaDci();
            DataCopy<T, ND, cfg>(dstTensor, gmIn_[inputIdx][off], params);
        } else {
            // RANK > 5：外层 for 折叠（每次调一次 NDDMA）
            int64_t outerIters = nddmaOuterIters_[inputIdx];
            for (int64_t oi = 0; oi < outerIters; oi++) {
                // 把 oi 解析回外层 coord 增量（按 split 轴及内侧轴乘积反推）
                int64_t elem_adj = 0, tmp = oi;
                for (int64_t d = RANK - nddma_dims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? a_i_seg : dstShape[d];
                    elem_adj += (tmp % sz) * td_->input_strides[inputIdx][d];
                    tmp /= sz;
                }
                NdDmaDci();
                DataCopy<T, ND, cfg>(
                    dstTensor[oi * inner],
                    gmIn_[inputIdx][off + elem_adj],
                    params);
            }
        }
    }

    // ============================================================
    // CopyOutOne：单路 CopyOut（DataCopyPad，§12 32B 对齐 bug 防御）
    //   - 统一走 DataCopyPad byte-len 形态，硬件保证只写有效字节
    //   - count cnt × sizeof(T) 字节，trap-006 显式 cast uint32_t
    // ============================================================
    __aicore__ inline void CopyOutOne(
        const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
    {
        int64_t off = LambCalcOutputOffset(
            coord, td_->output_strides[outputIdx], RANK);
        int64_t cnt = LambCalcOutputTransferCount(
            td_->output_shapes[outputIdx], RANK,
            td_->split.axis, a_i_seg);

        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen   = static_cast<uint32_t>(cnt * sizeof(T));
        extParams.srcStride  = 0;
        extParams.dstStride  = 0;
        DataCopyPad(gmOut_[outputIdx][off], GetBufT(slot), extParams);
    }
};

// ============================================================
// VF 函数实现 —— 全部用 RegBase 寄存器链（references/05 §8 / design §B.2）
//
// VF 内只允许调 __simd_callee__ 与 constexpr aicore 函数；
// 禁 LocalTensor / __aicore__ 函数；必须用 RegTensor<T> / AddrReg / MaskReg。
// ============================================================

// ============================================================
// VF-A: OneMinusBetaStepsVF<T>     dst = 1 - exp(steps · log(beta))
//   覆盖 N8/N12 (log) + N9/N13 (mul) + N10/N14 (exp) + N11/N15 (1 - x)
//   寄存器链：LoadAlign steps/beta → Ln(beta) → Mul(steps·log) → Exp
//             → Sub(Dup(1) - exp) → StoreAlign dst
// ============================================================
template <typename T>
__simd_vf__ inline void OneMinusBetaStepsVF(
    __ubuf__ T* dstAddr, __ubuf__ T* stepsAddr, __ubuf__ T* betaAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> rSteps, rBeta, rLog, rExp, rOne, rDst;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // 载入 steps、beta
        AscendC::Reg::LoadAlign(rSteps, stepsAddr, aReg);
        AscendC::Reg::LoadAlign(rBeta,  betaAddr,  aReg);

        // N8/N12: log(beta)
        AscendC::Reg::Ln(rLog, rBeta, mask);
        // N9/N13: steps · log(beta)
        AscendC::Reg::Mul(rExp, rSteps, rLog, mask);
        // N10/N14: exp(steps · log(beta))   (= pow(beta, steps))
        AscendC::Reg::Exp(rExp, rExp, mask);
        // N11/N15: 1 - exp(...)   常量 1 寄存器内构造（[c] RegBase 常量融合）
        // 修复：SDK 中 namespace AscendC::Reg 没有 Dup<T>，正确 API 是 Duplicate(dst, scalarValue, mask)
        // 参考：cann-9.0.0-beta.2/.../reg_compute/kernel_reg_compute_vec_duplicate_intf_impl.h
        AscendC::Reg::Duplicate<T>(rOne, static_cast<T>(1), mask);
        AscendC::Reg::Sub(rDst, rOne, rExp, mask);

        // 写出
        AscendC::Reg::StoreAlign(dstAddr, rDst, aReg, mask);
    }
}

// ============================================================
// VF-B: SqrtAddEpsVF<T>            dst = sqrt(src) + eps
//   覆盖 N18 (sqrt) + N19 (add eps)；备用回退路径
//   寄存器链：LoadAlign src/eps → Sqrt → Add → StoreAlign dst
// ============================================================
template <typename T>
__simd_vf__ inline void SqrtAddEpsVF(
    __ubuf__ T* dstAddr, __ubuf__ T* srcAddr, __ubuf__ T* epsAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> rSrc, rEps, rSqrt, rDst;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // 载入 src、eps
        AscendC::Reg::LoadAlign(rSrc, srcAddr, aReg);
        AscendC::Reg::LoadAlign(rEps, epsAddr, aReg);

        // N18: sqrt(src)
        AscendC::Reg::Sqrt(rSqrt, rSrc, mask);
        // N19: sqrt + eps
        AscendC::Reg::Add(rDst, rSqrt, rEps, mask);

        // 写出
        AscendC::Reg::StoreAlign(dstAddr, rDst, aReg, mask);
    }
}

// ============================================================
// VF-C: RsqrtCoreDivVF<T>          dst = src0 / (sqrt(src1) + eps)
//   覆盖 N18 (sqrt) + N19 (add eps) + N20 (div)；Phase 5 默认选
//   寄存器链：LoadAlign src0/src1/eps → Sqrt → Add → Div → StoreAlign dst
// ============================================================
template <typename T>
__simd_vf__ inline void RsqrtCoreDivVF(
    __ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
    __ubuf__ T* epsAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> rSrc0, rSrc1, rEps, rSqrt, rDenom, rDst;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // 载入 src0 (nm_unbiased)、src1 (nv_unbiased)、eps
        AscendC::Reg::LoadAlign(rSrc0, src0Addr, aReg);
        AscendC::Reg::LoadAlign(rSrc1, src1Addr, aReg);
        AscendC::Reg::LoadAlign(rEps,  epsAddr,  aReg);

        // N18: sqrt(nv_unbiased)
        AscendC::Reg::Sqrt(rSqrt, rSrc1, mask);
        // N19: sqrt + eps
        AscendC::Reg::Add(rDenom, rSqrt, rEps, mask);
        // N20: nm_unbiased / (sqrt + eps)
        AscendC::Reg::Div(rDst, rSrc0, rDenom, mask);

        // 写出
        AscendC::Reg::StoreAlign(dstAddr, rDst, aReg, mask);
    }
}
