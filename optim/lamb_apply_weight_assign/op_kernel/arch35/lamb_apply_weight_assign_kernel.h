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
 * \file lamb_apply_weight_assign_kernel.h
 * \brief LambApplyWeightAssignKernel<T, RANK> — broadcast 类合约 Kernel 类
 *        （A5 / Ascend 950PR / arch35 / DAV_3510）
 *
 * 算子：LambApplyWeightAssign — LAMB 优化器 weight assign 单步 broadcast 算子
 *   - 5 输入：wNorm, gNorm, inputLr (3 路 scalar) + update, inputParam (2 路 F 主张量)
 *   - 1 输出：outParam
 *
 * 计算公式（与 design/01-semantics.md §1 + design/02-physical.md §C 一致）：
 *   N1: g_norm_plus = (g_norm == 0) ? g_norm + 1 : g_norm
 *   N2: w_over_g    = w_norm / g_norm_plus
 *   N3: inner_sel   = (g_norm > 0) ? w_over_g : 1.0
 *   N4: ratio       = (w_norm > 0) ? inner_sel : 1.0
 *   N5: update_with_lr       = update × inputlr
 *   N6: ratio_update_with_lr = ratio × update_with_lr
 *   N7: out_param            = input_param − ratio_update_with_lr
 *
 * 设计依据（不可协商，所有数字来自前序阶段已锁定产物）：
 *   - design/01-semantics.md ：5 入 / 1 出；DAG N1..N7；L=2
 *   - design/02-physical.md  ：P_fp32=2 / P_fp16=4；8 micro-step opt 计算流；
 *                              2 个自定义 VF（AddSelGNormPlusVF / RatioFullVF）+ 3 处基础
 *                              V 流水（Mul / Mul / Sub）
 *   - design/02-pseudo.md    ：§7-a/§7-b/§7-c 三段伪代码（fp32 + fp16 + VF 函数体）
 *   - design/03-budget.md    ：per_buf_bytes=125824(fp32)/62912(fp16)；
 *                              per_buf_elems_safe=31424(fp32)/15680(fp16)；
 *                              2F+7S slot 池（fp32），4F+7S（fp16）
 *   - design/04-tiling.md    ：模板分档 RANK ∈ {4, 8} + Tiling 函数
 *   - design/05-hold-law.md  ：8 step 三态表 + 7 对 SetFlag/WaitFlag 同步
 *
 * dtype 路径（Phase 1 §1.1 冻结，bf16 禁用）：
 *   - fp32 ：直接走 fp32 主路径，无 Cast；P=2，2 块 F slot + 7 块 S slot
 *   - fp16 ：入侧 Cast 升 fp32（独立 F_CASTIN/F_CASTIN2 slot）→ 全链 fp32 →
 *            出侧 Cast 降回 fp16（F_CASTIN2 视图复用为 F_CASTOUT）；P=4
 *
 * EventID 风格（trap-001）：**风格 A（串行）**
 *   - 整 Kernel 串行编排 CopyIn → Wait → Compute → Wait → CopyOut
 *   - 同硬件事件类型只取 1 个共享 FetchEventID（4 个总：MTE2_V / V_MTE2 / V_MTE3 / MTE3_MTE2）
 *   - V_MTE2 反向同步：F slot 在 8 micro-step 内多次复用，CopyIn 覆写前下反向同步对
 *
 * NDDMA broadcast（trap-002 / H3）：N_IN=5 路全走 MultiCopyParams
 *   - 主张量 (2 F)：行主序 strides，loopSize 来自 normalized shape
 *   - scalar (3 路)：所有维 stride=0 → 硬件随路 broadcast；loopSrcStride=0
 *   - 禁 GetValue+Muls / DataCopyPad+Duplicate
 *
 * GM 偏移单位（trap-014 / H9）：CalcInputOffset / CalcOutputOffset 返回**元素**偏移；
 *   gmIn_[i][off] 直接 element-indexing，**不**乘 sizeof(T)。NDDMA 维度翻转：
 *   nd = RANK - 1 - d（NDDMA[0] = 最内维 vs Tiling[RANK-1] = 最内维）。
 *
 * H10 RegBase VF：2 个核心融合（AddSelGNormPlusVF / RatioFullVF）
 *   均 __simd_vf__ + asc_vf_call；3 处 Mul/Mul/Sub 走 references/07 §3 基础 API 表内直用
 *   （design/02 §B.1 §B.3 明确许可）。
 */
#pragma once
#include "kernel_operator.h"
#include "lamb_apply_weight_assign_tiling_struct.h"

// 全文件作用域 using：让 SetFlag<HardEvent::...> / WaitFlag<HardEvent::...> 直接命中
// H14 / trap-015：禁 AscendC:: 前缀冗余声明
using namespace AscendC;

// ============================================================
// Kernel 侧辅助函数（int64_t* 接口；device 端无 std::vector，trap-008）
// 与 host 端 op_host/arch35/lamb_apply_weight_assign_tiling_arch35.h 同款 inline，
// 签名一致便于交叉验证
// ============================================================

// GetCoreRange：本核处理的 [start, end) tile 区间
//   tiling 端 MultiCoreSplit 约定：前 cores_tail 个核多 1 tile，其余拿 tiles_main 个
__aicore__ inline void LambWaGetCoreRange(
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
__aicore__ inline int64_t LambWaGetUBSplitRange(
    int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

// FlatToEffectiveCoord：flat ∈ [0, total_tiles) → eff_coord[RANK]
//   a_o 是 flatten 的最内维；切分轴 coord 用元素起始下标 = a_o_off × a_i；
//   内侧轴起始坐标全为 0（按整体搬入）
__aicore__ inline void LambWaFlatToEffectiveCoord(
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
__aicore__ inline int64_t LambWaCalcInputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++) offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t LambWaCalcOutputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++) offset += eff_coord[d] * strides[d];
    return offset;
}

// CalcOutputTransferCount：本 tile 输出 GM 搬出元素数
//   切分轴 normal_shape=1（out_param 与 max_bro_shape 同形 → 永远 a_i_seg 份）
__aicore__ inline int64_t LambWaCalcOutputTransferCount(
    const int64_t* normal_shape, int64_t rank, int64_t split_axis, int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++) inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

// ============================================================
// VF 函数前向声明（实现在文件末尾）
//   2 个自定义 VF（VF1 / VF4 in design §B.1），全部以 <float> 实例化
//   （计算永远 fp32，Phase 1 §1.1 冻结）
//
//   VF5/VF6/VF7（design/02 §B.1 §B.3）走 AscendC::Mul / AscendC::Sub 直用，
//   不需要自定义 VF（design §B.3 明确许可）
// ============================================================

// VF-A：AddSelGNormPlusVF<T>   dst = (g_norm == 0) ? g_norm + 1 : g_norm   (S 类，3 步链)
//   覆盖 N1（vcmpsel(eq, g_norm, 0, g_norm+1, g_norm)）
template <typename T>
__simd_vf__ inline void AddSelGNormPlusVF(
    __ubuf__ T* dstAddr, __ubuf__ T* gNormAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF-B：RatioFullVF<T>   dst = (w_norm > 0) ? ((g_norm > 0) ? (w_norm / g_norm_plus) : 1.0) : 1.0   (S 类，5 步链)
//   覆盖 N2 + N3 + N4（嵌套 vcmpsel）
template <typename T>
__simd_vf__ inline void RatioFullVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* wNormAddr, __ubuf__ T* gNormAddr, __ubuf__ T* gNormPlusAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// ============================================================
// LambApplyWeightAssignKernel — broadcast 5 入 1 出
//   模板参数：
//     T   ：输入 dtype（fp32 / fp16；bf16 已禁用，design §1.1 冻结）
//     RANK：实际 rank 上限（4 / 8 两档，由 TilingKey 编译期分发）
//   编译期常量：
//     ND       = min(RANK, 5)  —— NDDMA 维度上限（CANN API MultiCopyParams dim ≤ 5）
//     NEED_CAST = (sizeof(T) == 2)：入出两侧 Cast 升降精度（路径 A）
//   UB 槽位分配（fp32 路径 P=2，2 块 F slot + 7 块 S slot；
//                fp16 路径 P=4，4 块 F slot（F0/F1 持 half + F_CASTIN/F_CASTIN2 持 fp32）+ 7 块 S slot）：
//     fp32 (P=2)：
//       slot_F[0..1]：F 类 TBuf，125824 B
//       slot_S[0..6]：S 类 TBuf，与 F slot 同 per_buf_bytes（简化调度）
//     fp16 (P=4)：
//       slot_F[0..3]：F 类 TBuf，62912 B
//         （F0/F1 主张量 half slot；F_CASTIN/F_CASTIN2 主张量 fp32 中间槽，
//          F_CASTOUT 与 F_CASTIN2 物理共槽——视图复用）
//       slot_S[0..6]：S 类 TBuf
//
// F slot 跨步语义（与 design/05-hold-law.md 三态表对齐）：
//   slot_F[0]：update → update_with_lr(N5) → ratio_update_with_lr(N6)
//   slot_F[1]：input_param → out_param(N7) → CopyOut
//   slot_F[2]（fp16 only，F_CASTIN）：update_fp32 → update_with_lr_fp32 → ratio_update_with_lr_fp32
//   slot_F[3]（fp16 only，F_CASTIN2/F_CASTOUT）：input_param_fp32 → out_param_fp32 → out_param_half
//
// S slot 语义（NDDMA replicate broadcast）：
//   slot_S[0]：w_norm
//   slot_S[1]：g_norm
//   slot_S[2]：inputlr
//   slot_S[3]：g_norm_plus（VF1 输出）
//   slot_S[4]：ratio（VF4 输出）
//   slot_S[5..6]：备用
// ============================================================
template <typename T, int64_t RANK>
class LambApplyWeightAssignKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    // dtype 编译期分支（与 xlogy / lamb_apply_optimizer_assign 同款）
    //   sizeof(T) == 2 → fp16，需 Cast 升 fp32
    //   sizeof(T) == 4 → fp32，无 Cast
    static constexpr bool IS_HALF      = (sizeof(T) == 2);
    static constexpr bool NEED_CAST    = IS_HALF;
    // 物理 F slot 总数（H13 命名常量化；与 design/03 §5 一致）
    static constexpr int  NUM_F_FP32   = kPhysNodesFp32;  // = 2
    static constexpr int  NUM_F_FP16   = kPhysNodesFp16;  // = 4
    static constexpr int  NUM_F        = NEED_CAST ? NUM_F_FP16 : NUM_F_FP32;
    // 物理 S slot 总数：fp32 路径 7 块；fp16 路径 9 块（trap-022 修复 +2 块独立 Cast dst）
    static constexpr int  NUM_S_FP32   = kNumSFp32;       // = 7
    static constexpr int  NUM_S_FP16   = kNumSFp16;       // = 9
    static constexpr int  NUM_S        = NEED_CAST ? NUM_S_FP16 : NUM_S_FP32;

    TPipe pipe_;
    const LambApplyWeightAssignTilingData<RANK>* td_;
    GlobalTensor<T> gmIn_[kMaxInputSlots];   // 5 路 input（H13 禁魔数）
    GlobalTensor<T> gmOut_[kMaxOutputSlots]; // 1 路 output（H13）

    // F slot：fp32 路径 2 块；fp16 路径 4 块（额外 castin / castin2，F_castout 与 castin2 物理共槽）
    TBuf<TPosition::VECCALC> buf_F_[NUM_F_FP16];   // 编译期最大尺寸 4，fp32 路径只用前 2 块
    // S slot：编译期按最大值（9）分配，fp32 路径只用前 7 块
    TBuf<TPosition::VECCALC> buf_S_[NUM_S_FP16];

    // NDDMA 静态参数：N_IN=5 路独立（trap-002 强制；H3：scalar 也走 NDDMA）
    MultiCopyParams<T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaOuterIters_[kMaxInputSlots];  // RANK > 5 时外层折叠次数
    int64_t nddma_dims_;                        // 实际填的 NDDMA 维度数

    // F slot 语义常量（与 design/05-hold-law.md §3 三态表一致；非魔数）
    static constexpr int F_SLOT_0       = 0;   // update → update_with_lr → ratio_update_with_lr
    static constexpr int F_SLOT_1       = 1;   // input_param → out_param
    static constexpr int F_CASTIN       = 2;   // fp16 only：update_fp32 → ... → ratio_update_with_lr_fp32
    static constexpr int F_CASTIN2      = 3;   // fp16 only：input_param_fp32 → out_param_fp32 → out_param_half(视图)

    // S slot 语义常量
    static constexpr int S_SLOT_0       = 0;   // w_norm（fp32 路径 fp32；fp16 路径 half 输入 buffer）
    static constexpr int S_SLOT_1       = 1;   // g_norm（fp32 路径 fp32；fp16 路径 half 输入 buffer）
    static constexpr int S_SLOT_2       = 2;   // inputlr（fp32 路径 fp32；fp16 路径 half 输入 buffer）
    static constexpr int S_SLOT_3       = 3;   // g_norm_plus（VF1 输出 fp32）
    static constexpr int S_SLOT_4       = 4;   // ratio（VF4 输出 fp32）
    static constexpr int S_SLOT_5       = 5;   // fp16 路径 w_norm fp32（trap-022：Cast dst ≠ src）
    static constexpr int S_SLOT_6       = 6;   // fp16 路径 g_norm fp32（trap-022：Cast dst ≠ src）

    // fp16 only：Cast in-place 修复新增 2 个 S 槽（trap-022）
    static constexpr int S_SLOT_7       = 7;   // fp16 路径 inputlr fp32（Cast dst）
    static constexpr int S_SLOT_8       = 8;   // fp16 路径 out_param half（输出 Cast dst）

    // Input 通道索引（与 OpDef 顺序对齐）
    //   3 路 scalar：wNorm, gNorm, inputLr = 0..2
    //   2 路主张量：update, inputParam = 3..4
    static constexpr int IN_W_NORM      = 0;
    static constexpr int IN_G_NORM      = 1;
    static constexpr int IN_INPUTLR     = 2;
    static constexpr int IN_UPDATE      = 3;
    static constexpr int IN_INPUT_PARAM = 4;

    // Output 通道索引
    //   output0 = outParam
    static constexpr int OUT_OUT_PARAM  = 0;

public:
    // ============================================================
    // Init：注册 GM 通道 + 初始化 UB buffer + 预算 NDDMA 静态参数
    //   - SetGlobalBuffer 标准模式（H8 豁免：跨地址 cast 仅在 SetGlobalBuffer 内合法）
    //   - per_buf_bytes 来自 TilingData（host 端已 32B 对齐，design §5.5）
    //   - NDDMA 静态预算：切分轴 loopSize 占位 0（trap-002，运行时 CopyInOne 内更新）；
    //     非切分轴 loopSize = max_bro_shape[d]；loopSrcStride 直接传 input_strides
    //     （3 路 scalar 全 0 stride，硬件随路 broadcast；trap-014 NDDMA nd = RANK-1-d）
    // ============================================================
    __aicore__ inline void Init(
        GM_ADDR* inputs, GM_ADDR* outputs,
        const LambApplyWeightAssignTilingData<RANK>* td)
    {
        td_ = td;
        // SetGlobalBuffer 标准模式（H8 豁免跨地址 cast）
        for (int i = 0; i < kMaxInputSlots; i++) {
            gmIn_[i].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputs[i]));
        }
        for (int i = 0; i < kMaxOutputSlots; i++) {
            gmOut_[i].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputs[i]));
        }
        // F slot 分配：fp32 路径分配 2 块；fp16 路径分配 4 块
        for (int i = 0; i < NUM_F; i++) {
            pipe_.InitBuffer(buf_F_[i], td_->per_buf_bytes);
        }
        // S slot 分配：7 块，与 F slot 同 per_buf_bytes（简化调度；
        //   注：NDDMA replicate 后 scalar 沿 broadcast 维填满 tile，需同 F 尺寸）
        for (int i = 0; i < NUM_S; i++) {
            pipe_.InitBuffer(buf_S_[i], td_->per_buf_bytes);
        }

        // 预算 N_IN=5 路 NDDMA 静态参数（trap-002：类成员，非栈变量）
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
                // loopSrcStride 元素单位（3 路 scalar 全 0 → 硬件随路 broadcast）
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
    //   - V_MTE2 反向同步：F slot 在 8 micro-step 内多次复用
    //     （详见 ProcessFP32 / ProcessHalfCast 同步注释 + design/05-hold-law.md §4/§5）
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
        LambWaGetCoreRange(GetBlockIdx(),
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
            int64_t a_i_seg = LambWaGetUBSplitRange(
                flat % td_->split.a_o, td_->split.a_o,
                td_->split.a_i, td_->split.a_i_tail);
            int64_t count = a_i_seg * inner_count;
            LambWaFlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                                       td_->split.axis, td_->split.a_i,
                                       td_->split.a_o, coord);

            // 跨迭代环形 barrier（MTE3→MTE2）：上轮 CopyOut 已搬走输出，本轮 CopyIn
            // 才允许覆写共享 slot（首轮跳过）
            if (flat != start) {
                WaitFlag<HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            }

            // dtype 编译期分发（H10：2 个自定义 VF 走 asc_vf_call；3 处 Mul/Mul/Sub 基础 API 直用）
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
    // ProcessFP32：fp32 主路径（P=2，与 design/02-pseudo.md §7-b 8 micro-step opt 计算流逐行对齐）
    //
    // 8 step 三态表（精简版，完整版见 design/05-hold-law.md §4）：
    //   Step1  CopyIn 3 scalar (w_norm/g_norm/inputlr) → S0/S1/S2     alive(S)={S0,S1,S2}
    //   Step2  VF1 AddSelGNormPlusVF → S3=g_norm_plus                  alive(S)={S0,S1,S2,S3}
    //   Step3  VF4 RatioFullVF → S4=ratio                              alive(S)={S2,S4}（S0/S1/S3 used）
    //   Step4  V→MTE2 反向同步; CopyIn update → F0                      alive(F)={F0}, alive(S)={S2,S4}
    //   Step5  N5 Mul: F0 = F0 × S2 → update_with_lr（F0 覆写）         alive(F)={F0}, alive(S)={S4}
    //   Step6  V→MTE2 反向同步; CopyIn input_param → F1                 alive(F)={F0,F1}, alive(S)={S4}  ← P_FP32=2
    //   Step7  N6 Mul: F0 = S4 × F0 → ratio_update_with_lr             alive(F)={F0,F1}, alive(S)={}
    //          N7 Sub: F1 = F1 - F0 → out_param（F1 覆写）              alive(F)={F1}（F0 used）        ← P 持平
    //   Step8  V→MTE3; CopyOut F1 → out_param_gm
    //
    // 持有法则：每个"× → ✓"覆写点都对应一次 V→MTE2 反向同步对（Set 在 V 读末，Wait 在
    // 下一次 MTE2 写前），具体配对位置见 design/05-hold-law.md §6 同步推导表
    // ============================================================
    __aicore__ inline void ProcessFP32(
        const int64_t* coord, int64_t a_i_seg, int32_t count,
        int32_t evMTE2toV, int32_t evVtoMTE2, int32_t evVtoMTE3)
    {
        // ---------- Step1: CopyIn 3 scalar (NDDMA replicate broadcast) ----------
        CopyInOne(coord, IN_W_NORM,  S_SLOT_0 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_G_NORM,  S_SLOT_1 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_INPUTLR, S_SLOT_2 + NUM_F_FP16, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);    // 同步对 #1: MTE2 → V
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);

        // ---------- Step2: VF1 AddSelGNormPlusVF → S3 = g_norm_plus ----------
        // VF1: g_norm_plus = (g_norm == 0) ? g_norm + 1 : g_norm
        // 【Phase 7C runtime fix】GetBufFloat() 根据 slot 索引决定走 F/S 槽：
        //   slot < NUM_F_FP16(=4) → buf_F_[slot]
        //   slot >= NUM_F_FP16    → buf_S_[slot - NUM_F_FP16]
        // 所以 S 槽访问必须传 S_SLOT_X + NUM_F_FP16，与 CopyInOne 调用一致。
        // 原 BUG：直接传 S_SLOT_3=3 → GetBufFloat(3) 落到 buf_F_[3]，
        //         而 fp32 路径只 InitBuffer 了 buf_F_[0..1]，buf_F_[3] 物理地址未初始化 →
        //         VF write/read 触发 MTE OOB（aclError 507035 / errcode 263,82 与 271）。
        CallAddSelGNormPlusVF(S_SLOT_3 + NUM_F_FP16,
                              S_SLOT_1 + NUM_F_FP16, count);

        // ---------- Step3: VF4 RatioFullVF → S4 = ratio ----------
        // VF4: ratio = (w_norm > 0) ? ((g_norm > 0) ? (w_norm / g_norm_plus) : 1.0) : 1.0
        CallRatioFullVF(S_SLOT_4 + NUM_F_FP16,
                        S_SLOT_0 + NUM_F_FP16,
                        S_SLOT_1 + NUM_F_FP16,
                        S_SLOT_3 + NUM_F_FP16, count);
        // 至此 S[0]/S[1]/S[3] used；S[2]/S[4] alive

        // ---------- Step4: V→MTE2 反向同步; CopyIn update → F0 ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);    // 同步对 #2: V → MTE2（保护 F0 覆写）
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_UPDATE, F_SLOT_0, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);    // 同步对 #3: MTE2 → V
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);

        // ---------- Step5: N5 Mul → update_with_lr 落 F0（dst 覆写 update slot） ----------
        // VF5/N5: update_with_lr = update × inputlr_brc
        Mul(buf_F_[F_SLOT_0].template Get<float>(),
            buf_F_[F_SLOT_0].template Get<float>(),
            buf_S_[S_SLOT_2].template Get<float>(),
            count);
        // 至此 S[2] used；F[0]=update_with_lr, S[4]=ratio alive

        // ---------- Step6: V→MTE2 反向同步; CopyIn input_param → F1 (ASSUMPTION-11 推迟 CopyIn) ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);    // 同步对 #4: V → MTE2（保护 F1 覆写）
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_INPUT_PARAM, F_SLOT_1, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);    // 同步对 #5: MTE2 → V
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
        // 此时 alive(F)={F0=update_with_lr, F1=input_param}, alive(S)={S4=ratio}  ← P_FP32=2

        // ---------- Step7: N6 Mul → F0=ratio_update_with_lr; N7 Sub → F1=out_param ----------
        // VF6/N6: ratio_update_with_lr = ratio_brc × update_with_lr（dst 覆写 F0）
        Mul(buf_F_[F_SLOT_0].template Get<float>(),
            buf_S_[S_SLOT_4].template Get<float>(),     // ratio
            buf_F_[F_SLOT_0].template Get<float>(),     // update_with_lr
            count);
        // VF7/N7: out_param = input_param − ratio_update_with_lr（dst 覆写 F1）
        Sub(buf_F_[F_SLOT_1].template Get<float>(),
            buf_F_[F_SLOT_1].template Get<float>(),     // input_param
            buf_F_[F_SLOT_0].template Get<float>(),     // ratio_update_with_lr
            count);
        // 至此 S[4] used, F[0] used；F[1]=out_param alive

        // ---------- Step8: V→MTE3; CopyOut F1 → out_param_gm ----------
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);    // 同步对 #6: V → MTE3
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT_OUT_PARAM, F_SLOT_1, a_i_seg);
    }

    // ============================================================
    // ProcessHalfCast：fp16 路径（路径 A：升 fp32 后走与 ProcessFP32 同骨架）
    //
    // 关键策略（与 lamb_apply_optimizer_assign / xlogy fp16 path 同套）：
    //   1) 主张量 CopyIn 后 Cast(half→float, CAST_NONE)，**独立 TBuf**（F_CASTIN/F_CASTIN2，
    //      trap-022：Cast 4 参 + 不可 in-place）
    //   2) 【Phase 7D trap-022 修复】3 路 scalar Cast 也必须 dst ≠ src TBuf：
    //      half 输入落 S0/S1/S2，fp32 dst 用 S5/S6/S7（专供 Cast 的独立槽位）
    //      原 in-place 实现（dst/src 同 buf_S_[X] 不同视图）即便 dst 字节量更大也命中 trap-022
    //      硬件不支持（NPU 实跑 fp16 通过率仅 33.3%，max_abs_err ≥ 1e3 或 inf 验证）。
    //   3) CopyOut 前 Cast(float→half, CAST_RINT)，独立 dst 用 S_SLOT_8（替代原 F_CASTIN2 in-place）
    //
    // 详细 fp16 sub-table 见 design/05-hold-law.md §5
    // ============================================================
    __aicore__ inline void ProcessHalfCast(
        const int64_t* coord, int64_t a_i_seg, int32_t count,
        int32_t evMTE2toV, int32_t evVtoMTE2, int32_t evVtoMTE3)
    {
        // ---------- Step1: CopyIn 3 scalar (half) + Cast 升 fp32（dst≠src TBuf）----------
        CopyInOne(coord, IN_W_NORM,  S_SLOT_0 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_G_NORM,  S_SLOT_1 + NUM_F_FP16, a_i_seg);
        CopyInOne(coord, IN_INPUTLR, S_SLOT_2 + NUM_F_FP16, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
        // 【Phase 7D trap-022 修复】Scalar Cast (half→float, CAST_NONE)：
        //   dst → buf_S_[5/6/7]（fp32 独立槽位），src → buf_S_[0/1/2]（half 原槽）
        //   原 in-place 同 buf 不同视图实现命中 trap-022 反例（硬件不支持），
        //   NPU 实跑 fp16 通过率仅 33.3% 已验证。
        Cast(buf_S_[S_SLOT_5].template Get<float>(),     // w_norm fp32 → S5
             buf_S_[S_SLOT_0].template Get<T>(),         // w_norm half ← S0
             RoundMode::CAST_NONE, count);
        Cast(buf_S_[S_SLOT_6].template Get<float>(),     // g_norm fp32 → S6
             buf_S_[S_SLOT_1].template Get<T>(),         // g_norm half ← S1
             RoundMode::CAST_NONE, count);
        Cast(buf_S_[S_SLOT_7].template Get<float>(),     // inputlr fp32 → S7
             buf_S_[S_SLOT_2].template Get<T>(),         // inputlr half ← S2
             RoundMode::CAST_NONE, count);

        // ---------- Step2~3: VF1 / VF4（全 fp32 寄存器链）----------
        // 【Phase 7D trap-022 修复】VF 读 fp32 scalar 改从 S5/S6/S7（Cast dst 独立槽位）
        // VF1: AddSelGNormPlusVF(dst=S3, g_norm=S6)
        CallAddSelGNormPlusVF(S_SLOT_3 + NUM_F_FP16,
                              S_SLOT_6 + NUM_F_FP16, count);
        // VF4: RatioFullVF(dst=S4, w_norm=S5, g_norm=S6, g_norm_plus=S3)
        CallRatioFullVF(S_SLOT_4 + NUM_F_FP16,
                        S_SLOT_5 + NUM_F_FP16,
                        S_SLOT_6 + NUM_F_FP16,
                        S_SLOT_3 + NUM_F_FP16, count);

        // ---------- Step4: V→MTE2; CopyIn update (half) → F0; Cast → F_CASTIN (fp32) ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_UPDATE, F_SLOT_0, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
        // trap-022: Cast 4 参 + 独立 TBuf（F_CASTIN ≠ F_SLOT_0）
        Cast(buf_F_[F_CASTIN].template Get<float>(),
             buf_F_[F_SLOT_0].template Get<T>(),
             RoundMode::CAST_NONE, count);
        // F[0] used (half data 已 Cast 出)；F_CASTIN = alive[update_fp32]

        // ---------- Step5: N5 Mul → F_CASTIN = update_with_lr_fp32（dst 覆写 F_CASTIN） ----------
        // 【Phase 7D trap-022 修复】inputlr fp32 改从 S_SLOT_7 读
        Mul(buf_F_[F_CASTIN].template Get<float>(),
            buf_F_[F_CASTIN].template Get<float>(),
            buf_S_[S_SLOT_7].template Get<float>(),     // inputlr fp32 ← S7
            count);
        // S[7] used；F_CASTIN = alive[update_with_lr_fp32]

        // ---------- Step6: V→MTE2; CopyIn input_param (half) → F1; Cast → F_CASTIN2 (fp32) ----------
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2);
        CopyInOne(coord, IN_INPUT_PARAM, F_SLOT_1, a_i_seg);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV);
        // trap-022: Cast 4 参 + 独立 TBuf（F_CASTIN2 ≠ F_SLOT_1）
        Cast(buf_F_[F_CASTIN2].template Get<float>(),
             buf_F_[F_SLOT_1].template Get<T>(),
             RoundMode::CAST_NONE, count);
        // F[1] used；F_CASTIN2 = alive[input_param_fp32]
        // 此时 alive(F_fp32)={F_CASTIN=update_with_lr, F_CASTIN2=input_param}, alive(S)={S4=ratio}

        // ---------- Step7: N6 Mul + N7 Sub（全 fp32） ----------
        Mul(buf_F_[F_CASTIN].template Get<float>(),
            buf_S_[S_SLOT_4].template Get<float>(),         // ratio
            buf_F_[F_CASTIN].template Get<float>(),         // update_with_lr_fp32
            count);
        Sub(buf_F_[F_CASTIN2].template Get<float>(),
            buf_F_[F_CASTIN2].template Get<float>(),        // input_param_fp32
            buf_F_[F_CASTIN].template Get<float>(),         // ratio_update_with_lr_fp32
            count);
        // S[4] used, F_CASTIN used；F_CASTIN2 = alive[out_param_fp32]

        // ---------- Step8: Cast(float→half, CAST_RINT) → S_SLOT_8（独立 dst）; CopyOut ----------
        // 【Phase 7D trap-022 修复】输出 Cast dst 改用 buf_S_[8]（half 视图），独立 TBuf
        // 替代原 F_CASTIN2 in-place（同 buf 不同 dtype 视图命中 trap-022 反例）。
        Cast(buf_S_[S_SLOT_8].template Get<T>(),            // out_param half → S8
             buf_F_[F_CASTIN2].template Get<float>(),       // out_param fp32 ← F_CASTIN2
             RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3);
        // CopyOut 从 S_SLOT_8 读 half 数据搬到 GM
        CopyOutOne(coord, OUT_OUT_PARAM, S_SLOT_8 + NUM_F_FP16, a_i_seg);
    }

    // ============================================================
    // 槽位访问辅助：slot 编号约定
    //   - slot < NUM_F_FP16：F slot（buf_F_[slot]）
    //   - slot >= NUM_F_FP16：S slot（buf_S_[slot - NUM_F_FP16]）
    //
    // 调用方在 ProcessFP32 / ProcessHalfCast 用 S_SLOT_X + NUM_F_FP16 作为 slot 索引
    // 内部 CopyInOne / CallXxxVF 都通过本辅助函数取到正确 TBuf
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
    // CallAddSelGNormPlusVF：H10 VF 强制调用包装（VF1：S 类 3 步链）
    //   dst = (g_norm == 0) ? g_norm + 1 : g_norm
    // ============================================================
    __aicore__ inline void CallAddSelGNormPlusVF(
        int dstSlot, int gNormSlot, int32_t count)
    {
        constexpr uint32_t oneRepeatSize = GetVecLen() / sizeof(float);
        uint16_t repeatTimes = CeilDivision(
            static_cast<uint32_t>(count), oneRepeatSize);
        __ubuf__ float* dstAddr   = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(dstSlot).GetPhyAddr());
        __ubuf__ float* gNormAddr = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(gNormSlot).GetPhyAddr());
        asc_vf_call<AddSelGNormPlusVF<float>>(
            dstAddr, gNormAddr,
            static_cast<uint32_t>(count), oneRepeatSize, repeatTimes);
    }

    // ============================================================
    // CallRatioFullVF：H10 VF 强制调用包装（VF4：S 类 5 步链）
    //   dst = (w_norm > 0) ? ((g_norm > 0) ? (w_norm / g_norm_plus) : 1.0) : 1.0
    // ============================================================
    __aicore__ inline void CallRatioFullVF(
        int dstSlot, int wNormSlot, int gNormSlot, int gNormPlusSlot, int32_t count)
    {
        constexpr uint32_t oneRepeatSize = GetVecLen() / sizeof(float);
        uint16_t repeatTimes = CeilDivision(
            static_cast<uint32_t>(count), oneRepeatSize);
        __ubuf__ float* dstAddr        = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(dstSlot).GetPhyAddr());
        __ubuf__ float* wNormAddr      = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(wNormSlot).GetPhyAddr());
        __ubuf__ float* gNormAddr      = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(gNormSlot).GetPhyAddr());
        __ubuf__ float* gNormPlusAddr  = reinterpret_cast<__ubuf__ float*>(
            GetBufFloat(gNormPlusSlot).GetPhyAddr());
        asc_vf_call<RatioFullVF<float>>(
            dstAddr, wNormAddr, gNormAddr, gNormPlusAddr,
            static_cast<uint32_t>(count), oneRepeatSize, repeatTimes);
    }

    // ============================================================
    // CopyInOne：NDDMA 单路 CopyIn（H3 强制：5 路 input 全走 NDDMA）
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
        int64_t off = LambWaCalcInputOffset(coord, td_->input_strides[inputIdx], RANK);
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
        int64_t off = LambWaCalcOutputOffset(
            coord, td_->output_strides[outputIdx], RANK);
        int64_t cnt = LambWaCalcOutputTransferCount(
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
// VF-A: AddSelGNormPlusVF<T>   dst = (g_norm == 0) ? g_norm + 1 : g_norm
//   覆盖 N1（vcmpsel(eq, g_norm, 0, g_norm+1, g_norm)）
//   寄存器链：LoadAlign g_norm → Duplicate(1)/Duplicate(0) → Add(g+1) → CmpEq(g, 0)
//             → Sel(cmp, g+1, g) → StoreAlign dst
// ============================================================
template <typename T>
__simd_vf__ inline void AddSelGNormPlusVF(
    __ubuf__ T* dstAddr, __ubuf__ T* gNormAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> rGNorm, rOne, rZero, rGNormPlus, rDst;
    AscendC::Reg::MaskReg cmpMask, mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // 载入 g_norm
        AscendC::Reg::LoadAlign(rGNorm, gNormAddr, aReg);

        // 常量 1 / 0 寄存器内构造（[c] RegBase 常量融合）
        // 参考：cann-9.0.0-beta.2/.../reg_compute/kernel_reg_compute_vec_duplicate_intf_impl.h
        AscendC::Reg::Duplicate<T>(rOne,  static_cast<T>(1), mask);
        AscendC::Reg::Duplicate<T>(rZero, static_cast<T>(0), mask);

        // N1 step 1: g_norm + 1
        AscendC::Reg::Add(rGNormPlus, rGNorm, rOne, mask);
        // N1 step 2: g_norm == 0 → cmpMask（真实 API：Compare<T, CMPMODE::EQ>，dst 通过参数返回）
        AscendC::Reg::Compare<T, AscendC::CMPMODE::EQ>(cmpMask, rGNorm, rZero, mask);
        // N1 step 3: Select(dst, src0=g+1, src1=g, mask=cmpMask)
        //   真实 API 签名 Select<T>(U& dst, U& src0, U& src1, MaskReg& mask)
        //   语义：mask=1 取 src0，mask=0 取 src1
        AscendC::Reg::Select<T>(rDst, rGNormPlus, rGNorm, cmpMask);

        // 写出
        AscendC::Reg::StoreAlign(dstAddr, rDst, aReg, mask);
    }
}

// ============================================================
// VF-B: RatioFullVF<T>   dst = (w_norm > 0) ? ((g_norm > 0) ? (w_norm / g_norm_plus) : 1.0) : 1.0
//   覆盖 N2 + N3 + N4（嵌套 vcmpsel 5 步链）
//   寄存器链：LoadAlign w_norm/g_norm/g_norm_plus → Duplicate(1)/Duplicate(0)
//             → Div(w / g+) → CmpGt(g, 0) → Sel(cmpG, w_over_g, 1)
//             → CmpGt(w, 0) → Sel(cmpW, inner_sel, 1) → StoreAlign dst
// ============================================================
template <typename T>
__simd_vf__ inline void RatioFullVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* wNormAddr, __ubuf__ T* gNormAddr, __ubuf__ T* gNormPlusAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> rWNorm, rGNorm, rGNormPlus, rOne, rZero;
    AscendC::Reg::RegTensor<T> rWOverG, rInnerSel, rDst;
    AscendC::Reg::MaskReg cmpG, cmpW, mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // 载入 w_norm / g_norm / g_norm_plus
        AscendC::Reg::LoadAlign(rWNorm,     wNormAddr,     aReg);
        AscendC::Reg::LoadAlign(rGNorm,     gNormAddr,     aReg);
        AscendC::Reg::LoadAlign(rGNormPlus, gNormPlusAddr, aReg);

        // 常量 1 / 0 寄存器内构造（[c] RegBase 常量融合）
        AscendC::Reg::Duplicate<T>(rOne,  static_cast<T>(1), mask);
        AscendC::Reg::Duplicate<T>(rZero, static_cast<T>(0), mask);

        // N2: w / g_norm_plus（分母经 N1 零保护安全）
        AscendC::Reg::Div(rWOverG, rWNorm, rGNormPlus, mask);
        // N3 step 1: g_norm > 0 → cmpG（真实 API：Compare<T, CMPMODE::GT>）
        AscendC::Reg::Compare<T, AscendC::CMPMODE::GT>(cmpG, rGNorm, rZero, mask);
        // N3 step 2: inner_sel = (g > 0) ? w_over_g : 1.0
        //   Select<T>(dst, src0=w_over_g, src1=1.0, mask=cmpG)
        AscendC::Reg::Select<T>(rInnerSel, rWOverG, rOne, cmpG);
        // N4 step 1: w_norm > 0 → cmpW
        AscendC::Reg::Compare<T, AscendC::CMPMODE::GT>(cmpW, rWNorm, rZero, mask);
        // N4 step 2: ratio = (w > 0) ? inner_sel : 1.0
        AscendC::Reg::Select<T>(rDst, rInnerSel, rOne, cmpW);

        // 写出
        AscendC::Reg::StoreAlign(dstAddr, rDst, aReg, mask);
    }
}
