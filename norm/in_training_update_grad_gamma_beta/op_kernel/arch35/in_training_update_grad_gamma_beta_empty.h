/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_kernel/arch35/in_training_update_grad_gamma_beta_empty.h
 * =============================================================================
 * Role: INTrainingUpdateGradGammaBeta empty-tensor kernel class (tilingKey = 2,
 *       空 tensor 短路；EMPTY_A / EMPTY_R 共用，kernel 内按 usedCoreNum 区分)
 *       on arch35 (Ascend 950).
 *
 * SOURCE OF TRUTH:
 *   - design/branches/DESIGN-BRANCH-2.md §3 整体计算流程（无输入侧流水：
 *     EMPTY_A 零计算零 IO 全核早退；EMPTY_R 单段「Duplicate(0) → CopyOut」
 *     串行流）/ §4 UB 内存规划（kPhysNodes=1：仅 postBuf 一份，封顶 64KB，
 *     EMPTY_A 为 0 不分配、不开 double buffer）/ §5.1 Init / §5.2 无 CopyIn /
 *     §5.3 Compute（VF 链 = Duplicate(0.0f) 常量固化一次）/ §5.4 CopyOut
 *     单路径 dense / §5.5 Sync（持有法则 trace：轮内 RAW V_MTE3 + 跨
 *     processIdx 轮 WAR MTE3_V，全局首末轮跳旗规则）
 *   - design/Kernel.md §9.9 空 tensor kernel（DuplicateEmptyROutputVf 范式
 *     源码 + CopyOut 单路径 dense 口径）+ §9.2 Tuple Reduce（N_REDUCES=2：
 *     0 = pd_gamma、1 = pd_beta；全局首轮跳 WaitFlag、全局末轮跳 SetFlag）
 *
 * 本分支与 base/group 的结构差异（DESIGN-BRANCH-2.md）：
 *   - 无 CopyIn（empty 不搬入输入——res_gamma/res_beta 完全不读、不绑定）；
 *   - 无 PreElewise / 二分缓存树 / ReduceSum / PostElewise（纯常量固化：
 *     kEmptyROutputValue = 0.0f，空集求和 = 0 是数学恒等式而非浮点计算）；
 *   - 唯一 buffer = postBuf（Duplicate(0.0f) 落点 = CopyOut 源，同一物理槽
 *     先写后读，TBuf 深度 1）；
 *   - EMPTY_A（任一非归约维 Ri=0，优先）：usedCoreNum=0 → 全核早退（两轮
 *     processIdx 同判），零计算零 IO 无同步，无 buffer 分配；
 *   - EMPTY_R（N=0 ∧ 其余维全 >0）：blockIdx → [aStart,aEnd) 按元素数切 +
 *     大小核均衡，Duplicate(0.0f) 一次 → for CopyOut 按 aOff 步进写 GM
 *     （输出 dim0 置 1、A 轴 dense；尾块 aEnd=min(aEnd,aTotal) 钳制）；
 *   - 无跨核同步（empty 不调用 SyncAll，host 不设 ScheduleMode）。
 * =============================================================================
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_EMPTY_H
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_EMPTY_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "in_training_update_grad_gamma_beta_tiling_data.h"
#include "in_training_update_grad_gamma_beta_struct.h"

namespace NsINTrainingUpdateGradGammaBeta {

using namespace AscendC;

// 空集求和值（DESIGN-BRANCH-2.md §1 编译期常量取值表：reducer = sum → 0；
// 对照 mean 类算子为 NaN——本算子纯 sum 无此分叉）。它以参数形式传入 VF
// （Kernel.md §9.9：常量经参数传入、VF 保持纯函数），不是 TilingData 字段。
constexpr float kEmptyROutputValue = 0.0f;

// ─────────────────────────────────────────────────────────────────────────────
// 空 tensor 共享 VF 链（Kernel.md §9.9 范式源码；__simd_vf__ C 函数格式，非类成员）
// ─────────────────────────────────────────────────────────────────────────────

// Duplicate 常量固化：dst[0..count) = value（EMPTY_R 唯一计算步——空集求和值
// 解析固化为常量，对应 Overview.md 数学公式的空集约定 Σ_∅ = 0；无浮点累加、
// 无精度敏感步、无中间量 dtype 分叉）
template <typename T>
__simd_vf__ inline void DuplicateEmptyROutputVfImpl(__ubuf__ T* dst, T value, uint32_t count, uint16_t repU16)
{
    constexpr uint32_t VL = 256 / sizeof(T); // 寄存器 VL（元素数）：fp32=64（b16=128）
    AscendC::Reg::RegTensor<T> vReg;
    AscendC::Reg::Duplicate(vReg, value);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repU16; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(VL);
        mask = AscendC::Reg::UpdateMask<T>(remaining); // remaining 引用传递、自动递减
        AscendC::Reg::StoreAlign(dst + off, vReg, mask);
    }
}

// 调用侧（asc_vf_call 显式传递所有模板参数；repU16 由 count 向上取整）
template <typename T>
__aicore__ inline void DuplicateEmptyROutputVf(__ubuf__ T* dst, T value, uint32_t count)
{
    constexpr uint32_t VL = 256 / sizeof(T); // 与 impl 一致：fp32=64
    uint16_t repU16 = static_cast<uint16_t>((count + VL - 1) / VL);
    asc_vf_call<DuplicateEmptyROutputVfImpl<T>>(dst, value, count, repU16);
}

// ─────────────────────────────────────────────────────────────────────────────
// Empty kernel 类（tilingKey=2；kPhysNodes=1：仅 postBuf 一份；Tuple Reduce
// 双路复用同一份 buffer / 同一份 Empty TilingData，禁止 ×2）
// ─────────────────────────────────────────────────────────────────────────────
template <typename D_T>
class INTrainingUpdateGradGammaBetaEmptyKernel {
public:
    using DT = D_T;

    __aicore__ inline INTrainingUpdateGradGammaBetaEmptyKernel() {}

    // Empty 初始化（DESIGN-BRANCH-2.md §5.1）：仅绑定两路输出 GM（输入
    // res_gamma/res_beta 不读不绑定）+ 切分参数预读 + TBuf 分配（仅 EMPTY_R：
    // postBufSize > 0；EMPTY_A 为 0 跳过）+ eventID 预取（EMPTY_A 早退不触达）。
    __aicore__ inline void Init(GM_ADDR pd_gamma, GM_ADDR pd_beta,
                                const INTrainingUpdateGradGammaBetaEmptyTilingData* td, TPipe* pipe);

    // Empty 主流程（§5.3 编排 + §5.5 带同步版；Tuple Reduce processIdx ∈ {0,1}）：
    // EMPTY_A 全核早退；EMPTY_R blockIdx→[aStart,aEnd) → Duplicate(0.0f) 一次
    // → for CopyOut 按 aOff 步进（目标按 processIdx 分发 pd_gamma/pd_beta）。
    __aicore__ inline void Process(int64_t processIdx);

private:
    // CopyOut 单路径 dense（§5.4）：postBuf[aLen] → GM{pd_gamma|pd_beta}[aOff]
    __aicore__ inline void CopyOut(int64_t processIdx, int64_t aOff, int64_t aLen);

    // Tuple Reduce 双路数（Kernel.md §9.2：算子级编译期常量，不进 TilingKey/
    // TilingData；0 = pd_gamma、1 = pd_beta，与入口 for 循环轮次一致）。
    static constexpr int64_t N_REDUCES = 2;

    // ─── GM：Tuple Reduce 两路输出（Init 一次绑定；输入不读不绑定，§5.1/§5.2）───
    GlobalTensor<DT> pdGammaGm_; // processIdx=0 写入目标
    GlobalTensor<DT> pdBetaGm_;  // processIdx=1 写入目标
    // ─── UB：kPhysNodes=1，统一 TBuf（Kernel.md §9.1 规则 1，不用 TQue）；
    //     Duplicate(0.0f) 落点 = CopyOut 源，同一物理槽先写后读，无独立 tmpBuf ───
    TBuf<QuePosition::VECCALC> postBuf_;
    TPipe* pipe_ = nullptr;
    const INTrainingUpdateGradGammaBetaEmptyTilingData* td_ = nullptr;

    // ─── 切分参数预读（DESIGN-BRANCH-2.md §1 TilingData 消费点表）───
    int32_t usedCoreNum_ = 0;       // EMPTY_A: 0（全核早退）；EMPTY_R: 切分核数
    int64_t aTotal_ = 0;            // ∏(非归约维)（EMPTY_A 不读，填 0）
    int64_t aUbFactor_ = 0;         // 单 chunk a 元素数（核内 [aStart,aEnd) 步进粒度）
    int32_t aBigCoreCnt_ = 0;       // 大核个数（blockIdx→[aStart,aEnd) 映射）
    int64_t aBigCoreLoopCnt_ = 0;   // 每大核 chunk 数
    int64_t aSmallCoreLoopCnt_ = 0; // 每小核 chunk 数

    // ─── 事件 ID（§5.5 Event ID 分配表：2 类；Set/Wait 必须成对）───
    int32_t eV2Mte3Id_ = 0;  // 轮内 RAW：Duplicate(V 写 postBuf) → 本轮首条 CopyOut(MTE3 读)
    int32_t eMte3ToVId_ = 0; // 跨 processIdx 轮 WAR：round 0 末 CopyOut(MTE3 读) → round 1 Duplicate(V 覆写)
};

// ─── Init（DESIGN-BRANCH-2.md §5.1）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaEmptyKernel<D_T>::Init(
    GM_ADDR pd_gamma, GM_ADDR pd_beta, const INTrainingUpdateGradGammaBetaEmptyTilingData* td, TPipe* pipe)
{
    td_ = td;
    pipe_ = pipe;

    // GM 绑定：Tuple Reduce 两路输出（processIdx 分发目标，Kernel.md §9.2）；
    // 输入 res_gamma/res_beta 不绑定——empty 不搬入任何输入（§5.2 无 CopyIn）
    pdGammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(pd_gamma)); // processIdx=0 目标
    pdBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(pd_beta));   // processIdx=1 目标

    // 切分参数预读（kernel 消费点 = TilingData.md §2.2）
    usedCoreNum_ = td->usedCoreNum; // EMPTY_A: 0 → Process 全核早退；EMPTY_R: 切分核数
    aTotal_ = td->aTotal;           // EMPTY_A: 0（不读）
    aUbFactor_ = td->aUbFactor;
    aBigCoreCnt_ = td->aBigCoreCnt;
    aBigCoreLoopCnt_ = td->aBigCoreLoopCnt;
    aSmallCoreLoopCnt_ = td->aSmallCoreLoopCnt;

    // TBuf 分配：仅 EMPTY_R（postBufSize > 0）；EMPTY_A 为 0 → 跳过（§4：无任何 buffer）
    if (td->postBufSize > 0) {
        pipe_->InitBuffer(postBuf_, static_cast<uint32_t>(td->postBufSize));
    }

    // eventID 预取（范式约束：FetchEventID 获取，禁止硬编码；用途见 §5.5 Event ID
    // 分配表；EMPTY_A 早退不触达任何 flag）
    eV2Mte3Id_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));  // 轮内 RAW
    eMte3ToVId_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V)); // 跨轮 WAR
}

// ─── Process — empty 模板主流程（§5.3 编排 + §5.5 带同步版；Tuple Reduce 双路）───
// Set/Wait 全局配对审计（§5.5）：V_MTE3 每轮内 Set 1 次 ↔ Wait 1 次；
// MTE3_V 全局 Set 1 次（round 0 末）↔ Wait 1 次（round 1 初）。
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaEmptyKernel<D_T>::Process(int64_t processIdx)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(usedCoreNum_)) {
        return; // ★ EMPTY_A: usedCoreNum=0 → 所有核早退（两轮 processIdx 同判）；EMPTY_R: 越界核 idle 早退
    }

    // ── 跨过程 WAR：仅非首轮——等上一轮最后一条 CopyOut(MTE3) 读完 postBuf 再覆写 ──
    // （全局首轮 processIdx==0 跳 WaitFlag，Kernel.md §9.2 约束 2）
    if (processIdx > 0) {
        WaitFlag<HardEvent::MTE3_V>(eMte3ToVId_);
    }

    // ── blockIdx → [aStart, aEnd)（§2.2 大小核映射，按 a 元素数切；分区与
    //    processIdx 无关（同一份 Empty TilingData），两轮早退集合一致，无 flag 配对悬挂）──
    int64_t aStart;
    int64_t aEnd;
    if (blockIdx < static_cast<int64_t>(aBigCoreCnt_)) {
        aStart = blockIdx * aBigCoreLoopCnt_ * aUbFactor_;
        aEnd = aStart + aBigCoreLoopCnt_ * aUbFactor_;
    } else {
        aStart = static_cast<int64_t>(aBigCoreCnt_) * aBigCoreLoopCnt_ * aUbFactor_ +
                 (blockIdx - static_cast<int64_t>(aBigCoreCnt_)) * aSmallCoreLoopCnt_ * aUbFactor_;
        aEnd = aStart + aSmallCoreLoopCnt_ * aUbFactor_;
    }
    aEnd = (aEnd > aTotal_) ? aTotal_ : aEnd; // 尾块钳制（防越界，§2.2 GM 偏移公式）
    if (aStart >= aEnd) {
        return; // 空段防御（§2.2 切分保证被调度核恒非空段，正常不触发）
    }

    // ── S1 [V 写 postBuf]：Duplicate(0.0f) 常量固化（一次，与 aOff 无关；§5.3）──
    // 调用侧提取局部指针（VF 规则：asc_vf_call 调用侧提取临时变量，禁止 VF 访问对象级成员）
    __ubuf__ DT* outPtr = reinterpret_cast<__ubuf__ DT*>(postBuf_.Get<DT>().GetPhyAddr());
    DuplicateEmptyROutputVf<DT>(outPtr, static_cast<DT>(kEmptyROutputValue), static_cast<uint32_t>(aUbFactor_));
    SetFlag<HardEvent::V_MTE3>(eV2Mte3Id_); // postBuf: V 写毕 → MTE3 可读（轮内 RAW）

    // ── S2 [MTE3 读 postBuf]：CopyOut 循环（postBuf 内容恒为 0.0f，各 aOff
    //    迭代读同一未变内容；MTE3 队列内同向操作硬件保序，后续迭代免 Wait）──
    bool firstIter = true;
    for (int64_t aOff = aStart; aOff < aEnd; aOff += aUbFactor_) {
        if (firstIter) { // 仅首条 CopyOut 前 Wait（轮内 postBuf 不再覆写）
            WaitFlag<HardEvent::V_MTE3>(eV2Mte3Id_);
            firstIter = false;
        }
        const int64_t aLen = (aEnd - aOff < aUbFactor_) ? (aEnd - aOff) : aUbFactor_; // 尾块 valid 长度
        CopyOut(processIdx, aOff, aLen);
    }

    // ── 跨过程 WAR：仅非末轮——本轮 CopyOut 已入队，置旗供下一轮 Duplicate
    //    覆写前等待（全局末轮 processIdx==N_REDUCES-1 跳 SetFlag，Kernel.md §9.2 约束 2）──
    if (processIdx < N_REDUCES - 1) {
        SetFlag<HardEvent::MTE3_V>(eMte3ToVId_);
    }
}

// ─── CopyOut — 单路径 dense（§5.4）：postBuf[aLen] → GM{pd_gamma|pd_beta}[aOff] ───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaEmptyKernel<D_T>::CopyOut(int64_t processIdx, int64_t aOff,
                                                                              int64_t aLen)
{
    // 目标按 processIdx 分发（Tuple Reduce，Kernel.md §9.2；两路输出内容相同
    // = 0.0f，各写各的 GM、地址不重叠，无 alias——本算子非 inplace）
    const GlobalTensor<DT>& dstGm = (processIdx == 0) ? pdGammaGm_ : pdBetaGm_;
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(
        aLen * static_cast<int64_t>(sizeof(DT))); // 有效字节（尾块 aLen < aUbFactor 时按 valid 拷出）
    params.srcStride = 0;                         // UB 侧 gap=0（postBuf dense）
    params.dstStride = 0;                         // GM 侧 dense（输出 dim0=1，A 轴 dense）
    params.rsv = 0;                               // 必须显式填 0（datacopypad-rules.md，同 base CopyOut）
    // UB→GM 方向不需要也不支持 DataCopyPadExtParams padParams（Kernel.md §8）
    DataCopyPad(dstGm[aOff], postBuf_.Get<DT>(), params);
}

} // namespace NsINTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_EMPTY_H
