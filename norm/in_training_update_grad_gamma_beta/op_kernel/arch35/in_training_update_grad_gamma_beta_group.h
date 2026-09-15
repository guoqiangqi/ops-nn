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
 * op/op_kernel/arch35/in_training_update_grad_gamma_beta_group.h
 * =============================================================================
 * Role: INTrainingUpdateGradGammaBeta Group kernel class (tilingKey = 1,
 *       A×R 2D 分核 + workspace 二次归约) on arch35 (Ascend 950).
 *
 * SOURCE OF TRUTH:
 *   - design/branches/DESIGN-BRANCH-1.md §3 两阶段结构（ProcessGroup =
 *     Phase1Process → SyncAll → Phase2Process，每轮 processIdx 一次）、
 *     §4 UB 4 物理槽（Phase 1/Phase 2/两轮 processIdx 共用，禁止 ×2）、
 *     §5.1 InitGroup / §5.2 CopyIn（含 CopyInWorkspace 硬约束）/ §5.3 两阶段
 *     VF 链编排 / §5.4 CopyOut（workspace 三路径 + Final 单路径）/ §5.5 同步
 *     （持有法则 trace：2×MTE2_V + V_MTE2 + V_MTE3 + MTE3_V，两级 SyncAll）
 *   - design/Kernel.md §9.10 Group Phase 1/Phase 2 结构骨架（2D 坐标 / R 方向
 *     大小核式均匀分配 ⛔禁止 CeilDiv 截断 / 局部树根 / Phase 2 现算切分 /
 *     CopyIn workspace 参数逐条硬约束 / RA ReduceSum srcShape 用 a_len_ub）
 *   - 跨分支共享 VF 链（design/Kernel.md §9）按 DESIGN-BRANCH-1.md §5.3
 *     「直接引用，不重复产出」：以 private 继承复用 base 的 CopyIn/pad 清零/
 *     Phase A Merge/二分缓存树 DoCaching/UniformScale/PostElewise 直通 VF 链
 *     与 BuildUBAxes/Unravel 等成员（base.h 即其已验证落地产物）。
 *
 * 本分支与 base 的结构差异（DESIGN-BRANCH-1.md §5.3 编排说明）：
 *   - 两阶段串联：Phase 1 每核局部 rCount 个 R chunk × 1 个 A chunk
 *     （aPerCore=1）二分缓存树 → 段部分和写 workspace[rChunkIdx, aTotal]；
 *     SyncAll（含 fence，host 已 SetScheduleMode(1)）→ Phase 2 RA mini-kernel
 *     消解 rGroupCnt 维 → GM 输出。两次 Reduce 串联合并等价于 base 的一次
 *     全 R reduce。
 *   - Phase 1 二分树参数按本核 rCount 局部重算（⛔ 禁用全局 rLoopCntTotal，
 *     DESIGN-BRANCH-1.md §5.3 关键差异）；树根 rootOff 用局部
 *     CalLog2(FindNearestPower2(rCount))×levelStride。
 *   - Phase 2 切分（aUbFactorP2/aBigCore* 系）全部 kernel 侧现算、不进
 *     TilingData（TilingData.md §3 范式约束）；CopyIn 复用 Phase 1 preBuf
 *     物理槽（布局 [rGroupCnt, a_len_ub]），ReduceSum dst 直写 cacheBuf[0]。
 *   - Tuple Reduce（N_REDUCES=2）：ProcessGroup(processIdx) 每轮末尾由入口
 *     SyncAll 兜 workspace/UB 跨过程 WAR（workspace 复用，禁止 ×2）。
 *   - BOUNDARY-OVERFLOW FIX v2（supervisor-sanctioned，与 base 同款 2026-09-09
 *     裁决）：统一 2 幂缩放 K=ceil(log2(N))（N=R 轴总元素）——Phase 1 每个
 *     CopyIn tile pad 清零后、Phase A 合并前 ×2^-K（保护主尾块逐元素 Add 与
 *     ReduceSum 树形部分和两条中间溢出路径），workspace partial 落在统一缩放
 *     域（任意中间量 ≤ N·FLT_MAX·2^-K ≤ FLT_MAX）；Phase 2 PostElewise 后
 *     outBuf 一次性 ×2^K（真总和 ≤ FLT_MAX 的列精确还原；超 FLT_MAX 列溢出
 *     ±Inf = golden fp64→fp32 cast 语义）。纯 2 幂缩放与舍入可交换（无溢出/
 *     次正规时逐位不变）；K=0 跳过。
 * =============================================================================
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_GROUP_H
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_GROUP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "adv_api/reduce/reduce.h"
#include "in_training_update_grad_gamma_beta_tiling_data.h"
#include "in_training_update_grad_gamma_beta_struct.h"
// 共享 VF 链 + UBAxisDesc + 范式常量（design/Kernel.md §9）——DESIGN-BRANCH-1.md
// §5.3「直接引用，不重复产出」：group 以 private 继承复用 base 已验证的
// CopyIn/pad 清零/Merge/DoCaching/UniformScale 成员与全部 __simd_vf__ 自由函数。
#include "in_training_update_grad_gamma_beta_base.h"

namespace NsINTrainingUpdateGradGammaBeta {

using namespace AscendC;

// ─────────────────────────────────────────────────────────────────────────────
// Group kernel 类（tilingKey=1，A×R 2D 分核；kPhysNodes=4 与 base 共用 4 物理槽）
// ─────────────────────────────────────────────────────────────────────────────
template <typename D_T>
class INTrainingUpdateGradGammaBetaGroupKernel : private INTrainingUpdateGradGammaBetaBaseKernel<D_T> {
    using Base = INTrainingUpdateGradGammaBetaBaseKernel<D_T>;

public:
    __aicore__ inline INTrainingUpdateGradGammaBetaGroupKernel() {}

    // Group 初始化（DESIGN-BRANCH-1.md §5.1）：base Init（4 GM 绑定 + 4 TBuf
    // 分配 + pattern/缩放派生量 + 4 eventID）+ workspace 绑定 + group 参数
    // 预计算 + 第 2 个 MTE2_V eventID（Phase 1 尾块独立 flag，§5.5 分配表）。
    __aicore__ inline void InitGroup(GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR pd_gamma, GM_ADDR pd_beta,
                                     GM_ADDR workspace, const INTrainingUpdateGradGammaBetaTilingData* td, TPipe* pipe);

    // Group 主流程（每轮 processIdx 一次）：Phase1Process → SyncAll →
    // Phase2Process（入口 for 循环两轮后各跟一次 SyncAll，Kernel.md §1）。
    __aicore__ inline void ProcessGroup(int64_t processIdx);

private:
    // Phase 1：局部二分缓存树（Σ_{n∈本核 R 段} res[n,·]）→ workspace[rChunkIdx 行]
    __aicore__ inline void Phase1Process(const GlobalTensor<D_T>& srcGm);
    // Phase 2：RA mini-kernel（Σ_{段=0}^{rGroupCnt-1} partial[段,·]，固定行序）→ GM 输出
    __aicore__ inline void Phase2Process(const GlobalTensor<D_T>& dstGm);
    // Phase 2 workspace → preReduceResult（复用 Phase 1 物理槽，[rGroupCnt, a_len_ub]）
    __aicore__ inline void CopyInWorkspace(int64_t aOff, int64_t aLen);
    // Phase 2 PostElewise 直通：cacheBuf[0] → outBuf（valid a_len，fp32 无 Cast）
    __aicore__ inline void PostElewiseDirect(int64_t aLen);
    // Phase 1 CopyOut：cacheBuf[localRoot] → workspace[rChunkIdx, aTotal]（fp32 三路径）
    __aicore__ inline void CopyOutWorkspace(int64_t rChunkIdx, int64_t chunkOutOff, int32_t rootOff, int64_t aLen);
    // Phase 2 CopyOut：outBuf → GM pd_gamma|pd_beta[aOff]（tail-A+LastA 单路径）
    __aicore__ inline void CopyOutFinal(const GlobalTensor<D_T>& dstGm, int64_t aOff, int64_t aLen);

    // ─── group 专有状态（§1 TilingData 消费表；Phase 2 私有量不进 TilingData）───
    GlobalTensor<float> wsGm_; // workspace [rGroupCnt, aTotal] fp32（Phase 1 写 / Phase 2 读）
    int64_t aTotal_ = 0;       // ∏ 合轴后 A 轴 size（workspace 行宽）
    int64_t rGroupCnt_ = 0;    // Phase 1 分组数 = Phase 2 workspace R 维大小
    int64_t usedCoreNum_ = 0;  // Phase 1 参与核数（= blockDim）
    int32_t evMTE2V1_ = 0;     // Phase 1 尾块 CopyIn(P1) 独立 MTE2_V flag（§5.5 分配表）
};

// ─── InitGroup（DESIGN-BRANCH-1.md §5.1）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::InitGroup(
    GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR pd_gamma, GM_ADDR pd_beta, GM_ADDR workspace,
    const INTrainingUpdateGradGammaBetaTilingData* td, TPipe* pipe)
{
    // base Init：Tuple Reduce 4 GM 绑定 + 4 TBuf 分配（§4 表：pre×2/cache/out，
    // Phase 1/Phase 2/两轮 processIdx 共用同一组物理槽）+ isTailR_/levelStride_/
    // outStride_/统一 2 幂缩放参数（K=ceil(log2(N))）+ 4 类 eventID。
    // base 的 bisectionPos_/cacheCount_ 为全局 rLoopCntTotal 派生量，group 不
    // 消费——Phase 1 按本核 rCount 局部重算（§5.3 ⛔ 关键差异）。
    Base::Init(res_gamma, res_beta, pd_gamma, pd_beta, td, pipe);

    // workspace 绑定（group 专有；fp32，布局 [rGroupCnt, aTotal] dense 行优先）
    wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

    // group 参数预计算（全部由 TilingData 纯函数推导）
    aTotal_ = 1;
    for (int32_t k = 0; k < td->axisNum; k += AXIS_INTERVAL) {
        aTotal_ *= td->axisShape[k];
    }
    rGroupCnt_ = td->rGroupCnt;
    usedCoreNum_ = static_cast<int64_t>(td->usedCoreNum);

    // 第 2 个 MTE2_V eventID：Phase 1 尾块 CopyIn（P1）独立 flag（§5.5 Event ID
    // 分配表：MTE2_V ×2——主/尾两个 CopyIn 的搬→算 RAW 分开计数）
    evMTE2V1_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
}

// ─── ProcessGroup：两阶段编排（DESIGN-BRANCH-1.md §5.3；Kernel.md §9.10）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::ProcessGroup(int64_t processIdx)
{
    GlobalTensor<D_T> srcGm, dstGm;
    Base::SelectProcessGm(processIdx, srcGm, dstGm); // 0: res_gamma→pd_gamma / 1: res_beta→pd_beta
    Phase1Process(srcGm);                            // 段部分和 → workspace[rChunkIdx 行]
    AscendC::SyncAll();                              // 跨核栅栏（含 fence 语义）；host 已 SetScheduleMode(1)
    Phase2Process(dstGm);                            // RA 二次归约 → GM 输出
}

// ─── Phase 1：局部二分缓存树（DESIGN-BRANCH-1.md §5.3 / §2.5 公式）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::Phase1Process(const GlobalTensor<D_T>& srcGm)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= usedCoreNum_) {
        return; // idle 核早退（usedCoreNum=numBlocks≤coreNum；
    } //  SyncAll 在 ProcessGroup，仍会被到达）

    // ── 2D 坐标 + R 方向大小核式均匀分配（§2.5；⛔ 禁止 CeilDiv 截断式分配——
    //    空组行无人写，Phase 2 读脏数据）──
    const int64_t aChunkIdx = blockIdx / rGroupCnt_; // ∈ [0, aLoopCntTotal)，aPerCore=1 恒成立
    const int64_t rChunkIdx = blockIdx % rGroupCnt_; // ∈ [0, rGroupCnt)，= workspace 行号
    const int64_t rSmallGroupLoopCnt = this->td_->rLoopCntTotal / rGroupCnt_;
    const int64_t rBigGroupCnt = this->td_->rLoopCntTotal % rGroupCnt_;
    const int64_t rBigGroupLoopCnt = rSmallGroupLoopCnt + (rBigGroupCnt > 0 ? 1 : 0);
    int64_t rStart;
    int64_t rCount;
    if (rChunkIdx < rBigGroupCnt) {
        rStart = rChunkIdx * rBigGroupLoopCnt;
        rCount = rBigGroupLoopCnt;
    } else {
        rStart = rBigGroupCnt * rBigGroupLoopCnt + (rChunkIdx - rBigGroupCnt) * rSmallGroupLoopCnt;
        rCount = rSmallGroupLoopCnt;
    }
    const int64_t rEnd = rStart + rCount; // rGroupCnt ≤ rLoopCntTotal 恒成立，无空组
    // ── 局部二分树参数（⛔ 按本核 rCount 局部重算，禁用全局 rLoopCntTotal）──
    const int64_t bisectionPos = static_cast<int64_t>(Base::FindNearestPower2(static_cast<uint64_t>(rCount)));
    const int64_t bisectionTail = rCount - bisectionPos;

    for (int64_t aLoopIdx = aChunkIdx; aLoopIdx < aChunkIdx + 1; ++aLoopIdx) { // aPerCore=1 恒成立
        // ── UnravelALoop：aLoopIdx → (aIdx[外层 A], aSplitChunkIdx)（base 同款解码）──
        int64_t aIdx[MAX_PATTERN_RANK] = {0};
        int64_t aSplitChunkIdx = 0;
        Base::UnravelALoop(aLoopIdx, aIdx, aSplitChunkIdx);

        // 输入 GM 偏移 A 侧贡献（§5.2 offset_in：外层 A 轴 + A 切分轴）
        int64_t chunkGmOff = aSplitChunkIdx * this->td_->aUbFactor * this->td_->axisStride[this->td_->aSplitIdx];
        for (int32_t k = this->td_->aSplitIdx - AXIS_INTERVAL; k >= 0; k -= AXIS_INTERVAL) {
            chunkGmOff += aIdx[k] * this->td_->axisStride[k];
        }
        // workspace 列偏移 chunkOutOff（线性 A 空间；同 base 输出偏移公式，outStride_ dense）
        int64_t chunkOutOff = aSplitChunkIdx * this->td_->aUbFactor * this->outStride_[this->td_->aSplitIdx];
        for (int32_t k = this->td_->aSplitIdx - AXIS_INTERVAL; k >= 0; k -= AXIS_INTERVAL) {
            chunkOutOff += aIdx[k] * this->outStride_[k];
        }
        // A 尾块 valid（A 方向 garbage 天然隔离：各 lane 独立、CopyOut 按 valid 拷出，§9.8）
        const int64_t aSplitAxisSize = this->td_->axisShape[this->td_->aSplitIdx];
        const int64_t aChunkStart = aSplitChunkIdx * this->td_->aUbFactor;
        const int64_t aChunkEnd = aChunkStart + this->td_->aUbFactor;
        const int64_t aLen = (aChunkEnd > aSplitAxisSize) ? (aSplitAxisSize - aChunkStart) : this->td_->aUbFactor;

        __ubuf__ float* preResM = reinterpret_cast<__ubuf__ float*>(
            this->preReduceResult_.template Get<float>().GetPhyAddr());
        __ubuf__ float* preResT = reinterpret_cast<__ubuf__ float*>(
            this->preReduceResultTail_.template Get<float>().GetPhyAddr());
        const uint32_t aBundle = static_cast<uint32_t>(this->td_->aUbFactor * this->td_->innerAProdAlign);
        const uint32_t rBundle = static_cast<uint32_t>(this->td_->rUbFactorAlign * this->td_->innerRProdAlign);

        // ── R 二分循环：Phase A/B 配对（局部 P = bisectionPos，T = bisectionTail）──
        for (int64_t rIdx = 0; rIdx < bisectionPos; ++rIdx) {
            // 跨 rIdx WAR：下轮 CopyIn 等上轮 V 链读完 P0/P1（首轮跳——更早轮次
            // 由 SyncAll fence 兜，§5.5 #3）
            if (rIdx > 0) {
                WaitFlag<HardEvent::V_MTE2>(this->evVtoMTE2_);
            }

            // (1) 主块 CopyIn → P0（MTE2；局部 R 全局下标 = rStart + rIdx）
            int64_t rOuterIdxM[MAX_PATTERN_RANK] = {0};
            int64_t rChunkIdxM = 0;
            int64_t rLenM = 0;
            const int64_t rOffM = Base::UnravelRLoop(rStart + rIdx, rOuterIdxM, rChunkIdxM, rLenM);
            Base::DoCopyInTile(srcGm, chunkGmOff + rOffM, aLen, rLenM, this->preReduceResult_.template Get<D_T>());
            SetFlag<HardEvent::MTE2_V>(this->evMTE2toV_); // P0: MTE2→V RAW
            WaitFlag<HardEvent::MTE2_V>(this->evMTE2toV_);

            // (2) 主块 pad 清零（R 尾块 ExtensionPad / tail-R BurstPad → 0，pad 不进 Σ）
            //     + 统一预缩放 ×2^-K（BOUNDARY-OVERFLOW FIX v2：Phase A 合并前，
            //       保护主尾块逐元素 Add 溢出路径；pad 零 ×s 仍零）
            Base::ClearRDirPads(preResM, rLenM);
            if (this->bscaleK_ > 0) {
                Base::UniformScaleVf(preResM, this->bscaleS_, aBundle * rBundle);
            }

            // (3) Phase A（rIdx < bisectionTail）：二分尾块 CopyIn → P1 + 清零/缩放
            //     + 主尾配对逐元素 Merge（求和结合律，Kernel.md §9.5）
            if (rIdx < bisectionTail) {
                int64_t rOuterIdxT[MAX_PATTERN_RANK] = {0};
                int64_t rChunkIdxT = 0;
                int64_t rLenT = 0;
                const int64_t rOffT = Base::UnravelRLoop(rStart + rIdx + bisectionPos, rOuterIdxT, rChunkIdxT, rLenT);
                Base::DoCopyInTile(srcGm, chunkGmOff + rOffT, aLen, rLenT,
                                   this->preReduceResultTail_.template Get<D_T>());
                SetFlag<HardEvent::MTE2_V>(evMTE2V1_); // P1: MTE2→V RAW（独立 event）
                WaitFlag<HardEvent::MTE2_V>(evMTE2V1_);
                Base::ClearRDirPads(preResT, rLenT);
                if (this->bscaleK_ > 0) {
                    Base::UniformScaleVf(preResT, this->bscaleS_, aBundle * rBundle);
                }
                Base::MergeTmpBufVf(preResM, preResT); // sum 系 merge = Add（asc_vf_call 单链）
            }

            // (4) ReduceSum → cacheBuf[GetCacheID(rIdx)×levelStride]（AR/RA 运行时
            //     分发，srcShape padded；NaN/±Inf 沿 IEEE 754 自然传播）
            const uint16_t cacheID = Base::GetCacheID(rIdx);
            const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(this->levelStride_);
            if (this->isTailR_) { // AR：沿内层 R reduce，保留外层 A
                uint32_t srcShape[REDUCE_SHAPE_DIM] = {aBundle, rBundle};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                    this->cacheBuf_.template Get<float>()[levelOff], this->preReduceResult_.template Get<float>(),
                    this->preReduceResultTail_.template Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            } else { // RA：沿外层 R reduce，保留内层 A
                uint32_t srcShape[REDUCE_SHAPE_DIM] = {rBundle, aBundle};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                    this->cacheBuf_.template Get<float>()[levelOff], this->preReduceResult_.template Get<float>(),
                    this->preReduceResultTail_.template Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            }

            // (5) DoCaching：cacheBuf 层内就地正序吸收低层（§9.4 固定树形累加顺序；
            //     v2 全树统一缩放域——跨 level/跨 chunk 吸收无混尺度）
            Base::DoCachingVf(cacheID);

            // 跨 rIdx WAR：释放 P0/P1 给下轮 CopyIn（末轮跳——此后无 Phase 1
            // CopyIn，Phase 2 前有 SyncAll fence 兜，§5.5 #3）
            if (rIdx < bisectionPos - 1) {
                SetFlag<HardEvent::V_MTE2>(this->evVtoMTE2_);
            }
        }

        // (6) CopyOut：局部树根 → workspace（MTE3；⛔ 树根必须用本核局部参数
        //     rootOff = CalLog2(FindNearestPower2(rCount))×levelStride，禁全局 cacheCount_）
        const int32_t rootOff = static_cast<int32_t>(Base::CalLog2(static_cast<uint64_t>(bisectionPos))) *
                                static_cast<int32_t>(this->levelStride_);
        SetFlag<HardEvent::V_MTE3>(this->evVtoMTE3_); // cacheBuf: V→MTE3 RAW（树根就绪）
        WaitFlag<HardEvent::V_MTE3>(this->evVtoMTE3_);
        CopyOutWorkspace(rChunkIdx, chunkOutOff, rootOff, aLen);
    }
}

// ─── Phase 2：RA mini-kernel（DESIGN-BRANCH-1.md §5.3 / §2.7 现算公式）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::Phase2Process(const GlobalTensor<D_T>& dstGm)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());

    // ── Phase 2 切分 kernel 侧现算（§2.7；全部现算不进 TilingData，aUbFactorP2
    //    ≠ Phase 1 aUbFactor：Phase 1 UB 布局 R 在内、Phase 2 布局 [rGroupCnt,
    //    a_len_ub] A 在内，切分方向不同）──
    const int64_t preInElems = this->td_->preBufSize / static_cast<int64_t>(sizeof(float));
    constexpr int64_t BS_FP32 = static_cast<int64_t>(UB_BLOCK_BYTES) / static_cast<int64_t>(sizeof(float)); // = 8
    int64_t aUbFactorP2 = preInElems / rGroupCnt_; // 按 R 分组均分 preBuf（floor）
    if (aUbFactorP2 >= BS_FP32) {
        aUbFactorP2 = aUbFactorP2 / BS_FP32 * BS_FP32; // burst 尾轴 32B 对齐（小值不归零）
    }
    const int64_t postCapElems = this->td_->postBufSize / static_cast<int64_t>(sizeof(D_T));
    aUbFactorP2 = (aUbFactorP2 < postCapElems) ? aUbFactorP2 : postCapElems;   // post 容量钳制
    aUbFactorP2 = (aUbFactorP2 < aTotal_) ? aUbFactorP2 : aTotal_;             // aTotal 兜底
    const int64_t aLoopCntTotalP2 = (aTotal_ + aUbFactorP2 - 1) / aUbFactorP2; // outerAProd=1 退化
    const int64_t aSmallCoreLoopCntP2 = aLoopCntTotalP2 / usedCoreNum_;
    const int64_t aBigCoreCntP2 = aLoopCntTotalP2 % usedCoreNum_;
    const int64_t aBigCoreLoopCntP2 = aSmallCoreLoopCntP2 + (aBigCoreCntP2 > 0 ? 1 : 0);
    const int64_t usedCoreNumP2 = (aSmallCoreLoopCntP2 > 0) ? usedCoreNum_ : aBigCoreCntP2;
    if (blockIdx >= usedCoreNumP2) {
        return; // Phase 2 可能用不满 usedCoreNum（多余核早退）
    }
    int64_t aLoopStart;
    int64_t aLoopEnd;
    if (blockIdx < aBigCoreCntP2) {
        aLoopStart = blockIdx * aBigCoreLoopCntP2;
        aLoopEnd = aLoopStart + aBigCoreLoopCntP2;
    } else {
        aLoopStart = aBigCoreCntP2 * aBigCoreLoopCntP2 + (blockIdx - aBigCoreCntP2) * aSmallCoreLoopCntP2;
        aLoopEnd = aLoopStart + aSmallCoreLoopCntP2;
    }

    for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
        const int64_t aOff = aLoopIdx * aUbFactorP2;
        const int64_t remain = aTotal_ - aOff;
        const int64_t aLen = (aUbFactorP2 < remain) ? aUbFactorP2 : remain; // valid 当前块长
        const int64_t aLenUb = (aLen + BS_FP32 - 1) / BS_FP32 * BS_FP32;    // padded UB 行步长（srcShape 用）

        // 跨 aLoopIdx WAR：P0（下轮 CopyIn 覆写）+ outBuf（下轮 PostElewise 覆写）；
        // 首轮跳——Phase 1 结束时 flag 已全部消费清零，跨 Phase 由 SyncAll fence 兜（§5.5）
        if (aLoopIdx > aLoopStart) {
            WaitFlag<HardEvent::V_MTE2>(this->evVtoMTE2_);
            WaitFlag<HardEvent::MTE3_V>(this->evMte3toV_);
        }

        // (1) CopyIn workspace（MTE2 → P0，复用 Phase 1 物理槽；§5.2 硬约束逐条）
        CopyInWorkspace(aOff, aLen);
        SetFlag<HardEvent::MTE2_V>(this->evMTE2toV_); // P0: MTE2→V RAW（复用 evMTE2V0）
        WaitFlag<HardEvent::MTE2_V>(this->evMTE2toV_);

        // (2) ReduceSum RA 单 chunk：Σ_{段=0}^{rGroupCnt-1} partial[段,·]（固定行序
        //     0..rGroupCnt-1，stable_in_axis），dst=cacheBuf[0]（无二分树层级）；
        //     ⚠ srcShape 必须用 a_len_ub（padded）：ReduceSum 按 a_len_ub 行步长读
        uint32_t srcShape[REDUCE_SHAPE_DIM] = {static_cast<uint32_t>(rGroupCnt_), static_cast<uint32_t>(aLenUb)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
            this->cacheBuf_.template Get<float>()[0], this->preReduceResult_.template Get<float>(),
            this->preReduceResultTail_.template Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);

        // (3) PostElewise 直通（V；cacheBuf[0] → outBuf，fp32 无 Cast；按 valid
        //     a_len 处理——Phase 2 UB 内 dense，行 pad 在 A 方向不进 reduce 结果）
        PostElewiseDirect(aLen);

        // (4) 最终一次性反缩放（BOUNDARY-OVERFLOW FIX v2）：outBuf ×2^K——全链
        //     统一缩放域（workspace partial 亦在缩放域），真总和 ≤ FLT_MAX 的列
        //     精确还原（纯 2 幂乘）；超 FLT_MAX 列溢出 ±Inf = golden fp64→fp32
        //     cast 语义；K=0 跳过
        if (this->bscaleK_ > 0) {
            __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(
                this->outBuf_.template Get<float>().GetPhyAddr());
            Base::UniformScaleVf(outPtr, this->bscaleU_, static_cast<uint32_t>(aLen));
        }

        // (5) CopyOut：outBuf → GM（MTE3；V→MTE3 RAW 每迭代一对）
        SetFlag<HardEvent::V_MTE3>(this->evVtoMTE3_);
        WaitFlag<HardEvent::V_MTE3>(this->evVtoMTE3_);
        CopyOutFinal(dstGm, aOff, aLen);

        // 跨 aLoopIdx WAR（末轮跳——此后无 Phase 2 迭代，跨 processIdx 由入口
        // SyncAll 兜，§5.5）
        if (aLoopIdx < aLoopEnd - 1) {
            SetFlag<HardEvent::V_MTE2>(this->evVtoMTE2_); // 下轮 CopyIn 前等本轮 V 读 P0
            SetFlag<HardEvent::MTE3_V>(this->evMte3toV_); // 下轮 PostElewise 前等本轮 MTE3 读
        }
    }
}

// ─── Phase 2 CopyIn：workspace → preReduceResult（DESIGN-BRANCH-1.md §5.2 硬约束）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::CopyInWorkspace(int64_t aOff, int64_t aLen)
{
    DataCopyExtParams ext;
    ext.blockLen = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(float))); // valid（不是 a_len_ub）
    ext.blockCount = static_cast<uint16_t>(rGroupCnt_); // ⛔ 全部 R 分组（rGroupCnt），不是 1
    ext.srcStride = aTotal_ * static_cast<int64_t>(sizeof(float)) -
                    static_cast<int64_t>(ext.blockLen); // ⛔ 行间 gap = aTotal − blockLen（不是 0/不是 a_len_ub）
    ext.dstStride = 0; // 块间 gap=0，HW 自动按 CeilAlign(blockLen, 32B) 放置下一块
    ext.rsv = 0;
    DataCopyPadExtParams<float> padParams{/*isPad=*/false, /*leftPadding=*/0,
                                          /*rightPadding=*/0, /*paddingValue=*/0.0f};
    // ⚠ srcStride 必须用 aTotal_：workspace 布局 [rGroupCnt, aTotal]，每行 aTotal 个 float
    DataCopyPad(this->preReduceResult_.template Get<float>(), wsGm_[aOff], ext, padParams);
    // Phase 2 无 pad 清零：tail-A，行 pad 在 A 方向不进 reduce 结果（A 各 lane 独立，§9.10）
}

// ─── Phase 2 PostElewise 直通：cacheBuf[0] → outBuf（Kernel.md §9.7/§9.10）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::PostElewiseDirect(int64_t aLen)
{
    __ubuf__ float* rootPtr = reinterpret_cast<__ubuf__ float*>(
        this->cacheBuf_.template Get<float>().GetPhyAddr()); // cacheBuf[0]
    __ubuf__ D_T* outPtr = reinterpret_cast<__ubuf__ D_T*>(this->outBuf_.template Get<D_T>().GetPhyAddr());
    const uint32_t laneN = static_cast<uint32_t>(aLen); // valid（Phase 2 UB 内 dense，§9.10）
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + REP_F32_U16 - 1) / REP_F32_U16);
    asc_vf_call<PostElewiseVfImpl<D_T>>(rootPtr, outPtr, laneN, repeatTime);
}

// ─── Phase 1 CopyOut：cacheBuf[localRoot] → workspace（DESIGN-BRANCH-1.md §5.4 三路径）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::CopyOutWorkspace(int64_t rChunkIdx,
                                                                                       int64_t chunkOutOff,
                                                                                       int32_t rootOff, int64_t aLen)
{
    // innerAProd：aSplitIdx 右侧 A 轴积（kernel 端从 axisShape 现算，不依赖 TilingData 传递）
    int64_t innerAProd = 1;
    for (int32_t k = this->td_->aSplitIdx + AXIS_INTERVAL; k <= Base::LastAAxis(); k += AXIS_INTERVAL) {
        innerAProd *= this->td_->axisShape[k];
    }

    DataCopyExtParams ext;
    ext.srcStride = 0; // 路径 1/2 恒 0；路径 3 覆写
    if (this->isTailR_) {
        // 路径 1：tail-R，A_bundle dense 单 burst（⛔ 禁止套用路径 3 多 burst 公式）
        ext.blockLen = static_cast<uint32_t>(aLen * innerAProd * static_cast<int64_t>(sizeof(float)));
        ext.blockCount = 1;
    } else {
        const int32_t lastA = Base::LastAAxis();
        const int64_t lastASize = this->td_->axisShape[lastA];
        if (this->td_->aSplitIdx == lastA) {
            // 路径 2：tail-A + aSplitIdx==LastA（C>64 档），单 burst
            ext.blockLen = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(float)));
            ext.blockCount = 1;
        } else {
            // 路径 3：tail-A + aSplitIdx!=LastA（C≤64 档，A0.i 切分、A2 内轴 padded），多 burst
            ext.blockLen = static_cast<uint32_t>(lastASize * static_cast<int64_t>(sizeof(float)));
            ext.blockCount = static_cast<uint16_t>(aLen * innerAProd / lastASize);
            const int64_t lastASizeAlign = (lastASize + UB_BLOCK_F32 - 1) / UB_BLOCK_F32 * UB_BLOCK_F32;
            ext.srcStride = (lastASizeAlign - lastASize) * static_cast<int64_t>(sizeof(float)) /
                            static_cast<int64_t>(UB_BLOCK_BYTES);
        }
    }
    ext.dstStride = 0; // GM dense（workspace 行内 dense）
    ext.rsv = 0;
    // ⛔ 直写 cacheBuf 局部树根，禁中转（中转 buf 容量可能小于 cacheBuf）
    DataCopyPad(wsGm_[rChunkIdx * aTotal_ + chunkOutOff], this->cacheBuf_.template Get<float>()[rootOff], ext);
}

// ─── Phase 2 CopyOut：outBuf → GM pd_gamma|pd_beta[aOff]（tail-A+LastA 单路径）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaGroupKernel<D_T>::CopyOutFinal(const GlobalTensor<D_T>& dstGm,
                                                                                   int64_t aOff, int64_t aLen)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(D_T))); // 有效字节（末 chunk 自然兜尾）
    params.srcStride = 0;
    params.dstStride = 0; // GM dense（输出 dim0=1、A 轴 dense）
    params.rsv = 0;
    DataCopyPad(dstGm[aOff], this->outBuf_.template Get<D_T>(), params);
}

} // namespace NsINTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_GROUP_H
