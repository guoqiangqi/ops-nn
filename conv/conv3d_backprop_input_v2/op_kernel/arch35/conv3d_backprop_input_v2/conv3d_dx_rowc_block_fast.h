/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_dx_rowc_block_fast.h
 * \brief Reworked dx block computation — 参数预计算 + 精简 K 循环
 *
 * 结构对标正向卷积(参考 conv_iterate_base_impl.h ReduceK 模式):
 *   1. M/N 块入口: 复用原 CalcA1*Dn2NzLoadParams(kIdx=0) 一次设置 K 不变参数,
 *      PreComputeKParams() 预计算所有 K 变化参数
 *   2. K 循环: 只做 PreLoad + L0装载 + MMAD (~50条指令/迭代)
 *   3. B1 装载按原 LoadGmDataToB1 完整分派(vecTrans/xType/KS 模式)
 *
 * 覆盖模板: GM_TO_L1 + 非C04 + 非bias + 非ENLARGE + xType(NCDHW/NDHWC) + 非int8,
 * kernelSplit 三模式(NO_SPLIT/KS-HW/KS-H) — KS 参数由原 Calc 函数族自动处理;
 * 其他模板走原有 ComputeForKIter 路径
 */

#ifndef CONV3D_DX_ROWC_BLOCK_FAST_H
#define CONV3D_DX_ROWC_BLOCK_FAST_H

#include "../convolution_3d_backprop/conv3d_bp_common_func.h"

namespace Convolution3DBackpropFunc {

// ============================================================
// K 参数预计算结构 — 每个K迭代的完整装载/Mmad参数
// ============================================================
struct KFastParamEntry {
    uint64_t srcAOff;   // A1 GM源偏移(元素)
    uint64_t srcBOff;   // B1 GM源偏移(元素)
    uint32_t coutSizeA; // A1 dn2NzParams.dValue
    uint32_t coutSizeB; // B1 侧 coutSize
    uint32_t mmadK;     // mmad_.k
    uint32_t kExt;      // load3d_.kExtension (= mmadK)
};

constexpr uint32_t KFAST_MAX_KITER = 32;
// Minimum kIter for V2 to amortize the precomputation overhead (~250 instr)
// against per-iteration savings; below this the original path is cheaper.
constexpr uint32_t KFAST_MIN_KITER = 4;

// ============================================================
// 参数预计算 — M/N块入口调用一次, 参考原有计算逻辑
// srcAOff 不再手工展开: Phase2 先调用原 CalcA1*Dn2NzLoadParams(kIdx=0)
// 拿到 srcAOff0(含 KS-HW 4KernelSplit 的 subPad 裁剪/woOffset/KS-H strideH=1 修正),
// 此处仅叠加每 k 变化的 cout 项(NCDHW: *doHoWo, NDHWC: +coutIdx);
// B1 固定偏移按 xType 布局与 vecTrans 状态三选一(镜像 LoadGmDataToB1 的偏移公式)。
// ============================================================
template <class Intf>
static __aicore__ inline void PreComputeKParamsChunk(Intf* self, uint64_t curInnerKdIdx, uint64_t srcAOff0,
                                                     KFastParamEntry* kp, uint32_t chunkSize, uint64_t startIdx)
{
    const uint64_t kIter = self->ctx.kIter_;
    const uint32_t baseK = self->ctx.tiling_->baseK;
    const uint32_t tailK = self->ctx.tailK_;

    // --- B1 固定偏移的三种布局变体(参考 LoadGmDataToB1 内的 offset 公式,
    // curHkIdx_/curWkIdx_ 在 GM_TO_L1 全 hkwk 装载下恒为 0) ---
    const uint32_t curCinIdx = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
    const uint32_t cinG = self->ctx.tiling_->cinG;
    const uint32_t dkHkWk = self->ctx.tiling_->dkHkWk;
    const uint32_t hkWk = self->ctx.tiling_->hkWk;
    const uint64_t kdOff = static_cast<uint64_t>(curInnerKdIdx) * hkWk;
    // --- coutSize mid/tail 两值(参考 CalcCurCoutSizeA1 / CalcCoutIndexAndSizeB1) ---
    // A1 侧按 stepKa 边界, B1 侧按 stepKb 边界; min 用 singleShapeCout_(与原逻辑一致)
    const uint32_t singleShapeCout = self->ctx.singleShapeCout_;
    const uint32_t midCoutSizeA = DivHkWk<Intf>(self, self->ctx.curStepKa_ * baseK);
    const uint32_t tailCoutSizeA = DivHkWk<Intf>(self, (self->ctx.stepKaTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryA = self->ctx.kIterStepKaTail;
    const uint32_t midCoutSizeB = DivHkWk<Intf>(self, self->ctx.curStepKb_ * baseK);
    const uint32_t tailCoutSizeB = DivHkWk<Intf>(self, (self->ctx.stepKbTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryB = self->ctx.kIterStepKbTail;

    // --- coutIdx 除法增量化: DivHkWk(i*baseK) 的操作数每项推进 baseK(等差),
    // 除数块内恒定(DivHkWk 内部: NO_SPLIT 取 singleShapeHWk_, KS 取
    // splitHkWkList_[splitIndex_], 均带 >1 守卫)。商每项固定加 quotStep、
    // 余数累加 remStep 后至多一次进位, 表项内的重复软件除法全部消除;
    // 每分块头做一次除法取起点商/余。除数<=1 时 divisor=1, 与 DivHkWk
    // 的 return-a 原样语义一致(quotStep=baseK, remStep=0, 无进位)。 ---
    uint32_t divWk = self->ctx.singleShapeHWk_;
    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
        divWk = self->ctx.splitHkWkList_[self->ctx.splitIndex_];
    }
    const uint32_t divisor = (divWk > 1) ? divWk : 1;
    const uint32_t quotStep = baseK / divisor;
    const uint32_t remStep = baseK % divisor;
    // 与原调用点一致的 u32 截断语义: DivHkWk 形参为 uint32_t
    const uint32_t kAbs0 = static_cast<uint32_t>(startIdx) * baseK;
    uint32_t coutIdx = kAbs0 / divisor;
    uint32_t rem = kAbs0 % divisor;

    for (uint32_t j = 0; j < chunkSize; j++) {
        const uint64_t i = startIdx + j;
        if (j > 0) {
            rem += remStep;
            coutIdx += quotStep;
            if (rem >= divisor) {
                rem -= divisor;
                ++coutIdx;
            }
        }
        if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            kp[j].srcAOff = srcAOff0 + static_cast<uint64_t>(coutIdx) * self->ctx.doHoWo_;
        } else {
            // Nd2Nz: coOffset = coutIdx(不乘 doHoWo, 参考 CalcA1Nd2NzLoadParams)
            kp[j].srcAOff = srcAOff0 + static_cast<uint64_t>(coutIdx);
        }
        if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
            // 前置转置布局(Cout,Dk,Hk,Wk,Cin1,Cin0): cinG 对齐到16
            const uint64_t cinAlign = static_cast<uint64_t>(AlignUp16(cinG));
            kp[j].srcBOff = static_cast<uint64_t>(coutIdx) * cinAlign * dkHkWk + curCinIdx + kdOff * cinAlign;
        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            // 1982 gm shape (cout, cin, dk, hk, wk)
            kp[j].srcBOff = static_cast<uint64_t>(coutIdx) * cinG * dkHkWk + curCinIdx * dkHkWk + kdOff;
        } else {
            // NDHWC (cout, dk, hk, wk, cin)
            kp[j].srcBOff = static_cast<uint64_t>(coutIdx) * cinG * dkHkWk + curCinIdx + kdOff * cinG;
        }
        uint32_t csA = (i >= tailBoundaryA) ? tailCoutSizeA : midCoutSizeA;
        kp[j].coutSizeA = csA < (singleShapeCout - coutIdx) ? csA : (singleShapeCout - coutIdx);
        uint32_t csB = (i >= tailBoundaryB) ? tailCoutSizeB : midCoutSizeB;
        kp[j].coutSizeB = csB < (singleShapeCout - coutIdx) ? csB : (singleShapeCout - coutIdx);
        kp[j].mmadK = (i + 1 == kIter || kIter == 1) ? tailK : baseK;
        kp[j].kExt = kp[j].mmadK;
    }
}

// ============================================================
// A1 快速装载 — 使用预计算参数直接 issue DataCopy
// 参数 dn2NzA/zeroInit/dstAOff 均由 Phase2 的原 Calc 函数产出
// (KS-HW 4KernelSplit 含 realWo 裁剪/逐行拷贝/负subPad处理)
// ============================================================
template <class Intf>
static __aicore__ inline void IssueA1LoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize,
                                              AscendC::Dn2NzParams& dn2NzA, uint64_t dstAOff, bool needZeroInit)
{
    auto buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
    if (needZeroInit) {
        InitZeroValue<Intf, typename Intf::SrcAT>(self, buf, true);
    }
    if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        dn2NzA.dValue = coutSize;
    } else {
        // Nd2Nz: dValue = channelSize_(K不变), Phase2 已设置, 此处不覆盖
    }
    if (dn2NzA.dnNum > 0) { // 与原 LoadToA1ForDn2Nz 一致: 参数无效时跳过搬运
        DataCopy(buf[dstAOff], self->ctx.outBackPropGlobal_[srcOff], dn2NzA);
    }
    self->ctx.inQueL1A_.EnQue(buf);
}

// ============================================================
// B1 快速装载 — 严格镜像 LoadGmDataToB1 的分派结构(叶子函数一致):
// 按 (enableVecTrans, xType格式, loadB2Condition, kernelSplitMode, dkHkWk)
// 完整分派; 前置转置布局走 Nd2NzTranspose/ForKernelSplit,
// KS 模式分派到 ForKernelSplit* 变体, dkHkWk==1 走 TransposeForDkHkWkIsOne
// ============================================================
template <class Intf>
static __aicore__ inline void IssueB1LoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize)
{
    auto buf = self->ctx.inQueL1B_.template AllocTensor<typename Intf::SrcBT>();
    uint32_t cinSize = CalcCurCinSizeB1(self, self->ctx.curNIdx_ * self->ctx.tiling_->baseN);
    if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
        // 前置转置布局: KS 走 ForKernelSplit(子kernel重排), NO_SPLIT 走 Nd2NzTranspose
        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
            LoadToB1Nd2NzForKernelSplit<Intf>(self, cinSize, coutSize, srcOff, buf);
        } else {
            LoadToB1Nd2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (unlikely(self->ctx.tiling_->dkHkWk == 1)) {
                LoadToB1TransposeForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
                LoadToB1Dn2NzTransposeForKernelSplitH<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
                // V2准入已排除 ksCoutFullLoad, 此处恒为子kernel重排装载
                LoadToB1Dn2NzTransposeForKernelSplitHW<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else {
                LoadToB1Dn2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
            }
        } else if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_TRANSPOSE_ONLY) {
            LoadToB1Nd2NzForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
        } else {
            // TRANSPOSE_AND_REVERSE + NO_TRANSPOSE_NO_REVERSE
            LoadToB1Dn2Nz<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    } else {
        // NDHWC 权重布局
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (unlikely(self->ctx.tiling_->dkHkWk == 1)) {
                LoadToB1TransposeForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
                LoadToB1Nd2NzForKernelSplit<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else {
                LoadToB1Nd2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
            }
        } else if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_TRANSPOSE_ONLY) {
            LoadToB1Nd2NzForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
        } else {
            LoadToB1Nd2Nz<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    }
    self->ctx.inQueL1B_.EnQue(buf);
}

// ============================================================
// 精简 K 循环 — 核心重构点
// 结构: [WaitL0 → L0装载 → PreLoad下一K → MMAD → ReleaseL0]
// 目标 ~50 条标量指令/迭代(原 ~410)
// ============================================================
// 注意: 本函数及 ArmCrossBlockPreload/CrossBlockPreloadA1/PrefetchNextRoundA1Head
// 均不可加 noinline — 这些函数的深栈帧(本函数含kp[32]预计算表~1.3KB局部数组)在
// 独立栈帧下与 KS-HW 模板的深调用链(KsBlock继承OswBlock, IterateAllForKernelSplit→
// Iterate→Compute→块循环)叠加会栈溢出触发 AICore 执行异常; 内联进调用者帧后
// 编译器跨作用域合并优化, 实际栈深更小
template <class Intf, bool hasBias>
static __aicore__ inline void ComputeForKIterV2(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                                LocalTensor<typename Intf::SrcBT>& l0b,
                                                LocalTensor<typename Intf::L0cT>& l0c, uint64_t curInnerKdIdx,
                                                int64_t curDoutIdx, bool isFirstDk, uint8_t& l0PingPongFlag,
                                                bool isLastKd)
{
    const uint64_t kIter = self->ctx.kIter_;
    uint32_t curStepKa = self->ctx.curStepKa_;
    uint32_t curStepKb = self->ctx.curStepKb_;
    const uint32_t l0aPPAddr = self->ctx.l0aPingPongAddr_;
    const uint32_t l0bPPAddr = self->ctx.l0bPingPongAddr_;
    const uint8_t enableL0PP = self->ctx.enableL0PingPong_;

    // ---- Phase 1: K-invariant 搬运参数一次性设置(kIdx=0 时点) ----
    // 复用原 CalcA1*Dn2NzLoadParams(与原 K 循环逐次调用的是同一函数, 语义完全一致):
    // - NCDHW: CalcA1Dn2NzLoadParams — NO_SPLIT 简单/复杂分支(strideH/W>1 放大补零)、
    //   KS-HW 走 4KernelSplit 分支(subPad 裁剪/realWo 收缩/末批 curHoSize 收缩/逐行拷贝),
    //   KS-H strideH 视作 1; 均含 fmatrix 设置与负 pad 处理
    // - NDHWC: CalcA1Nd2NzLoadParams — 字段逐一拷入 Dn2NzA(两者布局一致)
    // 该调用使 V2 自动获得全部 KS 模式的正确 A1 参数
    AscendC::Dn2NzParams dn2NzA;
    uint64_t srcAOff0 = 0;
    uint64_t dstAOff = 0;
    bool needZeroInit = false;
    {
        const uint32_t curDoutIdxU32 = static_cast<uint32_t>(curDoutIdx);
        if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            Convolution3DBackpropFunc::CalcA1Dn2NzLoadParams<Intf, false>(self, 0, curDoutIdxU32, dn2NzA, srcAOff0,
                                                                          dstAOff, needZeroInit);
        } else {
            AscendC::Nd2NzParams nd2NzA;
            Convolution3DBackpropFunc::CalcA1Nd2NzLoadParams<Intf>(self, 0, curDoutIdxU32, nd2NzA, srcAOff0, dstAOff,
                                                                   needZeroInit);
            dn2NzA.dnNum = nd2NzA.ndNum;
            dn2NzA.nValue = nd2NzA.nValue;
            dn2NzA.dValue = nd2NzA.dValue;
            dn2NzA.srcDnMatrixStride = nd2NzA.srcNdMatrixStride;
            dn2NzA.srcDValue = nd2NzA.srcDValue;
            dn2NzA.dstNzC0Stride = nd2NzA.dstNzC0Stride;
            dn2NzA.dstNzNStride = nd2NzA.dstNzNStride;
            dn2NzA.dstNzMatrixStride = nd2NzA.dstNzMatrixStride;
        }
    }

    // ---- Phase 2: K 参数分块预计算(支持任意 kIter, 每 KFAST_MAX_KITER 步重填) ----
    KFastParamEntry kp[KFAST_MAX_KITER];
    const uint64_t firstChunk = (kIter < KFAST_MAX_KITER) ? kIter : KFAST_MAX_KITER;
    PreComputeKParamsChunk<Intf>(self, curInnerKdIdx, srcAOff0, kp, static_cast<uint32_t>(firstChunk), 0);

    // ---- Phase 3: initial A1/B1 load (kIdx=0) ----
    // Single gate for all preload/keep consumption checks: when no feature
    // was armed for this block (calRound=1, admission failed, or full-load),
    // all three flags are statically 0 and the entire check block is bypassed.
    const bool featuresActive = (self->ctx.a1HeadPreloaded_ != 0) || (self->ctx.b1HeadPreloaded_ != 0) ||
                                (self->ctx.b1KeepActive_ != 0) || (self->ctx.curEnableFullLoad_ != 0);
    if ASCEND_IS_AIC_SCALAR {
        if (unlikely(featuresActive)) {
            if (unlikely(self->ctx.a1HeadPreloaded_ != 0)) {
                self->ctx.a1HeadPreloaded_ = 0;
                auto savedMStartPt = self->ctx.load3d_.mStartPt;
                auto savedMExtension = self->ctx.load3d_.mExtension;
                self->ctx.load3d_ = self->ctx.xblkLoad3d_;
                self->ctx.load3d_.mStartPt = savedMStartPt;
                self->ctx.load3d_.mExtension = savedMExtension;
                self->ctx.realWoSize_ = self->ctx.xblkRealWoSize_;
                // The snapshot fmatrix is invalid here (overwritten by the next
                // round of arming before consumption); Phase 1 already computed
                // this block's own fmatrix, so recompute to undo the clobber.
                uint32_t woExpandCur = ((self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW) + 1;
                Convolution3DBackpropFunc::CalcSetFmatrixParams<Intf>(self, self->ctx.curHoSize_, woExpandCur);
            } else {
                IssueA1LoadFast<Intf>(self, kp[0].srcAOff, kp[0].coutSizeA, dn2NzA, dstAOff, needZeroInit);
            }
            if (likely(self->ctx.b1KeepActive_ == 0)) {
                if (unlikely(self->ctx.b1HeadPreloaded_ != 0)) {
                    self->ctx.b1HeadPreloaded_ = 0;
                } else {
                    IssueB1LoadFast<Intf>(self, kp[0].srcBOff, kp[0].coutSizeB);
                }
            }
        } else {
            IssueA1LoadFast<Intf>(self, kp[0].srcAOff, kp[0].coutSizeA, dn2NzA, dstAOff, needZeroInit);
            IssueB1LoadFast<Intf>(self, kp[0].srcBOff, kp[0].coutSizeB);
        }
    }

    // ---- Phase 4: 精简 K 循环 ----
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    // 窗口边界装载提前标志: 上一迭代尾部已提前发射本迭代的 L0 装载时,
    // 本迭代的装载段(Wait槽/Get/装载/Set)整体跳过
    bool l0Hoisted = false;
    // stepKa/stepKb 尾部切换(与原 UpdateL1KParams 一致):
    // kIter==1 时直接用尾步长; kIdx==kIterStepKaTail 时切 stepKa;
    // kIdx==kIterStepKbTail 时切 stepKb 并更新 curLoadKbl1_
    if (kIter == 1) {
        curStepKa = self->ctx.stepKaTail;
        curStepKb = self->ctx.stepKbTail;
    }
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        // 分块重填: kIdx 到达当前块末尾时为下一块预填(与当前块 MMAD 重叠)
        if (kIdx > 0 && (kIdx % KFAST_MAX_KITER) == 0) {
            uint64_t rem = kIter - kIdx;
            uint32_t csz = (rem < KFAST_MAX_KITER) ? static_cast<uint32_t>(rem) : KFAST_MAX_KITER;
            PreComputeKParamsChunk<Intf>(self, curInnerKdIdx, srcAOff0, kp, csz, kIdx);
        }
        const uint32_t ki = static_cast<uint32_t>(kIdx % KFAST_MAX_KITER);

        // stepKa/stepKb 尾部切换(与原 UpdateL1KParams 一致, 无 kIdx>0 守卫):
        // kIterStepKaTail==0 时(kIter<=stepKa, 整个K循环是一个尾窗)必须从 kIdx=0
        // 就切换到 stepKaTail, 否则 CalcL0KIdx 窗口循环和 PreLoad 目标都错
        if (kIdx == self->ctx.kIterStepKaTail) {
            curStepKa = self->ctx.stepKaTail;
        }
        if (kIdx == self->ctx.kIterStepKbTail) {
            curStepKb = self->ctx.stepKbTail;
        }

        // PreLoad 下一窗口的 A1/B1 — 窗口边界发射(stepKa/stepKb 各自独立):
        // A1 仅在 l0aKIdx==0(A窗口头)时发射, 目标 kIdx+stepKa(下一窗口头)
        // B1 仅在 l0bKIdx==0(B窗口头)时发射, 目标 kIdx+stepKb(下一窗口头)
        // 与原 ComputeL1APreLoad/BPreLoad 的 loadFlag=(l0aKIdx/l0bKIdx==0) 语义等价
        // [fix] 跨分块预读守卫: 预读目标(kIdx+stepK)越过当前分块覆盖范围时,
        // kp[ni] 还是上一轮的残留表项(下一块的重填要到 kIdx 对齐 32 才发生)——
        // 读到全局 k 相差 32 的偏移/尺寸, 该窗口装载源数据全错。
        // 越界时现场计算单个表项(每 32 迭代至多发生一次, 除法开销摊销可忽略)。
        {
            const uint64_t chunkStart = kIdx - static_cast<uint64_t>(ki);
            const uint64_t chunkEnd = chunkStart + KFAST_MAX_KITER;
            if ASCEND_IS_AIC_SCALAR {
                if (l0aKIdx == 0) {
                    const uint64_t nextA1KIdx = kIdx + curStepKa;
                    if (nextA1KIdx < kIter) {
                        if (nextA1KIdx >= chunkEnd) {
                            KFastParamEntry tmp;
                            PreComputeKParamsChunk<Intf>(self, curInnerKdIdx, srcAOff0, &tmp, 1, nextA1KIdx);
                            IssueA1LoadFast<Intf>(self, tmp.srcAOff, tmp.coutSizeA, dn2NzA, dstAOff, needZeroInit);
                        } else {
                            const uint32_t ni = static_cast<uint32_t>(nextA1KIdx % KFAST_MAX_KITER);
                            IssueA1LoadFast<Intf>(self, kp[ni].srcAOff, kp[ni].coutSizeA, dn2NzA, dstAOff,
                                                  needZeroInit);
                        }
                    } else if (isLastKd && self->ctx.isLastIter_ != 0 &&
                               Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_HW) {
                        CrossBlockPreloadA1<Intf, false>(self, kIdx);
                    }
                }
                if (l0bKIdx == 0 && (likely(!featuresActive) || likely(self->ctx.b1KeepActive_ == 0))) {
                    const uint64_t nextB1KIdx = kIdx + curStepKb;
                    if (nextB1KIdx < kIter) {
                        if (nextB1KIdx >= chunkEnd) {
                            KFastParamEntry tmp;
                            PreComputeKParamsChunk<Intf>(self, curInnerKdIdx, srcAOff0, &tmp, 1, nextB1KIdx);
                            IssueB1LoadFast<Intf>(self, tmp.srcBOff, tmp.coutSizeB);
                        } else {
                            const uint32_t ni = static_cast<uint32_t>(nextB1KIdx % KFAST_MAX_KITER);
                            IssueB1LoadFast<Intf>(self, kp[ni].srcBOff, kp[ni].coutSizeB);
                        }
                    }
                }
            }
        }

        if (likely(!l0Hoisted)) {
            if ASCEND_IS_AIC_SCALAR {
                WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
                l0a = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
                l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
                if (l0PingPongFlag) {
                    l0a = l0a[l0aPPAddr];
                    l0b = l0b[l0bPPAddr];
                }

                // L0A 装载: 只更新 kStartPt 和 kExtension(从预计算表)
                self->ctx.load3d_.kStartPt = l0aKIdx * self->ctx.tiling_->baseK;
                self->ctx.load3d_.kExtension = kp[ki].kExt;
                self->ctx.baseUseK_ = kp[ki].mmadK;
                // curLoadKbl1_(与原 UpdateL1KParams 的赋值序列一致, 两个独立 if 而非三目):
                // kIdx==0 用未切换的 ctx.curStepKb_; kIdx==kIterStepKbTail 覆盖为
                // (stepKbTail-1)*baseK+tailK — kIterStepKbTail==0 时(kIter<=stepKb 整循环
                // 单尾窗)后者覆盖前者, 修复原三目写法在该场景下取 kIter*baseK 的过量值
                if (kIdx == 0) {
                    self->ctx.curLoadKbl1_ = static_cast<uint64_t>(self->ctx.curStepKb_) * self->ctx.tiling_->baseK;
                }
                if (kIdx == self->ctx.kIterStepKbTail) {
                    self->ctx.curLoadKbl1_ = (static_cast<uint64_t>(curStepKb) - 1) * self->ctx.tiling_->baseK +
                                             self->ctx.tailK_;
                }
                ComputeL0A<Intf>(self, l0aKIdx, curStepKa, l0a);
            }
            // L0B 装载(内部含 DeQue + LoadToB2 + Free)
            ComputeL0B<Intf, hasBias, false>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx);
            if ASCEND_IS_AIC_SCALAR {
                SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            }
        }

        // MMAD
        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            // MMAD 参数从预计算表(仅 k 和 cmatrixInitVal 变化)
            self->ctx.mmad_.k = kp[ki].mmadK;
            self->ctx.mmad_.cmatrixInitVal = (kIdx == 0 && isFirstDk);
            MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c);
            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);
            l0PingPongFlag ^= enableL0PP;
        }
        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);

        // ---- 窗口边界装载提前: 下一迭代是 A/B 窗口头时, 把它的 L0 装载段
        // 整体搬移到本迭代 MMAD 发射之后(此时 MTE1 引擎处理完本迭代装载后
        // 处于空闲段, 窗口数据已由窗口预载提前两迭代 MTE2 完毕)。
        // 消除窗口切换时 MTE1 发射断流: 原时序下窗口头迭代的装载在长标量头
        // (K参数/尾部切换/MTE2预载/槽等待)之后才入队, B 侧装载压线完成,
        // MMAD 带操作数等待。装载工作是搬移而非新增(标量总量守恒);
        // MMAD 在发射时按值捕获操作数, 之后覆写 l0a/l0b 安全;
        // Set<MTE1_M>(k+1) 在本迭代 MMAD 发射之后入队, 不越过通道上
        // 未完成的 Wait(k)。ki+1==KFAST_MAX_KITER 时 kp[0] 是残留表项
        // (重填要到 k+1 迭代顶), 跳过本次提前, 每 32 迭代至多损失一次。
        l0Hoisted = false;
        if (kIdx + 1 < kIter && (l0aKIdx == 0 || l0bKIdx == 0) && ki + 1 != KFAST_MAX_KITER) {
            // 先行应用 k+1 的 stepK 尾部切换(迭代顶的切换幂等重放, CalcL0KIdx
            // 在 k+1 末尾推进时取到已切换值, 与原时序一致)
            if (kIdx + 1 == self->ctx.kIterStepKaTail) {
                curStepKa = self->ctx.stepKaTail;
            }
            if (kIdx + 1 == self->ctx.kIterStepKbTail) {
                curStepKb = self->ctx.stepKbTail;
            }
            if ASCEND_IS_AIC_SCALAR {
                WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
                l0a = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
                l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
                if (l0PingPongFlag) {
                    l0a = l0a[l0aPPAddr];
                    l0b = l0b[l0bPPAddr];
                }
                const uint32_t ki1 = ki + 1;
                self->ctx.load3d_.kStartPt = l0aKIdx * self->ctx.tiling_->baseK;
                self->ctx.load3d_.kExtension = kp[ki1].kExt;
                self->ctx.baseUseK_ = kp[ki1].mmadK;
                if (kIdx + 1 == self->ctx.kIterStepKbTail) {
                    self->ctx.curLoadKbl1_ = (static_cast<uint64_t>(curStepKb) - 1) * self->ctx.tiling_->baseK +
                                             self->ctx.tailK_;
                }
                ComputeL0A<Intf>(self, l0aKIdx, curStepKa, l0a);
            }
            ComputeL0B<Intf, hasBias, false>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx + 1);
            if ASCEND_IS_AIC_SCALAR {
                SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            }
            l0Hoisted = true;
        }
        isFirstDk = false;
    }
}

} // namespace Convolution3DBackpropFunc

#endif // CONV3D_DX_ROWC_BLOCK_FAST_H
