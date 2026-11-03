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
 * \brief KR12: 重构版 dx 块计算 — 参数预计算 + 精简 K 循环
 *
 * 结构对标正向卷积(参考 conv_iterate_base_impl.h ReduceK 模式):
 *   1. M/N 块入口: PreComputeKParams() 一次预计算所有 K 变化参数
 *   2. K 循环: 只做 PreLoad + L0装载 + MMAD (~50条指令/迭代)
 *   3. 指令配置计算参考原有 CalcA1Dn2NzLoadParams / UpdateL1KParams / CalcParamsMmad
 *
 * 仅覆盖主用例模板: NO_SPLIT + GM_TO_L1 + NCDHW + 非C04 + strideH/W==1 + 非bias
 * 其他模板走原有 ComputeForKIter 路径
 */

#ifndef CONV3D_DX_ROWC_BLOCK_FAST_H
#define CONV3D_DX_ROWC_BLOCK_FAST_H

#include "../convolution_3d_backprop/conv3d_bp_common_func.h"

namespace Convolution3DBackpropFunc {

// ============================================================
// KR12: K 参数预计算结构 — 每个K迭代的完整装载/Mmad参数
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

// ============================================================
// KR12: 参数预计算 — M/N块入口调用一次, 参考原有计算逻辑
// ============================================================
template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline uint32_t PreComputeKParams(Intf* self, uint64_t curInnerKdIdx, int64_t curDoutIdx,
                                                    KFastParamEntry* kp, uint32_t maxKIter)
{
    const uint64_t kIter = self->ctx.kIter_;
    if (kIter > maxKIter)
        return 0; // 超出表容量, 回退原路径
    const uint32_t baseK = self->ctx.tiling_->baseK;
    const uint32_t tailK = self->ctx.tailK_;

    // --- A1 固定偏移(参考 CalcA1Dn2NzLoadParams 的 K不变部分) ---
    const int64_t curHoStartOffset = self->ctx.curHoStartIdx_ < 0 ? 0 : self->ctx.curHoStartIdx_;
    const int64_t curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : (self->ctx.curHoIdx_ - curHoStartOffset);
    const uint64_t hoOffset = static_cast<uint64_t>(curHoIdx) * self->ctx.tiling_->wo;
    const uint64_t doOffset = static_cast<uint64_t>(curDoutIdx) * self->ctx.hoWo_;
    const uint64_t doHoWo = self->ctx.doHoWo_;
    const uint64_t fixedA = doOffset + hoOffset;

    // --- B1 固定偏移(参考 LoadGmDataToB1 NCDHU 路径) ---
    const uint32_t curCinIdx = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
    const uint32_t cinG = self->ctx.tiling_->cinG;
    const uint32_t dkHkWk = self->ctx.tiling_->dkHkWk;
    const uint32_t hkWk = self->ctx.tiling_->hkWk;
    const uint64_t fixedB = static_cast<uint64_t>(curCinIdx) * dkHkWk + static_cast<uint64_t>(curInnerKdIdx) * hkWk;

    // --- coutSize mid/tail 两值(参考 CalcCurCoutSizeA1 / CalcCoutIndexAndSizeB1) ---
    // A1 侧按 stepKa 边界, B1 侧按 stepKb 边界; min 用 singleShapeCout_(与原逻辑一致)
    const uint32_t singleShapeCout = self->ctx.singleShapeCout_;
    const uint32_t midCoutSizeA = DivHkWk<Intf>(self, self->ctx.curStepKa_ * baseK);
    const uint32_t tailCoutSizeA = DivHkWk<Intf>(self, (self->ctx.stepKaTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryA = self->ctx.kIterStepKaTail;
    const uint32_t midCoutSizeB = DivHkWk<Intf>(self, self->ctx.curStepKb_ * baseK);
    const uint32_t tailCoutSizeB = DivHkWk<Intf>(self, (self->ctx.stepKbTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryB = self->ctx.kIterStepKbTail;

    // --- A1 dn2NzParams 的 K不变字段(参考 CalcLoadToA1Dn2NzParams, strideH/W==1) ---
    // dnNum=1, nValue=curHoSize*wo, srcDnMatrixStride=0, srcDValue=doHoWo
    // dstNzC0Stride=curHoSize*wo, dstNzNStride=1, dstNzMatrixStride=0
    // (设置一次, K循环内仅更新 dValue)

    // --- B1 的 K不变字段(参考 LoadToB1Dn2Nz) ---
    // dnNum=coutSize(变化), srcDnMatrixStride=cinG*dkHkWk
    // dstNzMatrixStride=c0, dValue=curCinSize, srcDValue=dkHkWk
    // (B1 的 curCinSize 不随 kIdx 变化, 但 coutSize 变化)

    for (uint32_t i = 0; i < kIter; i++) {
        const uint32_t coutIdx = DivHkWk<Intf>(self, i * baseK);
        kp[i].srcAOff = fixedA + static_cast<uint64_t>(coutIdx) * doHoWo;
        kp[i].srcBOff = static_cast<uint64_t>(coutIdx) * cinG * dkHkWk + fixedB;
        uint32_t csA = (i >= tailBoundaryA) ? tailCoutSizeA : midCoutSizeA;
        kp[i].coutSizeA = csA < (singleShapeCout - coutIdx) ? csA : (singleShapeCout - coutIdx);
        uint32_t csB = (i >= tailBoundaryB) ? tailCoutSizeB : midCoutSizeB;
        kp[i].coutSizeB = csB < (singleShapeCout - coutIdx) ? csB : (singleShapeCout - coutIdx);
        kp[i].mmadK = (i + 1 == kIter || kIter == 1) ? tailK : baseK;
        kp[i].kExt = kp[i].mmadK;
    }
    return static_cast<uint32_t>(kIter);
}

// ============================================================
// KR12: A1 快速装载 — 使用预计算参数直接 issue DataCopy
// ============================================================
template <class Intf>
static __aicore__ inline void IssueA1LoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize,
                                              AscendC::Dn2NzParams& dn2NzA, uint64_t dstAOff)
{
    auto buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
    dn2NzA.dValue = coutSize;
    DataCopy(buf[dstAOff], self->ctx.outBackPropGlobal_[srcOff], dn2NzA);
    self->ctx.inQueL1A_.EnQue(buf);
}

// ============================================================
// KR12: B1 快速装载 — 使用预计算参数直接 issue DataCopy
// ============================================================
template <class Intf>
static __aicore__ inline void IssueB1LoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize)
{
    auto buf = self->ctx.inQueL1B_.template AllocTensor<typename Intf::SrcBT>();
    LoadToB1Dn2Nz<Intf>(self, CalcCurCinSizeB1(self, self->ctx.curNIdx_ * self->ctx.tiling_->baseN), coutSize, srcOff,
                        buf);
    self->ctx.inQueL1B_.EnQue(buf);
}

// ============================================================
// KR12: 精简 K 循环 — 核心重构点
// 结构: [WaitL0 → L0装载 → PreLoad下一K → MMAD → ReleaseL0]
// 目标 ~50 条标量指令/迭代(原 ~410)
// ============================================================
template <class Intf, bool hasBias, bool ksCoutFullLoad>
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

    // ---- Phase 1: 参数预计算(M/N块入口一次) ----
    KFastParamEntry kp[KFAST_MAX_KITER];
    const uint32_t nEntries = PreComputeKParams<Intf, ksCoutFullLoad>(self, curInnerKdIdx, curDoutIdx, kp,
                                                                      KFAST_MAX_KITER);
    if (nEntries == 0) {
        // 超出表容量或异常, 回退原路径
        ComputeForKIter<Intf, hasBias, ksCoutFullLoad>(self, l0a, l0b, l0c, curInnerKdIdx, curDoutIdx, isFirstDk,
                                                       l0PingPongFlag, isLastKd);
        return;
    }

    // ---- Phase 2: K-invariant 参数一次性设置 ----
    // A1 dn2Nz 的 K不变字段(strideH/W==1 简化版, 参考 CalcLoadToA1Dn2NzParams else 分支)
    AscendC::Dn2NzParams dn2NzA;
    {
        const uint32_t curHoSize = self->ctx.curHoSize_;
        const uint32_t wo = self->ctx.tiling_->wo;
        dn2NzA.dnNum = 1;
        dn2NzA.nValue = curHoSize * wo;
        dn2NzA.srcDnMatrixStride = 0;
        dn2NzA.srcDValue = self->ctx.doHoWo_;
        dn2NzA.dstNzC0Stride = curHoSize * wo;
        dn2NzA.dstNzNStride = 1;
        dn2NzA.dstNzMatrixStride = 0;
    }
    // A1 dst 偏移: strideH==1 → hDstDataSkipLine=0 → out2A1DstAddrOffset=0
    constexpr uint64_t dstAOff = 0;

    // KR12 fix: fmatrix 参数设置(K不变, 每块一次)。原代码在每次 LoadToA1 的
    // CalcLoadToA1Dn2NzParams 尾部调用 CalcSetFmatrixParams 更新 load3d_.l1H/l1W/padList
    // (padList[2] 依赖 curHoIdx_, 随 M 块变化); V2 不设则残留上一块的 fmatrix → L0A 取错数据。
    // strideH/W==1 且 pad>=0 时 woExpand==wo, 与原路径参数一致。
    Convolution3DBackpropFunc::CalcSetFmatrixParams<Intf>(self, self->ctx.curHoSize_, self->ctx.tiling_->wo);

    // L0 load3d K不变字段(参考 InitLoadToA2Params + UpdateLoadToA2ParamsM)
    // kStartPt 每迭代变化(= l0aKIdx * baseK), kExtension 从 kp 读取

    // ---- Phase 3: 初始 A1/B1 装载(kIdx=0) ----
    // KR12 fix: 处理跨块预取的 a1HeadPreloaded_ / b1KeepActive_ —
    // 首块的 A1 已由上一块的 CrossBlockPreloadA1 装入 L1 队列, 不能重装;
    // 需恢复 load3d_ 快照(与原 ComputeL1A skip 分支语义一致)
    if ASCEND_IS_AIC_SCALAR {
        if (unlikely(self->ctx.a1HeadPreloaded_ != 0)) {
            self->ctx.a1HeadPreloaded_ = 0;
            auto savedMStartPt = self->ctx.load3d_.mStartPt;
            auto savedMExtension = self->ctx.load3d_.mExtension;
            self->ctx.load3d_ = self->ctx.xblkLoad3d_;
            self->ctx.load3d_.mStartPt = savedMStartPt;
            self->ctx.load3d_.mExtension = savedMExtension;
            self->ctx.realWoSize_ = self->ctx.xblkRealWoSize_;
            // A1 不重装, 但 B1 还是需要(除非 b1KeepActive_)
        } else {
            IssueA1LoadFast<Intf>(self, kp[0].srcAOff, kp[0].coutSizeA, dn2NzA, dstAOff);
        }
        if (likely(self->ctx.b1KeepActive_ == 0)) {
            if (unlikely(self->ctx.b1HeadPreloaded_ != 0)) {
                // B头已由上一块 CrossBlockPreloadA1 装入队列, 不能重装(原 ComputeL1B skip 分支语义)
                self->ctx.b1HeadPreloaded_ = 0;
            } else {
                IssueB1LoadFast<Intf>(self, kp[0].srcBOff, kp[0].coutSizeB);
            }
        }
        // b1KeepActive_!=0 时 B1 由上一块驻留, 不重装
        // ComputeL0B 内部的 b1KeepActive_ 分支会正确选择驻留 tensor
    }

    // ---- Phase 4: 精简 K 循环 ----
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    // stepKa/stepKb 尾部切换(与原 UpdateL1KParams 一致):
    // kIter==1 时直接用尾步长; kIdx==kIterStepKaTail 时切 stepKa;
    // kIdx==kIterStepKbTail 时切 stepKb 并更新 curLoadKbl1_
    if (kIter == 1) {
        curStepKa = self->ctx.stepKaTail;
        curStepKb = self->ctx.stepKbTail;
    }
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        const uint32_t ki = static_cast<uint32_t>(kIdx);

        // stepKa/stepKb 尾部切换(非首迭代)
        if (kIdx > 0 && kIdx == self->ctx.kIterStepKaTail) {
            curStepKa = self->ctx.stepKaTail;
        }
        if (kIdx > 0 && kIdx == self->ctx.kIterStepKbTail) {
            curStepKb = self->ctx.stepKbTail;
        }

        // PreLoad 下一 K 的 A1/B1 — 与原代码位置一致(L0之前), 确保时序等价:
        // 原代码顺序: ComputeL1A/B → ComputeL1APreLoad/BPreLoad → [WaitFlag, L0, MMAD]
        // V2 顺序: PreLoad(预计算参数) → [WaitFlag, L0, MMAD]
        {
            const uint64_t nextKIdx = kIdx + 1;
            if ASCEND_IS_AIC_SCALAR {
                if (nextKIdx < kIter) {
                    const uint32_t ni = static_cast<uint32_t>(nextKIdx);
                    IssueA1LoadFast<Intf>(self, kp[ni].srcAOff, kp[ni].coutSizeA, dn2NzA, dstAOff);
                    if (likely(self->ctx.b1KeepActive_ == 0)) {
                        // b1Keep 驻留块不装载 B1(原 LoadToB1 的 b1KeepActive_ 检查)
                        IssueB1LoadFast<Intf>(self, kp[ni].srcBOff, kp[ni].coutSizeB);
                    }
                } else if (isLastKd && self->ctx.isLastIter_ != 0) {
                    CrossBlockPreloadA1<Intf, ksCoutFullLoad>(self, kIdx);
                }
            }
        }

        if ASCEND_IS_AIC_SCALAR {
            // 等待 L0 slot(前一个 MMAD 释放)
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
            // curLoadKbl1_: kIdx==0 用 curStepKb*baseK; stepKb尾切换后用 (stepKbTail-1)*baseK+tailK
            self->ctx.curLoadKbl1_ = (kIdx == 0) ? (static_cast<uint64_t>(curStepKb) * self->ctx.tiling_->baseK) :
                                     (kIdx == self->ctx.kIterStepKbTail) ?
                                                   ((static_cast<uint64_t>(curStepKb) - 1) * self->ctx.tiling_->baseK +
                                                    self->ctx.tailK_) :
                                                   self->ctx.curLoadKbl1_;
            ComputeL0A<Intf>(self, l0aKIdx, curStepKa, l0a);
        }
        // L0B 装载(内部含 DeQue + LoadToB2 + Free)
        ComputeL0B<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx);

        // MMAD
        if ASCEND_IS_AIC_SCALAR {
            SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            // MMAD 参数从预计算表(仅 k 和 cmatrixInitVal 变化)
            self->ctx.mmad_.k = kp[ki].mmadK;
            self->ctx.mmad_.cmatrixInitVal = (kIdx == 0 && isFirstDk);
            MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c);
            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);
            l0PingPongFlag ^= enableL0PP;
        }
        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);
        isFirstDk = false;
    }
}

} // namespace Convolution3DBackpropFunc

#endif // CONV3D_DX_ROWC_BLOCK_FAST_H
