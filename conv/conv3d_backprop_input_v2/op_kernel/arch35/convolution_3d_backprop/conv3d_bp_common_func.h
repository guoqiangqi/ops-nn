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
 * \file conv3d_bp_common_func.h
 * \brief
 */

#ifndef CONV3D_BP_COMMON_FUNC_ADVANCE_H
#define CONV3D_BP_COMMON_FUNC_ADVANCE_H

#include "conv3d_bp_util_arch35.h"
#include "basic_api/kernel_basic_intf.h"
#include "../../conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "../../../inc/macro.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || __DAV_35_FAMILY__
#include "impl/conv_bp_input_sub_func.h"
#endif
namespace Convolution3DBackpropFunc {

// 跨块A1预取的前向声明(实现在conv3d_bp_func_arch35.h)
template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CrossBlockPreloadA1(Intf* self);

using TypeFalse = struct {
    __uint128_t _[1024];
};

static __aicore__ inline void CalcL0KIdx(uint32_t& l0aKIdx, uint32_t& l0bKIdx, uint32_t curStepKa, uint32_t curStepKb)
{
    // 用局部变量更新取代频繁的除法和取余操作
    if (unlikely(l0aKIdx + 1 == curStepKa)) {
        l0aKIdx = 0;
    } else {
        ++l0aKIdx;
    }
    if (unlikely(l0bKIdx + 1 == curStepKb)) {
        l0bKIdx = 0;
    } else {
        ++l0bKIdx;
    }
}

template <class Intf>
__aicore__ inline uint32_t CalFmapH(Intf* self, uint32_t mL1Size)
{
    uint32_t hiCal;
    if (mL1Size >= self->ctx.tiling_->wi) {
        hiCal = mL1Size / self->ctx.tiling_->wi;
        if (mL1Size != hiCal * self->ctx.tiling_->wi) {
            hiCal += 2; // 多搬运首尾两行
        }
    } else {
        hiCal = self->ctx.tiling_->wi % mL1Size == 0 ? 1 : 2; // 不能整除要跨行搬运
    }
    uint32_t curHk = self->ctx.tiling_->hk;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        curHk = self->ctx.splitHkList_[0];
    }

    if constexpr (Intf::conv3dConfig.loadB1Condition != TPL_GM_TO_L1) {
        curHk = 1;
    }

    uint32_t khDilation = (curHk == self->ctx.tiling_->hk) ? self->ctx.tiling_->khDilation :
                                                             (curHk - 1) * self->ctx.tiling_->dilationH + 1;
    return (hiCal - 1) + khDilation;
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1A(Intf* self, uint64_t kIdx, int64_t curDoutIdx, uint32_t l0aKIdx,
                                         bool al1PbufferGt1)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    bool loadFlag = false;
    if (al1PbufferGt1) {
        loadFlag = (kIdx == 0);
        if (unlikely(loadFlag && self->ctx.a1HeadPreloaded_ != 0)) {
            loadFlag = false;
            self->ctx.a1HeadPreloaded_ = 0;
            // mStartPt/mExtension 保留本块 ComputeStart/UpdateL1ComputeInfo 刚算的值:
            // 块首 Iterate 对 M 起点与 M 维长度做了正确重算, 而武装点快照的这两个字段是
            // 武装块(可能是全块)的残留值, 整体拷贝会覆盖; M 尾块消费头预取时 mExtension
            // 被覆写为武装块的全块长度, LoadData3D 的 M 维几何错误(ci0024: 武装块256 覆盖
            // 尾块160, 约0.26%元素首窗贡献错误); 其余 fmatrix/kExtension 字段用快照
            // (kExtension 已按 kIdx==0 语义修正)
            auto savedMStartPt = self->ctx.load3d_.mStartPt;
            auto savedMExtension = self->ctx.load3d_.mExtension;
            self->ctx.load3d_ = self->ctx.xblkLoad3d_;
            self->ctx.load3d_.mStartPt = savedMStartPt;
            self->ctx.load3d_.mExtension = savedMExtension;
            self->ctx.realWoSize_ = self->ctx.xblkRealWoSize_;
        }
    } else {
        loadFlag = (l0aKIdx == 0);
    }
    Convolution3DBackpropFunc::LoadToA1<Intf, typename Intf::SrcAT, ksCoutFullLoad>(self, kIdx, curDoutIdx, loadFlag);
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1B(Intf* self, uint64_t kIdx, int64_t curKdIdx, uint32_t l0bKIdx,
                                         bool bl1PbufferGt1)
{
    bool loadFlag = false;
    if (bl1PbufferGt1) {
        loadFlag = (kIdx == 0);
        if (unlikely(loadFlag && self->ctx.b1HeadPreloaded_ != 0)) {
            loadFlag = false;
            self->ctx.b1HeadPreloaded_ = 0;
        }
    } else {
        loadFlag = (l0bKIdx == 0);
    }
    Convolution3DBackpropFunc::LoadToB1<Intf, typename Intf::SrcBT, ksCoutFullLoad>(self, kIdx, curKdIdx, loadFlag);
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1APreLoad(Intf* self, uint64_t kIdx, int64_t curDoutIdx, uint32_t l0aKIdx,
                                                bool al1PbufferGt1, bool isLastKd)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    if (!al1PbufferGt1) {
        return;
    }
    uint64_t nextKIdx = static_cast<uint64_t>(self->ctx.curStepKa_) + kIdx;
    if (nextKIdx >= self->ctx.kIter_) {
        // 仅最后iterate+最后kd的末K窗口头触发跨块预取: dk>1时每kd的K循环末都达此条件,
        // 非尾kd触发会被后续kd错消费; isLastKd经传参链传入(不加ctx字段, 布局敏感UB规避)
        if (l0aKIdx == 0 && self->ctx.isLastIter_ != 0 && isLastKd) {
            Convolution3DBackpropFunc::CrossBlockPreloadA1<Intf, ksCoutFullLoad>(self);
        }
        return;
    }
    Convolution3DBackpropFunc::LoadToA1<Intf, typename Intf::SrcAT, ksCoutFullLoad>(self, nextKIdx, curDoutIdx,
                                                                                    l0aKIdx == 0);
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1BPreLoad(Intf* self, uint64_t kIdx, int64_t curKdIdx, uint32_t l0bKIdx,
                                                bool bl1PbufferGt1)
{
    if (!bl1PbufferGt1) {
        return;
    }
    Convolution3DBackpropFunc::LoadToB1<Intf, typename Intf::SrcBT, ksCoutFullLoad>(self, self->ctx.curStepKb_ + kIdx,
                                                                                    curKdIdx, l0bKIdx == 0);
}

template <class Intf>
static __aicore__ inline void ComputeBTBias(Intf* self)
{
    if (self->ctx.tiling_->isBiasFullLoad) {
        return;
    }
    Convolution3DBackpropFunc::LoadBiasToBT<Intf>(self);
}

template <class Intf>
static __aicore__ inline void ComputeL0AForKernelSplit(Intf* self, uint32_t l0aKIdx, uint64_t curKdIdx,
                                                       uint32_t curStepKa, LocalTensor<typename Intf::SrcAT>& l0a)
{
    if (unlikely(l0aKIdx == 0 &&
                 (!self->ctx.isA1FullLoadFlag_ || (self->ctx.isA1FullLoadFlag_ && self->ctx.isLoadA1_)))) {
        self->ctx.isLoadA1_ = false;
        self->ctx.cacheA1Buf_ = self->ctx.inQueL1A_.template DeQue<typename Intf::SrcAT>();
    }

    LoadToA2<Intf>(self, self->ctx.cacheA1Buf_, l0a);

    if ((l0aKIdx == curStepKa - 1) &&
        (!self->ctx.isA1FullLoadFlag_ || (self->ctx.isA1FullLoadFlag_ && self->ctx.isFreeA1_))) {
        self->ctx.isLoadA1_ = true;
        self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
    }
}

template <class Intf>
static __aicore__ inline void ComputeL0A(Intf* self, uint32_t l0aKIdx, uint32_t curStepKa,
                                         LocalTensor<typename Intf::SrcAT>& l0a)
{
    if (unlikely(l0aKIdx == 0)) {
        self->ctx.cacheA1Buf_ = self->ctx.inQueL1A_.template DeQue<typename Intf::SrcAT>();
    }

    LoadToA2<Intf>(self, self->ctx.cacheA1Buf_, l0a);

    if (l0aKIdx == curStepKa - 1) {
        self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
    }
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL0BForTQueData(Intf* self, uint32_t l0bKIdx, uint32_t curStepKb,
                                                    LocalTensor<typename Intf::SrcBT>& l0b, uint64_t kIdx)
{
    if (unlikely(l0bKIdx == 0 && self->ctx.b1KeepActive_ != 0)) {
        self->ctx.cacheB1Buf_ = (kIdx < curStepKb) ? self->ctx.b1KeepHead_ : self->ctx.b1KeepG2_;
    } else if (unlikely(l0bKIdx == 0 &&
                        (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isLoadB1_)))) {
        self->ctx.isLoadB1_ = false;
        self->ctx.cacheB1Buf_ = self->ctx.inQueL1B_.template DeQue<typename Intf::SrcBT>();
        if (unlikely(self->ctx.b1KeepNext_ != 0)) {
            if (kIdx < curStepKb) {
                // 覆盖记录时释放旧记录tensor: 记录块多M迭代(mIter>1)下每迭代DeQue一个新
                // B1并记录, 若只记录不释放旧记录, 全程Alloc无Free导致槽位/事件泄漏;
                // 任意时刻仅保活当前Head_/G2_各一个tensor, 槽位平衡
                if (self->ctx.b1KeepHead_.GetPhyAddr() != 0 &&
                    self->ctx.b1KeepHead_.GetPhyAddr() != self->ctx.cacheB1Buf_.GetPhyAddr()) {
                    self->ctx.inQueL1B_.FreeTensor(self->ctx.b1KeepHead_);
                }
                self->ctx.b1KeepHead_ = self->ctx.cacheB1Buf_;
            } else {
                if (self->ctx.b1KeepG2_.GetPhyAddr() != 0 &&
                    self->ctx.b1KeepG2_.GetPhyAddr() != self->ctx.cacheB1Buf_.GetPhyAddr()) {
                    self->ctx.inQueL1B_.FreeTensor(self->ctx.b1KeepG2_);
                }
                self->ctx.b1KeepG2_ = self->ctx.cacheB1Buf_;
            }
        }
    }

    LoadToB2<Intf, ksCoutFullLoad>(self, self->ctx.cacheB1Buf_, l0bKIdx, l0b);

    if ((l0bKIdx == curStepKb - 1) &&
        (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isFreeB1_))) {
        // free条件用b1KeepNext_而非b1KeepActive_: 记录块(b1KeepNext_!=0)窗口尾不free,
        // 保活b1KeepHead_/b1KeepG2_供下一块复用(use-after-free); keep链终结块
        // (b1KeepActive_!=0但b1KeepNext_==0)窗口尾free驻留tensor归还ping-pong槽, 槽计数平衡。
        // 终结块的驻留tensor跨iterate复用(不重新DeQue), 仅在块内最后一个iterate的窗口尾
        // free一次; 若每个iterate都free, 同一tensor被重复FreeTensor, 槽计数错乱导致后续
        // Alloc重叠覆写B1数据(mIter>1的大shape场景实测约3%元素超差)。
        if (likely(self->ctx.b1KeepNext_ == 0)) {
            if (likely(self->ctx.b1KeepActive_ == 0) || self->ctx.isLastIter_ != 0) {
                self->ctx.isLoadB1_ = true;
                self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
            }
        }
        if (hasBias && (!self->ctx.tiling_->isBiasFullLoad)) {
            self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
        }
    }
}

template <class Intf>
static __aicore__ inline void ComputeL0BForTBufData(Intf* self, uint32_t l0bKIdx, uint64_t curKdIdx, uint32_t curStepKb,
                                                    LocalTensor<typename Intf::SrcBT>& l0b, uint64_t kIdx)
{
    if (unlikely(l0bKIdx == 0 &&
                 (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isLoadB1_)))) {
        self->ctx.isLoadB1_ = false;
        if ASCEND_IS_AIC_SCALAR {
            WaitForVecBeforeLoadToB2<Intf>(self);
        }
        self->ctx.cacheB1Buf_ = GetB1Tbuf<Intf>(self, kIdx);
    }

    if ASCEND_IS_AIC_SCALAR {
        LoadToB2<Intf, false>(self, self->ctx.cacheB1Buf_, l0bKIdx, l0b);
    }

    if ((l0bKIdx == curStepKb - 1) &&
        (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isFreeB1_))) {
        self->ctx.isLoadB1_ = true;
        if ASCEND_IS_AIC_SCALAR {
            NotifyVecAfterLoadToB2<Intf>(self);
        }
    }
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL0B(Intf* self, uint32_t l0bKIdx, uint64_t curKdIdx, uint32_t curStepKb,
                                         LocalTensor<typename Intf::SrcBT>& l0b, uint64_t kIdx)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        if (ksCoutFullLoad) {
            UpdateLoadToB2ParamsKForKernelSplit<Intf>(self, l0bKIdx);
        }
    } else {
        UpdateLoadToB2ParamsK<Intf>(self, l0bKIdx);
    }

    if (!EnableVecGroupEnlarge(self) && !Intf::conv3dConfig.enableC04Flag) {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }
        ComputeL0BForTQueData<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curStepKb, l0b, kIdx);
    } else {
        ComputeL0BForTBufData<Intf>(self, l0bKIdx, curKdIdx, curStepKb, l0b, kIdx);
    }
}

// ============================================================
// K 窗口参数预计算 + L1 PreLoad 快速发射:
// 原 ComputeForKIter 每次调用 LoadToA1/LoadToB1 时都要现场执行
// CalcA1Dn2NzLoadParams/CalcCoutIndexAndSizeB1 的除法链与派生计算,
// 该标量开销位于 DataCopy 发射点之前, 推迟 MTE2 装载的发出时机,
// 在块边界与 K 窗口之间形成流水线空隙(实测主用例约 8.5us)。
// 本方案在 K 循环入口一次预计算全部窗口的 GM 源偏移与 cout 尺寸,
// 并将 A1/B1 PreLoad 的发射挪到迭代最顶(其余结构不变):
// GM->L1 拷贝尽早发出, 与上一窗口的 L0 装载/MMAD 重叠。
// 覆盖条件与回退: 仅 NO_SPLIT+GM_TO_L1+TRANSPOSE_AND_REVERSE+非C04+非bias+
// NCDHW 且 strideH/W==1/无尾块/stepKa==stepKb==1 等受限场景启用,
// 其余场景 useFast=false 走原 ComputeL1APreLoad/ComputeL1BPreLoad 路径。
// ============================================================
struct KDParamEntry {
    uint64_t srcAOff;
    uint64_t srcBOff;
    uint32_t coutSizeA;
    uint32_t coutSizeB;
};
constexpr uint32_t KD_MAX_KITER = 32;

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline uint32_t PreComputeKDParams(Intf* self, uint64_t curInnerKdIdx, int64_t curDoutIdx,
                                                     KDParamEntry* kp, uint32_t maxKIter)
{
    const uint64_t kIter = self->ctx.kIter_;
    if (kIter > maxKIter) {
        return 0;
    }
    const uint32_t baseK = self->ctx.tiling_->baseK;
    const uint32_t tailK = self->ctx.tailK_;
    const int64_t curHoStartOffset = self->ctx.curHoStartIdx_ < 0 ? 0 : self->ctx.curHoStartIdx_;
    const int64_t curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : (self->ctx.curHoIdx_ - curHoStartOffset);
    const uint64_t hoOffset = static_cast<uint64_t>(curHoIdx) * self->ctx.tiling_->wo;
    const uint64_t doOffset = static_cast<uint64_t>(curDoutIdx) * self->ctx.hoWo_;
    const uint64_t doHoWo = self->ctx.doHoWo_;
    const uint64_t fixedA = doOffset + hoOffset;
    const uint32_t curCinIdx = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
    const uint32_t cinG = self->ctx.tiling_->cinG;
    const uint32_t dkHkWk = self->ctx.tiling_->dkHkWk;
    const uint32_t hkWk = self->ctx.tiling_->hkWk;
    const uint64_t fixedB = static_cast<uint64_t>(curCinIdx) * dkHkWk + static_cast<uint64_t>(curInnerKdIdx) * hkWk;
    const uint32_t singleShapeCout = self->ctx.singleShapeCout_;
    const uint32_t midCoutSizeA = DivHkWk<Intf>(self, self->ctx.curStepKa_ * baseK);
    const uint32_t tailCoutSizeA = DivHkWk<Intf>(self, (self->ctx.stepKaTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryA = self->ctx.kIterStepKaTail;
    const uint32_t midCoutSizeB = DivHkWk<Intf>(self, self->ctx.curStepKb_ * baseK);
    const uint32_t tailCoutSizeB = DivHkWk<Intf>(self, (self->ctx.stepKbTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryB = self->ctx.kIterStepKbTail;
    for (uint32_t i = 0; i < kIter; i++) {
        const uint32_t coutIdx = DivHkWk<Intf>(self, i * baseK);
        kp[i].srcAOff = fixedA + static_cast<uint64_t>(coutIdx) * doHoWo;
        kp[i].srcBOff = static_cast<uint64_t>(coutIdx) * cinG * dkHkWk + fixedB;
        uint32_t csA = (i >= tailBoundaryA) ? tailCoutSizeA : midCoutSizeA;
        kp[i].coutSizeA = csA < (singleShapeCout - coutIdx) ? csA : (singleShapeCout - coutIdx);
        uint32_t csB = (i >= tailBoundaryB) ? tailCoutSizeB : midCoutSizeB;
        kp[i].coutSizeB = csB < (singleShapeCout - coutIdx) ? csB : (singleShapeCout - coutIdx);
    }
    return static_cast<uint32_t>(kIter);
}

template <class Intf>
static __aicore__ inline void IssueA1PreLoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize,
                                                 AscendC::Dn2NzParams& dn2NzA)
{
    auto buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
    dn2NzA.dValue = coutSize;
    DataCopy(buf[0], self->ctx.outBackPropGlobal_[srcOff], dn2NzA);
    self->ctx.inQueL1A_.EnQue(buf);
}

template <class Intf>
static __aicore__ inline void IssueB1PreLoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize, uint32_t cinSize)
{
    auto buf = self->ctx.inQueL1B_.template AllocTensor<typename Intf::SrcBT>();
    LoadToB1Dn2Nz<Intf>(self, cinSize, coutSize, srcOff, buf);
    self->ctx.inQueL1B_.EnQue(buf);
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeForKIter(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                              LocalTensor<typename Intf::SrcBT>& l0b,
                                              LocalTensor<typename Intf::L0cT>& l0c, uint64_t curInnerKdIdx,
                                              int64_t curDoutIdx, bool isFirstDk, uint8_t& l0PingPongFlag,
                                              bool isLastKd)
{
    uint32_t curStepKa = self->ctx.curStepKa_;
    uint32_t curStepKb = self->ctx.curStepKb_;
    // K循环不变量外提: kIter_/pingpong字段仅在块内setup写入循环内只读, 避免每迭代从ctx重复Load;
    // al1/bl1Pbuffer同理, 一次读取传参, 消除L1判断链的双层间接
    const uint64_t kIter = self->ctx.kIter_;
    const uint32_t l0aPPAddr = self->ctx.l0aPingPongAddr_;
    const uint32_t l0bPPAddr = self->ctx.l0bPingPongAddr_;
    const uint8_t enableL0PP = self->ctx.enableL0PingPong_;
    const bool al1PP = self->ctx.tiling_->al1Pbuffer > 1;
    const bool bl1PP = self->ctx.tiling_->bl1Pbuffer > 1;
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    // 参数表 + K不变 dn2Nz 字段(一次预计算), 满足条件则 PreLoad 走快速发射
    KDParamEntry kpD[KD_MAX_KITER];
    uint32_t nD = 0;
    uint32_t cinSizeD = 0;
    AscendC::Dn2NzParams dn2NzD;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL &&
                  Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 &&
                  Intf::conv3dConfig.loadB2Condition == TPL_TRANSPOSE_AND_REVERSE &&
                  !Intf::conv3dConfig.enableC04Flag && !hasBias &&
                  Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        if (!self->ctx.enableSplitK_ && !self->ctx.kSCoutFullLoad_ && !self->ctx.isB1FullLoadFlag_ &&
            !self->ctx.isA1FullLoadFlag_ && al1PP && bl1PP && self->ctx.tiling_->strideW == 1 &&
            self->ctx.tiling_->strideH == 1 && self->ctx.realWoSize_ == self->ctx.tiling_->wo &&
            self->ctx.tiling_->backpropPadLeft >= 0 && self->ctx.tiling_->backpropPadRight >= 0 &&
            self->ctx.tailK_ == self->ctx.tiling_->baseK && self->ctx.curStepKa_ == 1 && self->ctx.curStepKb_ == 1) {
            nD = PreComputeKDParams<Intf, ksCoutFullLoad>(self, curInnerKdIdx, curDoutIdx, kpD, KD_MAX_KITER);
            if (nD != 0) {
                cinSizeD = CalcCurCinSizeB1(self, self->ctx.curNIdx_ * self->ctx.tiling_->baseN);
                const uint32_t curHoSizeD = self->ctx.curHoSize_;
                const uint32_t woD = self->ctx.tiling_->wo;
                dn2NzD.dnNum = 1;
                dn2NzD.nValue = curHoSizeD * woD;
                dn2NzD.srcDnMatrixStride = 0;
                dn2NzD.srcDValue = self->ctx.doHoWo_;
                dn2NzD.dstNzC0Stride = curHoSizeD * woD;
                dn2NzD.dstNzNStride = 1;
                dn2NzD.dstNzMatrixStride = 0;
            }
        }
    }
    const bool useFast = (nD != 0);
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        // PreLoad 发射提前到迭代顶(UpdateL1KParams/ComputeL1A/B 之前), 让 MTE2 尽早拿到
        // 装载指令; kIdx==0 时初始装载(ComputeL1A/B 内)必须先于首条 PreLoad 入队, 保持
        // 队列 FIFO 顺序, 故首迭代特例后置发射
        if (useFast && kIdx > 0) {
            const uint64_t nextKIdx = kIdx + 1;
            if (nextKIdx < kIter) {
                const uint32_t ni = static_cast<uint32_t>(nextKIdx);
                if ASCEND_IS_AIC_SCALAR {
                    IssueA1PreLoadFast<Intf>(self, kpD[ni].srcAOff, kpD[ni].coutSizeA, dn2NzD);
                    if (likely(self->ctx.b1KeepActive_ == 0)) {
                        IssueB1PreLoadFast<Intf>(self, kpD[ni].srcBOff, kpD[ni].coutSizeB, cinSizeD);
                    }
                }
            } else if (isLastKd && self->ctx.isLastIter_ != 0) {
                Convolution3DBackpropFunc::CrossBlockPreloadA1<Intf, ksCoutFullLoad>(self);
            }
        }
        UpdateL1KParams<Intf>(self, kIdx, curStepKa, curStepKb);
        ComputeL1A<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx, al1PP);
        ComputeL1B<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx, bl1PP);
        if (useFast) {
            // kIdx==0 的首条 PreLoad 在初始装载之后发出(队列顺序: A(0) 先于 A(1))
            if (kIdx == 0 && kIter > 1) {
                if ASCEND_IS_AIC_SCALAR {
                    IssueA1PreLoadFast<Intf>(self, kpD[1].srcAOff, kpD[1].coutSizeA, dn2NzD);
                    if (likely(self->ctx.b1KeepActive_ == 0)) {
                        IssueB1PreLoadFast<Intf>(self, kpD[1].srcBOff, kpD[1].coutSizeB, cinSizeD);
                    }
                }
            }
        } else {
            ComputeL1APreLoad<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx, al1PP, isLastKd);
            ComputeL1BPreLoad<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx, bl1PP);
        }
        if (hasBias) {
            ComputeBTBias<Intf>(self);
        }

        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
            l0a = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
            l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
            if (l0PingPongFlag) {
                l0a = l0a[l0aPPAddr];
                l0b = l0b[l0bPPAddr];
            }
            UpdateLoadToA2ParamsK<Intf>(self, l0aKIdx);
            // kernel拆分后，A1全载处理
            if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
                ComputeL0AForKernelSplit<Intf>(self, l0aKIdx, curInnerKdIdx, curStepKa, l0a);
            } else {
                ComputeL0A<Intf>(self, l0aKIdx, curStepKa, l0a);
            }
        }

        ComputeL0B<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx);
        if ASCEND_IS_AIC_SCALAR {
            SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            CalcParamsMmad<Intf>(self, kIdx, isFirstDk);
            MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c);
            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);

            l0PingPongFlag ^= enableL0PP;
        }

        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);
    }
}

template <class Intf, bool hasBias>
static __aicore__ inline void ComputeForBias(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                             LocalTensor<typename Intf::SrcBT>& l0b,
                                             LocalTensor<typename Intf::L0cT>& l0c, bool isFirstDk,
                                             uint8_t& l0PingPongFlag)
{
    ComputeBTBias<Intf>(self);
    if ASCEND_IS_AIC_SCALAR {
        WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
        l0a = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
        l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
        if (l0PingPongFlag) {
            l0a = l0a[self->ctx.l0aPingPongAddr_];
            l0b = l0b[self->ctx.l0bPingPongAddr_];
        }

        LoadL0Zero<Intf>(self, l0a, self->ctx.tiling_->baseM, l0b, self->ctx.tiling_->baseN);

        SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
        WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
        CalcParamsMmad<Intf>(self, 0, isFirstDk);
        self->ctx.mmad_.k = GetDataBlockSizeInBytes() / sizeof(typename Intf::SrcBT);
        MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c);
        self->ctx.mmad_.k = self->ctx.tiling_->baseK;
        SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);
        l0PingPongFlag ^= self->ctx.enableL0PingPong_;
    }
}

template <class Intf>
static __aicore__ inline bool CalcCurDoutIdx(Intf* self, uint64_t curInnerKdIdx, int64_t& curDoutIdx)
{
    // 由于膨胀卷积使dk的位置发生改变，求解dout_idx时，dk_idx需乘上膨胀系数再参与计算，才能求取正确的索引
    int64_t dTmp = self->ctx.curDinIdx_ + self->ctx.tiling_->padFront - curInnerKdIdx * self->ctx.tiling_->dilationD;
    if (dTmp < 0 || (self->ctx.tiling_->strideD > 1 && (dTmp % self->ctx.tiling_->strideD > 0)) ||
        dTmp >= self->ctx.tiling_->dout * self->ctx.tiling_->strideD) {
        return false;
    }

    // 当代码走到这，说明continue未生效，需要加载L1 L0参与mmad计算
    curDoutIdx = dTmp;
    if (self->ctx.tiling_->strideD > 1) {
        curDoutIdx = dTmp / self->ctx.tiling_->strideD;
    }

    return true;
}

template <class Intf>
static __aicore__ inline void UpdateCurHoSizeCore(Intf* self, uint32_t endHoIdx)
{
    if (self->ctx.curHoIdx_ < static_cast<int32_t>(self->ctx.hoExpand_) && endHoIdx > 0) {
        uint32_t realStartHo = self->ctx.curHoIdx_ < 0 ? 0 : self->ctx.curHoIdx_;
        uint32_t realEndHoIdx = endHoIdx > self->ctx.hoExpand_ ? self->ctx.hoExpand_ : endHoIdx;
        self->ctx.curHoSize_ = realEndHoIdx - realStartHo;
    } else {
        self->ctx.needComputeFlag_ = false;
        self->ctx.curHoSize_ = 0;
    }
}
} // namespace Convolution3DBackpropFunc
#endif
