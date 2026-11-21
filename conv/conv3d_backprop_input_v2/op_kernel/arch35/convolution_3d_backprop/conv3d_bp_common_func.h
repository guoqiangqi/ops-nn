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

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) || __DAV_35_FAMILY__
#include "impl/conv_bp_input_sub_func.h"
#endif
namespace Convolution3DBackpropFunc {

// 跨块A1预取的前向声明(实现在conv3d_bp_func_arch35.h)
template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CrossBlockPreloadA1(Intf* self, uint64_t kIdx, bool b1DirectActive);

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

    uint32_t khDilation = (curHk == self->ctx.tiling_->hk) ? self->ctx.khDilation_ :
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
        if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1) {
            if (unlikely(loadFlag && self->ctx.a1HeadPreloaded_ != 0)) {
                // Preserve mStartPt/mExtension from this block's ComputeStart;
                // the armed snapshot's values are stale from the arming block.
                auto savedMStartPt = self->ctx.load3d_.mStartPt;
                auto savedMExtension = self->ctx.load3d_.mExtension;
                self->ctx.load3d_ = self->ctx.xblkLoad3d_;
                self->ctx.load3d_.mStartPt = savedMStartPt;
                self->ctx.load3d_.mExtension = savedMExtension;
                self->ctx.realWoSize_ = self->ctx.xblkRealWoSize_;
                // fmatrix(l1H/l1W/padList) must NOT come from the snapshot:
                // the snapshot is overwritten by the NEXT round of arming (armed
                // at this block's entry for the block after next) before this
                // consumption point reads it, so its l1H is a neighbouring
                // block's row count. A wrong l1H shrinks the declared source
                // matrix of LoadData3D; when the M window walk crosses the
                // declared boundary, the trailing cross-row segment loses its
                // contributions. Skipping the own A1 load also skips
                // CalcSetFmatrixParams, so recompute it with this block's values.
                uint32_t woExpandCur = ((self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW) + 1;
                CalcSetFmatrixParams<Intf>(self, self->ctx.curHoSize_, woExpandCur);
                loadFlag = false;
                self->ctx.a1HeadPreloaded_ = 0;
            }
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
        if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1) {
            if (unlikely(loadFlag && self->ctx.b1HeadPreloaded_ != 0)) {
                loadFlag = false;
                self->ctx.b1HeadPreloaded_ = 0;
            }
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
        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_HW) {
            if (l0aKIdx == 0 && isLastKd && unlikely(self->ctx.featuresActive_ != 0) && self->ctx.isLastIter_ != 0) {
                Convolution3DBackpropFunc::CrossBlockPreloadA1<Intf, ksCoutFullLoad>(self, kIdx, false);
            }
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
    if constexpr (Intf::conv3dConfig.kernelSplitMode == 0) { // TPL_NO_SPLIT_KERNEL
        if (unlikely(l0bKIdx == 0 && self->ctx.b1KeepActive_ != 0)) {
            self->ctx.cacheB1Buf_ = (kIdx < curStepKb) ? self->ctx.b1KeepHead_ : self->ctx.b1KeepG2_;
        } else if (unlikely(l0bKIdx == 0 &&
                            (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isLoadB1_)))) {
            self->ctx.isLoadB1_ = false;
            self->ctx.cacheB1Buf_ = self->ctx.inQueL1B_.template DeQue<typename Intf::SrcBT>();
            if (unlikely(self->ctx.b1KeepNext_ != 0)) {
                if (kIdx < curStepKb) {
                    // Release stale recorded tensor before overwriting; validity
                    // tracked by explicit flags (GetPhyAddr unreliable after free).
                    if (self->ctx.b1KeepHeadValid_ != 0 &&
                        self->ctx.b1KeepHead_.GetPhyAddr() != self->ctx.cacheB1Buf_.GetPhyAddr()) {
                        self->ctx.inQueL1B_.FreeTensor(self->ctx.b1KeepHead_);
                    }
                    self->ctx.b1KeepHead_ = self->ctx.cacheB1Buf_;
                    self->ctx.b1KeepHeadValid_ = 1;
                } else {
                    if (self->ctx.b1KeepG2Valid_ != 0 &&
                        self->ctx.b1KeepG2_.GetPhyAddr() != self->ctx.cacheB1Buf_.GetPhyAddr()) {
                        self->ctx.inQueL1B_.FreeTensor(self->ctx.b1KeepG2_);
                    }
                    self->ctx.b1KeepG2_ = self->ctx.cacheB1Buf_;
                    self->ctx.b1KeepG2Valid_ = 1;
                }
            }
        }
    } else {
        if (unlikely(l0bKIdx == 0 &&
                     (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isLoadB1_)))) {
            self->ctx.isLoadB1_ = false;
            self->ctx.cacheB1Buf_ = self->ctx.inQueL1B_.template DeQue<typename Intf::SrcBT>();
        }
    }

    LoadToB2<Intf, ksCoutFullLoad>(self, self->ctx.cacheB1Buf_, l0bKIdx, l0b);

    if ((l0bKIdx == curStepKb - 1) &&
        (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isFreeB1_))) {
        if constexpr (Intf::conv3dConfig.kernelSplitMode == 0) { // TPL_NO_SPLIT_KERNEL
            // Free gated by b1KeepNext_: recording blocks keep tensors alive;
            // terminating block frees once at its last iterate for slot balance.
            if (likely(self->ctx.b1KeepNext_ == 0)) {
                if (likely(self->ctx.b1KeepActive_ == 0) || self->ctx.isLastIter_ != 0) {
                    self->ctx.isLoadB1_ = true;
                    self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
                    if (unlikely(self->ctx.b1KeepActive_ != 0)) {
                        // Invalidate flags on release to prevent double-free.
                        if (self->ctx.b1KeepHeadValid_ != 0 &&
                            self->ctx.cacheB1Buf_.GetPhyAddr() == self->ctx.b1KeepHead_.GetPhyAddr()) {
                            self->ctx.b1KeepHeadValid_ = 0;
                        }
                        if (self->ctx.b1KeepG2Valid_ != 0 &&
                            self->ctx.cacheB1Buf_.GetPhyAddr() == self->ctx.b1KeepG2_.GetPhyAddr()) {
                            self->ctx.b1KeepG2Valid_ = 0;
                        }
                    }
                }
            }
        } else {
            self->ctx.isLoadB1_ = true;
            self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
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

    if (likely(!self->ctx.vecGroupEnlarge_) && !Intf::conv3dConfig.enableC04Flag) {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }
        ComputeL0BForTQueData<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curStepKb, l0b, kIdx);
    } else {
        ComputeL0BForTBufData<Intf>(self, l0bKIdx, curKdIdx, curStepKb, l0b, kIdx);
    }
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
    // L0 乒乓地址循环外一次预取(V2 同构): 缓冲基址块内不变, 迭代内按 flag 选择,
    // 消除每迭代经 TBuf 描述符的 Get 重算
    LocalTensor<typename Intf::SrcAT> l0aPP0, l0bPP0;
    if ASCEND_IS_AIC_SCALAR {
        l0aPP0 = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
        l0bPP0 = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
    }
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    // L0 装载提前发射标志: 上一迭代尾已提前发射本迭代的 L0 装载时,
    // 本迭代的装载段(Wait/装载)整体跳过, MMAD 段照常执行
    bool l0Hoisted = false;
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        UpdateL1KParams<Intf>(self, kIdx, curStepKa, curStepKb);
        ComputeL1A<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx, al1PP);
        ComputeL1B<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx, bl1PP);
        ComputeL1APreLoad<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx, al1PP, isLastKd);
        ComputeL1BPreLoad<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx, bl1PP);
        if (hasBias) {
            ComputeBTBias<Intf>(self);
        }

        if (likely(!l0Hoisted)) {
            if ASCEND_IS_AIC_SCALAR {
                WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
                l0a = (l0PingPongFlag != 0) ? l0aPP0[l0aPPAddr] : l0aPP0;
                l0b = (l0PingPongFlag != 0) ? l0bPP0[l0bPPAddr] : l0bPP0;
                UpdateLoadToA2ParamsK<Intf>(self, l0aKIdx);
                // kernel拆分后，A1全载处理
                if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
                    ComputeL0AForKernelSplit<Intf>(self, l0aKIdx, curInnerKdIdx, curStepKa, l0a);
                } else {
                    ComputeL0A<Intf>(self, l0aKIdx, curStepKa, l0a);
                }
            }

            ComputeL0B<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx);
        }
        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            CalcParamsMmad<Intf>(self, kIdx, isFirstDk);
            MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c);
            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);

            l0PingPongFlag ^= enableL0PP;
        }

        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);

        // L0 装载提前: 下一迭代是 A/B 窗口头时, 把它的 L0 装载段整体搬移到
        // 本迭代 MMAD 发射之后(此时 MTE1 处理完本迭代装载后处于空闲段,
        // 窗口数据已由窗口预载提前发射)。消除窗口切换时 MTE1 发射断流,
        // 标量不被 M_MTE1 卡住 → 更早到达 MTE2 预载发射点 → MTE2 空泡消除。
        l0Hoisted = false;
        if (kIdx + 1 < kIter && (l0aKIdx == 0 || l0bKIdx == 0)) {
            UpdateL1KParams<Intf>(self, kIdx + 1, curStepKa, curStepKb);
            if ASCEND_IS_AIC_SCALAR {
                l0a = (l0PingPongFlag != 0) ? l0aPP0[l0aPPAddr] : l0aPP0;
                l0b = (l0PingPongFlag != 0) ? l0bPP0[l0bPPAddr] : l0bPP0;
                UpdateLoadToA2ParamsK<Intf>(self, l0aKIdx);
                WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
                if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
                    ComputeL0AForKernelSplit<Intf>(self, l0aKIdx, curInnerKdIdx, curStepKa, l0a);
                } else {
                    ComputeL0A<Intf>(self, l0aKIdx, curStepKa, l0a);
                }
            }
            ComputeL0B<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx + 1);
            if ASCEND_IS_AIC_SCALAR {
                SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            }
            l0Hoisted = true;
        }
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
