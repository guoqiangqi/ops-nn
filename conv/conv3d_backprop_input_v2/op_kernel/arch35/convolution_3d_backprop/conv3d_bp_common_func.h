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

// 跨块A1预取的前向声明(实现在conv3d_bp_func_arch35.h, 此处被ComputeL1APreLoad调用)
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
static __aicore__ inline void ComputeL1A(Intf* self, uint64_t kIdx, int64_t curDoutIdx, uint32_t l0aKIdx)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    bool loadFlag = false;
    if (self->ctx.tiling_->al1Pbuffer > 1) {
        loadFlag = (kIdx == 0);
        if (unlikely(loadFlag && self->ctx.a1HeadPreloaded_ != 0)) {
            // 跨块预取已发出本块A1头部搬运，跳过发射; load3d_(fmatrix)/realWoSize_
            // 直接拷贝武装点快照, 免去完整参数重算(除法等重标量)供L1->L0A使用
            loadFlag = false;
            self->ctx.a1HeadPreloaded_ = 0;
            self->ctx.load3d_ = self->ctx.xblkLoad3d_;
            self->ctx.realWoSize_ = self->ctx.xblkRealWoSize_;
        }
    } else {
        loadFlag = (l0aKIdx == 0);
    }
    Convolution3DBackpropFunc::LoadToA1<Intf, typename Intf::SrcAT, ksCoutFullLoad>(self, kIdx, curDoutIdx, loadFlag);
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1B(Intf* self, uint64_t kIdx, int64_t curKdIdx, uint32_t l0bKIdx)
{
    bool loadFlag = false;
    if (self->ctx.tiling_->bl1Pbuffer > 1) {
        loadFlag = (kIdx == 0);
        if (unlikely(loadFlag && self->ctx.b1HeadPreloaded_ != 0)) {
            // 跨块预取已发出本块B1头部搬运，跳过避免双份入队
            loadFlag = false;
            self->ctx.b1HeadPreloaded_ = 0;
        }
    } else {
        loadFlag = (l0bKIdx == 0);
    }
    Convolution3DBackpropFunc::LoadToB1<Intf, typename Intf::SrcBT, ksCoutFullLoad>(self, kIdx, curKdIdx, loadFlag);
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1APreLoad(Intf* self, uint64_t kIdx, int64_t curDoutIdx, uint32_t l0aKIdx)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    if (self->ctx.tiling_->al1Pbuffer <= 1) {
        return;
    }
    uint64_t nextKIdx = static_cast<uint64_t>(self->ctx.curStepKa_) + kIdx;
    if (nextKIdx >= self->ctx.kIter_) {
        // 最后一个slot组的组边界(原LoadToA1的实际发射点, 仅此处触发一次):
        // 重定向为跨块预取（下一基本块的A1头部搬运）。必须带l0aKIdx==0门控,
        // 否则最后一个组内每个kIdx都会触发, 造成A1队列AllocTensor耗尽死循环。
        if (l0aKIdx == 0) {
            Convolution3DBackpropFunc::CrossBlockPreloadA1<Intf, ksCoutFullLoad>(self);
        }
        return;
    }
    Convolution3DBackpropFunc::LoadToA1<Intf, typename Intf::SrcAT, ksCoutFullLoad>(self, nextKIdx, curDoutIdx,
                                                                                    l0aKIdx == 0);
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1BPreLoad(Intf* self, uint64_t kIdx, int64_t curKdIdx, uint32_t l0bKIdx)
{
    if (self->ctx.tiling_->bl1Pbuffer <= 1) {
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

    LoadToA2<Intf>(self, self->ctx.cacheA1Buf_, l0a, self->ctx.load3d_);

    if ((l0aKIdx == curStepKa - 1) &&
        (!self->ctx.isA1FullLoadFlag_ || (self->ctx.isA1FullLoadFlag_ && self->ctx.isFreeA1_))) {
        self->ctx.isLoadA1_ = true;
        self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
    }
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL0BForTQueData(Intf* self, uint32_t l0bKIdx, uint32_t curStepKb,
                                                    LocalTensor<typename Intf::SrcBT>& l0b, B2HotParams<Intf>& hot,
                                                    uint64_t kIdx)
{
    if (unlikely(l0bKIdx == 0 && self->ctx.b1KeepActive_ != 0)) {
        // B1块间驻留复用: 不DeQue, 直接取记忆句柄(装载块FreeTensor后地址仍有效,
        // 复用块无新Alloc覆盖槽位); 头/二组分别对应两个ping-pong槽(kIdx<curStepKb为头)
        self->ctx.cacheB1Buf_ = (kIdx < curStepKb) ? self->ctx.b1KeepHead_ : self->ctx.b1KeepG2_;
    } else if (unlikely(l0bKIdx == 0 &&
                        (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isLoadB1_)))) {
        self->ctx.isLoadB1_ = false;
        self->ctx.cacheB1Buf_ = self->ctx.inQueL1B_.template DeQue<typename Intf::SrcBT>();
        if (unlikely(self->ctx.b1KeepNext_ != 0)) {
            // 下一块将复用: 记忆本组槽位句柄(头/二组各一)
            if (kIdx < curStepKb) {
                self->ctx.b1KeepHead_ = self->ctx.cacheB1Buf_;
            } else {
                self->ctx.b1KeepG2_ = self->ctx.cacheB1Buf_;
            }
        }
    }

    LoadToB2<Intf, ksCoutFullLoad>(self, self->ctx.cacheB1Buf_, l0bKIdx, l0b, hot);

    if ((l0bKIdx == curStepKb - 1) &&
        (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isFreeB1_))) {
        if (likely(self->ctx.b1KeepActive_ == 0)) {
            self->ctx.isLoadB1_ = true;
            self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
        }
        // 复用块跳过B释放(槽位驻留), bias队列纪律保持不变
        if (hasBias && (!self->ctx.tiling_->isBiasFullLoad)) {
            self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
        }
    }
}

template <class Intf>
static __aicore__ inline void ComputeL0BForTBufData(Intf* self, uint32_t l0bKIdx, uint64_t curKdIdx, uint32_t curStepKb,
                                                    LocalTensor<typename Intf::SrcBT>& l0b, uint64_t kIdx,
                                                    B2HotParams<Intf>& hot)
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
        LoadToB2<Intf, false>(self, self->ctx.cacheB1Buf_, l0bKIdx, l0b, hot);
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
                                         LocalTensor<typename Intf::SrcBT>& l0b, uint64_t kIdx, B2HotParams<Intf>& hot)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        if (ksCoutFullLoad) {
            UpdateLoadToB2ParamsKForKernelSplit<Intf>(self, l0bKIdx);
        }
    } else {
        // UpdateLoadToB2ParamsK(寄存器化): srcStride仅随curLoadKb变化, 每窗口1次寄存器写
        hot.ld2d.srcStride = hot.curLoadKb >> hot.c0BitsB;
    }

    if (!EnableVecGroupEnlarge(self) && !Intf::conv3dConfig.enableC04Flag) {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }
        ComputeL0BForTQueData<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curStepKb, l0b, hot, kIdx);
    } else {
        ComputeL0BForTBufData<Intf>(self, l0bKIdx, curKdIdx, curStepKb, l0b, kIdx, hot);
    }
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeForKIter(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                              LocalTensor<typename Intf::SrcBT>& l0b,
                                              LocalTensor<typename Intf::L0cT>& l0c, uint64_t curInnerKdIdx,
                                              int64_t curDoutIdx, bool isFirstDk, uint8_t& l0PingPongFlag)
{
    // ---- K循环热路径标量外提(matmul SplitPrepare模式) ----
    // queue/DataCopy等intrinsic具记忆体副作用, 编译器无法证明ctx/tiling字段跨intrinsic不变,
    // 原实现每窗口~97次LD重复加载; 循环不变量驻留寄存器并经内联参数传递消除读放大。
    // kernel拆分(TPL_SPLIT_KERNEL_HW)族保持原ctx路径(冷路径)。
    constexpr bool isKernelSplitHw = Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW;
    const uint64_t kIter = self->ctx.kIter_;
    const uint32_t baseK = self->ctx.tiling_->baseK;
    const uint32_t tailK = self->ctx.tailK_;
    const uint32_t kIterStepKaTail = self->ctx.kIterStepKaTail;
    const uint32_t kIterStepKbTail = self->ctx.kIterStepKbTail;
    const uint32_t stepKaTail = self->ctx.stepKaTail;
    const uint32_t stepKbTail = self->ctx.stepKbTail;
    const bool a1L1Db = self->ctx.tiling_->al1Pbuffer > 1;
    const bool b1L1Db = self->ctx.tiling_->bl1Pbuffer > 1;
    const uint8_t enableL0PingPong = self->ctx.enableL0PingPong_;
    const bool singleK = (kIter == 1);

    // A/B装载参数与Mmad参数本地副本: 每窗口仅变更kStartPt/kExtension/k/cmatrixInitVal等少量字段
    auto load3d = self->ctx.load3d_;
    auto mmad = self->ctx.mmad_;
    auto cacheA1 = self->ctx.cacheA1Buf_;
    uint32_t kExt = load3d.kExtension; // kExtension标量副本(组边界回读load3d_后需回填)
    B2HotParams<Intf> hot;
    hot.ld2d = self->ctx.load2dv2_;
    hot.baseUseK = self->ctx.baseUseK_;
    hot.curLoadKb = self->ctx.curLoadKbl1_;
    hot.blockBaseN = self->ctx.blockBaseN_;
    hot.baseB1Offset = self->ctx.baseB1Offset_;
    hot.dstB2Stride = self->ctx.dstB2Stride_;
    hot.singleShapeHWk = self->ctx.singleShapeHWk_;
    hot.c0BitsB = self->ctx.tiling_->c0BitsB;
    hot.baseK = baseK;
    if (singleK) {
        // kIter==1: 参数循环不变直接固化(原UpdateL1KParams每窗口重复设置)
        hot.baseUseK = tailK;
        kExt = tailK;
        load3d.kExtension = tailK;
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            mmad.k = AlignUp(tailK, self->ctx.tiling_->c0);
        } else {
            mmad.k = tailK;
        }
        hot.curLoadKb = tailK;
    }
    hot.curL1Cout = DivHkWk<Intf>(self, hot.curLoadKb) << hot.c0BitsB;
    hot.blockSize = self->ctx.tiling_->c0 << 4;

    // L0 ping-pong张量基址预计算: 每窗口仅1次SEL, 免去每窗口TBuf::Get与偏移地址加载
    auto l0aBase = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
    auto l0bBase = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
    auto l0aPp = l0aBase[self->ctx.l0aPingPongAddr_];
    auto l0bPp = l0bBase[self->ctx.l0bPingPongAddr_];

    uint32_t curStepKa = singleK ? stepKaTail : self->ctx.curStepKa_;
    uint32_t curStepKb = singleK ? stepKbTail : self->ctx.curStepKb_;
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        // UpdateL1KParams(寄存器化): 组边界/尾块参数更新, 中间窗口零开销。
        // 注意: ctx.baseUseK_/curLoadKbl1_/load3d_.kExtension/mmad_.k 必须与本地副本同步写回——
        // LoadToB2 的 TRANSPOSE_ONLY/NO_TRANS_NO_REV/REVERSE_ONLY 分支(kernel-split及ENLARGE路径)
        // 仍读ctx字段, 漏写会导致这些模板族读到陈旧值(块首为0 → B2零加载 → 输出全零)
        if constexpr (isKernelSplitHw) {
            UpdateL1KParams<Intf>(self, kIdx, curStepKa, curStepKb);
        } else {
            if (!singleK) {
                if (unlikely(kIdx == 0)) {
                    hot.curLoadKb = curStepKb * baseK;
                    hot.baseUseK = baseK;
                    kExt = baseK;
                    load3d.kExtension = kExt;
                    mmad.k = baseK;
                    self->ctx.curLoadKbl1_ = hot.curLoadKb;
                    self->ctx.baseUseK_ = hot.baseUseK;
                    self->ctx.load3d_.kExtension = kExt;
                    self->ctx.mmad_.k = mmad.k;
                }
                if (unlikely(kIdx + 1 == kIter)) {
                    hot.baseUseK = tailK;
                    kExt = tailK;
                    load3d.kExtension = kExt;
                    if constexpr (Intf::conv3dConfig.enableC04Flag) {
                        mmad.k = AlignUp(tailK, self->ctx.tiling_->c0); // C04场景尾块不一定对齐到c0
                    } else {
                        mmad.k = tailK;
                    }
                    self->ctx.baseUseK_ = hot.baseUseK;
                    self->ctx.load3d_.kExtension = kExt;
                    self->ctx.mmad_.k = mmad.k;
                }
                if (unlikely(kIdx == kIterStepKaTail)) {
                    curStepKa = stepKaTail;
                }
                if (unlikely(kIdx == kIterStepKbTail)) {
                    curStepKb = stepKbTail;
                    hot.curLoadKb = (stepKbTail - 1) * baseK + tailK;
                    self->ctx.curLoadKbl1_ = hot.curLoadKb;
                }
                if (unlikely(kIdx == 0) || unlikely(kIdx == kIterStepKbTail)) {
                    // curL1Cout仅随curLoadKb变化, 组边界刷新(原每窗口1次除法)。
                    // srcStride同步写回ctx: LoadToB2非TRANS_AND_REV分支读ctx.load2dv2_整结构
                    hot.curL1Cout = DivHkWk<Intf>(self, hot.curLoadKb) << hot.c0BitsB;
                    self->ctx.load2dv2_.srcStride = hot.curLoadKb >> hot.c0BitsB;
                }
            } else {
                // kIter==1: 参数循环不变直接固化(原UpdateL1KParams每窗口重复设置)
                self->ctx.curLoadKbl1_ = hot.curLoadKb;
                self->ctx.baseUseK_ = hot.baseUseK;
                self->ctx.load3d_.kExtension = kExt;
                self->ctx.mmad_.k = mmad.k;
                self->ctx.load2dv2_.srcStride = hot.curLoadKb >> hot.c0BitsB;
            }
        }
        // L1装载(GM->L1): 仅组边界执行, 非边界窗口单次比较跳过(原每窗口
        // tiling读取+AIV检查+LoadToA1/B1前置判断)
        if (a1L1Db ? unlikely(kIdx == 0) : unlikely(l0aKIdx == 0)) {
            ComputeL1A<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx);
        }
        if (b1L1Db ? unlikely(kIdx == 0) : unlikely(l0bKIdx == 0)) {
            ComputeL1B<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx);
        }
        if (unlikely(l0aKIdx == 0)) {
            ComputeL1APreLoad<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx);
        }
        if (unlikely(l0bKIdx == 0)) {
            ComputeL1BPreLoad<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx);
        }
        if (hasBias) {
            ComputeBTBias<Intf>(self);
        }

        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
            l0a = l0PingPongFlag ? l0aPp : l0aBase;
            l0b = l0PingPongFlag ? l0bPp : l0bBase;
            if constexpr (isKernelSplitHw) {
                // kernel拆分后，A1全载处理(原ctx路径)
                UpdateLoadToA2ParamsK<Intf>(self, l0aKIdx);
                ComputeL0AForKernelSplit<Intf>(self, l0aKIdx, curInnerKdIdx, curStepKa, l0a);
            } else {
                // ComputeL0A(内联+寄存器化): A2装载参数全走本地副本
                if (unlikely(l0aKIdx == 0)) {
                    // 组边界: L1装载路径(LoadToA1/跨块skip拷贝)可能刷新了ctx.load3d_(fmatrix参数)
                    self->ctx.cacheA1Buf_ = self->ctx.inQueL1A_.template DeQue<typename Intf::SrcAT>();
                    cacheA1 = self->ctx.cacheA1Buf_;
                    load3d = self->ctx.load3d_;
                    load3d.kExtension = kExt;
                }
                load3d.kStartPt = l0aKIdx * baseK;
                LoadToA2<Intf>(self, cacheA1, l0a, load3d);
                if (l0aKIdx == curStepKa - 1) {
                    self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
                }
            }
        }

        if constexpr (isKernelSplitHw) {
            auto hotCold = MakeB2HotParams<Intf>(self);
            ComputeL0B<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx, hotCold);
        } else {
            ComputeL0B<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx, hot);
        }
        if ASCEND_IS_AIC_SCALAR {
            SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            if constexpr (isKernelSplitHw) {
                CalcParamsMmad<Intf>(self, kIdx, isFirstDk);
                MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c, self->ctx.mmad_);
            } else {
                // CalcParamsMmad(寄存器化): cmatrixInitVal每窗口1次寄存器写
                mmad.cmatrixInitVal = (kIdx == 0 && isFirstDk);
                MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c, mmad);
            }
            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);

            l0PingPongFlag ^= enableL0PingPong;
        }

        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);
    }

    if (!isKernelSplitHw) {
        // 回写最终状态供块内后续路径(bias补算/存储/下一轮初始化)使用
        self->ctx.load3d_ = load3d;
        self->ctx.mmad_ = mmad;
        self->ctx.load2dv2_ = hot.ld2d;
        self->ctx.baseUseK_ = hot.baseUseK;
        self->ctx.curLoadKbl1_ = hot.curLoadKb;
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
        MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c, self->ctx.mmad_);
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
