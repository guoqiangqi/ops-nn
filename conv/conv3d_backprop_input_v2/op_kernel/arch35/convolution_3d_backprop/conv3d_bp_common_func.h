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

#include "conv3d_bp_util.h"
#include "basic_api/kernel_basic_intf.h"
#include "../../conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "../../../inc/macro.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || __DAV_35_FAMILY__
#include "impl/conv_bp_input_sub_func.h"
#endif
namespace Convolution3DBackpropFunc {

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

template <class Intf>
static __aicore__ inline void ComputeL1A(Intf* self, uint64_t kIdx, int64_t curDoutIdx, uint32_t l0aKIdx)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    const uint8_t al1Pbuffer = self->ctx.tiling_->al1Pbuffer;
    bool loadFlag = (al1Pbuffer > 1) ? (kIdx == 0) : (l0aKIdx == 0);
    Convolution3DBackpropFunc::LoadToA1<Intf, typename Intf::SrcAT, ksCoutFullLoad>(self, kIdx, curDoutIdx, loadFlag);
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL1B(Intf* self, uint64_t kIdx, int64_t curKdIdx, uint32_t l0bKIdx)
{
    const uint8_t bl1Pbuffer = self->ctx.tiling_->bl1Pbuffer;
    bool loadFlag = (bl1Pbuffer > 1) ? (kIdx == 0) : (l0bKIdx == 0);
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
    Convolution3DBackpropFunc::LoadToA1<Intf, typename Intf::SrcAT, ksCoutFullLoad>(self, self->ctx.curStepKa_ + kIdx,
                                                                                    curDoutIdx, l0aKIdx == 0);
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
        // TQue→TBuf: DeQue→WaitFlag+Get
        uint32_t a1Offset = self->ctx.tiling_->al1Pbuffer > 1 ?
                                (((self->ctx.curMIdx_ * self->ctx.tiling_->baseK / self->ctx.tiling_->stepKa) & 1) *
                                 self->ctx.l1aPingPongAddr_) :
                                0;
        event_t a1EventId = static_cast<event_t>(a1Offset > 0 ? 1 : 0);
        WaitFlag<HardEvent::MTE2_MTE1>(a1EventId);
        LocalTensor<typename Intf::SrcAT> l1aBase = self->ctx.l1aTbuf_.template Get<typename Intf::SrcAT>();
        self->ctx.cacheA1Buf_ = l1aBase[a1Offset];
    }

    LoadToA2<Intf>(self, self->ctx.cacheA1Buf_, l0a);

    if ((l0aKIdx == curStepKa - 1) &&
        (!self->ctx.isA1FullLoadFlag_ || (self->ctx.isA1FullLoadFlag_ && self->ctx.isFreeA1_))) {
        self->ctx.isLoadA1_ = true;
        // TQue→TBuf: FreeTensor→SetFlag<MTE1_MTE2>通知MTE2可写入
        uint32_t a1Offset = self->ctx.tiling_->al1Pbuffer > 1 ?
                                (((self->ctx.curMIdx_ * self->ctx.tiling_->baseK / self->ctx.tiling_->stepKa) & 1) *
                                 self->ctx.l1aPingPongAddr_) :
                                0;
        event_t a1EventId = static_cast<event_t>(a1Offset > 0 ? 1 : 0);
        SetFlag<HardEvent::MTE1_MTE2>(a1EventId);
    }
}

template <class Intf>
static __aicore__ inline void ComputeL0A(Intf* self, uint32_t l0aKIdx, uint32_t curStepKa,
                                         LocalTensor<typename Intf::SrcAT>& l0a)
{
    // TQue→TBuf: 用kIdx推导pingpong offset，DeQue→WaitFlag+Get
    uint32_t a1Offset = self->ctx.tiling_->al1Pbuffer > 1 ?
                            (((self->ctx.curMIdx_ * self->ctx.tiling_->baseK / self->ctx.tiling_->stepKa + l0aKIdx) &
                              1) *
                             self->ctx.l1aPingPongAddr_) :
                            0;
    if (unlikely(l0aKIdx == 0)) {
        event_t a1EventId = static_cast<event_t>(a1Offset > 0 ? 1 : 0);
        WaitFlag<HardEvent::MTE2_MTE1>(a1EventId);
        LocalTensor<typename Intf::SrcAT> l1aBase = self->ctx.l1aTbuf_.template Get<typename Intf::SrcAT>();
        self->ctx.cacheA1Buf_ = l1aBase[a1Offset];
    }

    LoadToA2<Intf>(self, self->ctx.cacheA1Buf_, l0a);

    if (l0aKIdx == curStepKa - 1) {
        // TQue→TBuf: FreeTensor→SetFlag<MTE1_MTE2>
        event_t a1EventId = static_cast<event_t>(a1Offset > 0 ? 1 : 0);
        SetFlag<HardEvent::MTE1_MTE2>(a1EventId);
    }
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeL0BForTQueData(Intf* self, uint32_t l0bKIdx, uint32_t curStepKb,
                                                    LocalTensor<typename Intf::SrcBT>& l0b)
{
    // TQue→TBuf: 用kIdx推导pingpong offset
    uint32_t b1Offset = self->ctx.tiling_->bl1Pbuffer > 1 ?
                            (((self->ctx.curMIdx_ * self->ctx.tiling_->baseK / self->ctx.tiling_->stepKb + l0bKIdx) &
                              1) *
                             self->ctx.l1bPingPongAddr_) :
                            0;
    event_t b1EventId = static_cast<event_t>(b1Offset > 0 ? 1 : 0);
    if (unlikely(l0bKIdx == 0 &&
                 (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isLoadB1_)))) {
        self->ctx.isLoadB1_ = false;
        // TQue→TBuf: DeQue→WaitFlag+Get
        WaitFlag<HardEvent::MTE2_MTE1>(b1EventId);
        LocalTensor<typename Intf::SrcBT> l1bBase = self->ctx.l1bTbuf_.template Get<typename Intf::SrcBT>();
        self->ctx.cacheB1Buf_ = l1bBase[b1Offset];
    }

    LoadToB2<Intf, ksCoutFullLoad>(self, self->ctx.cacheB1Buf_, l0bKIdx, l0b);

    if ((l0bKIdx == curStepKb - 1) &&
        (!self->ctx.isB1FullLoadFlag_ || (self->ctx.isB1FullLoadFlag_ && self->ctx.isFreeB1_))) {
        self->ctx.isLoadB1_ = true;
        // TQue→TBuf: FreeTensor→SetFlag<MTE1_MTE2>
        SetFlag<HardEvent::MTE1_MTE2>(b1EventId);
        if (hasBias && (!self->ctx.tiling_->isBiasFullLoad)) {
            // TQue→TBuf: 无需 FreeTensor，buffer 手动管理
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

    if constexpr (Intf::conv3dConfig.groupMode != TPL_GROUP_MODE_ENLARGE && !Intf::conv3dConfig.enableC04Flag) {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }
        ComputeL0BForTQueData<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curStepKb, l0b);
    } else {
        ComputeL0BForTBufData<Intf>(self, l0bKIdx, curKdIdx, curStepKb, l0b, kIdx);
    }
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeForKIter(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                              LocalTensor<typename Intf::SrcBT>& l0b,
                                              LocalTensor<typename Intf::L0cT>& l0c, uint64_t curInnerKdIdx,
                                              int64_t curDoutIdx, bool isFirstDk, uint8_t& l0PingPongFlag)
{
    const uint32_t curStepKa = self->ctx.curStepKa_;
    const uint32_t curStepKb = self->ctx.curStepKb_;
    const uint64_t kIter = self->ctx.kIter_;
    const uint32_t l0aPingPongAddr = self->ctx.l0aPingPongAddr_;
    const uint32_t l0bPingPongAddr = self->ctx.l0bPingPongAddr_;
    const uint8_t enableL0PingPong = self->ctx.enableL0PingPong_;
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        UpdateL1KParams<Intf>(self, kIdx, curStepKa, curStepKb);
        ComputeL1A<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx);
        ComputeL1B<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx);
        ComputeL1APreLoad<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx);
        ComputeL1BPreLoad<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx);
        if (hasBias) {
            ComputeBTBias<Intf>(self);
        }

        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
            l0a = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
            l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
            if (l0PingPongFlag) {
                l0a = l0a[l0aPingPongAddr];
                l0b = l0b[l0bPingPongAddr];
            }
            UpdateLoadToA2ParamsK<Intf>(self, l0aKIdx);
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

            l0PingPongFlag ^= enableL0PingPong;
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
    const auto* tiling = self->ctx.tiling_;
    const uint32_t strideD = tiling->strideD;
    const int64_t dTmp = self->ctx.curDinIdx_ + tiling->padFront - curInnerKdIdx * tiling->dilationD;
    if (dTmp < 0 || (strideD > 1 && (dTmp % strideD > 0)) || dTmp >= tiling->dout * strideD) {
        return false;
    }
    curDoutIdx = strideD > 1 ? (dTmp / strideD) : dTmp;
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
