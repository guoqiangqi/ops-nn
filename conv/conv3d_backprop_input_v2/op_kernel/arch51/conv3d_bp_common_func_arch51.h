/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_bp_common_func_arch51.h
 * \brief
 */

#ifndef CONV3D_BP_COMMON_FUNC_ARCH51_H
#define CONV3D_BP_COMMON_FUNC_ARCH51_H

namespace Convolution3DBackpropFunc {

template <class Intf>
static __aicore__ inline void ComputeL0AV5162(Intf* self, uint32_t l0aKIdx, uint32_t curStepKa)
{
    (void)curStepKa;
    if (unlikely(l0aKIdx == 0)) {
        self->ctx.cacheA1Buf_ = self->ctx.inQueL1A_.template DeQue<typename Intf::SrcAT>();
    }
}

template <class Intf, bool hasBias, bool ksCoutFullLoad>
static __aicore__ inline void ComputeForKIterV5162(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                                   LocalTensor<typename Intf::SrcBT>& l0b,
                                                   LocalTensor<typename Intf::L0cT>& l0c, uint64_t curInnerKdIdx,
                                                   int64_t curDoutIdx, bool isFirstDk, uint8_t& l0PingPongFlag)
{
    uint32_t curStepKa = self->ctx.curStepKa_;
    uint32_t curStepKb = self->ctx.curStepKb_;
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    for (uint64_t kIdx = 0; kIdx < self->ctx.kIter_; kIdx++) {
        UpdateL1KParamsV5162<Intf>(self, kIdx, curStepKa, curStepKb);
        ComputeL1A<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx);
        ComputeL1B<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx);
        ComputeL1APreLoad<Intf, ksCoutFullLoad>(self, kIdx, curDoutIdx, l0aKIdx);
        ComputeL1BPreLoad<Intf, ksCoutFullLoad>(self, kIdx, curInnerKdIdx, l0bKIdx);
        if (hasBias) {
            ComputeBTBias<Intf>(self);
        }
        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
            l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
            if (l0PingPongFlag) {
                l0b = l0b[self->ctx.l0bPingPongAddr_];
            }
            ComputeL0AV5162<Intf>(self, l0aKIdx, curStepKa);
        }
        ComputeL0B<Intf, hasBias, ksCoutFullLoad>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx);
        if ASCEND_IS_AIC_SCALAR {
            SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            self->ctx.curKIdx_ = static_cast<uint32_t>(kIdx);
            ConvToL1LocalV5162<Intf, hasBias>(self, self->ctx.cacheA1Buf_, l0b);
            self->ctx.l1ResPingPongFlag_++;
            if (l0aKIdx == curStepKa - 1) {
                self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
            }

            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);
            l0PingPongFlag ^= self->ctx.enableL0PingPong_;
        }
        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);
    }
}

template <class Intf, bool hasBias>
static __aicore__ inline void ComputeForBiasV5162(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                                  LocalTensor<typename Intf::SrcBT>& l0b,
                                                  LocalTensor<typename Intf::L0cT>& l0c, bool isFirstDk,
                                                  uint8_t& l0PingPongFlag)
{
    (void)l0a;
    (void)l0c;
    (void)isFirstDk;
    ComputeBTBias<Intf>(self);
    if ASCEND_IS_AIC_SCALAR {
        LocalTensor<typename Intf::SrcAT> a1ForBias = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
        InitZeroValue<Intf, typename Intf::SrcAT>(self, a1ForBias);
        l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
        if (l0PingPongFlag) {
            l0b = l0b[self->ctx.l0bPingPongAddr_];
        }
        SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
        WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
        self->ctx.curKIdx_ = 0;
        ConvParamsV5162<Intf>(self);
        auto quantPre = GetQuantPre<Intf, typename Intf::DstT>(self);
        self->ctx.convFixParams_.SetPreQuantMode(MapQuantModeToPreQuant(quantPre));
        ConvStrideBitModeParams strideParams;
        const uint32_t hiCal = DivCeil(self->ctx.baseUseM_ + self->ctx.load3d_.mStartPt, self->ctx.tiling_->wi);
        strideParams.SetLoop3DstStride(self->ctx.tiling_->wi);
        strideParams.SetLoop4DstStride(self->ctx.tiling_->wi * hiCal);
        SetConvStridePara(strideParams);
        if constexpr (hasBias) {
            const uint8_t biasFlag = self->ctx.l1ResPingPongFlag_ & 1;
            constexpr uint32_t halfResBytes = V516_L1_RES_HALF_BYTES;
            uint32_t biasOffset = biasFlag * halfResBytes / sizeof(typename Intf::DstT);
            if (self->ctx.fixmEventSeen_[biasFlag]) {
                WaitFlag<HardEvent::FIX_M>(biasFlag);
                self->ctx.fixmEventSeen_[biasFlag] = false;
            }
            ConvFix<typename Intf::DstT, typename Intf::SrcAT, typename Intf::SrcBT, typename Intf::L0cT>(
                self->ctx.wholeL1ResTensor_[biasOffset], a1ForBias, l0b, self->ctx.biasBTBuf_,
                self->ctx.convFixParams_);
            SetFlag<HardEvent::M_FIX>(biasFlag);
            self->ctx.l1ResPingPongFlag_++;
        }
        self->ctx.inQueL1A_.FreeTensor(a1ForBias);
        SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);
        l0PingPongFlag ^= self->ctx.enableL0PingPong_;
    }
}

} // namespace Convolution3DBackpropFunc

#endif // CONV3D_BP_COMMON_FUNC_ARCH51_H
