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
 * \file conv_bp_filter_sub_func_load_b1.h
 * \brief B1 matrix load functions for conv3d backprop filter
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_LOAD_B1_H
#define CONV3D_BP_FILTER_SUB_FUNC_LOAD_B1_H
#include "conv_bp_filter_sub_func_load_common.h"

namespace ConvolutionBackpropFunc {

template <class Intf>
static __aicore__ inline void LoadToB1Dn2Nz(
    Intf* self, const uint32_t hiCopyLen, const uint64_t out2B1SrcAddrOffset, const Out2L1ScalarParams& params,
    LocalTensor<typename Intf::SrcT>& useB1Buf)
{
    if (likely(!self->ctx.isSplitWo_)) {
        Dn2NzParams dn2NzParams;
        dn2NzParams.dnNum = self->ctx.curSingleCoreDk_;
        // 若curStepN_大于cinHkWkLoop_，则说明StepN上包含dk，因此在加载L1时，需要加载stepN/cinHkWkLoop_个dk
        if (self->ctx.curStepN_ > self->ctx.cinHkWkLoop_) {
            dn2NzParams.dnNum *= (self->ctx.curStepN_ / self->ctx.cinHkWkLoop_);
        }

        dn2NzParams.nValue = static_cast<uint64_t>(hiCopyLen) * self->ctx.tiling_->wi;
        dn2NzParams.dValue = self->ctx.bL1cin1CopyLen;
        dn2NzParams.srcDValue = self->ctx.dhwI_;
        dn2NzParams.srcDnMatrixStride = self->ctx.hwI_;

        dn2NzParams.dstNzC0Stride = dn2NzParams.nValue;
        dn2NzParams.dstNzNStride = 1;
        dn2NzParams.dstNzMatrixStride = ShiftCeilChannelSize<Intf>(dn2NzParams.dValue, self->ctx.tiling_->k0) *
                                        dn2NzParams.nValue * self->ctx.tiling_->k0;

        DataCopy(useB1Buf, self->ctx.fmapGlobal_[out2B1SrcAddrOffset], dn2NzParams);
    } else { // 切分出来的singleshapedi=1才可以，否则需要通过多条ND2NZ指令进行拼接
        Dn2NzParams dn2NzParams;
        dn2NzParams.dnNum = hiCopyLen;
        // 需要考虑左右边pad的情况，不能直接等于singleshapewi
        dn2NzParams.nValue = params.singleShapeWi - self->ctx.load3d_.padList[0] - self->ctx.load3d_.padList[1];
        dn2NzParams.dValue = self->ctx.bL1cin1CopyLen;
        dn2NzParams.srcDValue = self->ctx.dhwI_;
        dn2NzParams.srcDnMatrixStride = self->ctx.tiling_->wi;

        dn2NzParams.dstNzC0Stride = dn2NzParams.nValue * dn2NzParams.dnNum;
        dn2NzParams.dstNzNStride = 1;
        dn2NzParams.dstNzMatrixStride = dn2NzParams.nValue * self->ctx.tiling_->k0;

        DataCopy(useB1Buf, self->ctx.fmapGlobal_[out2B1SrcAddrOffset], dn2NzParams);
    }
}

template <class Intf>
static __aicore__ inline void LoadToB1Nd2Nz(
    Intf* self, const uint32_t hiCopyLen, const uint64_t out2B1SrcAddrOffset, const Out2L1ScalarParams& params,
    LocalTensor<typename Intf::SrcT>& useB1Buf)
{
    if (likely(!self->ctx.isSplitWo_)) {
        Nd2NzParams nd2NzParams;
        nd2NzParams.ndNum = self->ctx.curSingleCoreDk_;
        // 若curStepN_大于cinHkWkLoop_，则说明StepN上包含dk，因此在加载L1时，需要加载stepN/cinHkWkLoop_个dk
        if (self->ctx.curStepN_ > self->ctx.cinHkWkLoop_) {
            nd2NzParams.ndNum *= (self->ctx.curStepN_ / self->ctx.cinHkWkLoop_);
        }
        nd2NzParams.srcNdMatrixStride = self->ctx.hwI_ * self->ctx.tiling_->cin;

        nd2NzParams.nValue = static_cast<uint64_t>(hiCopyLen) * self->ctx.tiling_->wi;
        nd2NzParams.dValue = self->ctx.bL1cin1CopyLen;

        nd2NzParams.srcDValue = self->ctx.tiling_->cin;
        nd2NzParams.dstNzC0Stride = nd2NzParams.nValue;
        nd2NzParams.dstNzNStride = 1;
        nd2NzParams.dstNzMatrixStride = ShiftCeilChannelSize<Intf>(nd2NzParams.dValue, self->ctx.tiling_->k0) *
                                        nd2NzParams.nValue * self->ctx.tiling_->k0;

        DataCopy(useB1Buf, self->ctx.fmapGlobal_[out2B1SrcAddrOffset], nd2NzParams);
    } else {
        Nd2NzParams nd2NzParams;
        nd2NzParams.ndNum = hiCopyLen;
        // 需要考虑左右边pad的情况，不能直接等于singleshapewi
        nd2NzParams.nValue = params.singleShapeWi - self->ctx.load3d_.padList[0] - self->ctx.load3d_.padList[1];
        nd2NzParams.dValue = self->ctx.bL1cin1CopyLen;
        nd2NzParams.srcDValue = self->ctx.tiling_->cin;
        nd2NzParams.srcNdMatrixStride = self->ctx.tiling_->wi * self->ctx.tiling_->cin;

        nd2NzParams.dstNzC0Stride = nd2NzParams.nValue * nd2NzParams.ndNum;
        nd2NzParams.dstNzNStride = 1;
        nd2NzParams.dstNzMatrixStride = nd2NzParams.nValue * self->ctx.tiling_->k0;

        DataCopy(useB1Buf, self->ctx.fmapGlobal_[out2B1SrcAddrOffset], nd2NzParams);
    }
}

template <class Intf, class src1_T>
__aicore__ inline void LoadToB1(
    Intf* self, bool cachePosB1, const Out2L1ScalarParams& params, uint64_t kbStepIdx, bool& skipCurrentHiCompute)
{
    skipCurrentHiCompute = false;
    // 需要载入BL1的条件为，被计算的BL0块是BL1上的第一块数据，一次载入完整BL1大小
    // 此时满足以下条件之一需要载入BL1：
    // 1.BL1上无db，并且K方向需要多于一个buffer，每次都需要载入；BL1开db，并且K方向buffer数量小于等于2
    // 2.singleShapeK / stepKb > 2, 优先循环k方向，BL1上数据无法复用
    // 3.order_M时，L1上驻留AL1, BL1数据不复用
    // 4.order_N时，BL1驻留在L1上，且K <=
    // 2，即L1上可以栽下全部Kb，此时遍历M方向，BL1数据上数据不会被覆盖，只在M方向循环第一次时载入BL1
    if (params.isLoad2L1B) {
        // L0shape到orgShape的对应关系，L0和L1是16对齐的，orgShape是Wi对齐的,先算Wo对齐再算Wi对齐
        // 先算L0B所在BL1块的起始地址，16对齐的
        uint64_t b1SrcKAlign = kbStepIdx * self->ctx.kbl1_;
        // load3d必须有完整Wo，做Wo对齐，计算起始地址所在的Ho
        uint32_t b1SrcHo = b1SrcKAlign / self->ctx.singleShapeWo_;
        uint32_t b1SrcHoGm = b1SrcHo + self->ctx.hoStartIdx_;
        // 计算Ho对应的Hi，根据卷积原理
        int64_t b1SrcHiGm = static_cast<uint64_t>(b1SrcHoGm) * self->ctx.tiling_->strideH - self->ctx.tiling_->padUp;
        uint32_t b1SrcHi = 0;
        if (b1SrcHiGm > 0 && self->ctx.hiStartIdx_ > 0) {
            b1SrcHi = b1SrcHiGm - self->ctx.hiStartIdx_;
        } else if (b1SrcHiGm > 0) {
            b1SrcHi = b1SrcHiGm;
        }

        uint32_t kbl1 = self->ctx.kbl1_;
        if (self->ctx.stepKbRound == (kbStepIdx + 1)) {
            kbl1 = self->ctx.singleShapeHo_ * self->ctx.singleShapeWo_ - b1SrcKAlign;
        }
        uint32_t ho = CalRows2Copy(kbl1, self->ctx.singleShapeWo_);
        uint32_t hiCopyLen = ho * self->ctx.tiling_->strideH + self->ctx.strideKernelDilationH;
        if ((b1SrcHiGm + hiCopyLen <= 0) || (b1SrcHiGm >= self->ctx.tiling_->hi)) {
            skipCurrentHiCompute = true;
            return;
        }

        uint32_t padUp = 0;
        if (b1SrcHiGm < 0) {
            hiCopyLen = hiCopyLen + b1SrcHiGm;
            padUp = -b1SrcHiGm;
        }
        if (b1SrcHiGm + hiCopyLen > self->ctx.tiling_->hi) {
            hiCopyLen = self->ctx.tiling_->hi - b1SrcHiGm;
        }

        uint32_t hiRemainLen = params.singleShapeHi - b1SrcHi;
        hiCopyLen = hiRemainLen > hiCopyLen ? hiCopyLen : hiRemainLen;
        if (hiCopyLen == 0) {
            skipCurrentHiCompute = true;
            return;
        }
        LocalTensor<typename Intf::SrcT> useB1Buf;
        if (cachePosB1) {
            useB1Buf = self->ctx.b1Ping_.template AllocTensor<typename Intf::SrcT>();
        } else {
            useB1Buf = self->ctx.b1Pong_.template AllocTensor<typename Intf::SrcT>();
        }
        // 得到gm的偏移量
        uint64_t out2B1SrcAddrOffset = 0;
        if constexpr (Intf::Config::xType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
            out2B1SrcAddrOffset = params.out2B1SrcAddr + static_cast<uint64_t>(b1SrcHi) * self->ctx.tiling_->wi;
        } else {
            out2B1SrcAddrOffset =
                params.out2B1SrcAddr + static_cast<uint64_t>(b1SrcHi) * self->ctx.tiling_->wi * self->ctx.tiling_->cin;
        }

        if constexpr (Intf::Config::xType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
            LoadToB1Dn2Nz(self, hiCopyLen, out2B1SrcAddrOffset, params, useB1Buf);
        } else {
            LoadToB1Nd2Nz(self, hiCopyLen, out2B1SrcAddrOffset, params, useB1Buf);
        }

        if (cachePosB1) {
            self->ctx.bL1HiCopyLenPing = hiCopyLen;
            self->ctx.bL1PadUpPing = padUp;
            self->ctx.b1Ping_.EnQue(useB1Buf);
        } else {
            self->ctx.bL1HiCopyLenPong = hiCopyLen;
            self->ctx.bL1PadUpPong = padUp;
            self->ctx.b1Pong_.EnQue(useB1Buf);
        }
    }
}

} // namespace ConvolutionBackpropFunc

#endif
