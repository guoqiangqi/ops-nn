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
 * \file conv_bp_sub_func_load_gm_to_l1a.h
 * \brief Load outBackProp (A1 matrix) from GM to L1A: entry and implementation
 */

#ifndef CONV3D_BP_SUB_FUNC_LOAD_GM_TO_L1A_H
#define CONV3D_BP_SUB_FUNC_LOAD_GM_TO_L1A_H

#include "conv_bp_math_util.h"
#include "conv_bp_sub_func_load_gm_to_l1b_util.h"
#include "conv_bp_sub_func_load_gm_to_l1a_calc.h"
#include "../../../../inc/macro.h"

using AscendC::Dn2NzParams;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::Nd2NzParams;

namespace Convolution3DBackpropFunc {

template <class Intf, class src0_T, bool ksCoutFullLoad>
__aicore__ inline void LoadToA1ForDn2Nz(Intf* self, LocalTensor<typename Intf::SrcAT>& useA1Buf, uint32_t kIdx,
                                        uint32_t curDoutIdx)
{
    Dn2NzParams dn2NzParams;
    uint64_t out2A1DstAddrOffset = 0;
    uint64_t coOffset = 0;
    uint64_t hoOffset = 0;
    uint64_t woOffset = 0;
    // GM的绝对地址已经在API外部计算，这里采用绝对坐标时，需要去除起始坐标
    int64_t curHoStartOffset = self->ctx.curHoStartIdx_ < 0 ? 0 : self->ctx.curHoStartIdx_;
    int64_t curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : (self->ctx.curHoIdx_ - curHoStartOffset);
    // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点）
    int64_t curOriHoIdx = curHoIdx;
    uint32_t curCoutIdx = 0;
    if constexpr (!Intf::conv3dConfig.enableC04Flag) {
        curCoutIdx = DivHkWk<Intf>(self, kIdx * self->ctx.tiling_->baseK);
        curCoutIdx += self->ctx.enableSplitK_ ? self->ctx.curCoutStartIdx_ : 0;
    }
    coOffset = curCoutIdx * self->ctx.doHoWo_;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        CalcLoadToA1Dn2NzParams4KernelSplit<Intf, ksCoutFullLoad>(self, kIdx, dn2NzParams, curDoutIdx, curOriHoIdx,
                                                                  woOffset);
    } else {
        uint32_t strideH = self->ctx.tiling_->strideH;
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
            strideH = 1;
        }
        if (unlikely(self->ctx.tiling_->strideW * strideH > 1)) {
            InitZeroValue<Intf, typename Intf::SrcAT>(self, useA1Buf, true);
        }
        CalcLoadToA1Dn2NzParams<Intf, typename Intf::SrcAT>(self, dn2NzParams, out2A1DstAddrOffset, curCoutIdx, kIdx);
        if (strideH > 1) {
            curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : self->ctx.curHoIdx_;
            // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点, 用当前Ho的坐标（均是放大前的坐标）,
            // 减去当前分核起始点的坐标,获取当前点的src ho偏移（相对偏移）
            curOriHoIdx = DivCeil(curHoIdx, strideH) - DivCeil(curHoStartOffset, strideH);
        }
    }
    hoOffset = curOriHoIdx * self->ctx.tiling_->wo;
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
        woOffset += (self->ctx.curWoLeftIdx_ <= 0 ? 0 : DivCeil(self->ctx.curWoLeftIdx_, self->ctx.tiling_->strideW));
    } else if (self->ctx.tiling_->backpropPadLeft < 0) {
        woOffset += DivCeil(abs(self->ctx.tiling_->backpropPadLeft), self->ctx.tiling_->strideW);
    }
    uint64_t doOffset = static_cast<uint64_t>(curDoutIdx) * self->ctx.hoWo_;
    uint64_t out2A1SrcAddrOffset = coOffset + doOffset + hoOffset + woOffset;
    if (dn2NzParams.dnNum > 0) { // dn2nz参数有效时，才执行加载，否则先跳过；后续考虑提前计算dn2nz参数减少无效计算
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            DataCopy<typename Intf::SrcAT, true>(useA1Buf[out2A1DstAddrOffset],
                                                 self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], dn2NzParams);
        } else {
            DataCopy(useA1Buf[out2A1DstAddrOffset], self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], dn2NzParams);
        }
    }
}

template <class Intf, class src0_T>
__aicore__ inline void LoadToA1ForNd2Nz(Intf* self, LocalTensor<typename Intf::SrcAT>& useA1Buf, uint32_t kIdx,
                                        uint32_t curDoutIdx)
{
    Nd2NzParams nd2NzParams;
    uint64_t out2A1DstAddrOffset = 0;
    uint64_t coOffset = 0;
    uint64_t hoOffset = 0;
    // GM的绝对地址已经在API外部计算，这里采用绝对坐标时，需要去除起始坐标
    int64_t curHoStartOffset = self->ctx.curHoStartIdx_ < 0 ? 0 : self->ctx.curHoStartIdx_;
    int64_t curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : (self->ctx.curHoIdx_ - curHoStartOffset);
    // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点）
    int64_t curOriHoIdx = curHoIdx;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        CalcLoadToA1Nd2NzParams4KernelSplit(self, nd2NzParams);
    } else {
        uint32_t strideH = self->ctx.tiling_->strideH;
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
            strideH = 1;
        }
        if (unlikely(self->ctx.tiling_->strideW * strideH > 1)) {
            InitZeroValue<Intf, typename Intf::SrcAT>(self, useA1Buf, true);
        }
        uint32_t curCoutIdx = 0;
        if constexpr (!Intf::conv3dConfig.enableC04Flag) {
            curCoutIdx = DivHkWk<Intf>(self, kIdx * self->ctx.tiling_->baseK);
            curCoutIdx += self->ctx.enableSplitK_ ? self->ctx.curCoutStartIdx_ : 0;
        }
        CalcLoadToA1Nd2NzParams<Intf, typename Intf::SrcAT>(self, nd2NzParams, out2A1DstAddrOffset, curCoutIdx, kIdx);
        coOffset = curCoutIdx;
        if (strideH > 1) {
            curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : self->ctx.curHoIdx_;
            // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点, 用当前Ho的坐标（均是放大前的坐标）,
            // 减去当前分核起始点的坐标,获取当前点的src ho偏移（相对偏移）
            curOriHoIdx = DivCeil(curHoIdx, strideH) - DivCeil(curHoStartOffset, strideH);
        }
    }
    hoOffset = curOriHoIdx * self->ctx.tiling_->wo * self->ctx.tiling_->cout;
    uint64_t woOffset = 0;
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
        woOffset = (self->ctx.curWoLeftIdx_ <= 0 ?
                        0 :
                        DivCeil(self->ctx.curWoLeftIdx_, self->ctx.tiling_->strideW) * self->ctx.tiling_->cout);
    } else if (self->ctx.tiling_->backpropPadLeft < 0) {
        woOffset += DivCeil(abs(self->ctx.tiling_->backpropPadLeft), self->ctx.tiling_->strideW) *
                    self->ctx.tiling_->cout;
    }
    uint64_t doOffset = static_cast<uint64_t>(curDoutIdx) * self->ctx.hoWo_ * self->ctx.tiling_->cout;
    uint64_t out2A1SrcAddrOffset = coOffset + doOffset + hoOffset + woOffset;
    if (nd2NzParams.ndNum > 0) { // nd2nz参数有效时，才执行加载，否则先跳过；后续考虑提前计算dn2nz参数减少无效计算
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            DataCopy<typename Intf::SrcAT, true>(useA1Buf[out2A1DstAddrOffset],
                                                 self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], nd2NzParams);
        } else {
            DataCopy(useA1Buf[out2A1DstAddrOffset], self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], nd2NzParams);
        }
    }
}

template <class Intf, class src0_T, bool ksCoutFullLoad>
__aicore__ inline void LoadToA1(Intf* self, uint32_t kIdx, uint32_t curDoutIdx, bool loadFlag)
{
    if (!loadFlag || unlikely(kIdx >= self->ctx.kIter_ || (self->ctx.isA1FullLoadFlag_ && !self->ctx.isLoadA1_))) {
        return;
    }
    event_t a1EventId = GetA1EventIdByFlag(self->ctx.a1PingPongFlag_);
    WaitFlag<HardEvent::MTE1_MTE2>(a1EventId);

    if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        LoadToA1ForDn2Nz<Intf, typename Intf::SrcAT, ksCoutFullLoad>(
            self, self->ctx.a1PingPongFlag_ ? self->ctx.a1TPing_ : self->ctx.a1TPong_, kIdx, curDoutIdx);
    } else {
        LoadToA1ForNd2Nz<Intf, typename Intf::SrcAT>(
            self, self->ctx.a1PingPongFlag_ ? self->ctx.a1TPing_ : self->ctx.a1TPong_, kIdx, curDoutIdx);
    }
    SetFlag<HardEvent::MTE2_MTE1>(a1EventId);
}

} // namespace Convolution3DBackpropFunc

#endif
