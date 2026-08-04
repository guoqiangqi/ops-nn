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
 * \file conv_bp_sub_func_load_gm_to_l1b.h
 * \brief Load weight (B1 matrix) from GM to L1B: entry and dispatch
 */

#ifndef CONV3D_BP_SUB_FUNC_LOAD_GM_TO_L1B_H
#define CONV3D_BP_SUB_FUNC_LOAD_GM_TO_L1B_H

#include "conv_bp_math_util.h"
#include "conv_bp_sync.h"
#include "conv_bp_sub_func_load_gm_to_l1b_util.h"
#include "conv_bp_sub_func_load_gm_to_l1b_nd2nz.h"
#include "conv_bp_sub_func_load_gm_to_l1b_group.h"
#include "conv_bp_sub_func_load_gm_to_l1b_c04.h"
#include "../../../../inc/macro.h"

using AscendC::GlobalTensor;
using AscendC::LocalTensor;

namespace Convolution3DBackpropFunc {

template <class Intf, class src1_T, bool ksCoutFullLoad>
__aicore__ inline void LoadGmDataToB1(Intf* self, uint32_t kIdx, uint32_t curDkIdx)
{
    event_t b1EventId = GetB1EventIdByFlag(self->ctx.b1PingPongFlag_);
    WaitFlag<HardEvent::MTE1_MTE2>(b1EventId);

    uint32_t curCinIdx = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
    uint32_t curCinSize = CalcCurCinSizeB1(self, curCinIdx);
    uint32_t curCoutIdx = 0;
    uint32_t curCoutSize = 0;
    CalcCoutIndexAndSizeB1<Intf, ksCoutFullLoad>(self, kIdx, curCoutIdx, curCoutSize);

    // 1982 kernel gm shape: (cout, cin, dk, hk, wk)
    // because l1 not cut hk and wk, so,
    // srcAddrOffset = coutIdx * coutStride + cinIdx * cinStride + dkIdx *  dkStride
    if (self->ctx.tiling_->enableVecTrans) {
        uint64_t out2B1SrcAddrOffset = static_cast<uint64_t>(curCoutIdx) * AlignUp16(self->ctx.tiling_->cinG) *
                                           self->ctx.tiling_->dkHkWk +
                                       curCinIdx +
                                       curDkIdx * self->ctx.tiling_->hkWk * AlignUp16(self->ctx.tiling_->cinG);
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
            LoadToB1Nd2NzTranspose(self, curCinSize, curCoutSize, out2B1SrcAddrOffset,
                                   self->ctx.b1PingPongFlag_ ? self->ctx.b1TPing_ : self->ctx.b1TPong_);
        } else {
            LoadToB1Nd2NzForKernelSplit(self, curCinSize, curCoutSize, out2B1SrcAddrOffset,
                                        self->ctx.b1PingPongFlag_ ? self->ctx.b1TPing_ : self->ctx.b1TPong_);
        }
    } else {
        if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            uint64_t out2B1SrcAddrOffset = static_cast<uint64_t>(curCoutIdx) * self->ctx.tiling_->cinG *
                                               self->ctx.tiling_->dkHkWk +
                                           curCinIdx * self->ctx.tiling_->dkHkWk + curDkIdx * self->ctx.tiling_->hkWk +
                                           self->ctx.curHkIdx_ * self->ctx.tiling_->wk + self->ctx.curWkIdx_;
            LoadGmDataToB1ForDn2Nz<Intf, ksCoutFullLoad>(self, curCinSize, curCoutSize, out2B1SrcAddrOffset,
                                                         self->ctx.b1PingPongFlag_ ? self->ctx.b1TPing_ : self->ctx.b1TPong_);
        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::DHWCN) {
            uint64_t out2B1SrcAddrOffset = curCoutIdx + static_cast<uint64_t>(curCinIdx) * self->ctx.tiling_->cout +
                                           (curDkIdx * self->ctx.tiling_->hkWk +
                                            self->ctx.curHkIdx_ * self->ctx.tiling_->wk + self->ctx.curWkIdx_) *
                                               self->ctx.tiling_->cinG * self->ctx.tiling_->cout;
            LoadGmDataToB1DHWCN2NzTranspose(self, curCinSize, curCoutSize, out2B1SrcAddrOffset,
                                            self->ctx.b1PingPongFlag_ ? self->ctx.b1TPing_ : self->ctx.b1TPong_);
        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::FRACTALZ) {
            uint64_t out2B1SrcAddrOffset = static_cast<uint64_t>(curCoutIdx) * self->ctx.tiling_->hkWk *
                                               AlignUp16(self->ctx.tiling_->cinG) +
                                           (self->ctx.curHkIdx_ * self->ctx.tiling_->wk + self->ctx.curWkIdx_) *
                                               self->ctx.tiling_->cinG * self->ctx.tiling_->c0 +
                                           curCinIdx * self->ctx.tiling_->c0;
            LoadGmDataToB1ForFz(self, curCinSize, curCoutSize, out2B1SrcAddrOffset,
                                self->ctx.b1PingPongFlag_ ? self->ctx.b1TPing_ : self->ctx.b1TPong_);
        } else { // NDHWC
            uint64_t out2B1SrcAddrOffset = static_cast<uint64_t>(curCoutIdx) * self->ctx.tiling_->cinG *
                                               self->ctx.tiling_->dkHkWk +
                                           curCinIdx +
                                           (curDkIdx * self->ctx.tiling_->hkWk +
                                            self->ctx.curHkIdx_ * self->ctx.tiling_->wk + self->ctx.curWkIdx_) *
                                               self->ctx.tiling_->cinG;
            LoadGmDataToB1ForNd2Nz<Intf, ksCoutFullLoad>(self, curCinSize, curCoutSize, out2B1SrcAddrOffset,
                                                         self->ctx.b1PingPongFlag_ ? self->ctx.b1TPing_ : self->ctx.b1TPong_);
        }
    }

    SetFlag<HardEvent::MTE2_MTE1>(b1EventId);
}

template <class Intf, class src1_T, bool ksCoutFullLoad>
__aicore__ inline void LoadToB1(Intf* self, uint64_t kIdx, uint32_t curDkIdx, bool loadFlag)
{
    if (!loadFlag || unlikely(kIdx >= self->ctx.kIter_ || (self->ctx.isB1FullLoadFlag_ && !self->ctx.isLoadB1_))) {
        return;
    }

    if constexpr (Intf::conv3dConfig.groupMode == TPL_GROUP_MODE_ENLARGE) {
        if ASCEND_IS_AIV_SCALAR {
            GroupTransdataWeight<Intf>(self, kIdx, curDkIdx);
        }
        self->ctx.groupIterIdx_ += 1;
    } else if constexpr (Intf::conv3dConfig.enableC04Flag) {
        if ASCEND_IS_AIV_SCALAR {
            C04TransdataWeight<Intf>(self, kIdx, curDkIdx);
        }
        self->ctx.c04LoadToB1IterIdx_ += 1;
    } else {
        if ASCEND_IS_AIC_SCALAR {
            LoadGmDataToB1<Intf, typename Intf::SrcBT, ksCoutFullLoad>(self, kIdx, curDkIdx);
        }
    }
}

} // namespace Convolution3DBackpropFunc

#endif
