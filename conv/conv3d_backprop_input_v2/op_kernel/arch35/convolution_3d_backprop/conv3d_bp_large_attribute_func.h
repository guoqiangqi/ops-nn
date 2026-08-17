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
 * \file conv3d_bp_large_attribute_func.h
 * \brief
 */

#ifndef CONV3D_BP_LARGE_ATTRIBUTE_FUNC_ADVANCE_H
#define CONV3D_BP_LARGE_ATTRIBUTE_FUNC_ADVANCE_H

#include "conv3d_bp_common_func.h"

namespace Convolution3DBackpropFunc {

template <class Intf>
static __aicore__ inline bool ComputeForWkLoop(Intf* self, uint32_t kwDilation, uint32_t woExpand, int32_t woStartIdx,
                                               int64_t curWkIdx)
{
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK) {
        return true;
    }

    const auto* tiling = self->ctx.tiling_;
    const uint32_t dilationW = tiling->dilationW;
    const uint32_t strideW = tiling->strideW;
    self->ctx.load3d_.mStartPt = 0;
    self->ctx.curWkIdx_ = curWkIdx;
    self->ctx.curWoLeftIdx_ = kwDilation - curWkIdx * dilationW - 1 - tiling->backpropPadLeft + woStartIdx;
    uint32_t skipLeftWoSize = self->ctx.curWoLeftIdx_ > 0 ? self->ctx.curWoLeftIdx_ : 0;
    int32_t woRightIdx = self->ctx.curWoLeftIdx_ + self->ctx.baseUseM_;
    if (self->ctx.curWoLeftIdx_ >= static_cast<int32_t>(woExpand) || woRightIdx <= 0) {
        return false;
    }
    self->ctx.curWoRightIdx_ = woRightIdx < woExpand ? woRightIdx - woExpand :
                                                       self->ctx.baseUseM_ - woExpand + skipLeftWoSize;
    uint32_t skipRightWoSize = self->ctx.curWoRightIdx_ < 0 ? abs(self->ctx.curWoRightIdx_) : 0;
    self->ctx.realWoSize_ = tiling->wo - DivCeil(skipLeftWoSize, strideW) - DivCeil(skipRightWoSize, strideW);
    if (self->ctx.realWoSize_ <= 0) {
        return false;
    }
    return true;
}

template <class Intf, bool hasBias>
static __aicore__ inline void ComputeForTilingHkWk(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                                   LocalTensor<typename Intf::SrcBT>& l0b,
                                                   LocalTensor<typename Intf::L0cT>& l0c, uint8_t& l0PingPongFlag)
{
    const auto* tiling = self->ctx.tiling_;
    const uint32_t khDilation = tiling->khDilation;
    const uint32_t kwDilation = tiling->kwDilation;
    const uint32_t woExpand = tiling->woExpand;
    const uint32_t baseM = tiling->baseM;
    const uint32_t wi = tiling->wi;
    const uint32_t hk = tiling->hk;
    const uint32_t dilationH = tiling->dilationH;
    const uint32_t strideH = tiling->strideH;
    const uint64_t hoExpand = self->ctx.hoExpand_;
    const uint64_t curDkIdx = self->ctx.curDkIdx_;
    const uint64_t singleIterateDk = tiling->singleIterateDk;
    const int64_t wkIter = [&] {
        if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK) {
            return static_cast<int64_t>(1);
        } else {
            return static_cast<int64_t>(tiling->wk);
        }
    }();

    bool isFirstDHWk = true;
    int32_t curHoIdx = self->ctx.curHoIdx_;
    int32_t woStartIdx = (self->ctx.curMStartIdx_ + self->ctx.curMIdx_ * baseM) % wi;
    uint32_t curMStartPt = self->ctx.load3d_.mStartPt;
    for (uint64_t curInnerKdIdx = curDkIdx; curInnerKdIdx < curDkIdx + singleIterateDk; curInnerKdIdx++) {
        if constexpr (Intf::conv3dConfig.groupMode == TPL_GROUP_MODE_ENLARGE) {
            self->ctx.groupIterIdx_ = 0;
        }
        int64_t curDoutIdx = 0;
        if (!CalcCurDoutIdx<Intf>(self, curInnerKdIdx, curDoutIdx)) {
            continue;
        }

        self->ctx.curHoIdx_ += khDilation - 1;
        for (uint64_t curHkIdx = 0; curHkIdx < hk; curHkIdx++) {
            self->ctx.curHkIdx_ = curHkIdx;
            int32_t endHoIdx = self->ctx.curHoIdx_ + DivCeil(self->ctx.baseUseM_ + curMStartPt, wi);
            if (self->ctx.curHoIdx_ < static_cast<int32_t>(hoExpand) && endHoIdx > 0) {
                uint32_t realStartHo = self->ctx.curHoIdx_ < 0 ? 0 : self->ctx.curHoIdx_;
                uint32_t realEndHoIdx = endHoIdx > hoExpand ? hoExpand : endHoIdx;
                self->ctx.curHoSize_ = realEndHoIdx - realStartHo;
                if (realStartHo % strideH != 0 && (realStartHo % strideH + self->ctx.curHoSize_ - 1 < strideH)) {
                    self->ctx.curHoIdx_ -= dilationH;
                    continue;
                }
            } else {
                self->ctx.curHoIdx_ -= dilationH;
                continue;
            }

            for (int64_t curWkIdx = 0; curWkIdx < wkIter; curWkIdx++) {
                if (!ComputeForWkLoop<Intf>(self, kwDilation, woExpand, woStartIdx, curWkIdx)) {
                    continue;
                }
                ComputeForKIter<Intf, hasBias, false>(self, l0a, l0b, l0c, curInnerKdIdx, curDoutIdx, isFirstDHWk,
                                                      l0PingPongFlag);
                isFirstDHWk = false;
            }
            self->ctx.curHoIdx_ -= dilationH;
        }
        self->ctx.curHoIdx_ = curHoIdx;
    }
    if (hasBias && !self->ctx.computeBiasOnce_) {
        ComputeForBias<Intf, true>(self, l0a, l0b, l0c, isFirstDHWk, l0PingPongFlag);
    }
}

template <class Intf>
static __aicore__ inline void UpdateWkComputeStatus(Intf* self)
{
    if (!self->ctx.needComputeFlag_) {
        return;
    }

    const auto* tiling = self->ctx.tiling_;
    const uint32_t kwDilation = tiling->kwDilation;
    const uint32_t woExpand = tiling->woExpand;
    const uint32_t wi = tiling->wi;
    const uint32_t baseM = tiling->baseM;
    const uint32_t dilationW = tiling->dilationW;
    const uint32_t strideW = tiling->strideW;
    const int32_t backpropPadLeft = tiling->backpropPadLeft;
    const int64_t wk = tiling->wk;
    int32_t woStartIdx = (self->ctx.curMStartIdx_ + self->ctx.curMIdx_ * baseM) % wi;
    bool isKNeedCompute = false;
    for (int64_t curWkIdx = 0; curWkIdx < wk; curWkIdx++) {
        int32_t curWoLeftIdx = kwDilation - curWkIdx * dilationW - 1 - backpropPadLeft + woStartIdx;
        int32_t woRightIdx = curWoLeftIdx + self->ctx.baseUseM_;
        if (curWoLeftIdx >= static_cast<int32_t>(woExpand) || woRightIdx <= 0) {
            continue;
        }
        if (curWoLeftIdx > 0 && curWoLeftIdx % strideW != 0 &&
            DivCeil(curWoLeftIdx, strideW) == DivCeil(woRightIdx, strideW)) {
            continue;
        }
        isKNeedCompute = true;
        break;
    }

    self->ctx.needComputeFlag_ = isKNeedCompute;
}

template <class Intf>
static __aicore__ inline void UpdateHkComputeStatus(Intf* self)
{
    if (!self->ctx.needComputeFlag_) {
        return;
    }

    const auto* tiling = self->ctx.tiling_;
    const uint32_t hk = tiling->hk;
    const uint32_t khDilation = tiling->khDilation;
    const uint32_t dilationH = tiling->dilationH;
    const uint32_t strideH = tiling->strideH;
    const uint32_t wi = tiling->wi;
    const uint64_t hoExpand = self->ctx.hoExpand_;
    bool isKNeedCompute = false;
    int32_t curHoIdx = self->ctx.curHoIdx_ + khDilation - 1;
    for (uint64_t curHkIdx = 0; curHkIdx < hk; curHkIdx++) {
        int32_t endHoIdx = curHoIdx + DivCeil(self->ctx.baseUseM_ + self->ctx.load3d_.mStartPt, wi);
        if (curHoIdx >= static_cast<int32_t>(hoExpand) || endHoIdx <= 0) {
            curHoIdx -= dilationH;
            continue;
        }
        if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
            if (curHoIdx > 0 && curHoIdx % strideH != 0) {
                curHoIdx -= dilationH;
                continue;
            }
        } else {
            if (curHoIdx > 0 && curHoIdx % strideH != 0 && DivCeil(curHoIdx, strideH) == DivCeil(endHoIdx, strideH)) {
                curHoIdx -= dilationH;
                continue;
            }
        }
        isKNeedCompute = true;
        break;
    }
    self->ctx.needComputeFlag_ = isKNeedCompute;
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
        UpdateWkComputeStatus<Intf>(self);
    }
}
} // namespace Convolution3DBackpropFunc
#endif
