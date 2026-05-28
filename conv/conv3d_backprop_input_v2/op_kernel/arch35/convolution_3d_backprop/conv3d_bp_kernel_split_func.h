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
 * \file conv3d_bp_kernel_split_func.h
 * \brief
 */

#ifndef CONV3D_BP_KERNEL_SPLIT_FUNC_ADVANCE_H
#define CONV3D_BP_KERNEL_SPLIT_FUNC_ADVANCE_H

#include "conv3d_bp_common_func.h"

DECLARE_CHECK_IMPL(SetKernelSplitParams);
DECLARE_CHECK_IMPL(SetSingleShapeParams);
DECLARE_CHECK_IMPL(FreeB1Tensor);
DECLARE_CHECK_SYNC_IMPL(IterateAllForKernelSplit);
namespace Convolution3DBackpropFunc {

template <class Intf>
static __aicore__ inline void RecalcStepForKernelSplit(Intf* self)
{
    auto& ctx = self->ctx;
    const uint32_t splitHkWk = ctx.splitHkWkList_[ctx.splitIndex_];
    const uint32_t baseK = ctx.tiling_->baseK;
    const uint64_t kaProduct = static_cast<uint64_t>(ctx.channelSize_) * splitHkWk;
    const uint64_t kbProduct = static_cast<uint64_t>(ctx.coutChannelSize_) * splitHkWk;
    ctx.curStepKa_ = (kaProduct + baseK - 1) / baseK;
    ctx.curStepKb_ = (kbProduct + baseK - 1) / baseK;
    if (ctx.tiling_->stepKb % ctx.curStepKb_ == 0) {
        ctx.curStepKb_ = ctx.tiling_->stepKb;
    }
}

template <class Intf>
__aicore__ inline uint32_t CalFmapHForKernelSplitInner(Intf* self, uint32_t mL1Size, uint32_t hk)
{
    constexpr uint32_t fMapHNum = 2;
    const uint32_t splitWi = self->ctx.splitWi_;
    const uint32_t dilationH = self->ctx.tiling_->dilationH;
    uint32_t hiCal;
    if (mL1Size % splitWi == 0) {
        hiCal = mL1Size / splitWi;
    } else if (mL1Size > splitWi) {
        hiCal = mL1Size / splitWi + fMapHNum;
    } else {
        hiCal = fMapHNum;
    }
    uint32_t khDilation = (hk - 1) * dilationH + 1;
    return (hiCal - 1) + khDilation;
}

template <class Intf>
__aicore__ inline uint32_t CalFmapHForKernelSplit(Intf* self, uint32_t mL1Size)
{
    return CalFmapHForKernelSplitInner(self, mL1Size, self->ctx.splitHkList_[self->ctx.splitIndex_]);
}

template <class Intf>
__aicore__ inline uint32_t CalFmapHMaxForKernelSplit(Intf* self, uint32_t mL1Size)
{
    return CalFmapHForKernelSplitInner(self, mL1Size, self->ctx.splitHkList_[0]); // 0: max sub kernel
}

static __aicore__ inline int32_t CalcSubKernelBackpadBegin(
    int32_t kernelSize, int32_t stride, int32_t backPad, int32_t idx)
{
    int32_t subKernelSize = (kernelSize + stride - idx - 1) >> 1;
    int32_t subKernelBackPadMax = subKernelSize - 1;
    int32_t missPointNum = (kernelSize - idx - backPad) >> 1;
    return subKernelBackPadMax - missPointNum;
}

static __aicore__ inline int32_t CalcSubKernelBackpadEnd(
    int32_t kernelSize, int32_t stride, int32_t backPad, int32_t idx)
{
    int32_t subKernelSize = (kernelSize + stride - idx - 1) >> 1;
    int32_t subKernelBackPadMax = subKernelSize - 1;
    int32_t idxReverse = kernelSize - ((subKernelSize - 1) * stride + 1 + idx);
    int32_t missPointNum = (kernelSize - idxReverse - backPad) >> 1;
    return subKernelBackPadMax - missPointNum;
}

template <class Intf>
static __aicore__ inline void CalcSubKernelPadListForKernelSplit(Intf* self)
{
    auto& ctx = self->ctx;
    auto* t = ctx.tiling_;
    const int32_t wk = t->wk;
    const int32_t hk = t->hk;
    const int32_t strideW = t->strideW;
    const int32_t strideH = t->strideH;
    const int32_t backpropPadLeft = t->backpropPadLeft;
    const int32_t backpropPadRight = t->backpropPadRight;
    const int32_t backpropPadUp = t->backpropPadUp;
    const int32_t backpropPadDown = t->backpropPadDown;
    const bool wiIsOdd = (t->wi & 0x1) == 1;

    uint32_t subKernel02PadRight = 0;
    uint32_t subKernel13PadRight = 0;
    if (((backpropPadLeft == 0 || backpropPadLeft == 2) && (wk == 4 || wk == 2)) || (backpropPadLeft == 1 && wk == 3)) {
        if (wiIsOdd) {
            subKernel02PadRight = 1;
        }
    } else {
        if (wiIsOdd) {
            subKernel13PadRight = 1;
        }
    }

    ctx.subPadLeftList_[0] = CalcSubKernelBackpadBegin(wk, strideW, backpropPadLeft, 0);
    ctx.subPadLeftList_[1] = CalcSubKernelBackpadBegin(wk, strideW, backpropPadLeft, 1);
    ctx.subPadLeftList_[2] = ctx.subPadLeftList_[0];
    ctx.subPadLeftList_[3] = ctx.subPadLeftList_[1];
    ctx.subPadRightList_[0] = CalcSubKernelBackpadEnd(wk, strideW, backpropPadRight, 0) + subKernel02PadRight;
    ctx.subPadRightList_[1] = CalcSubKernelBackpadEnd(wk, strideW, backpropPadRight, 1) + subKernel13PadRight;
    ctx.subPadRightList_[2] = ctx.subPadRightList_[0];
    ctx.subPadRightList_[3] = ctx.subPadRightList_[1];
    ctx.subPadUpList_[0] = CalcSubKernelBackpadBegin(hk, strideH, backpropPadUp, 0);
    ctx.subPadUpList_[1] = ctx.subPadUpList_[0];
    ctx.subPadUpList_[2] = CalcSubKernelBackpadBegin(hk, strideH, backpropPadUp, 1);
    ctx.subPadUpList_[3] = ctx.subPadUpList_[2];
    ctx.subPadDownList_[0] = CalcSubKernelBackpadEnd(hk, strideH, backpropPadDown, 0);
    ctx.subPadDownList_[1] = ctx.subPadDownList_[0];
    ctx.subPadDownList_[2] = CalcSubKernelBackpadEnd(hk, strideH, backpropPadDown, 1);
    ctx.subPadDownList_[3] = ctx.subPadDownList_[2];
}

template <class Intf>
static __aicore__ inline void InitParamsForKernelSplitHW(Intf* self)
{
#ifdef __CCE_KT_TEST__
    ascendc_assert((self->ctx.tiling_->hk == self->ctx.tiling_->strideH), "kernelH should be EQ strideH");
    ascendc_assert((self->ctx.tiling_->wk == self->ctx.tiling_->strideW), "kernelW should be EQ strideW");
#endif
    auto& ctx = self->ctx;
    auto* t = ctx.tiling_;
    const uint32_t strideW = t->strideW;
    const uint32_t strideH = t->strideH;
    const uint32_t wk = t->wk;
    const uint32_t hk = t->hk;
    const uint32_t c0 = t->c0;

    ctx.splitWStartIndex_ = t->padLeft % strideW;
    ctx.splitHStartIndex_ = t->padUp % strideH;
    ctx.splitIndex_ = ctx.splitHStartIndex_ * strideW + ctx.splitWStartIndex_;

    ctx.splitWkList_[0] = (wk + strideW - 1) / strideW;
    ctx.splitWkList_[1] = wk - ctx.splitWkList_[0];
    ctx.splitWkList_[2] = ctx.splitWkList_[0];
    ctx.splitWkList_[3] = ctx.splitWkList_[1];
    ctx.splitHkList_[0] = (hk + strideH - 1) / strideH;
    ctx.splitHkList_[1] = ctx.splitHkList_[0];
    ctx.splitHkList_[2] = hk - ctx.splitHkList_[0];
    ctx.splitHkList_[3] = ctx.splitHkList_[2];

    ctx.splitHkWkList_[0] = ctx.splitWkList_[0] * ctx.splitHkList_[0];
    ctx.splitHkWkList_[1] = ctx.splitWkList_[1] * ctx.splitHkList_[1];
    ctx.splitHkWkList_[2] = ctx.splitWkList_[2] * ctx.splitHkList_[2];
    ctx.splitHkWkList_[3] = ctx.splitWkList_[3] * ctx.splitHkList_[3];
    ctx.splitHkWkC0List_[0] = ctx.splitHkWkList_[0] * c0;
    ctx.splitHkWkC0List_[1] = ctx.splitHkWkList_[1] * c0;
    ctx.splitHkWkC0List_[2] = ctx.splitHkWkList_[2] * c0;
    ctx.splitHkWkC0List_[3] = ctx.splitHkWkList_[3] * c0;

    ctx.splitWi_ = (t->wi + strideW - 1) / strideW;
    ctx.subKernelM_ = static_cast<uint64_t>(t->hi) / strideH * ctx.splitWi_;

    uint32_t alignedCout = AlignUpC0<Intf>(self, t->singleCoreCout);
    if (ctx.kSCoutFullLoad_) {
        ctx.channelSize_ = alignedCout;
    } else {
        uint32_t curChannelSize = (ctx.curStepKa_ * t->baseK) / ctx.splitHkWkList_[0];
        ctx.channelSize_ = curChannelSize > alignedCout ? alignedCout : curChannelSize;
    }
    ctx.coutChannelSize_ = ctx.curStepKb_ * t->baseK / ctx.splitHkWkList_[0];
    ctx.curHoSize_ = CalFmapHForKernelSplit(self, t->baseM);
    CalcSubKernelPadListForKernelSplit<Intf>(self);
}

template <class Intf>
static __aicore__ inline void InitParamsForKernelSplitH(Intf* self)
{
    auto& ctx = self->ctx;
    auto* t = ctx.tiling_;
    ctx.splitIndex_ = 0;
    ctx.splitWi_ = t->wi;
    ctx.splitWkList_[0] = t->wk;
    ctx.splitHkList_[0] = (t->hk + t->strideH - 1) / t->strideH;
    ctx.splitHkWkList_[0] = ctx.splitHkList_[0] * t->wk;
    uint32_t curChannelSize = ctx.curStepKa_ * t->baseK / ctx.splitHkWkList_[0];
    uint32_t alignedCout = AlignUpC0<Intf>(self, t->singleCoreCout);
    ctx.channelSize_ = curChannelSize > alignedCout ? alignedCout : curChannelSize;
    ctx.coutChannelSize_ = ctx.curStepKb_ * t->baseK / ctx.splitHkWkList_[0];
    uint32_t mL1Size = t->baseM;
    mL1Size = mL1Size > t->singleCoreM ? t->singleCoreM : mL1Size;
    ctx.curHoSize_ = CalFmapH<Intf>(self, mL1Size);
}

template <class Intf>
static __aicore__ inline void UpdateHoSizeForKernelSplit(Intf* self)
{
    auto& ctx = self->ctx;
    const uint32_t splitWi = ctx.splitWi_;
    const uint32_t splitHk = ctx.splitHkList_[ctx.splitIndex_];
    const uint32_t dilationH = ctx.tiling_->dilationH;
    uint32_t hiCal = (ctx.baseUseM_ + ctx.load3d_.mStartPt + splitWi - 1) / splitWi;
    uint32_t endHoIdx = ctx.curHoIdx_ + (hiCal + (splitHk - 1) * dilationH);
    UpdateCurHoSizeCore<Intf>(self, endHoIdx);
}

template <class Intf>
static __aicore__ inline void UpdateHoIdxForKernelSplit(Intf* self)
{
    auto& ctx = self->ctx;
    const bool padUpEq2 = ctx.tiling_->backpropPadUp == 2;
    const bool hkEq2or4 = ctx.tiling_->hk == 2 || ctx.tiling_->hk == 4;
    if (padUpEq2) {
        if (ctx.rearrangeHIndex_ > 0 && ctx.rearrangeWIndex_ == 0) {
            ++ctx.curHoIdx_;
            UpdateHoSizeForKernelSplit<Intf>(self);
        }
    }

    if (hkEq2or4) {
        return;
    }

    UpdateHoSizeForKernelSplit<Intf>(self);
}

template <class Intf>
static __aicore__ inline void RecalcBaseUseMForKernelSplit(Intf* self)
{
    auto& ctx = self->ctx;
    if (ctx.rearrangeHIndex_ == 0 || ctx.rearrangeWIndex_ > 0) {
        return;
    }

    uint64_t curMIdx = ctx.curMStartIdx_ + ctx.curMIdx_ * ctx.tiling_->baseM;
    if (curMIdx > ctx.subKernelM_) {
        ctx.needComputeFlag_ = false;
        ctx.curHoSize_ = 0;
    } else if (curMIdx + ctx.baseUseM_ > ctx.subKernelM_) {
        ctx.baseUseM_ = ctx.subKernelM_ - curMIdx;
        ctx.mmad_.m = ((ctx.baseUseM_ + BLOCK_CUBE - 1) >> 4) << 4;
    }
}

template <class Intf>
static __aicore__ inline bool IterateForKernelSplit(Intf* self)
{
    auto& ctx = self->ctx;
    auto* t = ctx.tiling_;
    const uint32_t strideW = t->strideW;
    const uint32_t strideH = t->strideH;
    bool res = true;
    if (++ctx.splitWIndex_ >= strideW) {
        ctx.splitWIndex_ = 0;
    }
    if (++ctx.rearrangeWIndex_ >= strideW) {
        ctx.rearrangeWIndex_ = 0;
        if (++ctx.splitHIndex_ >= strideH) {
            ctx.splitHIndex_ = 0;
        }
        if (++ctx.rearrangeHIndex_ >= strideH) {
            ctx.rearrangeHIndex_ = 0;
            res = false;
        }
    }

    const uint32_t splitIndex = ctx.splitHIndex_ * strideW + ctx.splitWIndex_;
    ctx.splitIndex_ = splitIndex;
    RecalcBaseUseMForKernelSplit<Intf>(self);
    UpdateHoIdxForKernelSplit<Intf>(self);
    RecalcStepForKernelSplit<Intf>(self);

    const uint32_t splitHkWkC0 = ctx.splitHkWkC0List_[splitIndex];
    const uint32_t baseK = t->baseK;
    uint32_t tmpSingleCoreK = t->group == 1 ? t->cout1 * splitHkWkC0 : t->cout1G * splitHkWkC0;
    uint64_t kIter = (tmpSingleCoreK + baseK - 1) / baseK;
    ctx.kIter_ = kIter;
    ctx.tailK_ = tmpSingleCoreK - (kIter - 1) * baseK;
    const uint64_t curStepKa = ctx.curStepKa_;
    const uint64_t curStepKb = ctx.curStepKb_;
    ctx.kIterStepKaTail = ((kIter + curStepKa - 1) / curStepKa - 1) * curStepKa;
    ctx.kIterStepKbTail = ((kIter + curStepKb - 1) / curStepKb - 1) * curStepKb;
    ctx.stepKaTail = kIter - ctx.kIterStepKaTail;
    ctx.stepKbTail = kIter - ctx.kIterStepKbTail;

    const uint32_t splitWk = ctx.splitWkList_[splitIndex];
    const uint32_t splitHk = ctx.splitHkList_[splitIndex];
    ctx.load3d_.filterW = splitWk;
    ctx.load3d_.filterH = splitHk;
    ctx.load3d_.filterSizeW = (splitWk >> 8) & 255;
    ctx.load3d_.filterSizeH = (splitHk >> 8) & 255;

    return res;
}

template <class Intf>
struct SetKernelSplitParams {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint32_t kSCoutFullLoad, uint32_t kSUseWorkSpace)
    {
        self->ctx.kSCoutFullLoad_ = kSCoutFullLoad;
        self->ctx.kSUseWorkSpace_ = kSUseWorkSpace;
    }
};

template <class Intf>
struct SetSingleShapeParams {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint32_t curSplitHk, int32_t curBackpropPadUp)
    {
        auto& ctx = self->ctx;
        const uint32_t splitIndex = ctx.splitIndex_;
        ctx.curBackPropPadUp_ = curBackpropPadUp;
        ctx.splitHkList_[splitIndex] = curSplitHk;
        const uint32_t splitWk = ctx.splitWkList_[splitIndex];
        const uint32_t splitHkWk = curSplitHk * splitWk;
        ctx.splitHkWkList_[splitIndex] = splitHkWk;
        ctx.splitHkWkC0List_[splitIndex] = splitHkWk * ctx.tiling_->c0;
        RecalcStepForKernelSplit<Intf>(self);

        ctx.load3d_.filterW = splitWk;
        ctx.load3d_.filterH = curSplitHk;
        ctx.load3d_.filterSizeW = (splitWk >> 8) & 255;
        ctx.load3d_.filterSizeH = (curSplitHk >> 8) & 255;
    }
};

template <class Intf>
struct FreeB1Tensor {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self)
    {
        // 整轮计算都未加载B1Tensor就不需要重复释放
        if (self->ctx.isLoadB1_ && !self->ctx.isFreeB1_) {
            return;
        }
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
            if (self->ctx.isB1FullLoadFlag_ && self->ctx.tiling_->dk == 1) {
                self->ctx.isLoadB1_ = true;
                self->ctx.isFreeB1_ = false;
                self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
            }
        } else if (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
            // c04场景和group>1（包括enlarge>1）场景不支持calRound间不释放B矩阵
            if (self->ctx.isB1FullLoadFlag_ && self->ctx.tiling_->dk == 1 && !Intf::conv3dConfig.enableC04Flag &&
                self->ctx.enableFullLoad_ && self->ctx.tiling_->group == 1) {
                self->ctx.isLoadB1_ = true;
                self->ctx.isFreeB1_ = false;
                self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
            }
        }
    }
};

template <class Intf>
__aicore__ inline void CrossCoreCSeitVForKS(Intf* self)
{
#ifndef __CCE_KT_TEST__
    if (self->ctx.needComputeFlag_) {
        if (self->ctx.kSUseWorkSpace_) {
            CvCrossCoreSet<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
        } else {
            CvCrossCoreSet<Intf, PIPE_FIX, PIPE_V>(self, FLAG_MTE2_VEC_ID);
        }
    }
#endif
}

template <class Intf>
__aicore__ inline void CrossCoreCWaitVForKS(Intf* self)
{
#ifndef __CCE_KT_TEST__
    if (self->ctx.needComputeFlag_) {
        CvCrossCoreWait<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
    }
#endif
}

template <class Intf>
__aicore__ inline void CrossCoreVSeitCForKS(Intf* self)
{
#ifndef __CCE_KT_TEST__
    if (self->ctx.needComputeFlag_) {
        CvCrossCoreSet<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
    }
#endif
}

template <class Intf>
__aicore__ inline void CrossCoreVWaitCForKS(Intf* self)
{
#ifndef __CCE_KT_TEST__
    if (self->ctx.needComputeFlag_) {
        if (self->ctx.kSUseWorkSpace_) {
            CvCrossCoreWait<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
        } else {
            CvCrossCoreWait<Intf, PIPE_FIX, PIPE_V>(self, FLAG_MTE2_VEC_ID);
        }
    }
#endif
}

template <class Intf, bool sync>
struct IterateAllForKernelSplit {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output, uint8_t enAtomic)
    {
        auto& ctx = self->ctx;
        const bool isKernel1x1 = (ctx.tiling_->wk == 1 && ctx.tiling_->hk == 1);
        const uint32_t lastRearrangeW = ctx.tiling_->strideW - 1;
        const bool hasBias = ctx.hasBias_;
        while (self->template Iterate<sync>(false, hasBias)) {
            const uint32_t rearrangeWIndex = ctx.rearrangeWIndex_;
            if (unlikely(isKernel1x1 && ctx.rearrangeHIndex_ != 0)) {
                continue;
            }
            if ASCEND_IS_AIC_SCALAR {
                if (rearrangeWIndex == 0) {
                    CrossCoreCWaitVForKS<Intf>(self);
                }
                if (!isKernel1x1 || rearrangeWIndex == 0) {
                    self->template GetTensorC<sync>(output, enAtomic);
                }
                if (rearrangeWIndex == lastRearrangeW) {
                    CrossCoreCSeitVForKS<Intf>(self);
                }
            }
            if ASCEND_IS_AIV_SCALAR {
                if (GetSubBlockIdx() != 0) {
                    continue;
                }
                if (rearrangeWIndex == lastRearrangeW) {
                    CrossCoreVWaitCForKS<Intf>(self);
                    if (ctx.needComputeFlag_) {
                        self->template VecPostProcess<sync>(output, enAtomic);
                    }
                    CrossCoreVSeitCForKS<Intf>(self);
                }
            }
        }
    }
};
} // namespace Convolution3DBackpropFunc
#endif