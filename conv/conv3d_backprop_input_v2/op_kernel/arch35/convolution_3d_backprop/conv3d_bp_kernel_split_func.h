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

// ========== 预计算缓存函数 ==========

template <class Intf>
static __aicore__ inline void PrecomputeSubKernelParams(Intf* self)
{
    auto* tiling = self->ctx.tiling_;
    auto* cache = self->ctx.subKernelCache_;

    for (uint32_t i = 0; i < SUB_KERNEL_NUM; i++) {
        uint32_t splitHkWkC0 = self->ctx.splitHkWkC0List_[i];

        uint64_t tmpSingleCoreK = tiling->group == 1 ? static_cast<uint64_t>(tiling->cout1) * splitHkWkC0 :
                                                       static_cast<uint64_t>(tiling->cout1G) * splitHkWkC0;

        cache[i].kIter = DivCeil(tmpSingleCoreK, tiling->baseK);
        cache[i].tailK = tmpSingleCoreK - (cache[i].kIter - 1) * tiling->baseK;
    }
}

// ========== Init函数（只添加预计算调用） ==========

template <class Intf>
static __aicore__ inline void InitParamsForKernelSplitHW(Intf* self)
{
#ifdef __CCE_KT_TEST__
    ascendc_assert((self->ctx.tiling_->hk == self->ctx.tiling_->strideH), "kernelH should be EQ strideH");
    ascendc_assert((self->ctx.tiling_->wk == self->ctx.tiling_->strideW), "kernelW should be EQ strideW");
#endif
    self->ctx.splitWStartIndex_ = self->ctx.tiling_->padLeft % self->ctx.tiling_->strideW;
    self->ctx.splitHStartIndex_ = self->ctx.tiling_->padUp % self->ctx.tiling_->strideH;
    self->ctx.splitIndex_ = self->ctx.splitHStartIndex_ * self->ctx.tiling_->strideW + self->ctx.splitWStartIndex_;

    // 0,1,2,3 sub kernel index,
    // kernel4*4：4个子kernel均为2*2；kernel3*3：2*2,2*1,1*2,1*1；kernel2*2：4个子kernel均为1*1
    self->ctx.splitWkList_[0] = DivCeil(self->ctx.tiling_->wk, self->ctx.tiling_->strideW);
    self->ctx.splitWkList_[1] = self->ctx.tiling_->wk - self->ctx.splitWkList_[0];
    self->ctx.splitWkList_[2] = self->ctx.splitWkList_[0];
    self->ctx.splitWkList_[3] = self->ctx.splitWkList_[1];
    self->ctx.splitHkList_[0] = DivCeil(self->ctx.tiling_->hk, self->ctx.tiling_->strideH);
    self->ctx.splitHkList_[1] = self->ctx.splitHkList_[0];
    self->ctx.splitHkList_[2] = self->ctx.tiling_->hk - self->ctx.splitHkList_[0];
    self->ctx.splitHkList_[3] = self->ctx.splitHkList_[2];

    for (uint32_t i = 0; i < SUB_KERNEL_NUM; i++) {
        self->ctx.splitHkWkList_[i] = self->ctx.splitWkList_[i] * self->ctx.splitHkList_[i];
        self->ctx.splitHkWkC0List_[i] = self->ctx.splitHkWkList_[i] * self->ctx.tiling_->c0;
    }

    self->ctx.splitWi_ = DivCeil(self->ctx.tiling_->wi, self->ctx.tiling_->strideW);
    // hi不对齐strideh时，subkernel Msize 比 first msize hi少1
    self->ctx.subKernelM_ =
        static_cast<uint64_t>(self->ctx.tiling_->hi) / self->ctx.tiling_->strideH * self->ctx.splitWi_;

    uint32_t alignedCout = AlignUpC0<Intf>(self, self->ctx.tiling_->singleCoreCout);
    if (self->ctx.kSCoutFullLoad_) {
        self->ctx.channelSize_ = alignedCout;
    } else {
        uint32_t curChannelSize = (self->ctx.curStepKa_ * self->ctx.tiling_->baseK) / self->ctx.splitHkWkList_[0];
        self->ctx.channelSize_ = curChannelSize > alignedCout ? alignedCout : curChannelSize;
    }
    self->ctx.coutChannelSize_ = self->ctx.curStepKb_ * self->ctx.tiling_->baseK / self->ctx.splitHkWkList_[0];
    self->ctx.curHoSize_ = CalFmapHForKernelSplit(self, self->ctx.tiling_->baseM);

    // 预计算缓存
    PrecomputeSubKernelParams<Intf>(self);

    CalcSubKernelPadListForKernelSplit<Intf>(self);
}

template <class Intf>
static __aicore__ inline void InitParamsForKernelSplitH(Intf* self)
{
    self->ctx.splitIndex_ = 0;
    self->ctx.splitWi_ = self->ctx.tiling_->wi;
    self->ctx.splitWkList_[0] = self->ctx.tiling_->wk;
    self->ctx.splitHkList_[0] = DivCeil(self->ctx.tiling_->hk, self->ctx.tiling_->strideH);
    self->ctx.splitHkWkList_[0] = self->ctx.splitHkList_[0] * self->ctx.tiling_->wk;
    uint32_t curChannelSize = self->ctx.curStepKa_ * self->ctx.tiling_->baseK / self->ctx.splitHkWkList_[0];
    uint32_t alignedCout = AlignUpC0<Intf>(self, self->ctx.tiling_->singleCoreCout);
    self->ctx.channelSize_ = curChannelSize > alignedCout ? alignedCout : curChannelSize;
    self->ctx.coutChannelSize_ = self->ctx.curStepKb_ * self->ctx.tiling_->baseK / self->ctx.splitHkWkList_[0];
    uint32_t mL1Size = self->ctx.tiling_->baseM;
    mL1Size = mL1Size > self->ctx.tiling_->singleCoreM ? self->ctx.tiling_->singleCoreM : mL1Size;
    self->ctx.curHoSize_ = CalFmapH<Intf>(self, mL1Size);
}

template <class Intf>
static __aicore__ inline void UpdateHoSizeForKernelSplit(Intf* self)
{
    // hoidx和 baseUseM或子kernel发生变化，需要重新计算 curHoSize
    uint32_t hiCal = DivCeil(self->ctx.baseUseM_ + self->ctx.load3d_.mStartPt, self->ctx.splitWi_);
    uint32_t endHoIdx = self->ctx.curHoIdx_ +
                        (hiCal + (self->ctx.splitHkList_[self->ctx.splitIndex_] - 1) * self->ctx.tiling_->dilationH);
    UpdateCurHoSizeCore<Intf>(self, endHoIdx);
}

template <class Intf>
static __aicore__ inline void UpdateHoIdxForKernelSplit(Intf* self)
{
    if (self->ctx.tiling_->backpropPadUp == 2) {
        if (self->ctx.rearrangeHIndex_ > 0 && self->ctx.rearrangeWIndex_ == 0) {
            ++self->ctx.curHoIdx_;
            UpdateHoSizeForKernelSplit<Intf>(self);
        }
    }

    if (self->ctx.tiling_->hk == 2 || self->ctx.tiling_->hk == 4) {
        return;
    }

    UpdateHoSizeForKernelSplit<Intf>(self);
}

template <class Intf>
static __aicore__ inline void RecalcBaseUseMForKernelSplit(Intf* self)
{
    if (self->ctx.rearrangeHIndex_ == 0 || self->ctx.rearrangeWIndex_ > 0) {
        return;
    }

    uint64_t curMIdx = self->ctx.curMStartIdx_ + self->ctx.curMIdx_ * self->ctx.tiling_->baseM;
    if (curMIdx > self->ctx.subKernelM_) {
        self->ctx.needComputeFlag_ = false;
        self->ctx.curHoSize_ = 0;
    } else if (curMIdx + self->ctx.baseUseM_ > self->ctx.subKernelM_) {
        self->ctx.baseUseM_ = self->ctx.subKernelM_ - curMIdx;
        self->ctx.mmad_.m = ((self->ctx.baseUseM_ + BLOCK_CUBE - 1) >> 4) << 4;
    }
}

template <class Intf>
static __aicore__ inline void RecalcStepForKernelSplit(Intf* self)
{
    // 保持原逻辑不变
    uint32_t splitHkWk = self->ctx.splitHkWkList_[self->ctx.splitIndex_];
    self->ctx.curStepKa_ = DivCeil(static_cast<uint64_t>(self->ctx.channelSize_) * splitHkWk, self->ctx.tiling_->baseK);
    uint32_t stepKb = DivCeil(static_cast<uint64_t>(self->ctx.coutChannelSize_) * splitHkWk, self->ctx.tiling_->baseK);
    if (self->ctx.tiling_->stepKb % stepKb == 0) {
        self->ctx.curStepKb_ = self->ctx.tiling_->stepKb;
    } else {
        self->ctx.curStepKb_ = stepKb;
    }
}

// ========== 热路径：只替换DivCeil为缓存读取 ==========

template <class Intf>
static __aicore__ inline bool IterateForKernelSplit(Intf* self)
{
    bool res = true;
    if (++self->ctx.splitWIndex_ >= self->ctx.tiling_->strideW) {
        self->ctx.splitWIndex_ = 0;
    }
    if (++self->ctx.rearrangeWIndex_ >= self->ctx.tiling_->strideW) {
        self->ctx.rearrangeWIndex_ = 0;
        if (++self->ctx.splitHIndex_ >= self->ctx.tiling_->strideH) {
            self->ctx.splitHIndex_ = 0;
        }
        if (++self->ctx.rearrangeHIndex_ >= self->ctx.tiling_->strideH) {
            self->ctx.rearrangeHIndex_ = 0;
            res = false;
        }
    }

    // 切换子kernel的时候刷新不同子kernel的参数
    self->ctx.splitIndex_ = self->ctx.splitHIndex_ * self->ctx.tiling_->strideW + self->ctx.splitWIndex_;
    RecalcBaseUseMForKernelSplit<Intf>(self);
    UpdateHoIdxForKernelSplit<Intf>(self);
    RecalcStepForKernelSplit<Intf>(self);

    // 唯一的优化：从缓存读取kIter和tailK
    self->ctx.kIter_ = self->ctx.subKernelCache_[self->ctx.splitIndex_].kIter;
    self->ctx.tailK_ = self->ctx.subKernelCache_[self->ctx.splitIndex_].tailK;

    // 保持原有逻辑
    self->ctx.kIterStepKaTail = (DivCeil(self->ctx.kIter_, self->ctx.curStepKa_) - 1) * self->ctx.curStepKa_;
    self->ctx.kIterStepKbTail = (DivCeil(self->ctx.kIter_, self->ctx.curStepKb_) - 1) * self->ctx.curStepKb_;
    self->ctx.stepKaTail = self->ctx.kIter_ - self->ctx.kIterStepKaTail;
    self->ctx.stepKbTail = self->ctx.kIter_ - self->ctx.kIterStepKbTail;
    self->ctx.load3d_.filterW = self->ctx.splitWkList_[self->ctx.splitIndex_];
    self->ctx.load3d_.filterH = self->ctx.splitHkList_[self->ctx.splitIndex_];
    self->ctx.load3d_.filterSizeW = (self->ctx.splitWkList_[self->ctx.splitIndex_] >> 8) & 255;
    self->ctx.load3d_.filterSizeH = (self->ctx.splitHkList_[self->ctx.splitIndex_] >> 8) & 255;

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
        self->ctx.curBackPropPadUp_ = curBackpropPadUp;
        self->ctx.splitHkList_[self->ctx.splitIndex_] = curSplitHk;
        self->ctx.splitHkWkList_[self->ctx.splitIndex_] =
            self->ctx.splitHkList_[self->ctx.splitIndex_] * self->ctx.splitWkList_[self->ctx.splitIndex_];
        self->ctx.splitHkWkC0List_[self->ctx.splitIndex_] =
            self->ctx.splitHkWkList_[self->ctx.splitIndex_] * self->ctx.tiling_->c0;
        RecalcStepForKernelSplit<Intf>(self);

        self->ctx.load3d_.filterW = self->ctx.splitWkList_[self->ctx.splitIndex_];
        self->ctx.load3d_.filterH = self->ctx.splitHkList_[self->ctx.splitIndex_];
        self->ctx.load3d_.filterSizeW = (self->ctx.splitWkList_[self->ctx.splitIndex_] >> 8) & 255;
        self->ctx.load3d_.filterSizeH = (self->ctx.splitHkList_[self->ctx.splitIndex_] >> 8) & 255;

        // 更新缓存
        uint32_t splitHkWkC0 = self->ctx.splitHkWkC0List_[self->ctx.splitIndex_];
        uint64_t tmpSingleCoreK = self->ctx.tiling_->group == 1 ?
                                      static_cast<uint64_t>(self->ctx.tiling_->cout1) * splitHkWkC0 :
                                      static_cast<uint64_t>(self->ctx.tiling_->cout1G) * splitHkWkC0;
        self->ctx.subKernelCache_[self->ctx.splitIndex_].kIter = DivCeil(tmpSingleCoreK, self->ctx.tiling_->baseK);
        self->ctx.subKernelCache_[self->ctx.splitIndex_].tailK =
            tmpSingleCoreK - (self->ctx.subKernelCache_[self->ctx.splitIndex_].kIter - 1) * self->ctx.tiling_->baseK;
    }
};

template <class Intf>
struct FreeB1Tensor {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self)
    {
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
        while (self->template Iterate<sync>()) {
            if (unlikely(self->ctx.tiling_->wk == 1 && self->ctx.tiling_->hk == 1 && self->ctx.rearrangeHIndex_ != 0)) {
                continue;
            }
            if ASCEND_IS_AIC_SCALAR {
                if (self->ctx.rearrangeWIndex_ == 0) {
                    CrossCoreCWaitVForKS<Intf>(self);
                }
                if (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1 || self->ctx.rearrangeWIndex_ == 0) {
                    self->template GetTensorC<sync>(output, enAtomic);
                }
                if (self->ctx.rearrangeWIndex_ == self->ctx.tiling_->strideW - 1) {
                    CrossCoreCSeitVForKS<Intf>(self);
                }
            }
            if ASCEND_IS_AIV_SCALAR {
                if (GetSubBlockIdx() != 0) {
                    continue;
                }
                if (self->ctx.rearrangeWIndex_ == self->ctx.tiling_->strideW - 1) {
                    CrossCoreVWaitCForKS<Intf>(self);
                    if (self->ctx.needComputeFlag_) {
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