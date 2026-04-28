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

constexpr uint32_t SUB_KERNEL_MAX = 4;
constexpr uint32_t BLOCK_CUBE = 16;

// ========== 快速计算函数 ==========

// 移位替代除法（NPU上除法20-50周期，移位1周期）
template <uint32_t BASE_K>
static __aicore__ inline uint32_t FastDivCeilByPowerOf2(uint64_t a)
{
    if constexpr (BASE_K == 256) {
        return (a + 255ULL) >> 8;
    } else if constexpr (BASE_K == 128) {
        return (a + 127ULL) >> 7;
    } else if constexpr (BASE_K == 64) {
        return (a + 63ULL) >> 6;
    } else if constexpr (BASE_K == 32) {
        return (a + 31ULL) >> 5;
    } else if constexpr (BASE_K == 16) {
        return (a + 15ULL) >> 4;
    } else {
        return (a + BASE_K - 1) / BASE_K;
    }
}

// 通用快速DivCeil（用于baseK不是常量时的预计算）
static __aicore__ inline uint64_t FastDivCeil64(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b;
}

static __aicore__ inline uint32_t FastDivCeil32(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

// ========== 预计算函数：Init阶段一次性计算所有子kernel参数 ==========

// 预计算版本的CalFmapHForKernelSplit
static __aicore__ inline uint32_t CalFmapHForKernelSplitPrecompute(uint32_t splitWi, uint32_t mL1Size, uint32_t hk, uint32_t dilationH)
{
    uint32_t hiCal;
    constexpr uint32_t fMapHNum = 2;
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
static __aicore__ inline void PrecomputeAllSubKernelParams(Intf* self)
{
    auto* tiling = self->ctx.tiling_;
    auto* cache = self->ctx.subKernelCache_;
    auto* gCache = &self->ctx.globalCache_;

    // 1. 缓存全局参数（避免后续tiling间接访问）
    gCache->strideW = tiling->strideW;
    gCache->strideH = tiling->strideH;
    gCache->baseK = tiling->baseK;
    gCache->baseM = tiling->baseM;
    gCache->cout1 = tiling->cout1;
    gCache->cout1G = tiling->cout1G;
    gCache->c0 = tiling->c0;
    gCache->group = tiling->group;
    gCache->backpropPadUp = tiling->backpropPadUp;
    gCache->hk = tiling->hk;
    gCache->wk = tiling->wk;
    gCache->dilationH = tiling->dilationH;
    gCache->subKernelM = self->ctx.subKernelM_;
    gCache->splitWi = self->ctx.splitWi_;
    gCache->channelSize = self->ctx.channelSize_;
    gCache->coutChannelSize = self->ctx.coutChannelSize_;
    gCache->stepKb = tiling->stepKb;

    // 2. 计算4个子kernel尺寸
    uint32_t strideW = gCache->strideW;
    uint32_t strideH = gCache->strideH;
    uint32_t wk = gCache->wk;
    uint32_t hk = gCache->hk;

    uint32_t splitWk0 = FastDivCeil32(wk, strideW);
    uint32_t splitWk1 = wk - splitWk0;
    uint32_t splitHk0 = FastDivCeil32(hk, strideH);
    uint32_t splitHk2 = hk - splitHk0;

    // 子kernel尺寸：索引 = hIdx * strideW + wIdx
    uint32_t splitHkArr[4] = {splitHk0, splitHk0, splitHk2, splitHk2};
    uint32_t splitWkArr[4] = {splitWk0, splitWk1, splitWk0, splitWk1};

    // 3. 为每个子kernel预计算所有参数
    uint32_t cout1 = gCache->cout1;
    uint32_t cout1G = gCache->cout1G;
    uint32_t group = gCache->group;
    uint32_t baseK = gCache->baseK;
    uint32_t c0 = gCache->c0;
    uint32_t channelSize = gCache->channelSize;
    uint32_t coutChannelSize = gCache->coutChannelSize;
    uint32_t stepKb = gCache->stepKb;
    uint32_t dilationH = gCache->dilationH;
    uint32_t splitWi = gCache->splitWi;
    uint32_t baseM = gCache->baseM;
    uint32_t backpropPadUp = gCache->backpropPadUp;

    for (uint32_t i = 0; i < SUB_KERNEL_MAX; i++) {
        uint32_t splitHk = splitHkArr[i];
        uint32_t splitWk = splitWkArr[i];
        uint32_t splitHkWk = splitHk * splitWk;
        uint32_t splitHkWkC0 = splitHkWk * c0;

        // K方向迭代参数（最关键的热路径参数）
        // 注意：group判断在预计算时就确定
        uint64_t tmpSingleCoreK =
            (group == 1) ? static_cast<uint64_t>(cout1) * splitHkWkC0 : static_cast<uint64_t>(cout1G) * splitHkWkC0;

        uint32_t kIter = FastDivCeil64(tmpSingleCoreK, baseK);
        uint32_t tailK = tmpSingleCoreK - (kIter - 1) * baseK;

        // stepKa/stepKb计算
        uint32_t stepKa = FastDivCeil64(static_cast<uint64_t>(channelSize) * splitHkWk, baseK);
        uint32_t stepKbCalc = FastDivCeil64(static_cast<uint64_t>(coutChannelSize) * splitHkWk, baseK);

        // 复用原始stepKb（如果可整除）
        if (stepKb % stepKbCalc == 0) {
            stepKbCalc = stepKb;
        }

        // 尾块迭代参数
        uint32_t kIterStepKaTail = (FastDivCeil32(kIter, stepKa) - 1) * stepKa;
        uint32_t kIterStepKbTail = (FastDivCeil32(kIter, stepKbCalc) - 1) * stepKbCalc;
        uint32_t stepKaTail = kIter - kIterStepKaTail;
        uint32_t stepKbTail = kIter - kIterStepKbTail;

        // 写入缓存（紧凑布局）
        cache[i].stepKa = stepKa;
        cache[i].stepKb = stepKbCalc;
        cache[i].kIter = kIter;
        cache[i].tailK = tailK;
        cache[i].kIterStepKaTail = kIterStepKaTail;
        cache[i].kIterStepKbTail = kIterStepKbTail;
        cache[i].stepKaTail = stepKaTail;
        cache[i].stepKbTail = stepKbTail;
        cache[i].splitHkWk = splitHkWk;
        cache[i].splitHkWkC0 = splitHkWkC0;
        cache[i].filterW = splitWk;
        cache[i].filterH = splitHk;
        cache[i].curHoSize = CalFmapHForKernelSplitPrecompute(splitWi, baseM, splitHk, dilationH);
        cache[i].hoIdxDelta = (backpropPadUp == 2 && i >= 2) ? 1 : 0;
        cache[i].filterSizeW = (splitWk >> 8) & 255;
        cache[i].filterSizeH = (splitHk >> 8) & 255;
    }

    // 设置当前缓存指针
    self->ctx.curCachePtr_ = &cache[self->ctx.splitIndex_];
}

// ========== 极致优化热路径：IterateForKernelSplit ==========

template <class Intf>
__attribute__((always_inline)) static __aicore__ inline bool IterateForKernelSplitOptimized(Intf *self)
{
    // 1. 从全局缓存读取（1次内存访问）
    auto* gCache = &self->ctx.globalCache_;
    uint32_t strideW = gCache->strideW;
    uint32_t strideH = gCache->strideH;
    uint32_t backpropPadUp = gCache->backpropPadUp;
    uint32_t hk = gCache->hk;
    uint64_t subKernelM = gCache->subKernelM;
    uint32_t baseM = gCache->baseM;

    // 2. 紧凑索引递增（位操作，无分支）
    uint32_t splitWIdx = self->ctx.splitWIndex_ + 1;
    uint32_t splitWWrap = (splitWIdx >= strideW);
    splitWIdx = splitWWrap ? 0 : splitWIdx;

    uint32_t rearrangeWIdx = self->ctx.rearrangeWIndex_ + 1;
    uint32_t rearrangeWWrap = (rearrangeWIdx >= strideW);
    rearrangeWIdx = rearrangeWWrap ? 0 : rearrangeWIdx;

    uint32_t splitHIdx = self->ctx.splitHIndex_;
    uint32_t rearrangeHIdx = self->ctx.rearrangeHIndex_;
    bool hasMore = true;

    if (rearrangeWWrap) {
        splitHIdx++;
        uint32_t splitHWrap = (splitHIdx >= strideH);
        splitHIdx = splitHWrap ? 0 : splitHIdx;

        rearrangeHIdx++;
        uint32_t rearrangeHWrap = (rearrangeHIdx >= strideH);
        rearrangeHIdx = rearrangeHWrap ? 0 : rearrangeHIdx;
        hasMore = !rearrangeHWrap;
    }

    // 3. 写回索引
    self->ctx.splitWIndex_ = splitWIdx;
    self->ctx.rearrangeWIndex_ = rearrangeWIdx;
    self->ctx.splitHIndex_ = splitHIdx;
    self->ctx.rearrangeHIndex_ = rearrangeHIdx;

    // 4. 计算splitIndex（一步乘法）
    uint32_t splitIndex = splitHIdx * strideW + splitWIdx;
    self->ctx.splitIndex_ = splitIndex;

    // 5. 指针直访缓存（关键优化：从数组索引变为指针）
    auto* curCache = &self->ctx.subKernelCache_[splitIndex];
    self->ctx.curCachePtr_ = curCache;

    // 6. 批量更新参数（直接从缓存读取，无除法）
    self->ctx.curStepKa_ = curCache->stepKa;
    self->ctx.curStepKb_ = curCache->stepKb;
    self->ctx.kIter_ = curCache->kIter;
    self->ctx.tailK_ = curCache->tailK;
    self->ctx.kIterStepKaTail = curCache->kIterStepKaTail;
    self->ctx.kIterStepKbTail = curCache->kIterStepKbTail;
    self->ctx.stepKaTail = curCache->stepKaTail;
    self->ctx.stepKbTail = curCache->stepKbTail;

    // 7. load3d参数（直接赋值）
    self->ctx.load3d_.filterW = curCache->filterW;
    self->ctx.load3d_.filterH = curCache->filterH;
    self->ctx.load3d_.filterSizeW = curCache->filterSizeW;
    self->ctx.load3d_.filterSizeH = curCache->filterSizeH;

    // 8. HoIdx处理（位操作替代分支）
    uint32_t needHoAdj = (backpropPadUp == 2) && (rearrangeHIdx > 0) && (rearrangeWIdx == 0);
    self->ctx.curHoIdx_ += needHoAdj;

    // 9. RecalcBaseUseM（紧凑内联）
    uint32_t needRecalcM = (rearrangeHIdx == 1) && (rearrangeWIdx == 0) && (hk != 2) && (hk != 4);
    if (needRecalcM) {
        uint64_t curMIdx = self->ctx.curMStartIdx_ + self->ctx.curMIdx_ * baseM;
        if (curMIdx > subKernelM) {
            self->ctx.needComputeFlag_ = false;
            self->ctx.curHoSize_ = 0;
        } else if (curMIdx + self->ctx.baseUseM_ > subKernelM) {
            self->ctx.baseUseM_ = subKernelM - curMIdx;
            self->ctx.mmad_.m = (self->ctx.baseUseM_ + BLOCK_CUBE - 1) & ~(BLOCK_CUBE - 1);
        }
    }

    // 10. HoIdx/HoSize更新（紧凑逻辑）
    if (backpropPadUp == 2 && needHoAdj) {
        uint32_t hiCal = FastDivCeil32(self->ctx.baseUseM_ + self->ctx.load3d_.mStartPt, gCache->splitWi);
        uint32_t endHoIdx = self->ctx.curHoIdx_ + hiCal + (curCache->filterH - 1) * gCache->dilationH;
        UpdateCurHoSizeCore<Intf>(self, endHoIdx);
    }

    if (hk != 2 && hk != 4) {
        uint32_t hiCal = FastDivCeil32(self->ctx.baseUseM_ + self->ctx.load3d_.mStartPt, gCache->splitWi);
        uint32_t endHoIdx = self->ctx.curHoIdx_ + hiCal + (curCache->filterH - 1) * gCache->dilationH;
        UpdateCurHoSizeCore<Intf>(self, endHoIdx);
    }

    // 11. curHoSize直接从缓存读取
    self->ctx.curHoSize_ = curCache->curHoSize;

    return hasMore;
}

// ========== 优化版Init函数 ==========

template <class Intf>
static __aicore__ inline void InitParamsForKernelSplitHWOptimized(Intf *self)
{
    auto* tiling = self->ctx.tiling_;

#ifdef __CCE_KT_TEST__
    ascendc_assert((tiling->hk == tiling->strideH), "kernelH should be EQ strideH");
    ascendc_assert((tiling->wk == tiling->strideW), "kernelW should be EQ strideW");
#endif

    self->ctx.splitWStartIndex_ = tiling->padLeft % tiling->strideW;
    self->ctx.splitHStartIndex_ = tiling->padUp % tiling->strideH;
    self->ctx.splitIndex_ = self->ctx.splitHStartIndex_ * tiling->strideW + self->ctx.splitWStartIndex_;

    // 计算子kernel尺寸
    self->ctx.splitWkList_[0] = FastDivCeil32(tiling->wk, tiling->strideW);
    self->ctx.splitWkList_[1] = tiling->wk - self->ctx.splitWkList_[0];
    self->ctx.splitWkList_[2] = self->ctx.splitWkList_[0];
    self->ctx.splitWkList_[3] = self->ctx.splitWkList_[1];
    self->ctx.splitHkList_[0] = FastDivCeil32(tiling->hk, tiling->strideH);
    self->ctx.splitHkList_[1] = self->ctx.splitHkList_[0];
    self->ctx.splitHkList_[2] = tiling->hk - self->ctx.splitHkList_[0];
    self->ctx.splitHkList_[3] = self->ctx.splitHkList_[2];

    for (uint32_t i = 0; i < SUB_KERNEL_NUM; i++) {
        self->ctx.splitHkWkList_[i] = self->ctx.splitWkList_[i] * self->ctx.splitHkList_[i];
        self->ctx.splitHkWkC0List_[i] = self->ctx.splitHkWkList_[i] * tiling->c0;
    }

    self->ctx.splitWi_ = FastDivCeil32(tiling->wi, tiling->strideW);
    self->ctx.subKernelM_ = (tiling->hi / tiling->strideH) * self->ctx.splitWi_;

    uint32_t alignedCout = ((tiling->singleCoreCout + tiling->c0 - 1) / tiling->c0) * tiling->c0;
    if (self->ctx.kSCoutFullLoad_) {
        self->ctx.channelSize_ = alignedCout;
    } else {
        uint32_t splitHkWk0 = self->ctx.splitHkWkList_[0];
        uint32_t curChannelSize = (self->ctx.curStepKa_ * tiling->baseK) / splitHkWk0;
        self->ctx.channelSize_ = (curChannelSize > alignedCout) ? alignedCout : curChannelSize;
    }
    self->ctx.coutChannelSize_ = self->ctx.curStepKb_ * tiling->baseK / self->ctx.splitHkWkList_[0];
    self->ctx.curHoSize_ = CalFmapHForKernelSplitPrecompute(
        self->ctx.splitWi_, tiling->baseM, self->ctx.splitHkList_[self->ctx.splitIndex_], tiling->dilationH);

    // 关键：调用预计算
    PrecomputeAllSubKernelParams<Intf>(self);

    CalcSubKernelPadListForKernelSplit<Intf>(self);
}

// ========== 优化版RecalcStep ==========

template <class Intf>
static __aicore__ inline void RecalcStepForKernelSplitOptimized(Intf *self)
{
    auto* curCache = self->ctx.curCachePtr_;
    self->ctx.curStepKa_ = curCache->stepKa;
    self->ctx.curStepKb_ = curCache->stepKb;
}

// ========== IterateAllForKernelSplit 保持原有调用结构 ==========

template <class Intf, bool sync>
struct IterateAllForKernelSplit {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf *self, const GlobalTensor<typename Intf::DstT>& output, uint8_t enAtomic)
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

// ========== 原有辅助函数保留（兼容性） ==========

template <class Intf>
__aicore__ inline uint32_t CalFmapHForKernelSplitInner(Intf *self, uint32_t mL1Size, uint32_t hk)
{
    uint32_t hiCal;
    constexpr uint32_t fMapHNum = 2;
    if (mL1Size % self->ctx.splitWi_ == 0) {
        hiCal = mL1Size / self->ctx.splitWi_;
    } else if (mL1Size > self->ctx.splitWi_) {
        hiCal = mL1Size / self->ctx.splitWi_ + fMapHNum;
    } else {
        hiCal = fMapHNum;
    }
    uint32_t khDilation = (hk - 1) * self->ctx.tiling_->dilationH + 1;
    return (hiCal - 1) + khDilation;
}

template <class Intf>
__aicore__ inline uint32_t CalFmapHForKernelSplit(Intf *self, uint32_t mL1Size)
{
    auto* curCache = self->ctx.curCachePtr_;
    return CalFmapHForKernelSplitInner(self, mL1Size, curCache->filterH);
}

template <class Intf>
__aicore__ inline uint32_t CalFmapHMaxForKernelSplit(Intf* self, uint32_t mL1Size)
{
    return CalFmapHForKernelSplitInner(self, mL1Size, self->ctx.globalCache_.hk);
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
static __aicore__ inline void CalcSubKernelPadListForKernelSplit(Intf *self)
{
    auto* tiling = self->ctx.tiling_;

    // 位操作替代复杂分支
    uint32_t padCond = ((tiling->backpropPadLeft == 0) || (tiling->backpropPadLeft == 2)) ? 1 : 0;
    uint32_t wkCond = ((tiling->wk == 4) || (tiling->wk == 2)) ? 1 : 0;
    uint32_t wiOdd = tiling->wi & 0x1;
    uint32_t flag1 = padCond & wkCond;
    uint32_t flag2 = (tiling->backpropPadLeft == 1) & (tiling->wk == 3);
    uint32_t needPad02 = (flag1 | flag2) & wiOdd;
    uint32_t needPad13 = (~flag1 & ~flag2) & wiOdd & 1;

    self->ctx.subPadLeftList_[0] = CalcSubKernelBackpadBegin(tiling->wk, tiling->strideW, tiling->backpropPadLeft, 0);
    self->ctx.subPadLeftList_[1] = CalcSubKernelBackpadBegin(tiling->wk, tiling->strideW, tiling->backpropPadLeft, 1);
    self->ctx.subPadLeftList_[2] = self->ctx.subPadLeftList_[0];
    self->ctx.subPadLeftList_[3] = self->ctx.subPadLeftList_[1];

    self->ctx.subPadRightList_[0] =
        CalcSubKernelBackpadEnd(tiling->wk, tiling->strideW, tiling->backpropPadRight, 0) + needPad02;
    self->ctx.subPadRightList_[1] =
        CalcSubKernelBackpadEnd(tiling->wk, tiling->strideW, tiling->backpropPadRight, 1) + needPad13;
    self->ctx.subPadRightList_[2] = self->ctx.subPadRightList_[0];
    self->ctx.subPadRightList_[3] = self->ctx.subPadRightList_[1];

    self->ctx.subPadUpList_[0] = CalcSubKernelBackpadBegin(tiling->hk, tiling->strideH, tiling->backpropPadUp, 0);
    self->ctx.subPadUpList_[1] = self->ctx.subPadUpList_[0];
    self->ctx.subPadUpList_[2] = CalcSubKernelBackpadBegin(tiling->hk, tiling->strideH, tiling->backpropPadUp, 1);
    self->ctx.subPadUpList_[3] = self->ctx.subPadUpList_[2];

    self->ctx.subPadDownList_[0] = CalcSubKernelBackpadEnd(tiling->hk, tiling->strideH, tiling->backpropPadDown, 0);
    self->ctx.subPadDownList_[1] = self->ctx.subPadDownList_[0];
    self->ctx.subPadDownList_[2] = CalcSubKernelBackpadEnd(tiling->hk, tiling->strideH, tiling->backpropPadDown, 1);
    self->ctx.subPadDownList_[3] = self->ctx.subPadDownList_[2];
}

template <class Intf>
static __aicore__ inline void InitParamsForKernelSplitH(Intf *self)
{
    self->ctx.splitIndex_ = 0;
    self->ctx.splitWi_ = self->ctx.tiling_->wi;
    self->ctx.splitWkList_[0] = self->ctx.tiling_->wk;
    self->ctx.splitHkList_[0] = FastDivCeil32(self->ctx.tiling_->hk, self->ctx.tiling_->strideH);
    self->ctx.splitHkWkList_[0] = self->ctx.splitHkList_[0] * self->ctx.tiling_->wk;

    uint32_t curChannelSize = self->ctx.curStepKa_ * self->ctx.tiling_->baseK / self->ctx.splitHkWkList_[0];
    uint32_t alignedCout = ((self->ctx.tiling_->singleCoreCout + 15) / 16) * 16;
    self->ctx.channelSize_ = (curChannelSize > alignedCout) ? alignedCout : curChannelSize;
    self->ctx.coutChannelSize_ = self->ctx.curStepKb_ * self->ctx.tiling_->baseK / self->ctx.splitHkWkList_[0];

    uint32_t mL1Size = self->ctx.tiling_->baseM;
    mL1Size = (mL1Size > self->ctx.tiling_->singleCoreM) ? self->ctx.tiling_->singleCoreM : mL1Size;
    self->ctx.curHoSize_ = CalFmapH<Intf>(self, mL1Size);
}

template <class Intf>
static __aicore__ inline void UpdateHoSizeForKernelSplit(Intf *self)
{
    auto* curCache = self->ctx.curCachePtr_;
    auto* gCache = &self->ctx.globalCache_;
    uint32_t hiCal = FastDivCeil32(self->ctx.baseUseM_ + self->ctx.load3d_.mStartPt, gCache->splitWi);
    uint32_t endHoIdx = self->ctx.curHoIdx_ + hiCal + (curCache->filterH - 1) * gCache->dilationH;
    UpdateCurHoSizeCore<Intf>(self, endHoIdx);
}

template <class Intf>
static __aicore__ inline void UpdateHoIdxForKernelSplit(Intf *self)
{
    auto* gCache = &self->ctx.globalCache_;
    uint32_t backpropPadUp = gCache->backpropPadUp;
    uint32_t hk = gCache->hk;

    if (backpropPadUp == 2 && self->ctx.rearrangeHIndex_ > 0 && self->ctx.rearrangeWIndex_ == 0) {
        self->ctx.curHoIdx_++;
        UpdateHoSizeForKernelSplit<Intf>(self);
    }
    if (hk != 2 && hk != 4) {
        UpdateHoSizeForKernelSplit<Intf>(self);
    }
}

template <class Intf>
static __aicore__ inline void RecalcBaseUseMForKernelSplit(Intf *self)
{
    if (self->ctx.rearrangeHIndex_ == 0 || self->ctx.rearrangeWIndex_ > 0) {
        return; // 仅需在rearrangeHIndex_=1, rearrangeWIndex_=0时进入
    }
    auto* gCache = &self->ctx.globalCache_;
    uint64_t curMIdx = self->ctx.curMStartIdx_ + self->ctx.curMIdx_ * gCache->baseM;
    if (curMIdx > gCache->subKernelM) {
        self->ctx.needComputeFlag_ = false;
        self->ctx.curHoSize_ = 0;
    } else if (curMIdx + self->ctx.baseUseM_ > gCache->subKernelM) {
        self->ctx.baseUseM_ = gCache->subKernelM - curMIdx;
        self->ctx.mmad_.m = (self->ctx.baseUseM_ + BLOCK_CUBE - 1) & ~(BLOCK_CUBE - 1);
    }
}

template <class Intf>
static __aicore__ inline void RecalcStepForKernelSplit(Intf *self)
{
    RecalcStepForKernelSplitOptimized<Intf>(self);
}

template <class Intf>
static __aicore__ inline bool IterateForKernelSplit(Intf *self)
{
    return IterateForKernelSplitOptimized<Intf>(self);
}

template <class Intf>
static __aicore__ inline void InitParamsForKernelSplitHW(Intf* self)
{
    InitParamsForKernelSplitHWOptimized<Intf>(self);
}

// ========== 其他函数保持原有实现 ==========

template <class Intf>
struct SetKernelSplitParams {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf *self, uint32_t kSCoutFullLoad, uint32_t kSUseWorkSpace)
    {
        self->ctx.kSCoutFullLoad_ = kSCoutFullLoad;
        self->ctx.kSUseWorkSpace_ = kSUseWorkSpace;
    }
};

template <class Intf>
struct SetSingleShapeParams {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf *self, uint32_t curSplitHk, int32_t curBackpropPadUp)
    {
        self->ctx.curBackPropPadUp_ = curBackpropPadUp;
        auto* curCache = self->ctx.curCachePtr_;
        curCache->filterH = curSplitHk;
        curCache->splitHkWk = curSplitHk * curCache->filterW;
        curCache->splitHkWkC0 = curSplitHk * curCache->filterW * self->ctx.globalCache_.c0;
        self->ctx.load3d_.filterH = curSplitHk;
        self->ctx.load3d_.filterSizeH = (curSplitHk >> 8) & 255;
    }
};

template <class Intf>
struct FreeB1Tensor {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf *self)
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
            if (self->ctx.isB1FullLoadFlag_ && self->ctx.tiling_->dk == 1 &&
            !Intf::conv3dConfig.enableC04Flag && self->ctx.enableFullLoad_ && self->ctx.tiling_->group == 1) {
                self->ctx.isLoadB1_ = true;
                self->ctx.isFreeB1_ = false;
                self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
            }
        }
    }
};


template <class Intf>
__aicore__ inline void CrossCoreCSeitVForKS(Intf *self)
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
__aicore__ inline void CrossCoreCWaitVForKS(Intf *self)
{
#ifndef __CCE_KT_TEST__
    if (self->ctx.needComputeFlag_) {
        CvCrossCoreWait<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
    }
#endif
}

template <class Intf>
__aicore__ inline void CrossCoreVSeitCForKS(Intf *self)
{
#ifndef __CCE_KT_TEST__
    if (self->ctx.needComputeFlag_) {
        CvCrossCoreSet<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
    }
#endif
}

template <class Intf>
__aicore__ inline void CrossCoreVWaitCForKS(Intf *self)
{
#ifndef __CCE_KT_TEST__
    if (self->ctx.needComputeFlag_) {
        if (self->ctx.kSUseWorkSpace_) {
            // workspace方案会存在从gm往ub写的过程，因此vec首指令为MTE2
            CvCrossCoreWait<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
        } else {
            CvCrossCoreWait<Intf, PIPE_FIX, PIPE_V>(self, FLAG_MTE2_VEC_ID);
        }
    }
#endif
}

} // namespace Convolution3DBackpropFunc
#endif