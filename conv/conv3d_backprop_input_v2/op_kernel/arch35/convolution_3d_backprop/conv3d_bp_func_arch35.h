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
 * \file conv3d_bp_func.h
 * \brief
 */

#ifndef CONV3D_BP_FUNC_ADVANCE_H
#define CONV3D_BP_FUNC_ADVANCE_H

// 前置声明: common_func.h/fast.h 的跨块触发点在定义之前编译, 须先声明可见
namespace Convolution3DBackpropFunc {
template <class Intf>
static __aicore__ inline void ArmCrossBlockPreloadFromCtx(Intf* self);
template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CrossBlockPreloadA1(Intf* self, uint64_t kIdx, bool b1DirectActive);
} // namespace Convolution3DBackpropFunc

#include "conv3d_bp_common_func.h"
#include "conv3d_bp_large_attribute_func.h"
#include "conv3d_bp_kernel_split_func.h"
#include "../../../inc/macro.h"
// 重构版K循环(参数预计算+精简循环体)
// 前置声明: fast.h 的触发点在本文件定义之前编译, 须先声明可见
#include "../conv3d_backprop_input_v2/conv3d_dx_rowc_block_fast.h"

DECLARE_CHECK_IMPL(Init);
DECLARE_CHECK_IMPL(SetOutBackprop);
DECLARE_CHECK_IMPL(SetWeight);
DECLARE_CHECK_IMPL(SetBias);
DECLARE_CHECK_IMPL(SetScale);
DECLARE_CHECK_IMPL(SetSingleShape);
DECLARE_CHECK_IMPL(SetStartIdx);
DECLARE_CHECK_IMPL(SetBatchCoreIdx);
DECLARE_CHECK_IMPL(FreeBiasTensor);
DECLARE_CHECK_SYNC_IMPL(Iterate);
DECLARE_CHECK_SYNC_IMPL(IterateAll);
DECLARE_CHECK_SYNC_IMPL(GetTensorC);
DECLARE_CHECK_SYNC_IMPL(VecPreProcess);
DECLARE_CHECK_SYNC_IMPL(VecPostProcess);
DECLARE_CHECK_IMPL(End);
namespace Convolution3DBackpropFunc {

enum class IterateOrder : uint8_t {
    ORDER_M = 0,
    ORDER_N,
    ORDER_K,
    UNDEF,
};

template <class Intf>
__aicore__ inline void CheckTiling(Intf* self)
{
#ifdef __CCE_KT_TEST__
    ascendc_assert((self->ctx.tiling_->batch > 0), "orignal batch is %d , which should be larger than 0",
                   self->ctx.tiling_->batch);
    ascendc_assert((self->ctx.tiling_->cin > 0), "orignal cin is %d , which should be larger than 0",
                   self->ctx.tiling_->cin);
    ascendc_assert((self->ctx.tiling_->cout > 0), "orignal cout is %d , which should be larger than 0",
                   self->ctx.tiling_->cout);
    ascendc_assert((self->ctx.tiling_->ho > 0), "orignal ho is %d , which should be larger than 0",
                   self->ctx.tiling_->ho);
    ascendc_assert((self->ctx.tiling_->wo > 0), "orignal wo is %d , which should be larger than 0",
                   self->ctx.tiling_->wo);
    ascendc_assert((self->ctx.tiling_->hi > 0), "orignal hi is %d , which should be larger than 0",
                   self->ctx.tiling_->hi);
    ascendc_assert((self->ctx.tiling_->wi > 0), "orignal wi is %d , which should be larger than 0",
                   self->ctx.tiling_->wi);
    ascendc_assert((self->ctx.tiling_->hk > 0), "orignal hk is %d , which should be larger than 0",
                   self->ctx.tiling_->hk);
    ascendc_assert((self->ctx.tiling_->wk > 0), "orignal wk is %d , which should be larger than 0",
                   self->ctx.tiling_->wk);
    ascendc_assert((self->ctx.tiling_->singleCoreBatch > 0), "singleCoreBatch is %d , which should be larger than 0",
                   self->ctx.tiling_->singleCoreBatch);
    ascendc_assert((self->ctx.tiling_->singleCoreCout > 0), "singleCoreCout is %d , which should be larger than 0",
                   self->ctx.tiling_->singleCoreCout);
    ascendc_assert((self->ctx.tiling_->singleCoreCin > 0), "singleCoreCin is %d , which should be larger than 0",
                   self->ctx.tiling_->singleCoreCin);
    ascendc_assert((self->ctx.tiling_->baseM > 0), "baseM is %d , which should be larger than 0",
                   self->ctx.tiling_->baseM);
    ascendc_assert((self->ctx.tiling_->baseK > 0), "baseK is %d , which should be larger than 0",
                   self->ctx.tiling_->baseK);
    ascendc_assert((self->ctx.tiling_->baseN > 0), "baseN is %d , which should be larger than 0",
                   self->ctx.tiling_->baseN);
    ascendc_assert((self->ctx.tiling_->stepKa > 0), "stepKa is %d , which should be larger than 0",
                   self->ctx.tiling_->stepKa);
    ascendc_assert((self->ctx.tiling_->stepKb > 0), "stepKb is %d , which should be larger than 0",
                   self->ctx.tiling_->stepKb);
    ascendc_assert((self->ctx.tiling_->dk % self->ctx.tiling_->singleIterateDk == 0),
                   "tiling_->dk should be divisible by tiling_->singleIterateDk");
#endif
}

template <class Intf>
__aicore__ inline void InitStepMParams(Intf* self)
{
    self->ctx.mIter_ = DivCeil(self->ctx.singleShapeM_, self->ctx.tiling_->baseM);
    self->ctx.tailM_ = self->ctx.singleShapeM_ - (self->ctx.mIter_ - 1) * self->ctx.tiling_->baseM;
#ifdef __CCE_KT_TEST__
    ascendc_assert((self->ctx.mIter_ > 0), "self->ctx.mIter_ is %d , which should be larger than 0", self->ctx.mIter_);
#endif
}

template <class Intf>
__aicore__ inline void InitStepKParams(Intf* self)
{
    uint64_t tmpSingleCoreK = 0;
    // kernel拆分后，K方向去除无效计算
    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
        tmpSingleCoreK = self->ctx.tiling_->group == 1 ? static_cast<uint64_t>(self->ctx.tiling_->cout1) *
                                                             self->ctx.splitHkWkC0List_[self->ctx.splitIndex_] :
                                                         static_cast<uint64_t>(self->ctx.tiling_->cout1G) *
                                                             self->ctx.splitHkWkC0List_[self->ctx.splitIndex_];
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
            RecalcStepForKernelSplit<Intf>(self); // 当pad大于0时，子kernel顺序会变化，stepka需要重新计算
        }
    } else {
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            tmpSingleCoreK = self->ctx.singleShapeHWk_ * C04_COUT_SIZE;
        } else {
            uint32_t singleShapeCout1 = DivCeilC0<Intf>(self, self->ctx.singleShapeCout_);
            tmpSingleCoreK = singleShapeCout1 * self->ctx.singleShapeHWk_ * self->ctx.tiling_->c0;
        }
    }
    self->ctx.kIter_ = DivCeil(tmpSingleCoreK, self->ctx.tiling_->baseK);
    self->ctx.tailK_ = tmpSingleCoreK - (self->ctx.kIter_ - 1) * self->ctx.tiling_->baseK;
    self->ctx.kIterStepKaTail = (DivCeil(self->ctx.kIter_, self->ctx.curStepKa_) - 1) * self->ctx.curStepKa_;
    self->ctx.kIterStepKbTail = (DivCeil(self->ctx.kIter_, self->ctx.curStepKb_) - 1) * self->ctx.curStepKb_;
    self->ctx.stepKaTail = self->ctx.kIter_ - self->ctx.kIterStepKaTail;
    self->ctx.stepKbTail = self->ctx.kIter_ - self->ctx.kIterStepKbTail;
#ifdef __CCE_KT_TEST__
    ascendc_assert((self->ctx.kIter_ > 0), "self->ctx.kIter_ is %d , which should be larger than 0", self->ctx.kIter_);
#endif
}

template <class Intf>
__aicore__ inline void InitStepNParams(Intf* self)
{
    self->ctx.nIter_ = DivCeil(self->ctx.singleShapeCin_, self->ctx.tiling_->baseN);
    self->ctx.tailN_ = self->ctx.singleShapeCin_ - (self->ctx.nIter_ - 1) * self->ctx.tiling_->baseN;
#ifdef __CCE_KT_TEST__
    ascendc_assert((self->ctx.nIter_ > 0), "self->ctx.nIter_ is %d , which should be larger than 0", self->ctx.nIter_);
#endif
}

template <class Intf>
static __aicore__ inline void InitParamsForSplitDkSplit(Intf* self)
{
    self->ctx.enableSplitDk_ = self->ctx.tiling_->singleIterateDk != self->ctx.tiling_->dk;
#ifdef __CCE_KT_TEST__
    ascendc_assert(
        (!self->ctx.enableSplitDk_ || (self->ctx.tiling_->iterateOrder == static_cast<int>(IterateOrder::ORDER_K))),
        "iterateOrder must be ORDER_K when splitDK.");
#endif
}

template <class Intf>
__aicore__ inline void InitFullLoadFlag(Intf* self)
{
    if constexpr (Intf::conv3dConfig.loadB1Condition != TPL_GM_TO_L1) {
        self->ctx.isB1FullLoadFlag_ = false;
        self->ctx.isA1FullLoadFlag_ = false;
        return;
    }
    if (unlikely(UseLocalWWindow<Intf>(self))) {
        self->ctx.isB1FullLoadFlag_ = false;
        self->ctx.isA1FullLoadFlag_ = false;
        return;
    }
    bool isDoutDkFullLoad = self->ctx.tiling_->dk == 1 || self->ctx.tiling_->dout == 1;
    bool baseB1Cond = self->ctx.tiling_->baseN >= self->ctx.tiling_->singleCoreCin && self->ctx.tiling_->enlarge == 1;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        bool needReloadA1 = self->ctx.tiling_->wk == 3 ||
                            ((self->ctx.tiling_->backpropPadLeft == 0 || self->ctx.tiling_->backpropPadLeft == 2) &&
                             (self->ctx.tiling_->wk == 4 || self->ctx.tiling_->wk == 2));
        self->ctx.isA1FullLoadFlag_ = self->ctx.kSCoutFullLoad_ && self->ctx.tiling_->al1Pbuffer == 1 &&
                                      isDoutDkFullLoad && !needReloadA1;
        self->ctx.isB1FullLoadFlag_ = self->ctx.kSCoutFullLoad_ && baseB1Cond && self->ctx.tiling_->bl1Pbuffer == 1 &&
                                      isDoutDkFullLoad;
    } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        self->ctx.isA1FullLoadFlag_ = false;
        self->ctx.isB1FullLoadFlag_ = baseB1Cond && isDoutDkFullLoad &&
                                      self->ctx.tiling_->baseK * self->ctx.curStepKb_ >=
                                          self->ctx.tiling_->singleCoreCout * self->ctx.splitHkWkList_[0];
    } else {
        self->ctx.isA1FullLoadFlag_ = false;
        self->ctx.isB1FullLoadFlag_ = baseB1Cond &&
                                      self->ctx.tiling_->baseK * self->ctx.curStepKb_ >=
                                          self->ctx.tiling_->singleCoreCout * self->ctx.singleShapeHWk_ &&
                                      self->ctx.tiling_->bl1Pbuffer == 1 && self->ctx.tiling_->singleIterateDk == 1;
    }
}

template <class Intf>
__aicore__ inline void InitC04Params(Intf* self)
{
    if constexpr (Intf::conv3dConfig.enableC04Flag) {
        if ASCEND_IS_AIV_SCALAR {
            self->ctx.c04LoadToB1IterIdx_ = 0;
            uint32_t c04UbBufSize = (AscendC::TOTAL_UB_SIZE - AscendC::VECTOR_REG_WIDTH - MASK_REG_WIDTH -
                                     AscendC::ONE_BLOCK_SIZE) >>
                                    1;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
            if constexpr (std::is_same<typename Intf::SrcT, bfloat16_t>::value ||
                          std::is_same<typename Intf::SrcT, half>::value) {
                c04UbBufSize = BIT16_GATHER_MAX_BUF_SIZE;
            }
#endif
            uint32_t c04UbPixNum = DivDtypeByte<typename Intf::SrcBT>(c04UbBufSize);
            uint32_t tmpVal1 = self->ctx.dkHkWk_ << C04_SHIFT_SIZE;
            uint32_t tmpVal2 = AlignUp((self->ctx.hkWk_ << C04_SHIFT_SIZE), self->ctx.tiling_->c0);
            uint32_t tmpVal3 = tmpVal1 > tmpVal2 ? tmpVal1 : tmpVal2;
            self->ctx.vecBlockN_ = ((c04UbPixNum / tmpVal3) >> 4)
                                   << 4; // >> 4 等价于除BLOCK_CUBE，<< 4 等价于乘BLOCK_CUBE
        }
    }
}

template <class Intf>
__aicore__ inline void InitParamsPart3(Intf* self)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) || __DAV_35_FAMILY__
    self->ctx.dstB2Stride_ = 0;
    self->ctx.startAddrOffset_ = 0;
    self->ctx.headWi_ = 0;
    self->ctx.midHi_ = 0;
    self->ctx.tailWi_ = 0;
    self->ctx.curBackPropPadUp_ = 0;
    self->ctx.localWoStart_ = 0;
    self->ctx.localL1W_ = 0;
    self->ctx.localPadLeft_ = 0;
    self->ctx.localPadRight_ = 0;
#endif
    if (unlikely(self->ctx.vecGroupEnlarge_)) {
        self->ctx.groupIterIdx_ = 0;
    }
    if (self->ctx.tiling_->enlarge > 1) {
        self->ctx.curEnlarge = 0;
    }
}
template <class Intf>
__aicore__ inline void InitParamsPart2(Intf* self)
{
    self->ctx.mIter_ = 0;
    self->ctx.nIter_ = 0;
    self->ctx.kIter_ = 0;
    self->ctx.tailM_ = 0;
    self->ctx.tailN_ = 0;
    self->ctx.tailK_ = 0;
    self->ctx.curMIdx_ = 0;
    self->ctx.curNIdx_ = 0;
    self->ctx.curLoadKbl1_ = 0;
    self->ctx.curDinIdx_ = 0;
    self->ctx.curDkIdx_ = 0;
    self->ctx.kIterStepKaTail = 0;
    self->ctx.kIterStepKbTail = 0;
    self->ctx.stepKaTail = 0;
    self->ctx.stepKbTail = 0;
    self->ctx.curHoIdx_ = 0;
    self->ctx.baseB1Offset_ = 0;
    self->ctx.blockBaseN_ = 0;
    self->ctx.baseUseM_ = 0;
    self->ctx.baseUseN_ = 0;
    self->ctx.baseUseK_ = 0;
    self->ctx.curEnlargeCin1_ = 0;
    self->ctx.curDinStartIdx_ = 0;
    self->ctx.curHoStartIdx_ = 0;
    self->ctx.curCinStartIdx_ = 0;
    self->ctx.curCoutStartIdx_ = 0;
    self->ctx.rearrangeHIndex_ = 0;
    self->ctx.rearrangeWIndex_ = 0;
    self->ctx.splitHIndex_ = 0;
    self->ctx.splitWIndex_ = 0;
    self->ctx.curMStartIdx_ = 0;
    self->ctx.curHkIdx_ = 0;
    self->ctx.curWkIdx_ = 0;
    self->ctx.curWoLeftIdx_ = 0;
    self->ctx.curWoRightIdx_ = 0;
    self->ctx.isLoadA1_ = true;
    self->ctx.isLoadB1_ = true;
    self->ctx.isFreeA1_ = false;
    self->ctx.isFreeB1_ = false;
    self->ctx.isLastKSegment_ = false;
    self->ctx.needComputeFlag_ = true;
    self->ctx.realMSize_ = 0;
    self->ctx.computeBiasOnce_ = false;
}

template <class Intf>
static __aicore__ inline void InitParamsForNormal(Intf* self)
{
    if constexpr (Intf::conv3dConfig.enableC04Flag) {
        self->ctx.channelSize_ = C04_COUT_SIZE;
    } else {
        uint32_t curChannelSize = DivHkWk<Intf>(self, self->ctx.curStepKa_ * self->ctx.tiling_->baseK);
        uint32_t alignedCout = AlignUpC0<Intf>(self, self->ctx.tiling_->singleCoreCout);
        self->ctx.channelSize_ = curChannelSize > alignedCout ? alignedCout : curChannelSize;
    }
    uint32_t mL1Size = self->ctx.tiling_->baseM;
    mL1Size = mL1Size > self->ctx.tiling_->singleCoreM ? self->ctx.tiling_->singleCoreM : mL1Size;
    self->ctx.curHoSize_ = CalFmapH<Intf>(self, mL1Size);
}

template <class Intf>
__aicore__ inline void InitSingleShapeParams(Intf* self)
{
    // 初始化为0，避免decache功能开启后全局变量不会初始化为0，出现随机值导致未知问题
    self->ctx.hkWk_ = static_cast<uint64_t>(self->ctx.tiling_->hk) * self->ctx.tiling_->wk;
    self->ctx.dkHkWk_ = static_cast<uint64_t>(self->ctx.tiling_->dk) * self->ctx.hkWk_;
    self->ctx.khDilation_ = (self->ctx.tiling_->hk - 1) * self->ctx.tiling_->dilationH + 1;
    self->ctx.kwDilation_ = (self->ctx.tiling_->wk - 1) * self->ctx.tiling_->dilationW + 1;
    self->ctx.woExpand_ = (self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW + 1;
    self->ctx.cin1G_ = (self->ctx.tiling_->cinG + 15) >> 4;
    self->ctx.singleShapeDin_ = 0;
    self->ctx.singleShapeM_ = 0;
    self->ctx.singleShapeCin_ = 0;
    self->ctx.singleShapeCout_ = 0;
    self->ctx.groupNzUbBytes_ = 0;
    self->ctx.vselrScatterPadElems_ = 0;
    self->ctx.singleShapeHWk_ = self->ctx.hkWk_;
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK) {
        self->ctx.singleShapeHWk_ = self->ctx.tiling_->wk;
    } else if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
        self->ctx.singleShapeHWk_ = 1;
    }
}

template <class Intf>
static __aicore__ inline bool IsCrossBlockPreloadEligible(Intf* self);

template <class Intf>
__aicore__ inline void InitParams(Intf* self)
{
    InitSingleShapeParams<Intf>(self);
    // ENLARGE 路由 kernel 级一次判定(tiling 不变量): 置于所有 InitParamsFor* 之前,
    // 后续初始化与热路径统一只读此 bool, 免逐次 tiling 双字段读取
    self->ctx.vecGroupEnlarge_ = EnableVecGroupEnlarge(self);
    self->ctx.l0cPingPongFlag_ = 1;
    self->ctx.isFirstIter_ = true;
    self->ctx.curStepKa_ = self->ctx.tiling_->stepKa;
    self->ctx.curStepKb_ = self->ctx.tiling_->stepKb;
    InitParamsForSplitDkSplit<Intf>(self);
    self->ctx.enableSplitK_ = self->ctx.tiling_->enableSplitK;
    self->ctx.useUbAccumForSplitK_ = self->ctx.tiling_->useUbAccumForSplitK;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
        // hkWkDivisor_ 为裸字段(DEFINE_STUCT_FIELD 不清零): Normal 路径 InitParamsForNormal 与
        // CalcMatrixByteSize 在首块 UpdateL1ComputeInfo 收口前即消费 DivHkWk, Init 期先取快照;
        // KS 分支不可提前刷(splitIndex_ 亦未初始化), 其 InitParamsFor* 内自带刷新
        RefreshHkWkDivisor<Intf>(self);
    }
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        InitParamsForKernelSplitHW<Intf>(self);
    } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        InitParamsForKernelSplitH<Intf>(self);
    } else {
        InitParamsForNormal<Intf>(self);
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) || __DAV_35_FAMILY__
    self->ctx.hoWo_ = static_cast<uint64_t>(self->ctx.tiling_->ho) * self->ctx.tiling_->wo;
    self->ctx.doHoWo_ = self->ctx.tiling_->dout * self->ctx.hoWo_;
    self->ctx.hiWi_ = static_cast<uint64_t>(self->ctx.tiling_->hi) * self->ctx.tiling_->wi;
    self->ctx.diHiWi_ = self->ctx.tiling_->di * self->ctx.hiWi_;
    self->ctx.realWoSize_ = self->ctx.tiling_->wo;
    InitFullLoadFlag<Intf>(self);
    InitC04Params<Intf>(self);
#endif
    self->ctx.hoExpand_ = (self->ctx.tiling_->ho - 1) * self->ctx.tiling_->strideH + 1;
    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
        self->ctx.hoExpand_ = self->ctx.tiling_->ho;
    }
    self->ctx.l0PingPongFlag_ = 0;
    self->ctx.a1HeadPreloaded_ = 0;
    self->ctx.b1HeadPreloaded_ = 0;
    self->ctx.xblkPreloadValid_ = 0;
    // V2 B1 直连事件惰性分配的哨兵: ComputeForKIterV2 首个 V2 活跃块据此分配
    self->ctx.fastB1ReadyEv0_ = AscendC::INVALID_TEVENTID;
    self->ctx.fastB1ReadyEv1_ = AscendC::INVALID_TEVENTID;
    self->ctx.fastB1WarEv0_ = AscendC::INVALID_TEVENTID;
    self->ctx.fastB1WarEv1_ = AscendC::INVALID_TEVENTID;
    self->ctx.b1KeepNext_ = 0;
    self->ctx.b1KeepActive_ = 0;
    self->ctx.b1KeepHeadValid_ = 0;
    self->ctx.b1KeepG2Valid_ = 0;
    // 跨块武装推迟的 pending 初值清零: featuresActive_==0 的块头部不写此字段,
    // 裸字段垃圾值会使 K 循环触发点误发武装(垃圾参数 -> 疯狂循环边界 -> 挂死)
    self->ctx.xblkArmDeferred_ = 0;
    self->ctx.isLastIter_ = 0;
    // 跨块预取/b1Keep 资格一次判定(准入条件均为 Init 期不变量, 见IsCrossBlockPreloadEligible):
    // 块循环与触发点以一次位测试替代每块的完整准入检查, 不满足时整段落入冷路径
    self->ctx.featuresActive_ = IsCrossBlockPreloadEligible<Intf>(self) ? 1 : 0;
    self->ctx.l0aPingPongAddr_ = DivDtypeByte<typename Intf::SrcAT>(TOTAL_L0A_SIZE >> 1);
    self->ctx.l0bPingPongAddr_ = DivDtypeByte<typename Intf::SrcBT>(TOTAL_L0B_SIZE >> 1);
    self->ctx.enableL0PingPong_ = (self->ctx.tiling_->al0Pbuffer - 1) & (self->ctx.tiling_->bl0Pbuffer - 1);
    InitLoadToA2Params<Intf>(self);
    InitLoadToB2Params<Intf>(self);
    InitParamsPart2<Intf>(self);
    InitParamsPart3<Intf>(self);
}

template <class Intf>
__aicore__ inline void CalcMatrixByteSize(Intf* self, uint32_t& aMatrixByteSize, uint32_t& bMatrixByteSize)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        uint32_t hoSize = CalFmapHMaxForKernelSplit(self, self->ctx.tiling_->baseM);
        hoSize = self->ctx.tiling_->ho < hoSize ? self->ctx.tiling_->ho : hoSize;
        aMatrixByteSize = hoSize * self->ctx.tiling_->wo * self->ctx.channelSize_ * sizeof(typename Intf::SrcAT);
        if (self->ctx.kSCoutFullLoad_) {
            bMatrixByteSize = self->ctx.tiling_->baseN * self->ctx.channelSize_ * self->ctx.singleShapeHWk_ *
                              sizeof(typename Intf::SrcBT);
        } else {
            bMatrixByteSize = self->ctx.tiling_->baseN * self->ctx.curStepKb_ * self->ctx.tiling_->baseK *
                              sizeof(typename Intf::SrcBT);
        }
    } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        uint32_t hoSize = self->ctx.tiling_->ho < self->ctx.curHoSize_ ? self->ctx.tiling_->ho : self->ctx.curHoSize_;
        aMatrixByteSize = hoSize * self->ctx.tiling_->wo * self->ctx.tiling_->strideW * self->ctx.channelSize_ *
                          sizeof(typename Intf::SrcAT);
        bMatrixByteSize = self->ctx.tiling_->baseN * self->ctx.curStepKb_ * self->ctx.tiling_->baseK *
                          sizeof(typename Intf::SrcBT);
    } else {
        uint32_t hoSize = self->ctx.hoExpand_ < static_cast<uint64_t>(self->ctx.curHoSize_) ?
                              static_cast<uint32_t>(self->ctx.hoExpand_) :
                              self->ctx.curHoSize_;
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            aMatrixByteSize = hoSize * self->ctx.tiling_->wo * self->ctx.tiling_->strideW * C04_COUT_SIZE *
                              sizeof(typename Intf::SrcAT);
        } else if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
            // 不加载L1不加载完整的hkwk时, wo无需搬一整行
            aMatrixByteSize = self->ctx.tiling_->baseM *
                              DivHkWk<Intf>(self, self->ctx.curStepKa_ * self->ctx.tiling_->baseK) *
                              sizeof(typename Intf::SrcAT);
        } else if (unlikely(UseLocalWWindow<Intf>(self))) {
            uint32_t localL1W = self->ctx.tiling_->baseM + self->ctx.kwDilation_ - 1;
            aMatrixByteSize = localL1W * DivHkWk<Intf>(self, self->ctx.curStepKa_ * self->ctx.tiling_->baseK) *
                              sizeof(typename Intf::SrcAT);
        } else {
            aMatrixByteSize = hoSize * self->ctx.tiling_->wo * self->ctx.tiling_->strideW *
                              DivHkWk<Intf>(self, self->ctx.curStepKa_ * self->ctx.tiling_->baseK) *
                              sizeof(typename Intf::SrcAT);
        }
        bMatrixByteSize = self->ctx.tiling_->baseN * self->ctx.curStepKb_ * self->ctx.tiling_->baseK *
                          sizeof(typename Intf::SrcBT);
    }
}

template <class Intf>
__aicore__ inline uint32_t CalcBiasL1Size(Intf* self)
{
    // 64: BT Buffer 需要64B对齐，加63后右移6位代替乘64
    uint32_t biasSize = self->ctx.tiling_->isBiasFullLoad ?
                            (DivCeil(self->ctx.tiling_->singleCoreCin * sizeof(typename Intf::BiasT), 64) << 6) :
                            (DivCeil(self->ctx.tiling_->baseN * sizeof(typename Intf::BiasT), 64) << 6);
    return AlignUp(biasSize, ONE_BLK_SIZE);
}

template <class Intf>
__aicore__ inline uint32_t CalcScaleBufSize(Intf* self)
{
    uint32_t scaleSize = DivCeil(self->ctx.tiling_->singleCoreCin * sizeof(typename Intf::ScaleT0), ONE_BLK_SIZE) *
                         ONE_BLK_SIZE;
    return AlignUp(scaleSize, ONE_BLK_SIZE);
}

template <class Intf>
__aicore__ inline void InitBiasTque(Intf* self)
{
    uint32_t biasSize = CalcBiasL1Size<Intf>(self);
    self->ctx.pipe_.InitBuffer(self->ctx.biasL1Que_, 1, biasSize);
    self->ctx.pipe_.InitBuffer(self->ctx.biasBTQue_, 1, biasSize);
}

template <class Intf>
__aicore__ inline uint32_t CalcScaleL1Size(Intf* self)
{
    uint32_t totalScaleSize = 0;
    uint32_t scaleSize = CalcScaleBufSize<Intf>(self);
    if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            totalScaleSize += scaleSize;
        }
    }
#ifdef DTYPE_Y1
    using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
    if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.hasSecondOutput_ &&
            self->ctx.tiling_->quantMode1 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            totalScaleSize += scaleSize;
        }
    }
#endif
    return totalScaleSize;
}

template <class Intf>
__aicore__ inline void InitScaleTque(Intf* self)
{
    uint32_t scaleSize = CalcScaleBufSize<Intf>(self);
    if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            self->ctx.pipe_.InitBuffer(self->ctx.scale0L1Que_, 1, scaleSize);
        }
    }
#ifdef DTYPE_Y1
    using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
    if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.hasSecondOutput_) {
            if (self->ctx.tiling_->quantMode1 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                self->ctx.pipe_.InitBuffer(self->ctx.scale1L1Que_, 1, scaleSize);
            }
        }
    }
#endif
}

template <class Intf>
__aicore__ inline void InitScaleL1Tque(Intf* self, uint32_t scaleOffset)
{
    uint32_t scaleSize = CalcScaleBufSize<Intf>(self);
    if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            self->ctx.pipe_.InitBuffer(self->ctx.scale0L1Que_, Std::make_tuple(scaleOffset, scaleSize));
            scaleOffset += scaleSize;
        }
    }
#ifdef DTYPE_Y1
    using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
    if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.hasSecondOutput_ &&
            self->ctx.tiling_->quantMode1 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            self->ctx.pipe_.InitBuffer(self->ctx.scale1L1Que_, Std::make_tuple(scaleOffset, scaleSize));
        }
    }
#endif
}

template <class Intf>
__aicore__ inline void InitL0TBuf(Intf* self)
{
    if (self->ctx.tiling_->cl0Pbuffer > 1) {
        uint32_t l0cSize = TOTAL_L0C_SIZE >> 1;
        self->ctx.pipe_.InitBuffer(self->ctx.l0cPing_, 1, l0cSize);
        self->ctx.pipe_.InitBuffer(self->ctx.l0cPong_, 1, l0cSize);
    } else {
        self->ctx.pipe_.InitBuffer(self->ctx.l0cPing_, 1, TOTAL_L0C_SIZE);
    }
    self->ctx.pipe_.InitBuffer(self->ctx.l0aBuf_, TOTAL_L0A_SIZE);
    self->ctx.pipe_.InitBuffer(self->ctx.l0bBuf_, TOTAL_L0B_SIZE);
}

// UB→L1B 场景须严格保持原始 InitBuffer 调用顺序（b1UbPing/Pong 先于 AIC 侧分配），
// 否则 AIV/AIC 两侧 B1 地址错位引发精度问题
template <class Intf>
__aicore__ inline void InitTqueForUbToL1B(Intf* self, const bool hasBias, uint32_t aMatrixByteSize,
                                          uint32_t bMatrixByteSize)
{
    self->ctx.pipe_.InitBuffer(self->ctx.b1UbPing_, bMatrixByteSize);
    if (self->ctx.tiling_->bl1Pbuffer > 1) {
        self->ctx.pipe_.InitBuffer(self->ctx.b1UbPong_, bMatrixByteSize);
    }
    if ASCEND_IS_AIC_SCALAR {
        self->ctx.pipe_.InitBuffer(self->ctx.inQueL1A_, self->ctx.tiling_->al1Pbuffer, aMatrixByteSize);
        InitL0TBuf<Intf>(self);
        if (unlikely(hasBias)) {
            InitBiasTque(self);
        }
        InitScaleTque(self);
    }
}

// 普通场景（GM→L1B 直载）bank 分离布局，偏移 ONE_BLK_SIZE 对齐：
//   bank0: A1-ping | B1-ping | bias | scale0/scale1；bank1: A1-pong | B1-pong
//   bias/scale 溢出 bank0 时 pong 区顺延
template <class Intf>
__aicore__ inline void InitTqueBankSeparated(Intf* self, const bool hasBias, uint32_t aMatrixByteSize,
                                             uint32_t bMatrixByteSize)
{
    bool a1DoubleBuf = self->ctx.tiling_->al1Pbuffer > 1;
    bool b1DoubleBuf = self->ctx.tiling_->bl1Pbuffer > 1;
    constexpr uint32_t halfL1Size = TOTAL_L1_SIZE / 2;
    uint32_t aAligned = AlignUp(aMatrixByteSize, ONE_BLK_SIZE);
    uint32_t bAligned = AlignUp(bMatrixByteSize, ONE_BLK_SIZE);
    uint32_t biasSize = hasBias ? CalcBiasL1Size<Intf>(self) : 0;
    uint32_t scaleSize = CalcScaleL1Size<Intf>(self);

    uint32_t l1A1PingOffset = 0;
    uint32_t l1B1PingOffset = aAligned;
    uint32_t l1BiasOffset = l1B1PingOffset + bAligned;
    uint32_t l1ScaleOffset = l1BiasOffset + biasSize;
    uint32_t l1PongOffset = halfL1Size;
    if (l1ScaleOffset + scaleSize > l1PongOffset) {
        l1PongOffset = l1ScaleOffset + scaleSize;
    }
#ifdef __CCE_KT_TEST__
    if (a1DoubleBuf || b1DoubleBuf) {
        uint32_t pongEnd = l1PongOffset + (a1DoubleBuf ? aAligned : 0) + (b1DoubleBuf ? bAligned : 0);
        ascendc_assert((pongEnd <= TOTAL_L1_SIZE), "bank-separated l1 layout exceeds limit");
    } else {
        ascendc_assert((l1ScaleOffset + scaleSize <= TOTAL_L1_SIZE), "bank-separated l1 layout exceeds limit");
    }
#endif

    if ASCEND_IS_AIC_SCALAR {
        if (unlikely(hasBias)) {
            self->ctx.pipe_.InitBuffer(self->ctx.biasL1Que_, Std::make_tuple(l1BiasOffset, biasSize));
            self->ctx.pipe_.InitBuffer(self->ctx.biasBTQue_, 1, biasSize);
        }
        InitScaleL1Tque<Intf>(self, l1ScaleOffset);
        if (a1DoubleBuf) {
            self->ctx.pipe_.InitBuffer(self->ctx.inQueL1A_, Std::make_tuple(l1A1PingOffset, aMatrixByteSize),
                                       Std::make_tuple(l1PongOffset, aMatrixByteSize));
        } else {
            self->ctx.pipe_.InitBuffer(self->ctx.inQueL1A_, Std::make_tuple(l1A1PingOffset, aMatrixByteSize));
        }
        if (b1DoubleBuf) {
            self->ctx.pipe_.InitBuffer(self->ctx.inQueL1B_, Std::make_tuple(l1B1PingOffset, bMatrixByteSize),
                                       Std::make_tuple(l1PongOffset + aAligned, bMatrixByteSize));
        } else {
            self->ctx.pipe_.InitBuffer(self->ctx.inQueL1B_, Std::make_tuple(l1B1PingOffset, bMatrixByteSize));
        }
        InitL0TBuf<Intf>(self);
    }
}

template <class Intf>
__aicore__ inline void InitTque(Intf* self, const bool hasBias)
{
    uint32_t bMatrixByteSize = 0;
    uint32_t aMatrixByteSize = 0;
    CalcMatrixByteSize(self, aMatrixByteSize, bMatrixByteSize);
#ifdef __CCE_KT_TEST__
    uint32_t usedBufferSize = aMatrixByteSize * self->ctx.tiling_->al1Pbuffer +
                              bMatrixByteSize * self->ctx.tiling_->bl1Pbuffer;
    ascendc_assert((usedBufferSize <= TOTAL_L1_SIZE), "l1 size exceeds limit");
#endif

    // 路由须与 B1 搬运路径一致：fractal_z 直搬（loadB1FractalZ==1）走 inQueL1B_，不能进 b1UbPing 路径
    if (unlikely(self->ctx.vecGroupEnlarge_) || Intf::conv3dConfig.enableC04Flag) {
        InitTqueForUbToL1B<Intf>(self, hasBias, aMatrixByteSize, bMatrixByteSize);
    } else {
        InitTqueBankSeparated<Intf>(self, hasBias, aMatrixByteSize, bMatrixByteSize);
        // V2 B1 直连窗口事件改为 V2 路径内惰性分配(见 ComputeForKIterV2): 本 Init 被
        // conv3d_transpose_v2 等共享, 事件池按方向深度有限, 共享分配挤占其他算子的
        // 事件配额(TransposeV2 fp32 精度回归根因)
    }

    InitUbByteSize(self);
}

template <class Intf>
static __aicore__ inline void FreeFullLoadL1Tensor(Intf* self)
{
    if ASCEND_IS_AIC_SCALAR {
        // 全载场景，如果Tensor已经被载入了，进行释放
        if (self->ctx.isB1FullLoadFlag_ && self->ctx.isFreeB1_ && !self->ctx.isLoadB1_) {
            self->ctx.inQueL1B_.FreeTensor(self->ctx.cacheB1Buf_);
            self->ctx.isLoadB1_ = true;
        }

        if (self->ctx.isA1FullLoadFlag_ && self->ctx.isFreeA1_ && !self->ctx.isLoadA1_) {
            self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
            self->ctx.isLoadA1_ = true;
        }
    }
}

template <class Intf, bool hasBias>
static __aicore__ inline void ComputeForNoTilingHWk(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                                    LocalTensor<typename Intf::SrcBT>& l0b,
                                                    LocalTensor<typename Intf::L0cT>& l0c, uint8_t& l0PingPongFlag)
{
    bool isFirstDk = (self->ctx.curDkIdx_ == 0);
    const uint32_t strideD = self->ctx.tiling_->strideD;
    const int64_t strideDMulDout = self->ctx.tiling_->dout * strideD;
    const bool strideDgtOne = strideD > 1;
    // 重构版 V2 K 循环(参数寄存器化+精简循环体), 不满足准入的模板走原路径
    // 支持全部 loadB2Condition 和 cType(NCDHW/NDHWC);
    // stepK 尾部切换: kIterStepKaTail==0 时整个K循环是一个尾窗, 必须从 kIdx=0 切换
    // stepKa/stepKb 与 tailK/baseK 可不相等
    // 支持 strideH/strideW > 1 和 realWoSize < wo
    // 允许 KS-HW + KS-H: A1 参数复用原 CalcA1*Dn2NzLoadParams
    //   (KS-HW 走4KernelSplit分支含subPad裁剪/realWo收缩/逐行拷贝, KS-H strideH视作1),
    //   B1 走 ForKernelSplit* 变体, 负 backpropPad 由 4KernelSplit 处理
    // 排除 DHWCN/FRACTAL_Z 布局与 int8(A16W8 Fz)、ENLARGE(AIV transdata)
    // 准入在块入口一次判定存本地位: kIter_/splitIndex_ 仅在块边界(子kernel切换)刷新,
    // 块内不变; kd循环仅剩一次位测试, 避免多字段读取比较留在热循环(取指窗/标量开销)
    bool v2Active = false;
    {
        constexpr bool v2XTypeOk = (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW ||
                                    Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC);
        // V2 仅准入 NO_SPLIT: V2 的窗口预载偏移是增量公式
        // (srcAOff0 + coutIdx*doHoWo), 只与 NO_SPLIT 下
        // CalcA1Dn2NzLoadParams 的逐窗重算等价; KS-HW/KS-H 的 4KernelSplit
        // 分支按 subPad/realWo/curHoSize 对 A1 源偏移做逐窗空间修正, 增量公式
        // 从第 2 窗起偏离正确值(读错 dy 行, stride-2 KS 用例 W 相位位置
        // ±1~2 小偏差损坏) — KS 模板交回原路径, 后续如需恢复需逐窗调用原 Calc。
        constexpr bool v2TemplateOk = (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL);
        if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 && Intf::conv3dConfig.enableC04Flag == false &&
                      !hasBias && v2XTypeOk && v2TemplateOk && !std::is_same<typename Intf::SrcBT, int8_t>::value) {
            // ENLARGE(AIV transdata) 路由为运行时判定(tiling 字段), constexpr
            // 条件不可调用运行时函数, 收敛为运行时门
            const bool v2NotEnlarge = !self->ctx.vecGroupEnlarge_;
            // KS-HW 负 subPad/负 backpropPad 由 4KernelSplit 分支处理, 不需 pad 门控
            const bool v2PadOk = (self->ctx.tiling_->backpropPadLeft >= 0 &&
                                  self->ctx.tiling_->backpropPadRight >= 0) ||
                                 (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW);
            // kIter 下限门: 过少时块入口的参数设置(Phase1 Calc + 窗口尺寸除法)
            // 摊不回精简循环的每迭代收益, 原路径更省。
            // ksCoutFullLoad 的窗口尺寸语义(curCoutSize=singleCoreCout 等全载分支)只在
            // 原路径 ComputeForKIter<true> 的模板分派里生效, V2 固定按非全载窗口数学
            // 预计算, 必须在准入排除(V2 内部对该语义硬编码 false)。
            v2Active = v2NotEnlarge && !self->ctx.enableSplitK_ && !self->ctx.kSCoutFullLoad_ &&
                       !self->ctx.curEnableFullLoad_ && self->ctx.tiling_->al1Pbuffer > 1 &&
                       self->ctx.tiling_->bl1Pbuffer > 1 && self->ctx.kIter_ >= KFAST_MIN_KITER && v2PadOk;
        }
    }
    for (uint64_t curInnerKdIdx = self->ctx.curDkIdx_;
         curInnerKdIdx < self->ctx.curDkIdx_ + self->ctx.tiling_->singleIterateDk; curInnerKdIdx++) {
        if (unlikely(self->ctx.vecGroupEnlarge_)) {
            self->ctx.groupIterIdx_ = 0;
        }

        int64_t dTmp = self->ctx.curDinIdx_ + self->ctx.tiling_->padFront -
                       curInnerKdIdx * self->ctx.tiling_->dilationD;
        if (dTmp < 0 || (strideDgtOne && (dTmp % strideD > 0)) || dTmp >= strideDMulDout) {
            continue;
        }
        int64_t curDoutIdx = strideDgtOne ? (dTmp / strideD) : dTmp;
        const bool isLastKd = (curInnerKdIdx + 1 >= self->ctx.curDkIdx_ + self->ctx.tiling_->singleIterateDk);
        if (unlikely(v2Active)) {
            ComputeForKIterV2<Intf, hasBias>(self, l0a, l0b, l0c, curInnerKdIdx, curDoutIdx, isFirstDk, l0PingPongFlag,
                                             isLastKd);
            isFirstDk = false;
            continue;
        }
        if (self->ctx.kSCoutFullLoad_) {
            ComputeForKIter<Intf, hasBias, true>(self, l0a, l0b, l0c, curInnerKdIdx, curDoutIdx, isFirstDk,
                                                 l0PingPongFlag, isLastKd);
        } else {
            ComputeForKIter<Intf, hasBias, false>(self, l0a, l0b, l0c, curInnerKdIdx, curDoutIdx, isFirstDk,
                                                  l0PingPongFlag, isLastKd);
        }
        isFirstDk = false;
    }
    if (hasBias) {
        if (!self->ctx.computeBiasOnce_) {
            ComputeForBias<Intf, hasBias>(self, l0a, l0b, l0c, isFirstDk, l0PingPongFlag);
        }
    }
}

template <class Intf>
static __aicore__ inline void ComputeStart(Intf* self, LocalTensor<typename Intf::L0cT>& l0c)
{
    if ASCEND_IS_AIC_SCALAR {
        InitMmadParams<Intf>(self);
        UpdateLoadToA2ParamsM<Intf>(self);
        UpdateLoadToB2ParamsN<Intf>(self);
        if (self->ctx.l0cPingPongFlag_) {
            l0c = self->ctx.l0cPing_.template AllocTensor<typename Intf::L0cT>();
        } else {
            l0c = self->ctx.l0cPong_.template AllocTensor<typename Intf::L0cT>();
        }
    }

    CrossCoreSetHead<Intf>(self);
}

template <class Intf>
static __aicore__ inline void ComputeEnd(Intf* self, LocalTensor<typename Intf::L0cT>& l0c, uint8_t l0PingPongFlag)
{
    if ASCEND_IS_AIC_SCALAR {
        if (self->ctx.l0cPingPongFlag_) {
            self->ctx.l0cPing_.EnQue(l0c);
        } else {
            self->ctx.l0cPong_.EnQue(l0c);
        }
    }

    self->ctx.l0PingPongFlag_ = l0PingPongFlag;
    CrossCoreWaitTail<Intf>(self);
}

template <class Intf, bool hasBias>
static __aicore__ inline void NoNeedComputeHandle(Intf* self)
{
    if (!hasBias) {
        FreeFullLoadL1Tensor<Intf>(self);
        return;
    }

    LocalTensor<typename Intf::SrcAT> l0a;
    LocalTensor<typename Intf::SrcBT> l0b;
    LocalTensor<typename Intf::L0cT> l0c;
    ComputeStart<Intf>(self, l0c);
    uint8_t l0PingPongFlag = self->ctx.l0PingPongFlag_;
    // 有bias场景 加bias再退出
    ComputeForBias<Intf, hasBias>(self, l0a, l0b, l0c, 1, l0PingPongFlag);
    self->ctx.needComputeFlag_ = true;
    FreeFullLoadL1Tensor<Intf>(self);
    ComputeEnd<Intf>(self, l0c, l0PingPongFlag);
}

template <class Intf, bool hasBias>
static __aicore__ inline void Compute(Intf* self)
{
    if (!self->ctx.needComputeFlag_) {
        NoNeedComputeHandle<Intf, hasBias>(self);
        return;
    }

    LocalTensor<typename Intf::SrcAT> l0a;
    LocalTensor<typename Intf::SrcBT> l0b;
    LocalTensor<typename Intf::L0cT> l0c;
    ComputeStart<Intf>(self, l0c);
    uint8_t l0PingPongFlag = self->ctx.l0PingPongFlag_;
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1) {
        ComputeForNoTilingHWk<Intf, hasBias>(self, l0a, l0b, l0c, l0PingPongFlag);
    } else {
        ComputeForTilingHkWk<Intf, hasBias>(self, l0a, l0b, l0c, l0PingPongFlag);
    }
    ComputeEnd<Intf>(self, l0c, l0PingPongFlag);
}

template <class Intf>
static __aicore__ inline void UpdateLocalWLoadInfo(Intf* self, uint64_t globalMStart)
{
    const int64_t strideW = self->ctx.tiling_->strideW;
    const int64_t wo = self->ctx.tiling_->wo;
    const int64_t expandedW = (wo - 1) * strideW + 1;
    const int64_t needStart = static_cast<int64_t>(globalMStart) - self->ctx.tiling_->backpropPadLeft;
    const int64_t needEnd = static_cast<int64_t>(globalMStart) + self->ctx.baseUseM_ -
                            self->ctx.tiling_->backpropPadLeft + self->ctx.kwDilation_ - 1;
    const int64_t clippedStart = needStart > 0 ? needStart : 0;
    const int64_t clippedEnd = needEnd < expandedW ? needEnd : expandedW;
    int64_t firstWo = (clippedStart + strideW - 1) / strideW;
    int64_t lastWo = (clippedEnd + strideW - 1) / strideW;
    firstWo = firstWo < wo ? firstWo : wo - 1;
    lastWo = lastWo <= wo ? lastWo : wo;
    lastWo = lastWo > firstWo ? lastWo : firstWo + 1;

    const int64_t realWo = lastWo - firstWo;
    const int64_t expandedOrigin = firstWo * strideW;
    const int64_t localL1W = (realWo - 1) * strideW + 1;
    const int64_t localPadLeft = expandedOrigin - needStart;
    const int64_t localPadRight = needEnd - expandedOrigin - localL1W;
    self->ctx.localWoStart_ = static_cast<uint32_t>(firstWo);
    self->ctx.realWoSize_ = static_cast<uint32_t>(realWo);
    self->ctx.localL1W_ = static_cast<uint32_t>(localL1W);
    self->ctx.localPadLeft_ = static_cast<uint32_t>(localPadLeft > 0 ? localPadLeft : 0);
    self->ctx.localPadRight_ = static_cast<uint32_t>(localPadRight > 0 ? localPadRight : 0);
    self->ctx.load3d_.mStartPt = 0;
}

template <class Intf>
static __aicore__ inline void UpdateCurHoSize(Intf* self)
{
    // 要从当前核hoStartIdx开始算，普通场景可以跨行，要从GM起点开始计算
    uint32_t curWi = self->ctx.tiling_->wi;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        curWi = self->ctx.splitWi_;
    }

    uint64_t curMIdx = self->ctx.curMStartIdx_ + self->ctx.curMIdx_ * self->ctx.tiling_->baseM;
    uint32_t curHiIdx;
    uint32_t curWiIdx;
    if (curMIdx == 0) {
        curHiIdx = 0;
        curWiIdx = 0;
    } else {
        curHiIdx = curMIdx / curWi;
        curWiIdx = curMIdx - curHiIdx * curWi;
    }
    self->ctx.load3d_.mStartPt = curWiIdx;
    uint32_t hiCal = DivCeil(self->ctx.baseUseM_ + curWiIdx, curWi);
    uint32_t endHoIdx = 0;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
        self->ctx.curHoIdx_ = static_cast<int32_t>(curHiIdx) - self->ctx.tiling_->backpropPadUp;
        endHoIdx = self->ctx.curHoIdx_ + (hiCal + (self->ctx.tiling_->hk - 1) * self->ctx.tiling_->dilationH);
    } else {
        self->ctx.curHoIdx_ = static_cast<int32_t>(curHiIdx) - self->ctx.curBackPropPadUp_;
        endHoIdx = self->ctx.curHoIdx_ +
                   (hiCal + (self->ctx.splitHkList_[self->ctx.splitIndex_] - 1) * self->ctx.tiling_->dilationH);
    }
    UpdateCurHoSizeCore<Intf>(self, endHoIdx);
    if (unlikely(UseLocalWWindow<Intf>(self))) {
        UpdateLocalWLoadInfo<Intf>(self, curMIdx);
    }
}

template <class Intf>
static __aicore__ inline void UpdateKComputeStatus(Intf* self)
{
    if (!self->ctx.needComputeFlag_) {
        // 其他方向要跳过计算，K可以不判断了
        return;
    }
    const uint32_t strideD = self->ctx.tiling_->strideD;
    const int64_t strideDThreshold = self->ctx.tiling_->dout * strideD;
    const bool strideDgtOne = strideD > 1;
    const int64_t DkThreshold = self->ctx.curDkIdx_ + self->ctx.tiling_->singleIterateDk;
    bool isKNeedCompute = false;
    for (uint64_t curKdIdx = self->ctx.curDkIdx_; curKdIdx < DkThreshold; curKdIdx++) {
        // 由于膨胀卷积使dk的位置发生改变，求解dout_idx时，dk_idx需乘上膨胀系数再参与计算，才能求取正确的索引
        int64_t dTmp = self->ctx.curDinIdx_ + self->ctx.tiling_->padFront - curKdIdx * self->ctx.tiling_->dilationD;
        if (dTmp < 0 || (strideDgtOne && (dTmp % strideD > 0)) || dTmp >= strideDThreshold) {
            continue;
        }
        isKNeedCompute = true;
        break;
    }

    self->ctx.needComputeFlag_ = isKNeedCompute;
    if constexpr (Intf::conv3dConfig.loadB1Condition != TPL_GM_TO_L1) {
        UpdateHkComputeStatus<Intf>(self);
    }
}

template <class Intf>
static __aicore__ inline bool CheckFreeA1ForKernelSplit(Intf* self)
{
    // 负 W pad 时各子 kernel 的裁剪区间不同，切换后需重新加载 A1。
    if (self->ctx.tiling_->backpropPadLeft < 0 || self->ctx.tiling_->backpropPadRight < 0) {
        return true;
    }
    // 反向 pad 为 0 的情况。
    if (self->ctx.tiling_->backpropPadUp == 0) {
        for (int splitIndex = 0; splitIndex < self->ctx.tiling_->strideW * self->ctx.tiling_->strideH; splitIndex++) {
            if (self->ctx.subPadUpList_[splitIndex] < 0) {
                return true;
            }
        }
    }
    if (self->ctx.tiling_->backpropPadLeft == 0) {
        for (int splitIndex = 0; splitIndex < self->ctx.tiling_->strideW * self->ctx.tiling_->strideH; splitIndex++) {
            if (self->ctx.subPadLeftList_[splitIndex] < 0) {
                return true;
            }
        }
    }

    return false;
}

template <class Intf>
static __aicore__ inline void UpdateFullLoadL1Status(Intf* self)
{
    if (!self->ctx.isB1FullLoadFlag_ && !self->ctx.isA1FullLoadFlag_) {
        return;
    }
    bool isLastMNIter = self->ctx.curMIdx_ == self->ctx.mIter_ - 1 && self->ctx.curNIdx_ == self->ctx.nIter_ - 1;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        bool isLastRearrangeHWIter = self->ctx.rearrangeWIndex_ == self->ctx.tiling_->strideW - 1 &&
                                     self->ctx.rearrangeHIndex_ == self->ctx.tiling_->strideH - 1;
        self->ctx.isFreeA1_ = isLastRearrangeHWIter || CheckFreeA1ForKernelSplit(self);
        self->ctx.isFreeB1_ = isLastMNIter && self->ctx.tiling_->dk > 1 && isLastRearrangeHWIter;
    } else {
        bool isLastDIter = (self->ctx.tiling_->dk == 1 &&
                            self->ctx.curDinIdx_ == self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_ - 1) ||
                           self->ctx.tiling_->dk > 1;
        bool suppressB1Free = self->ctx.isB1FullLoadFlag_ && self->ctx.tiling_->dk == 1 &&
                              self->ctx.curEnableFullLoad_ && !Intf::conv3dConfig.enableC04Flag &&
                              self->ctx.tiling_->group == 1;
        self->ctx.isFreeB1_ = isLastMNIter && isLastDIter && !suppressB1Free;
    }
}

template <class Intf>
static __aicore__ inline void UpdateL1ComputeInfo(Intf* self)
{
    self->ctx.baseUseM_ = (self->ctx.curMIdx_ + 1 == self->ctx.mIter_) ? self->ctx.tailM_ : self->ctx.tiling_->baseM;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
        uint32_t Hd = (self->ctx.tiling_->hk - 1) * self->ctx.tiling_->dilationH + 1;
        uint32_t Wd = (self->ctx.tiling_->wk - 1) * self->ctx.tiling_->dilationW + 1;
        // load3d指令的padList[3]固定为255
        uint32_t backpropPadDown = self->ctx.tiling_->backpropPadDown > 255 ? self->ctx.tiling_->backpropPadDown : 255;
        uint32_t Hp = self->ctx.hoExpand_ + self->ctx.tiling_->backpropPadUp + backpropPadDown;
        uint32_t Wp = (self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW + 1 +
                      self->ctx.tiling_->backpropPadLeft + self->ctx.tiling_->backpropPadRight;
        uint64_t M = (Hp - Hd + 1) * (Wp - Wd + 1);
        if (unlikely(M < self->ctx.baseUseM_) && self->ctx.mIter_ == 1) {
            self->ctx.baseUseM_ = M;
        }
    }
    self->ctx.baseUseN_ = (self->ctx.curNIdx_ + 1 == self->ctx.nIter_) ? self->ctx.tailN_ : self->ctx.tiling_->baseN;
    self->ctx.needComputeFlag_ = true;
    RefreshHkWkDivisor<Intf>(self); // 块边界收口刷新: 除数随块内首子kernel状态取快照
    UpdateCurHoSize<Intf>(self);
    UpdateKComputeStatus<Intf>(self);
    UpdateFullLoadL1Status<Intf>(self);
}

template <class Intf>
static __aicore__ inline void UpdateSplitKTail(Intf* self, uint32_t kIdx)
{
    if (kIdx + self->ctx.tiling_->kSegment < self->ctx.tiling_->coutG) {
        return;
    }
    self->ctx.isLastKSegment_ = true;
    self->ctx.singleShapeCout_ = self->ctx.tiling_->kSegmentTail;
    uint64_t tmpSingleCoreK = 0;
    uint32_t singleShapeCout1 = DivCeilC0<Intf>(self, self->ctx.singleShapeCout_);
    tmpSingleCoreK = singleShapeCout1 * self->ctx.singleShapeHWk_ * self->ctx.tiling_->c0;

    self->ctx.kIter_ = DivCeil(tmpSingleCoreK, self->ctx.tiling_->baseK);
    self->ctx.tailK_ = tmpSingleCoreK - (self->ctx.kIter_ - 1) * self->ctx.tiling_->baseK;
    self->ctx.kIterStepKaTail = (DivCeil(self->ctx.kIter_, self->ctx.curStepKa_) - 1) * self->ctx.curStepKa_;
    self->ctx.kIterStepKbTail = (DivCeil(self->ctx.kIter_, self->ctx.curStepKb_) - 1) * self->ctx.curStepKb_;

    self->ctx.stepKaTail = self->ctx.kIter_ - self->ctx.kIterStepKaTail;
    self->ctx.stepKbTail = self->ctx.kIter_ - self->ctx.kIterStepKbTail;
}

template <class Intf>
static __aicore__ inline void CalcInWorkspace(Intf* self, const GlobalTensor<typename Intf::DstT>& output)
{
    // 无需在workspace上累加的场景不需要搬出
    if (!self->ctx.useUbAccumForSplitK_) {
        return;
    }
    // 无需计算场景不需要搬出
    if (!self->ctx.needComputeFlag_) {
        return;
    }
    if ASCEND_IS_AIV_SCALAR {
        CvCrossCoreWait<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
        AccumulateSegmentOnWorkspace<Intf>(self, output);
    }
}

template <class Intf>
static __aicore__ inline void SetDequantScale(Intf* self)
{
    bool hasVectorScale = false;
    if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        hasVectorScale = self->ctx.tiling_->quantMode0 ==
                         static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT);
    }
#ifdef DTYPE_Y1
    using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
    if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        hasVectorScale = hasVectorScale || (self->ctx.hasSecondOutput_ &&
                                            self->ctx.tiling_->quantMode1 ==
                                                static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT));
    }
#endif
    if (hasVectorScale) {
        event_t eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::FIX_MTE2));
        SetFlag<HardEvent::FIX_MTE2>(eventId);
        WaitFlag<HardEvent::FIX_MTE2>(eventId);
        Convolution3DBackpropFunc::FullLoadToScaleL1<Intf>(self);
    }
}

template <class Intf, bool sync>
static __aicore__ inline void CalcSplitK_(Intf* self, uint8_t& enAtomic,
                                          const GlobalTensor<typename Intf::DstT>& output, bool hasBias)
{
    // calRound多轮场景重置标志位
    self->ctx.isLastKSegment_ = false;
    // bias 需计算singlecoreM部分
    int32_t computeBiasTimes = (self->ctx.tiling_->singleCoreM - 1) / self->ctx.tiling_->baseM;

    if (unlikely(hasBias)) {
        self->ctx.computeBiasOnce_ = false;
    }
    for (uint32_t kIdx = self->ctx.curCoutStartIdx_; kIdx < self->ctx.tiling_->coutG;
         kIdx += self->ctx.tiling_->kSegment) {
        self->ctx.curCoutStartIdx_ = kIdx;
        UpdateSplitKTail<Intf>(self, kIdx);
        // fp32: 使用atomic累加到GM; 非fp32: 使用atomic累加到workspace
        enAtomic = (kIdx == 0) ? 0 : 1;
        uint32_t iterCnt = 0;
        while (self->template Iterate<sync>(false, hasBias)) {
            self->ctx.realMSize_ = (iterCnt++ != 0) ? self->ctx.tiling_->singleCoreM : self->ctx.baseUseM_;
            self->template GetTensorC<sync>(output, enAtomic);
            if (unlikely(hasBias && computeBiasTimes > 0)) {
                self->ctx.computeBiasOnce_ = false;
                computeBiasTimes -= 1;
            }
        }
        self->template VecPostProcess<sync>(output, enAtomic);
        self->ctx.isFirstIter_ = true;
    }
    CalcInWorkspace<Intf>(self, output);
}

template <class Intf>
struct Init {
    // 定义call函数的默认重载函数，支持任意类型任意数量的参数
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const Conv3DBackpropInputArch35TilingData& tiling,
                                       const bool hasBias, const bool hasSecondOutput = false)
    {
        self->ctx.hasBias_ = hasBias;
#ifdef DTYPE_Y1
        self->ctx.hasSecondOutput_ = hasSecondOutput;
#endif
        // kernel侧通过ctx持有tiling指针，供后续全流程访问，避免向kernel内部逐层传递引用
        self->ctx.tiling_ = &(tiling);
        self->ctx.isLocalW_ = self->ctx.tiling_->enableLocalW == 1;
        self->ctx.curEnableFullLoad_ = self->ctx.tiling_->enableFullLoad;
        if (self->ctx.tiling_->hf32Flag) {
            SetHF32Mode(true);
        }
        CheckTiling<Intf>(self);
        InitParams<Intf>(self);
        InitTque<Intf>(self, hasBias);
        // kernel拆分、切Dk、C04场景，Init()先空下一个CrossCoreSetFlag()来保证End()里下的CrossCoreWaitFlag()可以成对
        CrossCoreSetHeadForMix<Intf>(self);
    }
};

template <class Intf>
struct FreeBiasTensor {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self)
    {
        if ASCEND_IS_AIC_SCALAR {
            self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
            self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
        }
    }
};

template <class Intf>
struct SetWeight {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::SrcBT>& weight)
    {
        self->ctx.weightGlobal_ = weight;
    }
};

template <class Intf>
struct SetOutBackprop {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::SrcAT>& outBackprop)
    {
        self->ctx.outBackPropGlobal_ = outBackprop;
    }
};

template <class Intf>
struct SetBias {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::BiasT>& bias)
    {
        self->ctx.biasGlobal_ = bias;
    }
};

template <class Intf>
struct SetScale {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::ScaleT0>& scale)
    {
        self->ctx.scale0Global_ = scale;
    }
};

template <class Intf>
struct SetSingleShape {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint64_t singleShapeM, uint64_t singleShapeK, uint32_t singleShapeN,
                                       uint32_t singleShapeD)
    {
        if (self->ctx.singleShapeDin_ != singleShapeD) {
            self->ctx.singleShapeDin_ = singleShapeD;
        }

        if (self->ctx.singleShapeM_ != singleShapeM) {
            self->ctx.singleShapeM_ = singleShapeM;
            InitStepMParams<Intf>(self);
        }

        if (self->ctx.singleShapeCin_ != singleShapeN) {
            self->ctx.singleShapeCin_ = singleShapeN;
            InitStepNParams<Intf>(self);
        }

        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
            self->ctx.singleShapeCout_ = singleShapeK / self->ctx.singleShapeHWk_;
            InitStepKParams<Intf>(self);
        } else {
            if (self->ctx.singleShapeCout_ * self->ctx.singleShapeHWk_ != singleShapeK) {
                self->ctx.singleShapeCout_ = singleShapeK / self->ctx.singleShapeHWk_;
                InitStepKParams<Intf>(self);
            }
        }

        if (self->ctx.tiling_->enlarge > 1) {
            self->ctx.curEnlarge = self->ctx.singleShapeCout_ / (self->ctx.tiling_->cout / self->ctx.tiling_->oriGroup);
            self->ctx.curEnlargeCin1_ = DivCeil16(self->ctx.curEnlarge *
                                                  (self->ctx.tiling_->cin / self->ctx.tiling_->oriGroup));
        }
    }
};

template <class Intf>
struct SetStartIdx {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint32_t curDinStartIdx, int64_t curMStartIdx,
                                       int32_t curCinStartIdx, int32_t curCoutStartIdx)
    {
        // 需要增加入参的startDinIdx判断，否则无法确定padding和补0问题
        // 增加入参，传参判断
        self->ctx.curDinStartIdx_ = curDinStartIdx;
        self->ctx.curMStartIdx_ = curMStartIdx;
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
            self->ctx.curHoStartIdx_ = static_cast<int32_t>(curMStartIdx / self->ctx.tiling_->wi) -
                                       self->ctx.tiling_->backpropPadUp;
        } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
            self->ctx.curBackPropPadUp_ = self->ctx.tiling_->backpropPadUp >> 1;
            self->ctx.curHoStartIdx_ = static_cast<int32_t>(curMStartIdx / (self->ctx.splitWi_)) -
                                       self->ctx.curBackPropPadUp_;
        } else {
            self->ctx.curHoStartIdx_ = static_cast<int32_t>(curMStartIdx / self->ctx.tiling_->wi) -
                                       self->ctx.curBackPropPadUp_;
        }
        self->ctx.curCinStartIdx_ = curCinStartIdx;
        self->ctx.curCoutStartIdx_ = curCoutStartIdx;
    }
};

template <class Intf>
struct SetBatchCoreIdx {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint32_t batchCoreIdx) { self->ctx.curBatchCoreIdx_ = batchCoreIdx; }
};

template <class Intf>
static __aicore__ inline void InitFirstIterState(Intf* self)
{
    if (unlikely(self->ctx.vecGroupEnlarge_)) {
        // 初始化 AIV transdata 迭代器。
        self->ctx.groupIterIdx_ = 0;
    }
    self->ctx.needComputeFlag_ = true;
    self->ctx.curMIdx_ = 0;
    self->ctx.curNIdx_ = 0;
    self->ctx.curDinIdx_ = self->ctx.curDinStartIdx_;
    self->ctx.curDkIdx_ = 0;
    self->ctx.curHoIdx_ = self->ctx.curHoStartIdx_;
    self->ctx.isFirstIter_ = false;
    self->ctx.isLastIter_ = (self->ctx.mIter_ <= 1 && self->ctx.nIter_ <= 1 &&
                             self->ctx.curDinIdx_ + 1 >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) ?
                                1 :
                                0;
    self->ctx.isLoadA1_ = true;
    self->ctx.isFreeA1_ = false;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        self->ctx.rearrangeHIndex_ = 0;
        self->ctx.rearrangeWIndex_ = 0;
        self->ctx.splitHIndex_ = self->ctx.splitHStartIndex_;
        self->ctx.splitWIndex_ = self->ctx.splitWStartIndex_;
        if (self->ctx.tiling_->dk > 1) { // dk等于1时，全载时无需重复加载B矩阵
            self->ctx.isLoadB1_ = true;
            self->ctx.isFreeB1_ = false;
        }
    } else {
        if (!self->ctx.isB1FullLoadFlag_ || self->ctx.tiling_->dk > 1 || Intf::conv3dConfig.enableC04Flag ||
            !self->ctx.curEnableFullLoad_ || self->ctx.tiling_->group != 1) {
            self->ctx.isLoadB1_ = true;
            self->ctx.isFreeB1_ = false;
        }
    }
}

template <class Intf>
static __aicore__ inline bool ProcessKernelSplitIteration(Intf* self, bool hasBias)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        if (!IterateForKernelSplit<Intf>(self)) {
            return false;
        }
        UpdateFullLoadL1Status<Intf>(self);
        if (unlikely(self->ctx.tiling_->hk == 1)) {
            if (unlikely(hasBias && self->ctx.needComputeFlag_)) {
                self->ctx.needComputeFlag_ = false;
                Compute<Intf, true>(self);
            }
            return true;
        }
        if (unlikely(hasBias)) {
            Compute<Intf, true>(self);
        } else {
            Compute<Intf, false>(self);
        }
        return true;
    }
    return false;
}

template <class Intf>
static __aicore__ inline bool AdvanceIterIndices(Intf* self)
{
    if (++self->ctx.curMIdx_ >= self->ctx.mIter_) {
        self->ctx.curMIdx_ = 0;
        if (++self->ctx.curNIdx_ >= self->ctx.nIter_) {
            self->ctx.curNIdx_ = 0;
            if (++self->ctx.curDinIdx_ >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) {
                return false;
            }
        }
    }
    // 预判本iterate是否块内最后一个(M/N/Din全到尾): 预取触发点据此限定时机,
    // 避免预取数据被块内后续iterate错消费(见isLastIter_字段注释)
    self->ctx.isLastIter_ = (self->ctx.curMIdx_ + 1 >= self->ctx.mIter_ && self->ctx.curNIdx_ + 1 >= self->ctx.nIter_ &&
                             self->ctx.curDinIdx_ + 1 >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) ?
                                1 :
                                0;
    return true;
}
// 跨块A1+B1预取的武装(块间调用, 非K循环关键路径): 换入下一基本块首iterate状态,
// 预计算A1(Dn2NzParams/源偏移/目的偏移/清零标志)与B1(cin/cout尺寸)的全部搬运参数存入shadow,
// K循环触发点(CrossBlockPreloadA1)仅执行AllocTensor+DataCopy+EnQue。
// 此处Calc会写ctx.load3d_/realWoSize_等(下一块值), 当前块的kIdx=0加载会随即覆写, 安全。
// 门控(缺一不可, 与触发点解耦后在此统一判定):
// - 模板: 非KS-H + GM_TO_L1 + 非C04 + 非ENLARGE + xType(NCDHW/NDHWC) + 非int8
// - 运行时: 非splitK/ksCoutFullLoad/fullLoad, al1Pbuffer>1, ORDER_N, singleShapeDin==1
//   (host tiling 对 D 一律按单平面分块, 该门通常恒成立; dk>1 由 isLastKd 守卫准入),
//   任意mIter/nIter(触发点限定最后iterate末K窗口, 见ComputeL1APreLoad的isLastIter_守卫)
// 跨块预取特性门控(供块类在调用PrefetchNextRoundA1Head之前前置判断):
// 不满足时整块跳过下一块参数预计算, 避免白付索引换入换出/偏移重算的标量开销。
// 与ArmCrossBlockPreload内部的完整门控保持一致(在相同时间点读相同ctx字段)。
// 各 loadB2Condition 布局(REVERSE_ONLY/TRANSPOSE_*)均放开: REVERSE_ONLY 曾按
// "B侧MTE2快, 仅L0C乒乓才可能暴露MTE2边界" 保守整体关闭; memory-bound(大kIter)
// 场景的块间隙MTE2等待在该布局同样存在, 预取仍有实际收益, 故与其他布局一致放开,
// 仅保留 REVERSE_ONLY 下 cl0Pbuffer>1 的约束。
template <class Intf>
static __aicore__ inline bool IsCrossBlockPreloadEligible(Intf* self)
{
    constexpr bool preloadXTypeOk = (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW ||
                                     Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC);
    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_H &&
                  Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 && !Intf::conv3dConfig.enableC04Flag &&
                  preloadXTypeOk && !std::is_same<typename Intf::SrcBT, int8_t>::value) {
        if (unlikely(self->ctx.vecGroupEnlarge_)) { // ENLARGE 运行时路由, constexpr 不可调运行时函数
            return false;
        }
        return !(self->ctx.enableSplitK_ || self->ctx.curEnableFullLoad_ || self->ctx.tiling_->al1Pbuffer <= 1 ||
                 self->ctx.tiling_->bl1Pbuffer <= 1);
    }
    return false;
}

template <class Intf>
static __aicore__ inline void ArmCrossBlockPreloadImpl(Intf* self, uint64_t nextMStart, uint64_t nextDin,
                                                       int32_t nextHoStart, uint32_t nextMIter, uint32_t nextTailM,
                                                       uint32_t nextSingleCin, uint8_t nextSameWeightB,
                                                       uint32_t nextBatchCoreIdx);
template <class Intf>
static __aicore__ inline void ArmCrossBlockPreload(Intf* self, uint64_t nextMStart, uint64_t nextDin,
                                                   int32_t nextHoStart, uint32_t nextMIter, uint32_t nextTailM,
                                                   uint32_t nextSingleCin, uint8_t nextSameWeightB,
                                                   uint32_t nextBatchCoreIdx)
{
    ArmCrossBlockPreloadImpl<Intf>(self, nextMStart, nextDin, nextHoStart, nextMIter, nextTailM, nextSingleCin,
                                   nextSameWeightB, nextBatchCoreIdx);
}
// 武装推迟形态: 参数由块头打包进 ctx(xblkArm*), K循环首迭代触发
template <class Intf>
static __aicore__ inline void ArmCrossBlockPreloadFromCtx(Intf* self)
{
    ArmCrossBlockPreloadImpl<Intf>(self, self->ctx.xblkArmNextBlkMStart_, self->ctx.xblkArmNextBlkDinIdx_,
                                   self->ctx.xblkArmNextBlkHoStartIdx_, self->ctx.xblkArmNextBlkMIter_,
                                   self->ctx.xblkArmNextBlkTailM_, self->ctx.xblkArmNextBlkCinUse_,
                                   self->ctx.xblkArmNextBlkSameWeight_, self->ctx.xblkArmNextBlkBatchCoreIdx_);
}

template <class Intf>
static __aicore__ inline void ArmCrossBlockPreloadImpl(Intf* self, uint64_t nextMStart, uint64_t nextDin,
                                                       int32_t nextHoStart, uint32_t nextMIter, uint32_t nextTailM,
                                                       uint32_t nextSingleCin, uint8_t nextSameWeightB,
                                                       uint32_t nextBatchCoreIdx)
{
    // 允许 KS-HW: 块边界的 split 状态自同步(见IsCrossBlockPreloadEligible注释),
    // 武装点所见 splitIndex_/filterW/H/kIter_/stepK 即下一块首子kernel的正确值;
    // 新增 nextBatchCoreIdx 换入: KS-HW 的 CalcCurHoSize4KernelSplit 末批 curHoSize 收缩
    // 依赖 curBatchCoreIdx_(NO_SPLIT 不读该字段, 换入无副作用)
    constexpr bool armXTypeOk = (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW ||
                                 Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC);
    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_H &&
                  Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 && !Intf::conv3dConfig.enableC04Flag &&
                  armXTypeOk && !std::is_same<typename Intf::SrcBT, int8_t>::value) {
        if (unlikely(self->ctx.vecGroupEnlarge_)) { // ENLARGE 运行时路由, constexpr 不可调运行时函数
            return;
        }
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (self->ctx.tiling_->cl0Pbuffer <= 1) {
                return;
            }
        }
        if (unlikely(self->ctx.enableSplitK_ || self->ctx.curEnableFullLoad_ || self->ctx.tiling_->al1Pbuffer <= 1 ||
                     self->ctx.tiling_->bl1Pbuffer <= 1)) {
            return;
        }
        if ASCEND_IS_AIC_SCALAR {
            // save 当前块的寻址与迭代字段(GM基址无需换入: Calc只计算偏移, 触发点用shadow基址)
            auto savedMStart = self->ctx.curMStartIdx_;
            auto savedHoStart = self->ctx.curHoStartIdx_;
            auto savedMIdx = self->ctx.curMIdx_;
            auto savedNIdx = self->ctx.curNIdx_;
            auto savedDin = self->ctx.curDinIdx_;
            auto savedMIter = self->ctx.mIter_;
            auto savedTailM = self->ctx.tailM_;
            auto savedSingleCin = self->ctx.singleShapeCin_;
            auto savedBatchCoreIdx = self->ctx.curBatchCoreIdx_;
            auto savedLoad3d = self->ctx.load3d_;
            auto savedRealWoSize = self->ctx.realWoSize_;
            // 武装推迟后触发点位于当前块 K 循环内: 以下字段被换入期间的重算覆写,
            // 且当前循环/块尾仍要消费, 一并保存恢复(原头上武装由当前块入口重算自然覆盖)
            auto savedBaseUseM = self->ctx.baseUseM_;
            auto savedBaseUseN = self->ctx.baseUseN_;
            auto savedNeedCompute = self->ctx.needComputeFlag_;
            auto savedCurHoIdx = self->ctx.curHoIdx_;
            auto savedCurHoSize = self->ctx.curHoSize_;
            auto savedIsFreeA1 = self->ctx.isFreeA1_;
            auto savedIsFreeB1 = self->ctx.isFreeB1_;
            // 切换到下一块(其首个iterate的状态)
            self->ctx.curMStartIdx_ = nextMStart;
            self->ctx.curHoStartIdx_ = nextHoStart;
            self->ctx.curMIdx_ = 0;
            self->ctx.curNIdx_ = 0;
            self->ctx.curDinIdx_ = nextDin;
            self->ctx.mIter_ = nextMIter;
            self->ctx.tailM_ = nextTailM;
            self->ctx.singleShapeCin_ = nextSingleCin;
            self->ctx.curBatchCoreIdx_ = nextBatchCoreIdx;
            // 切入下一块窗0的 W-left 状态: Calc 的 load3d padList/woOffset 读
            // curWoLeftIdx_(跨窗字段, 块头不重置), 块头武装时该字段是上一块
            // 尾窗残留, 不切入则预取拷贝分形错误 -> 消费块首两个 m-block 损坏
            if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
                self->ctx.curWkIdx_ = 0;
                self->ctx.curWoLeftIdx_ = self->ctx.kwDilation_ - 1 - self->ctx.tiling_->backpropPadLeft +
                                          (nextMStart % self->ctx.tiling_->wi);
            }
            UpdateL1ComputeInfo<Intf>(self);
            if (likely(self->ctx.needComputeFlag_)) {
                int64_t nextDoutIdx = 0;
                if (likely(CalcCurDoutIdx<Intf>(self, 0, nextDoutIdx))) {
                    uint64_t srcOff = 0;
                    uint64_t dstOff = 0;
                    bool zeroInit = false;
                    bool a1ParamsOk = false;
                    if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
                        Convolution3DBackpropFunc::CalcA1Dn2NzLoadParams<Intf, false>(
                            self, 0, static_cast<uint32_t>(nextDoutIdx), self->ctx.xblkDn2NzA_, srcOff, dstOff,
                            zeroInit);
                        a1ParamsOk = self->ctx.xblkDn2NzA_.dnNum > 0;
                    } else {
                        Convolution3DBackpropFunc::CalcA1Nd2NzLoadParams<Intf>(
                            self, 0, static_cast<uint32_t>(nextDoutIdx), self->ctx.xblkNd2NzA_, srcOff, dstOff,
                            zeroInit);
                        a1ParamsOk = self->ctx.xblkNd2NzA_.ndNum > 0;
                    }
                    if (a1ParamsOk) {
                        self->ctx.xblkASrcOff_ = srcOff;
                        self->ctx.xblkADstOff_ = dstOff;
                        self->ctx.xblkAZeroInit_ = zeroInit ? 1 : 0;
                        self->ctx.xblkB1Ok_ = 0;
                        // 下一块load3d_/realWoSize_快照: skip分支拷贝替代完整Calc重算
                        self->ctx.xblkLoad3d_ = self->ctx.load3d_;
                        // kExtension修正: 武装时点ctx.load3d_.kExtension是当前块K循环末尾
                        // 残留的尾窗值, 下一块kIdx=0窗口的正确值应为kIter_>1?baseK:tailK
                        // (对齐UpdateL1KParams的kIdx==0分支)
                        self->ctx.xblkLoad3d_.kExtension = (self->ctx.kIter_ > 1) ? self->ctx.tiling_->baseK :
                                                                                    self->ctx.tailK_;
                        self->ctx.xblkRealWoSize_ = self->ctx.realWoSize_;
                        if (self->ctx.tiling_->bl1Pbuffer > 1) {
                            // B1内容随(kd,hk,wk)位置变化(LoadToB1源偏移含curDkIdx/curHkIdx_/curWkIdx_),
                            // 消费块LoadToB1整体跳过、所有位置复用同一驻留切片, 仅当块内
                            // 单一kernel位置(dkHkWk==1)时内容不变才正确; 多位置块(如kd=3且
                            // strideD=2的双kd贡献平面)会消费到错误权重切片, 此类场景回退为跨块B头预取
                            // 门控kIter_<=curStepKb_限定单组驻留: 双组驻留存在未定位根因的精度
                            // 缺陷, 保守只放开单组; kIter超出门控的块回退为跨块B头预取。
                            // b1Keep 仅限 NO_SPLIT: KS-HW 块内其余子kernel的 B1
                            // 装载(strideH*strideW-1次)会循环覆写 ping-pong 槽, 驻留 tensor
                            // 无法存活到下一块, 强制走跨块B头预取
                            if (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL && nextSameWeightB != 0 &&
                                self->ctx.kIter_ <= self->ctx.curStepKb_ && self->ctx.dkHkWk_ == 1) {
                                // B1块间驻留复用: 下一块权重切片与本块相同(offsetB_相等),
                                // 触发点不预取B头, 下一块kIdx=0起直接复用L1驻留数据,
                                // 消除每块2次NCDHW跨步B搬运(碎片化访问, 带宽主要构成)。
                                // 门控kIter_<=2*stepKb: 每块B1组数<=2时头/二组各占一个
                                // ping-pong槽且组内不被后续组覆写; 组数>2时槽被循环覆写,
                                // 无法驻留, 回退为跨块B头预取
                                self->ctx.b1KeepNext_ = 1;
                            } else {
                                // B头部(kIdx=0,kd=0,hk=0,wk=0)的GM源偏移恒为0, 仅预计算尺寸
                                self->ctx.xblkCinSize_ = CalcCurCinSizeB1(self, 0);
                                uint32_t nextCoutIdx = 0;
                                Convolution3DBackpropFunc::CalcCoutIndexAndSizeB1<Intf, false>(self, 0, nextCoutIdx,
                                                                                               self->ctx.xblkCoutSize_);
                                self->ctx.xblkB1Ok_ = 1;
                            }
                        }
                        self->ctx.xblkPreloadValid_ = 1;
                    }
                }
            }
            // restore 当前块(派生字段无需重算: 当前块kIdx=0的加载会重新初始化load3d_等)
            self->ctx.curMStartIdx_ = savedMStart;
            self->ctx.curHoStartIdx_ = savedHoStart;
            self->ctx.curMIdx_ = savedMIdx;
            self->ctx.curNIdx_ = savedNIdx;
            self->ctx.curDinIdx_ = savedDin;
            self->ctx.mIter_ = savedMIter;
            self->ctx.tailM_ = savedTailM;
            self->ctx.singleShapeCin_ = savedSingleCin;
            self->ctx.curBatchCoreIdx_ = savedBatchCoreIdx;
            self->ctx.load3d_ = savedLoad3d;
            self->ctx.realWoSize_ = savedRealWoSize;
            self->ctx.baseUseM_ = savedBaseUseM;
            self->ctx.baseUseN_ = savedBaseUseN;
            self->ctx.needComputeFlag_ = savedNeedCompute;
            self->ctx.curHoIdx_ = savedCurHoIdx;
            self->ctx.curHoSize_ = savedCurHoSize;
            self->ctx.isFreeA1_ = savedIsFreeA1;
            self->ctx.isFreeB1_ = savedIsFreeB1;
            // 除数快照随现场恢复(switch-in 期间 UpdateL1ComputeInfo 已按下一块刷新):
            // splitIndex_ 未被 Arm 换动, 按当前块状态重取
            RefreshHkWkDivisor<Intf>(self);
        }
    }
}

// 跨块A1+B1预取触发(K循环最后一个slot组边界调用): 全部参数已由ArmCrossBlockPreload
// 预计算, 此处仅AllocTensor+DataCopy+EnQue(~40条指令), 不做ctx换入换出与参数重算,
// scalar overhead in the K-loop critical path would negate MTE2 overlap gains.
// B侧搬运较慢(DHWCN/分片权重碎片化访问), 是块间隙的主要构成, 必须与A侧一并提前。
//
// B1头预取死锁修复: 触发点(A侧预载耗尽)可能早于B侧预载耗尽(stepKb<stepKa时),
// 此时B1队列需同时容纳当前窗口+B头+同迭代的B预载窗口 = 3槽 > 2槽深度 → AllocTensor
// 自旋等待永不满足(FreeTensor在同一标量线程的后续迭代, 循环等待死锁)。
// 修复: 仅当 kIdx+stepKb >= kIter(B侧预载窗口同迭代已耗尽, 无后续B预载冲突)时
// 才执行B1头预取; 否则跳过, 下一块正常自装载。
template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CrossBlockPreloadA1(Intf* self, uint64_t kIdx, bool b1DirectActive)
{
    if (unlikely(self->ctx.xblkPreloadValid_ == 0)) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        // consume-once
        self->ctx.xblkPreloadValid_ = 0;
        // A1头部: 占用当前块刚释放的ping slot
        auto useA1Buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
        if (unlikely(self->ctx.xblkAZeroInit_ != 0)) {
            InitZeroValue<Intf, typename Intf::SrcAT>(self, useA1Buf, true);
        }
        if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            DataCopy(useA1Buf[self->ctx.xblkADstOff_], self->ctx.xblkOutBp_[self->ctx.xblkASrcOff_],
                     self->ctx.xblkDn2NzA_);
        } else {
            DataCopy(useA1Buf[self->ctx.xblkADstOff_], self->ctx.xblkOutBp_[self->ctx.xblkASrcOff_],
                     self->ctx.xblkNd2NzA_);
        }
        self->ctx.inQueL1A_.EnQue(useA1Buf);
        self->ctx.a1HeadPreloaded_ = 1;
        // B1头部: B ping slot与A ping同时释放
        // B1头安全条件: kIdx+stepKb >= kIter(同迭代B侧无预载冲突)
        if (likely(self->ctx.xblkB1Ok_ != 0 && !b1DirectActive && kIdx + self->ctx.curStepKb_ >= self->ctx.kIter_)) {
            // b1Direct 活跃时禁用 B1 头预取: 直连窗直写乒乓槽(绕过队列簿记),
            // 此处 Alloc 会拿到与直连窗在用的相同物理槽 -> 尾窗 B1 被污染
            auto savedWeightB = self->ctx.weightGlobal_;
            self->ctx.weightGlobal_ = self->ctx.xblkWeightB_;
            // KS-HW 的 B 头装载函数(LoadToB1Dn2NzTransposeForKernelSplitHW/
            // Nd2NzForKernelSplit)内部读 ctx.splitH/WIndex_/splitIndex_ 决定子kernel重排
            // 几何与权重源偏移; 触发点处于块内最后子kernel(状态为末子kernel), 需临时切回
            // 首子kernel(split start)状态 — 该三元组在块边界自同步, 此处镜像武装点所见
            uint32_t savedSplitHIdx = 0;
            uint32_t savedSplitWIdx = 0;
            uint32_t savedSplitIdx = 0;
            if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
                savedSplitHIdx = self->ctx.splitHIndex_;
                savedSplitWIdx = self->ctx.splitWIndex_;
                savedSplitIdx = self->ctx.splitIndex_;
                self->ctx.splitHIndex_ = self->ctx.splitHStartIndex_;
                self->ctx.splitWIndex_ = self->ctx.splitWStartIndex_;
                self->ctx.splitIndex_ = self->ctx.splitHStartIndex_ * self->ctx.tiling_->strideW +
                                        self->ctx.splitWStartIndex_;
                RefreshHkWkDivisor<Intf>(self); // 临时切回首子kernel: 除数快照随切(消费点读快照)
            }
            auto useB1Buf = self->ctx.inQueL1B_.template AllocTensor<typename Intf::SrcBT>();
            Convolution3DBackpropFunc::IssueB1HeadCopy<Intf>(self, self->ctx.xblkCinSize_, self->ctx.xblkCoutSize_,
                                                             useB1Buf);
            self->ctx.inQueL1B_.EnQue(useB1Buf);
            if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
                self->ctx.splitHIndex_ = savedSplitHIdx;
                self->ctx.splitWIndex_ = savedSplitWIdx;
                self->ctx.splitIndex_ = savedSplitIdx;
                RefreshHkWkDivisor<Intf>(self); // 恢复末子kernel状态: 除数快照随切回
            }
            self->ctx.weightGlobal_ = savedWeightB;
            self->ctx.b1HeadPreloaded_ = 1;
        }
    }
}

template <class Intf, bool sync>
struct Iterate {
    // 一次iterate计算(baseM, baseN, baseD)，当前baseD=1
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline bool call(Intf* self, bool enPartialSum, bool hasBias)
    {
        /*
        |   <---------singleShapeM------->        |
        |  <---L1A_ping--->  |  <---L1A_pong--->  |
        |_L0A1_|_L0A2_|_L0A3_|_L0A4_|_L0A5_|_L0A6_|
        ↑  <--curStepM_-->    |                    ↑
        curML0Idx_            ↑                  mIter_
        curML1Idx_        next_curML1Idx

        |   <---------singleShapeN------->        |
        |  <---L1B_ping--->  |  <---L1B_pong--->  |
        |_L0B1_|_L0B2_|_L0B3_|_L0B4_|_L0B5_|_L0B6_|
        ↑  <--curStepN_-->    |                    ↑
        curNL0Idx_            ↑                   nIter_
        curNL1Idx_       next_curNL1Idx

        order_N表示L1上驻留B循环A，顺序为L1A_ping * L1B_ping, L1A_pong * L1B_ping，L1A_ping * L1B_pong，L1A_pong *
        L1B_pong L0上也是驻留B，循环A order_N: L0A1*L0B1, L0A2*L0B1, L0A3*L0B1, L0A1*L0B2 …………
        L0A3*L0B3，L0A4*L0B1，L0A5*L0B1 …… L0A6*L0B6 order_M: L0A1*L0B1, L0A1*L0B2, L0A1*L0B3, L0A2*L0B1 …………
        L0A3*L0B3，L0A1*L0B4，L0A1*L0B5 …… L0A6*L0B6
        */
        // 更新idx，用L1、L1step、L0三个指针控制走位和计算offset，表示计算第几个mL0 * baseN
        if (unlikely(hasBias && !self->ctx.enableSplitK_)) {
            self->ctx.computeBiasOnce_ = false;
        }
        if (unlikely(self->ctx.isFirstIter_)) {
            InitFirstIterState<Intf>(self);
        } else {
            if (ProcessKernelSplitIteration<Intf>(self, hasBias)) {
                return true;
            }
            if (!AdvanceIterIndices<Intf>(self)) {
                return false;
            }
        }

        UpdateL1ComputeInfo<Intf>(self);
        if (unlikely(hasBias)) {
            Compute<Intf, true>(self);
        } else {
            Compute<Intf, false>(self);
        }
        return true;
    }
};

template <class Intf, bool sync>
struct IterateAll {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output, uint8_t enAtomic,
                                       bool fullLoadBiasFlag_, bool freeBiasFlag_)
    {
        bool hasBias = self->ctx.hasBias_;
        if (unlikely(hasBias && self->ctx.tiling_->isBiasFullLoad)) {
            if (freeBiasFlag_) {
                if ASCEND_IS_AIC_SCALAR {
                    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
                    self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
                }
            }
            if (fullLoadBiasFlag_) {
                Convolution3DBackpropFunc::FullLoadBias<Intf>(self);
            }
        }
        SetDequantScale<Intf>(self);
        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_HW) {
            if (self->ctx.enableSplitK_) {
                CalcSplitK_<Intf, sync>(self, enAtomic, output, hasBias);
            } else {
                while (self->template Iterate<sync>(false, hasBias)) {
                    self->template VecPreProcess<sync>(output, enAtomic);
                    self->template GetTensorC<sync>(output, enAtomic);
                    self->template VecPostProcess<sync>(output, enAtomic);
                }
            }
        } else {
            self->template IterateAllForKernelSplit<sync>(output, enAtomic);
        }

        if ASCEND_IS_AIC_SCALAR {
            if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (self->ctx.tiling_->quantMode0 ==
                    static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                    self->ctx.scale0L1Que_.FreeTensor(self->ctx.scale0L1Buf_);
                }
            }
#ifdef DTYPE_Y1
            using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
            if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (self->ctx.hasSecondOutput_ &&
                    self->ctx.tiling_->quantMode1 ==
                        static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                    self->ctx.scale1L1Que_.FreeTensor(self->ctx.scale1L1Buf_);
                }
            }
#endif
        }
        self->ctx.isFirstIter_ = true;
    }
};

template <class Intf, bool sync>
struct GetTensorC {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                       uint8_t enAtomic = 0, bool enSequentialWrite = false)
    {
        LoadL0c2Gm<Intf>(self, output, enAtomic, enSequentialWrite);
    }
};

template <class Intf, bool sync>
struct VecPreProcess {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                       uint8_t enAtomic = 0, bool enSequentialWrite = false)
    {
        if (unlikely(self->ctx.enableSplitDk_)) {
            if ASCEND_IS_AIC_SCALAR {
                // 反向event(实际只需要保证vector核内的时序,不加反向event时cube到vector之间的event有可能会下超过16次,导致报错)
                CvCrossCoreWait<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
            }
        }
    }
};

template <class Intf, bool sync>
struct VecPostProcess {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                       uint8_t enAtomic = 0, bool enSequentialWrite = false)
    {
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
            Rearrange2Gm<Intf>(self, output, enAtomic, enSequentialWrite);
        }
        if (unlikely(self->ctx.enableSplitDk_)) {
            if ASCEND_IS_AIC_SCALAR {
                CvCrossCoreSet<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
            }
            if ASCEND_IS_AIV_SCALAR {
                if (GetSubBlockIdx() != 0) {
                    return;
                }
                CvCrossCoreWait<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
                CastToDstType<Intf>(self, output, enAtomic, enSequentialWrite);
                CvCrossCoreSet<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
            }
        }
        // workSpace累加UB cast搬出
        if (self->ctx.useUbAccumForSplitK_) {
            if ASCEND_IS_AIC_SCALAR {
                // splitK场景最后一段KSegment且需要计算搬出
                if (self->ctx.isLastKSegment_ && self->ctx.needComputeFlag_) {
                    CvCrossCoreSet<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
                }
            }
        }
    }
};

template <class Intf>
struct End {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self)
    {
        CrossCoreWaitTailForMix<Intf>(self);

        self->ctx.inQueL1A_.FreeAllEvent();
        self->ctx.inQueL1B_.FreeAllEvent();

        self->ctx.l0cPing_.FreeAllEvent();
        if (self->ctx.tiling_->cl0Pbuffer > 1) {
            self->ctx.l0cPong_.FreeAllEvent();
        }

        if (unlikely(self->ctx.hasBias_)) {
            self->ctx.biasL1Que_.FreeAllEvent();
            self->ctx.biasBTQue_.FreeAllEvent();
        }

        if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (self->ctx.tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                self->ctx.scale0L1Que_.FreeAllEvent();
            }
        }
#ifdef DTYPE_Y1
        using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
        if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (self->ctx.hasSecondOutput_ &&
                self->ctx.tiling_->quantMode1 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                self->ctx.scale1L1Que_.FreeAllEvent();
            }
        }
#endif

        if (self->ctx.tiling_->hf32Flag) {
            SetHF32Mode(false);
        }
    }
};
} // namespace Convolution3DBackpropFunc
#endif
