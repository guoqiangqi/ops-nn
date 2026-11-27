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
 * \file conv3d_bp_func_arch35_compute.h
 * \brief Matrix compute and iteration helpers for conv3d backprop input
 */

#ifndef CONV3D_BP_FUNC_ARCH35_COMPUTE_H
#define CONV3D_BP_FUNC_ARCH35_COMPUTE_H

#include "conv3d_bp_common_func.h"
#include "conv3d_bp_large_attribute_func.h"
#include "conv3d_bp_kernel_split_func.h"
#include "../../../inc/macro.h"

namespace Convolution3DBackpropFunc {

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
    const int64_t strideDMulDout = self->ctx.strideDMulDout_;
    const bool strideDgtOne = self->ctx.strideDgtOne_ != 0;
    // 重构版 V2 K 循环(参数寄存器化+精简循环体), 不满足准入的模板走原路径。
    // V2 仅准入 NO_SPLIT 模板: KS-HW/KS-H 一律走原路径(其 4KernelSplit 分支按
    // subPad/realWo/curHoSize 对 A1 源偏移逐窗修正, V2 的增量偏移公式与之不等价)。
    // 支持全部 loadB2Condition 和 cType(NCDHW/NDHWC);
    // stepK 尾部切换: kIterStepKaTail==0 时整个K循环是一个尾窗, 必须从 kIdx=0 切换
    // stepKa/stepKb 与 tailK/baseK 可不相等
    // 支持 strideH/strideW > 1 和 realWoSize < wo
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
            // 负 backpropPad 走原路径: V2 固定按全量 pad 公式预计算窗口参数
            const bool v2PadOk = (self->ctx.tiling_->backpropPadLeft >= 0 && self->ctx.tiling_->backpropPadRight >= 0);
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
    // needComputeFlag_ 仅依赖 din 层字段(curDinIdx_/curDkIdx_ 固定 0), 同 din 的
    // m/n 块输出完全相同, 用 din 去重守护跳过重算; 命中时须回放缓存结果:
    // UpdateL1ComputeInfo 在本函数前已把 needComputeFlag_ 无条件置 true,
    // 直接早退会让禁算块(上一窗同 din 判 false)被误翻转成计算块
    if (self->ctx.kComputeDinIdx_ == self->ctx.curDinIdx_) {
        self->ctx.needComputeFlag_ = (self->ctx.kComputeNeedResult_ != 0);
        return;
    }
    self->ctx.kComputeDinIdx_ = self->ctx.curDinIdx_;
    const uint32_t strideD = self->ctx.tiling_->strideD;
    const int64_t strideDThreshold = static_cast<int64_t>(self->ctx.strideDMulDout_);
    const bool strideDgtOne = self->ctx.strideDgtOne_ != 0;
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
    self->ctx.kComputeNeedResult_ = isKNeedCompute ? 1 : 0;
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
        // 钳制常量已在 InitParams 预计算(纯每核常量), 此处仅保留钳制比较
        if (unlikely(self->ctx.noSplitClampM_ < self->ctx.baseUseM_) && self->ctx.mIter_ == 1) {
            self->ctx.baseUseM_ = self->ctx.noSplitClampM_;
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

// ============================================================
// 前导窗口0预发射 — 首条 A1/B1 DN2NZ 的发射点前移:
// 原: tiling落地 → InitParams+InitTque+块循环+Iterate 前导(纯标量)
//     → K循环 Phase3 才发首窗搬运
// 新: tiling落地 → AB队列初始化 → [本函数] 发首窗搬运 → 其余 Init/
//     块循环标量与 MTE2 传输重叠
// 协议: 完全走队列路径(Alloc/EnQue), Phase3 经 a1HeadPreloaded_/
// b1HeadPreloaded_ 标记跳过重发(与跨块预取同一消费协议); 窗口0无 WAR
// (队列空载首窗), 不引入额外同步。
// 前置条件(块类侧保证): 块0状态已按 CalBasicBlockCore j==0 同式换入
// (SetBatchCoreIdx/SetSingleShape/SetStartIdx/CalBasicBlockOffset/
// SetOutBackprop/SetWeight); InitPrologueSeed 已覆盖参数链读取的字段。
// 本函数准入与 V2 热路径 v2Active 同源, 外加一门外加门:
// 非负 W pad(块类侧门): 负 pad 时 A1 窗口0 分形参数(fmatrix W 收缩 +
//    W-left/W-right 游标)依赖跨窗游标, 由块/窗口循环维护, 武装点会显式
//    镜像(ArmCrossBlockPreload), Init 期仅零基未镜像 — 预发射取不到正确
//    值, 让位原路径(与 isLocalW_ 门同族)。
// vecTrans 不设门: 融合核标量序下转置(VecNotifyCube 收尾排空 MTE3)
// 先于 cube 侧标量执行, 预发射点 workspace 已落盘; vecTrans 的 B1 源
// 偏移与装载分派(B1CopyDispatch/Nd2NzTranspose)链路均已支持。
// 不满足时静默返回, 走原路径。
// ============================================================
template <class Intf>
static __aicore__ inline void PreIssueWindow0(Intf* self)
{
    if ASCEND_IS_AIC_SCALAR {
        if (unlikely(self->ctx.kIter_ < KFAST_MIN_KITER || self->ctx.kSCoutFullLoad_ || self->ctx.isLocalW_)) {
            // isLocalW_: localW 的 per-M块窗口状态(localWoStart_/localPad*)由块循环
            // 内 UpdateLocalWLoadInfo 维护, Init 期无正确值, 预发射整体让位原路径
            return;
        }
        // 块首迭代状态镜像(InitFirstIterState 同式): CalcA1 读 curHoIdx_/curDinIdx_,
        // 种子只给零基, 正确值必须从 SetStartIdx 换入的块0起始字段派生
        self->ctx.curHoIdx_ = self->ctx.curHoStartIdx_;
        self->ctx.curDinIdx_ = self->ctx.curDinStartIdx_;
        UpdateL1ComputeInfo<Intf>(self);
        if (unlikely(!self->ctx.needComputeFlag_)) {
            return;
        }
        // 首个有效 kd: 与 ComputeForNoTilingHWk 的 dTmp 过滤同式
        const int64_t strideDMulDout = self->ctx.strideDMulDout_;
        const bool strideDgtOne = self->ctx.strideDgtOne_ != 0;
        const uint32_t strideD = self->ctx.tiling_->strideD;
        int64_t curDoutIdx = 0;
        uint64_t firstKd = 0;
        bool kdValid = false;
        for (uint64_t kd = self->ctx.curDkIdx_; kd < self->ctx.curDkIdx_ + self->ctx.tiling_->singleIterateDk; kd++) {
            int64_t dTmp = self->ctx.curDinIdx_ + self->ctx.tiling_->padFront - kd * self->ctx.tiling_->dilationD;
            if (dTmp < 0 || (strideDgtOne && (dTmp % strideD > 0)) || dTmp >= strideDMulDout) {
                continue;
            }
            curDoutIdx = strideDgtOne ? (dTmp / strideD) : dTmp;
            firstKd = kd;
            kdValid = true;
            break;
        }
        if (unlikely(!kdValid)) {
            return;
        }
        // ---- A1 窗口0参数(V2 Phase1 同式) ----
        AscendC::Dn2NzParams dn2NzA;
        uint64_t srcAOff0 = 0;
        uint64_t dstAOff = 0;
        bool needZeroInit = false;
        const uint32_t curDoutIdxU32 = static_cast<uint32_t>(curDoutIdx);
        if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            Convolution3DBackpropFunc::CalcA1Dn2NzLoadParams<Intf, false>(self, 0, curDoutIdxU32, dn2NzA, srcAOff0,
                                                                          dstAOff, needZeroInit);
        } else {
            AscendC::Nd2NzParams nd2NzA;
            Convolution3DBackpropFunc::CalcA1Nd2NzLoadParams<Intf>(self, 0, curDoutIdxU32, nd2NzA, srcAOff0, dstAOff,
                                                                   needZeroInit);
            dn2NzA.dnNum = nd2NzA.ndNum;
            dn2NzA.nValue = nd2NzA.nValue;
            dn2NzA.dValue = nd2NzA.dValue;
            dn2NzA.srcDnMatrixStride = nd2NzA.srcNdMatrixStride;
            dn2NzA.srcDValue = nd2NzA.srcDValue;
            dn2NzA.dstNzC0Stride = nd2NzA.dstNzC0Stride;
            dn2NzA.dstNzNStride = nd2NzA.dstNzNStride;
            dn2NzA.dstNzMatrixStride = nd2NzA.dstNzMatrixStride;
        }
        // ---- 窗口0尺寸(V2 Phase2 同式): coutIdx=0 ----
        const uint32_t baseK = self->ctx.tiling_->baseK;
        const uint32_t tailK = self->ctx.tailK_;
        const uint32_t singleShapeCout = self->ctx.singleShapeCout_;
        const uint32_t midCoutSizeA = DivHkWk<Intf>(self, self->ctx.curStepKa_ * baseK);
        const uint32_t tailCoutSizeA = DivHkWk<Intf>(self, (self->ctx.stepKaTail - 1) * baseK + tailK);
        const uint32_t szA0raw = (self->ctx.kIterStepKaTail == 0) ? tailCoutSizeA : midCoutSizeA;
        const uint32_t initCoutSizeA = szA0raw < singleShapeCout ? szA0raw : singleShapeCout;
        IssueA1LoadFast<Intf>(self, srcAOff0, initCoutSizeA, dn2NzA, dstAOff, needZeroInit);
        // ---- B1 窗口0: 固定偏移(V2 Phase3 同式, 块首迭代 curNIdx_=0 → curCinIdx=0) ----
        // vecTrans 布局(Cout,Dk,Hk,Wk,Cin1,Cin0): 偏移=kdOff*cinAlign(与
        // fast.h Phase3 的 enableVecTrans 分支同式), 装载走 B1CopyDispatch
        // 的 Nd2NzTranspose
        const uint64_t kdOff = firstKd * self->ctx.hkWk_;
        uint64_t initBOff;
        if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
            const uint64_t cinAlign = static_cast<uint64_t>(AlignUp16(self->ctx.tiling_->cinG));
            initBOff = kdOff * cinAlign;
        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            initBOff = kdOff;
        } else {
            initBOff = kdOff * self->ctx.tiling_->cinG;
        }
        const uint32_t midCoutSizeB = DivHkWk<Intf>(self, self->ctx.curStepKb_ * baseK);
        const uint32_t tailCoutSizeB = DivHkWk<Intf>(self, (self->ctx.stepKbTail - 1) * baseK + tailK);
        const uint32_t szB0raw = (self->ctx.kIterStepKbTail == 0) ? tailCoutSizeB : midCoutSizeB;
        const uint32_t initCoutSizeB = szB0raw < singleShapeCout ? szB0raw : singleShapeCout;
        IssueB1LoadFast<Intf>(self, initBOff, initCoutSizeB);
        // ---- 快照 + 标记: Phase3 消费协议(值中性还原) ----
        self->ctx.xblkLoad3d_ = self->ctx.load3d_;
        self->ctx.xblkRealWoSize_ = self->ctx.realWoSize_;
        self->ctx.win0PreIssued_ = 1;
    }
}

} // namespace Convolution3DBackpropFunc

#endif
