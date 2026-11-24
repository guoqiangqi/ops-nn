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

// 前置声明: common_func.h/fast.h 的跨块触发点在定义之前编译, 须先声明可见
namespace Convolution3DBackpropFunc {
if (unlikely(self->ctx.vecGroupEnlarge_)) {
    template <class Intf>
    static __aicore__ inline void ArmCrossBlockPreloadFromCtx(Intf * self);
    template <class Intf, bool ksCoutFullLoad>
    static __aicore__ inline void CrossBlockPreloadA1(Intf * self, uint64_t kIdx, bool b1DirectActive);
} // namespace Convolution3DBackpropFunc

// 重构版K循环(参数预计算+精简循环体)
// 前置声明: fast.h 的触发点在本文件定义之前编译, 须先声明可见
#include "../conv3d_backprop_input_v2/conv3d_dx_rowc_block_fast.h"
#ifndef CONV3D_BP_FUNC_ADVANCE_H
#define CONV3D_BP_FUNC_ADVANCE_H

#include "conv3d_bp_common_func.h"
#include "conv3d_bp_large_attribute_func.h"
#include "conv3d_bp_kernel_split_func.h"
#include "../../../inc/macro.h"

#include "conv3d_bp_func_arch35_init_params.h"
#include "conv3d_bp_func_arch35_buffer_tque.h"
#include "conv3d_bp_func_arch35_compute.h"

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
                // 预判本iterate是否块内最后一个(M/N/Din全到尾): 预取触发点据此限定时机,
                // 避免预取数据被块内后续iterate错消费(见isLastIter_字段注释)
                self->ctx.isLastIter_ = (self->ctx.curMIdx_ + 1 >= self->ctx.mIter_ &&
                                         self->ctx.curNIdx_ + 1 >= self->ctx.nIter_ &&
                                         self->ctx.curDinIdx_ + 1 >=
                                             self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) ?
                                            1 :
                                            0;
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
                static __aicore__ inline bool IsCrossBlockPreloadEligible(Intf * self)
                {
                    constexpr bool preloadXTypeOk = (Intf::Config::xType::format ==
                                                         Convolution3DBackprop::CubeFormat::NCDHW ||
                                                     Intf::Config::xType::format ==
                                                         Convolution3DBackprop::CubeFormat::NDHWC);
                    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_H &&
                                  Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 &&
                                  !Intf::conv3dConfig.enableC04Flag && preloadXTypeOk &&
                                  !std::is_same<typename Intf::SrcBT, int8_t>::value) {
                        if (unlikely(self->ctx.vecGroupEnlarge_)) { // ENLARGE 运行时路由, constexpr 不可调运行时函数
                            return false;
                        }
                        return !(self->ctx.enableSplitK_ || self->ctx.curEnableFullLoad_ ||
                                 self->ctx.tiling_->al1Pbuffer <= 1 || self->ctx.tiling_->bl1Pbuffer <= 1);
                    }
                    return false;
                }

                template <class Intf>
                static __aicore__ inline void ArmCrossBlockPreload(
                    Intf * self, uint64_t nextMStart, uint64_t nextDin, int32_t nextHoStart, uint32_t nextMIter,
                    uint32_t nextTailM, uint32_t nextSingleCin, uint8_t nextSameWeightB, uint32_t nextBatchCoreIdx)
                {
                    // 允许 KS-HW: 块边界的 split 状态自同步(见IsCrossBlockPreloadEligible注释),
                    // 武装点所见 splitIndex_/filterW/H/kIter_/stepK 即下一块首子kernel的正确值;
                    // 新增 nextBatchCoreIdx 换入: KS-HW 的 CalcCurHoSize4KernelSplit 末批 curHoSize 收缩
                    // 依赖 curBatchCoreIdx_(NO_SPLIT 不读该字段, 换入无副作用)
                    constexpr bool armXTypeOk = (Intf::Config::xType::format ==
                                                     Convolution3DBackprop::CubeFormat::NCDHW ||
                                                 Intf::Config::xType::format ==
                                                     Convolution3DBackprop::CubeFormat::NDHWC);
                    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_H &&
                                  Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 &&
                                  !Intf::conv3dConfig.enableC04Flag && armXTypeOk &&
                                  !std::is_same<typename Intf::SrcBT, int8_t>::value) {
                        if (unlikely(self->ctx.vecGroupEnlarge_)) { // ENLARGE 运行时路由, constexpr 不可调运行时函数
                            return;
                        }
                        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
                            if (self->ctx.tiling_->cl0Pbuffer <= 1) {
                                return;
                            }
                        }
                        if (unlikely(self->ctx.enableSplitK_ || self->ctx.curEnableFullLoad_ ||
                                     self->ctx.tiling_->al1Pbuffer <= 1 || self->ctx.tiling_->bl1Pbuffer <= 1)) {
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
                            // Calc会以"下一块"参数覆写load3d_/realWoSize_: 先保存当前块值,
                            // Calc后把下一块值存入快照(供skip分支直接拷贝), 再恢复当前块值
                            auto savedLoad3d = self->ctx.load3d_;
                            auto savedRealWoSize = self->ctx.realWoSize_;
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
                                self->ctx.curWoLeftIdx_ = self->ctx.kwDilation_ - 1 -
                                                          self->ctx.tiling_->backpropPadLeft +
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
                                    if constexpr (Intf::Config::cType::format ==
                                                  Convolution3DBackprop::CubeFormat::NCDHW) {
                                        Convolution3DBackpropFunc::CalcA1Dn2NzLoadParams<Intf, false>(
                                            self, 0, static_cast<uint32_t>(nextDoutIdx), self->ctx.xblkDn2NzA_, srcOff,
                                            dstOff, zeroInit);
                                        a1ParamsOk = self->ctx.xblkDn2NzA_.dnNum > 0;
                                    } else {
                                        Convolution3DBackpropFunc::CalcA1Nd2NzLoadParams<Intf>(
                                            self, 0, static_cast<uint32_t>(nextDoutIdx), self->ctx.xblkNd2NzA_, srcOff,
                                            dstOff, zeroInit);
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
                                        self->ctx.xblkLoad3d_.kExtension = (self->ctx.kIter_ > 1) ?
                                                                               self->ctx.tiling_->baseK :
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
                                            if (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL &&
                                                nextSameWeightB != 0 && self->ctx.kIter_ <= self->ctx.curStepKb_ &&
                                                self->ctx.dkHkWk_ == 1) {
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
                                                Convolution3DBackpropFunc::CalcCoutIndexAndSizeB1<Intf, false>(
                                                    self, 0, nextCoutIdx, self->ctx.xblkCoutSize_);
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
                static __aicore__ inline void CrossBlockPreloadA1(Intf * self, uint64_t kIdx, bool b1DirectActive)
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
                        if (likely(self->ctx.xblkB1Ok_ != 0 && !b1DirectActive &&
                                   kIdx + self->ctx.curStepKb_ >= self->ctx.kIter_)) {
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
                            Convolution3DBackpropFunc::IssueB1HeadCopy<Intf>(self, self->ctx.xblkCinSize_,
                                                                             self->ctx.xblkCoutSize_, useB1Buf);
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
    if (EnableVecGroupEnlarge(self)) {
        // 初始化 AIV transdata 迭代器。
        self->ctx.groupIterIdx_ = 0;
    }
    self->ctx.needComputeFlag_ = true;
    self->ctx.curMIdx_ = 0;
    self->ctx.curNIdx_ = 0;
    self->ctx.curDinIdx_ = self->ctx.curDinStartIdx_;
    self->ctx.isLastIter_ = (self->ctx.mIter_ <= 1 && self->ctx.nIter_ <= 1 &&
                             self->ctx.curDinIdx_ + 1 >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) ?
                                1 :
                                0;
    self->ctx.curDkIdx_ = 0;
    self->ctx.curHoIdx_ = self->ctx.curHoStartIdx_;
    self->ctx.isFirstIter_ = false;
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
    return true;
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
