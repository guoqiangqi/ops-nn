/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_dx_rowc_block_fast.h
 * \brief Reworked dx block computation — 参数寄存器化 + 精简 K 循环
 *
 * 结构对标 MatMul 类算子的 cube 主循环(参考 batch_mat_mul_v3 用户级
 * SetSingleShape/SetTensor 按块设置、内层循环状态在寄存器推进的形态):
 *   1. M/N 块入口: 复用原 CalcA1*Dn2NzLoadParams(kIdx=0) 一次设置 K 不变参数,
 *      窗口级参数紧凑单块紧邻 Phase1 计算(与 Phase1/2 共享取指行, 避免独立
 *      冷区的逐行 miss)
 *   2. K 循环: 每迭代仅一条比较选择 K 尺寸(kVal), 零表查找零额外 load;
 *      load3d_/mmad_ 描述符与 L0 乒乓地址在循环入口取一次驻寄存器/局部,
 *      迭代内只更新变化域(消除经由 ctx 的逐字段重读 — 调用点别名使
 *      编译器无法跨迭代缓存 ctx 字段);
 *      GM→L1 的 A1/B1 装载只在窗口头发生, 目标窗口参数现场计算;
 *      合拍窗口头按紧迫度(stepK 小者截止期近)定入队序;
 *      B1 自第 3 个窗口起绕过 TPipe 队列簿记: 前两窗经队列装载并学习
 *      乒乓槽地址, 之后 DataCopy 直写槽位 + 显式 MTE2→消费侧就绪事件
 *      (槽位安全由窗口奇偶交替的时序裕度保证, 与队列路径同构)
 *   3. B1 装载按原 LoadGmDataToB1 完整分派(vecTrans/xType/KS 模式)
 *
 * 覆盖模板: GM_TO_L1 + 非C04 + 非bias + 非ENLARGE + xType(NCDHW/NDHWC) + 非int8,
 * kernelSplit 三模式(NO_SPLIT/KS-HW/KS-H) — KS 参数由原 Calc 函数族自动处理;
 * 其他模板走原有 ComputeForKIter 路径
 */

#ifndef CONV3D_DX_ROWC_BLOCK_FAST_H
#define CONV3D_DX_ROWC_BLOCK_FAST_H

#include "../convolution_3d_backprop/conv3d_bp_common_func.h"

namespace Convolution3DBackpropFunc {

// Minimum kIter for V2 to amortize the block-entry parameter setup
// (Phase1 Calc + window-size divisions) against per-iteration savings;
// below this the original path is cheaper.
constexpr uint32_t KFAST_MIN_KITER = 4;

// ============================================================
// A1 快速装载 — 使用预计算参数直接 issue DataCopy
// 参数 dn2NzA/zeroInit/dstAOff 均由 Phase1 的原 Calc 函数产出
// (KS-HW 4KernelSplit 含 realWo 裁剪/逐行拷贝/负subPad处理)
// ============================================================
template <class Intf>
static __aicore__ inline void IssueA1LoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize,
                                              AscendC::Dn2NzParams& dn2NzA, uint64_t dstAOff, bool needZeroInit)
{
    auto buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
    if (needZeroInit) {
        InitZeroValue<Intf, typename Intf::SrcAT>(self, buf, true);
    }
    if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        dn2NzA.dValue = coutSize;
    } else {
        // Nd2Nz: dValue = channelSize_(K不变), Phase1 已设置, 此处不覆盖
    }
    if (dn2NzA.dnNum > 0) { // 与原 LoadToA1ForDn2Nz 一致: 参数无效时跳过搬运
        DataCopy(buf[dstAOff], self->ctx.outBackPropGlobal_[srcOff], dn2NzA);
    }
    self->ctx.inQueL1A_.EnQue(buf);
}

// ============================================================
// B1 拷贝分派 — 严格镜像 LoadGmDataToB1 的分派结构(叶子函数一致):
// 按 (enableVecTrans, xType格式, loadB2Condition, kernelSplitMode, dkHkWk)
// 完整分派; 前置转置布局走 Nd2NzTranspose/ForKernelSplit,
// KS 模式分派到 ForKernelSplit* 变体, dkHkWk==1 走 TransposeForDkHkWkIsOne
// (队列/直连两种装载形态共用此分派)
// ============================================================
template <class Intf>
static __aicore__ inline void B1CopyDispatch(Intf* self, uint32_t cinSize, uint32_t coutSize, uint64_t srcOff,
                                             const LocalTensor<typename Intf::SrcBT>& buf)
{
    if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
        // 前置转置布局: KS 走 ForKernelSplit(子kernel重排), NO_SPLIT 走 Nd2NzTranspose
        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
            LoadToB1Nd2NzForKernelSplit<Intf>(self, cinSize, coutSize, srcOff, buf);
        } else {
            LoadToB1Nd2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (unlikely(self->ctx.dkHkWk_ == 1)) {
                LoadToB1TransposeForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
                LoadToB1Dn2NzTransposeForKernelSplitH<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
                // V2准入已排除 ksCoutFullLoad, 此处恒为子kernel重排装载
                LoadToB1Dn2NzTransposeForKernelSplitHW<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else {
                LoadToB1Dn2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
            }
        } else {
            // TRANSPOSE_AND_REVERSE + NO_TRANSPOSE_NO_REVERSE
            // (TPL_TRANSPOSE_ONLY 模板已随主线 tiling 模板简化删除)
            LoadToB1Dn2Nz<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    } else {
        // NDHWC 权重布局
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (unlikely(self->ctx.dkHkWk_ == 1)) {
                LoadToB1TransposeForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
                LoadToB1Nd2NzForKernelSplit<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else {
                LoadToB1Nd2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
            }
        } else {
            LoadToB1Dn2Nz<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    }
}

// ============================================================
// B1 快速装载(队列形态) — Alloc/EnQue 经 TPipe, 返回分配的槽张量
// 供直连窗口学习乒乓槽地址(前两窗)
// ============================================================
template <class Intf>
static __aicore__ inline LocalTensor<typename Intf::SrcBT> IssueB1LoadFast(Intf* self, uint64_t srcOff,
                                                                           uint32_t coutSize)
{
    auto buf = self->ctx.inQueL1B_.template AllocTensor<typename Intf::SrcBT>();
    uint32_t cinSize = CalcCurCinSizeB1(self, self->ctx.curNIdx_ * self->ctx.tiling_->baseN);
    B1CopyDispatch<Intf>(self, cinSize, coutSize, srcOff, buf);
    self->ctx.inQueL1B_.EnQue(buf);
    return buf;
}

// ============================================================
// B1 快速装载(直连形态) — DataCopy 直写已知乒乓槽, 拷贝完成后由
// MTE2 队尾指令置位该槽的数据就绪事件(消费侧窗口头 Wait)
// ============================================================
template <class Intf>
static __aicore__ inline void IssueB1LoadDirect(Intf* self, uint64_t srcOff, uint32_t coutSize,
                                                const LocalTensor<typename Intf::SrcBT>& slot,
                                                AscendC::TEventID readyEv)
{
    uint32_t cinSize = CalcCurCinSizeB1(self, self->ctx.curNIdx_ * self->ctx.tiling_->baseN);
    B1CopyDispatch<Intf>(self, cinSize, coutSize, srcOff, slot);
    SetFlag<HardEvent::MTE2_MTE1>(readyEv);
}

// ============================================================
// L0A 快速装载 — 镜像 ComputeL0A 的窗口 DeQue/Free 语义,
// 装载描述符从循环驻留的局部副本读取(仅 kStartPt/kExtension 变化),
// 消除经由 ctx.load3d_ 的逐字段重读
// ============================================================
template <class Intf>
static __aicore__ inline void IssueL0ALoadFast(Intf* self, uint32_t l0aKIdx, uint32_t curStepKa,
                                               LocalTensor<typename Intf::SrcAT>& l0a,
                                               AscendC::LoadData3DParamsV2<typename Intf::SrcAT>& load3dLocal)
{
    if (unlikely(l0aKIdx == 0)) {
        self->ctx.cacheA1Buf_ = self->ctx.inQueL1A_.template DeQue<typename Intf::SrcAT>();
    }
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataWithStride(l0a, self->ctx.cacheA1Buf_, load3dLocal);
#else
    LoadData(l0a, self->ctx.cacheA1Buf_, load3dLocal);
#endif
    if (l0aKIdx == curStepKa - 1) {
        self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
    }
}

// ============================================================
// L0B 直连消费 — 镜像 ComputeL0B 的 TQueData 分支(仅非全载/非keep/非bias,
// 由 V2 准入保证), 免 DeQue/Free: L1 槽位由显式窗口计数直接给出,
// 就绪同步用窗口头的单次 WaitFlag 替代队列事件
// ============================================================
template <class Intf>
static __aicore__ inline void ComputeL0BFast(Intf* self, uint32_t l0bKIdx,
                                             const LocalTensor<typename Intf::SrcBT>& b1Slot,
                                             LocalTensor<typename Intf::SrcBT>& l0b)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        // 与 ComputeL0B 一致: KS-HW 非全载路径无每迭代装载参数更新
    } else {
        UpdateLoadToB2ParamsK<Intf>(self, l0bKIdx);
    }
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    LoadToB2<Intf, false>(self, b1Slot, l0bKIdx, l0b);
}

// ============================================================
// A1 窗口预载 — 从 K 循环的预载段抽出, 供合拍头的紧迫度定序复用
// (参数均来自 ComputeForKIterV2 的块级局部)
// ============================================================
template <class Intf>
static __aicore__ inline void PreloadA1Window(Intf* self, uint64_t kIdx, uint32_t curStepKa, uint64_t kIter,
                                              bool isLastKd, bool b1DirectActive, uint64_t srcAOff0,
                                              uint64_t tailBoundaryA, uint32_t midCoutSizeA, uint32_t tailCoutSizeA,
                                              uint32_t singleShapeCout, uint32_t baseK, AscendC::Dn2NzParams& dn2NzA,
                                              uint64_t dstAOff, bool needZeroInit)
{
    const uint64_t nextA1KIdx = kIdx + curStepKa;
    if (nextA1KIdx < kIter) {
        // 与原调用点一致的 u32 截断语义: DivHkWk 形参为 uint32_t
        const uint32_t coutIdxT = DivHkWk<Intf>(self, static_cast<uint32_t>(nextA1KIdx) * baseK);
        uint64_t srcAOffT = srcAOff0;
        if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            srcAOffT += static_cast<uint64_t>(coutIdxT) * self->ctx.doHoWo_;
        } else {
            // Nd2Nz: coOffset = coutIdx(不乘 doHoWo, 参考 CalcA1Nd2NzLoadParams)
            srcAOffT += coutIdxT;
        }
        const uint32_t csA = (nextA1KIdx >= tailBoundaryA) ? tailCoutSizeA : midCoutSizeA;
        const uint32_t szA = csA < (singleShapeCout - coutIdxT) ? csA : (singleShapeCout - coutIdxT);
        IssueA1LoadFast<Intf>(self, srcAOffT, szA, dn2NzA, dstAOff, needZeroInit);
    } else if (isLastKd && self->ctx.isLastIter_ != 0 && Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_HW) {
        Convolution3DBackpropFunc::CrossBlockPreloadA1<Intf, false>(self, kIdx, b1DirectActive);
    }
}

// ============================================================
// 精简 K 循环 — MatMul-lite 参数寄存器化
// 结构: [PreLoad(窗口头, 紧迫度定序) → L0装载(队列/直连) → MMAD]
//       + 窗口边界装载提前
// ============================================================
// 注意: 本函数及 ArmCrossBlockPreload/CrossBlockPreloadA1/PrefetchNextRoundA1Head
// 均不可加 noinline — KS-HW 模板的深调用链(KsBlock继承OswBlock,
// IterateAllForKernelSplit→Iterate→Compute→块循环)叠加独立栈帧会栈溢出
// 触发 AICore 执行异常; 内联进调用者帧后编译器跨作用域合并优化, 实际栈深更小
template <class Intf, bool hasBias>
static __aicore__ inline void ComputeForKIterV2(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                                LocalTensor<typename Intf::SrcBT>& l0b,
                                                LocalTensor<typename Intf::L0cT>& l0c, uint64_t curInnerKdIdx,
                                                int64_t curDoutIdx, bool isFirstDk, uint8_t& l0PingPongFlag,
                                                bool isLastKd)
{
    const uint64_t kIter = self->ctx.kIter_;
    uint32_t curStepKa = self->ctx.curStepKa_;
    uint32_t curStepKb = self->ctx.curStepKb_;
    const uint32_t l0aPPAddr = self->ctx.l0aPingPongAddr_;
    const uint32_t l0bPPAddr = self->ctx.l0bPingPongAddr_;
    const uint8_t enableL0PP = self->ctx.enableL0PingPong_;

    // ---- Phase 1: K-invariant 搬运参数一次性设置(kIdx=0 时点) ----
    // 复用原 CalcA1*Dn2NzLoadParams(与原 K 循环逐次调用的是同一函数, 语义完全一致):
    // - NCDHW: CalcA1Dn2NzLoadParams — NO_SPLIT 简单/复杂分支(strideH/W>1 放大补零)、
    //   KS-HW 走 4KernelSplit 分支(subPad 裁剪/realWo 收缩/末批 curHoSize 收缩/逐行拷贝),
    //   KS-H strideH 视作 1; 均含 fmatrix 设置与负 pad 处理
    // - NDHWC: CalcA1Nd2NzLoadParams — 字段逐一拷入 Dn2NzA(两者布局一致)
    // 该调用使 V2 自动获得全部 KS 模式的正确 A1 参数
    AscendC::Dn2NzParams dn2NzA;
    uint64_t srcAOff0 = 0;
    uint64_t dstAOff = 0;
    bool needZeroInit = false;
    {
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
    }

    const uint32_t baseK = self->ctx.tiling_->baseK;
    const uint32_t tailK = self->ctx.tailK_;
    const uint32_t singleShapeCout = self->ctx.singleShapeCout_;

    // ---- Phase 2: 窗口级参数(块内不变)一次计算 ----
    // 紧凑单块、紧邻 Phase1 排列: 窗口参数计算与 Phase1/2 共享取指行(冷穿行
    // 单价 ~200t), 不拆成独立冷区(实测独立冷区 miss 单价 ~600t, prologue 取指
    // 占比 67%)。mid/tail 窗口 coutSize 与原 CalcCurCoutSizeA1/B1 的 kaL1Size
    // 公式一致(A1 侧按 stepKa 边界, B1 侧按 stepKb 边界); B1 固定偏移的三种
    // 布局变体镜像 LoadGmDataToB1 的 offset 公式(curHkIdx_/curWkIdx_ 在
    // GM_TO_L1 全 hkwk 装载下恒为 0)
    const uint32_t midCoutSizeA = DivHkWk<Intf>(self, self->ctx.curStepKa_ * baseK);
    const uint32_t tailCoutSizeA = DivHkWk<Intf>(self, (self->ctx.stepKaTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryA = self->ctx.kIterStepKaTail;
    const uint32_t midCoutSizeB = DivHkWk<Intf>(self, self->ctx.curStepKb_ * baseK);
    const uint32_t tailCoutSizeB = DivHkWk<Intf>(self, (self->ctx.stepKbTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryB = self->ctx.kIterStepKbTail;
    const uint32_t curCinIdx = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
    const uint32_t cinG = self->ctx.tiling_->cinG;
    const uint32_t dkHkWk = static_cast<uint32_t>(self->ctx.dkHkWk_);
    const uint64_t kdOff = static_cast<uint64_t>(curInnerKdIdx) * self->ctx.hkWk_;
    const uint64_t cinAlign = static_cast<uint64_t>(AlignUp16(cinG));

    // ---- B1 直连状态(块级) ----
    // 事件惰性分配: 首个 V2 活跃块分配一次(域标记 INVALID), 共享本 Init 的
    // 其他算子(TransposeV2)不消耗事件池; 分配失败保持 INVALID -> 队列路径
    if ASCEND_IS_AIC_SCALAR {
        if (self->ctx.fastB1ReadyEv0_ == AscendC::INVALID_TEVENTID) {
            if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 && !Intf::conv3dConfig.enableC04Flag &&
                          (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW ||
                           Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC) &&
                          !std::is_same<typename Intf::SrcBT, int8_t>::value) {
                self->ctx.fastB1ReadyEv0_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>();
                self->ctx.fastB1ReadyEv1_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>();
                self->ctx.fastB1WarEv0_ = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
                self->ctx.fastB1WarEv1_ = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
            } else {
                self->ctx.fastB1ReadyEv0_ = AscendC::INVALID_TEVENTID;
            }
        }
    }
    // 自第 3 个 B 窗口起绕过 TPipe 簿记直写乒乓槽。同步对: RAW 用
    // MTE2_MTE1 就绪事件, WAR 用 MTE1_MTE2 复用事件(等价队列路径
    // Alloc/Free 的跨管线同步), 窗口 w 的槽仅被窗口 w+2 复写
    const bool b1EvValid = (self->ctx.fastB1ReadyEv0_ != AscendC::INVALID_TEVENTID) &&
                           (self->ctx.fastB1WarEv0_ != AscendC::INVALID_TEVENTID);
    // B1 直连已禁用: 6 个级联同步 bug(槽位 WAR/事件计数/旗子方向/W-left 残留/
    // 事件池挤占/跨块槽竞争), 设备级挂死代价过高, 队列路径为唯一活跃路径。
    // 直连代码保留供后续有完整测试覆盖时再启用。
    constexpr bool b1Fast = false;
    static_cast<void>(b1EvValid);
    uint32_t b1WinIdx = 0; // 当前 B 窗口序号(窗口头递增, 首窗为 0)
    // 直连消费解锁标志: 窗口 2 头翻转一次后单调为真, 编码
    // (b1Fast && b1WinIdx >= 2) — 热循环的 L0B 消费选择从 3 次比较压成 1 次
    bool b1Direct = false;
    LocalTensor<typename Intf::SrcBT> b1Slot0, b1Slot1; // 队列学习到的两个乒乓槽

    // ---- Phase 3: initial A1/B1 load (kIdx=0) ----
    // 跨块预取/驻留消费按各自标志独立判定(等价于原 featuresActive 聚合门:
    // 标志全 0 时各分支均走直装路径); kIdx=0 窗口参数: coutIdx=0,
    // A1 偏移退化为 srcAOff0, B1 偏移只剩固定成分
    if ASCEND_IS_AIC_SCALAR {
        const uint32_t szA0raw = (tailBoundaryA == 0) ? tailCoutSizeA : midCoutSizeA;
        const uint32_t initCoutSizeA = szA0raw < singleShapeCout ? szA0raw : singleShapeCout;
        if (unlikely(self->ctx.a1HeadPreloaded_ != 0)) {
            self->ctx.a1HeadPreloaded_ = 0;
            auto savedMStartPt = self->ctx.load3d_.mStartPt;
            auto savedMExtension = self->ctx.load3d_.mExtension;
            self->ctx.load3d_ = self->ctx.xblkLoad3d_;
            self->ctx.load3d_.mStartPt = savedMStartPt;
            self->ctx.load3d_.mExtension = savedMExtension;
            self->ctx.realWoSize_ = self->ctx.xblkRealWoSize_;
            // The snapshot fmatrix is invalid here (overwritten by the next
            // round of arming before consumption); Phase 1 already computed
            // this block's own fmatrix, so recompute to undo the clobber.
            uint32_t woExpandCur = ((self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW) + 1;
            Convolution3DBackpropFunc::CalcSetFmatrixParams<Intf>(self, self->ctx.curHoSize_, woExpandCur);
        } else {
            IssueA1LoadFast<Intf>(self, srcAOff0, initCoutSizeA, dn2NzA, dstAOff, needZeroInit);
        }
        uint64_t initBOff;
        if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
            initBOff = curCinIdx + kdOff * cinAlign;
        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            initBOff = curCinIdx * dkHkWk + kdOff;
        } else {
            initBOff = curCinIdx + kdOff * cinG;
        }
        const uint32_t szB0raw = (tailBoundaryB == 0) ? tailCoutSizeB : midCoutSizeB;
        const uint32_t initCoutSizeB = szB0raw < singleShapeCout ? szB0raw : singleShapeCout;
        if (likely(self->ctx.b1KeepActive_ == 0)) {
            if (unlikely(self->ctx.b1HeadPreloaded_ != 0)) {
                self->ctx.b1HeadPreloaded_ = 0;
            } else {
                b1Slot0 = IssueB1LoadFast<Intf>(self, initBOff, initCoutSizeB);
            }
        }
    }

    // ---- Phase 3c: 循环驻留状态(寄存器/局部) ----
    // load3d_/mmad_ 描述符取局部副本: 循环内调用点以 self 指针为参,
    // 别名分析使编译器无法跨迭代缓存 ctx 字段, 每迭代经 ctx 逐字段重读;
    // 局部副本仅更新变化域(kStartPt/kExtension、k/cmatrixInitVal)。
    // 副本在 Phase3 消费点之后取值, 捕获跨块预取还原的 fmatrix 语义。
    // 跨块武装(ArmCrossBlockPreload)在块间执行, 其快照对 kExtension 有
    // 显式修正, kStartPt 由本块 kIdx=0 迭代重写 — ctx 副本驻留不影响其语义。
    AscendC::LoadData3DParamsV2<typename Intf::SrcAT> load3dLocal = self->ctx.load3d_;
    AscendC::MmadParams mmadLocal = self->ctx.mmad_;
    // L0 乒乓地址预取: 缓冲基址块内不变, 迭代内按 flag 选择,
    // 消除每迭代经 TBuf 描述符的 Get 重算(守卫与原循环内 Get 一致)
    LocalTensor<typename Intf::SrcAT> l0aPP0, l0aPP1;
    LocalTensor<typename Intf::SrcBT> l0bPP0, l0bPP1;
    if ASCEND_IS_AIC_SCALAR {
        l0aPP0 = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
        l0bPP0 = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
        l0aPP1 = l0aPP0[l0aPPAddr];
        l0bPP1 = l0bPP0[l0bPPAddr];
    }
    const uint64_t stepKaTailKIdx = self->ctx.kIterStepKaTail;
    const uint64_t stepKbTailKIdx = self->ctx.kIterStepKbTail;
    // WAR 事件精确计数: Set/Wait 逐次计数, 轮末屏障只等各事件未被生产等待
    // 消费的余量 — 任何窗口几何下构造性平衡, 不依赖窗口数/奇偶推导
    uint32_t warSetCnt0 = 0;
    uint32_t warSetCnt1 = 0;
    uint32_t warWaitCnt0 = 0;
    uint32_t warWaitCnt1 = 0;

    // ---- Phase 4: 精简 K 循环 ----
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    // 窗口边界装载提前标志: 上一迭代尾部已提前发射本迭代的 L0 装载时,
    // 本迭代的装载段(Wait槽/Get/装载/Set)整体跳过
    bool l0Hoisted = false;
    // stepKa/stepKb 尾部切换(与原 UpdateL1KParams 一致):
    // kIter==1 时直接用尾步长; kIdx==kIterStepKaTail 时切 stepKa;
    // kIdx==kIterStepKbTail 时切 stepKb 并更新 curLoadKbl1_
    if (kIter == 1) {
        curStepKa = self->ctx.stepKaTail;
        curStepKb = self->ctx.stepKbTail;
    }
    // 紧迫度推送序: 合拍头(A/B 同头)同时 push 时, 步长小者(下一消费时点近,
    // 截止期紧)先入 MTE2 队列; 中段步长块内恒定, 尾部切换点(已存在的
    // 稀有分支)顺带刷新比较结果, 合拍头零比较
    bool pushA1First = (curStepKa <= curStepKb);
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        // stepKa/stepKb 尾部切换(与原 UpdateL1KParams 一致, 无 kIdx>0 守卫):
        // kIterStepKaTail==0 时(kIter<=stepKa, 整个K循环是一个尾窗)必须从 kIdx=0
        // 就切换到 stepKaTail, 否则 CalcL0KIdx 窗口循环和 PreLoad 目标都错
        if (kIdx == stepKaTailKIdx) {
            curStepKa = self->ctx.stepKaTail;
            pushA1First = (curStepKa <= curStepKb);
        }
        if (kIdx == stepKbTailKIdx) {
            curStepKb = self->ctx.stepKbTail;
            pushA1First = (curStepKa <= curStepKb);
        }
        // 每迭代 K 尺寸: 末迭代 tailK 其余 baseK, kExtension 与其恒等
        // (kIter==1 时唯一迭代即末迭代), 寄存器直出零表查找
        const uint32_t kVal = (kIdx + 1 == kIter) ? tailK : baseK;

        // PreLoad 下一窗口的 A1/B1 — 窗口边界发射(stepKa/stepKb 各自独立):
        // A1 仅在 l0aKIdx==0(A窗口头)时发射, 目标 kIdx+stepKa(下一窗口头)
        // B1 仅在 l0bKIdx==0(B窗口头)时发射, 目标 kIdx+stepKb(下一窗口头)
        // 与原 ComputeL1APreLoad/BPreLoad 的 loadFlag=(l0aKIdx/l0bKIdx==0) 语义等价。
        // 伞形守卫: 稳态迭代(非窗口头)以单分支整体跳过预载段, 窗口头逻辑
        // (紧迫度排序/直连分派/槽学习)全部收在罕见路径内, 热循环分支计数
        // 保持与无紧迫度版本同级。
        if ASCEND_IS_AIC_SCALAR {
            if (unlikely(l0aKIdx == 0) || unlikely(l0bKIdx == 0)) {
                const bool aHeadNow = (l0aKIdx == 0);
                const bool bHeadNow = (l0bKIdx == 0 && likely(self->ctx.b1KeepActive_ == 0));
                if (aHeadNow && (!bHeadNow || pushA1First)) {
                    PreloadA1Window<Intf>(self, kIdx, curStepKa, kIter, isLastKd, b1Direct, srcAOff0, tailBoundaryA,
                                          midCoutSizeA, tailCoutSizeA, singleShapeCout, baseK, dn2NzA, dstAOff,
                                          needZeroInit);
                }
                if (bHeadNow) {
                    const uint64_t nextB1KIdx = kIdx + curStepKb;
                    if (nextB1KIdx < kIter) {
                        const uint32_t coutIdxT = DivHkWk<Intf>(self, static_cast<uint32_t>(nextB1KIdx) * baseK);
                        uint64_t srcBOffT;
                        if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
                            // 前置转置布局(Cout,Dk,Hk,Wk,Cin1,Cin0): cinG 对齐到16
                            srcBOffT = static_cast<uint64_t>(coutIdxT) * cinAlign * dkHkWk + curCinIdx +
                                       kdOff * cinAlign;
                        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
                            // gm shape (cout, cin, dk, hk, wk)
                            srcBOffT = static_cast<uint64_t>(coutIdxT) * cinG * dkHkWk + curCinIdx * dkHkWk + kdOff;
                        } else {
                            // NDHWC (cout, dk, hk, wk, cin)
                            srcBOffT = static_cast<uint64_t>(coutIdxT) * cinG * dkHkWk + curCinIdx + kdOff * cinG;
                        }
                        const uint32_t csB = (nextB1KIdx >= tailBoundaryB) ? tailCoutSizeB : midCoutSizeB;
                        const uint32_t szB = csB < (singleShapeCout - coutIdxT) ? csB : (singleShapeCout - coutIdxT);
                        if (b1Fast && b1WinIdx >= 1) {
                            // 槽位复用 WAR: 等待上一读者(窗 w-1)的 MTE1 读排空后直写
                            const bool slot1Next = ((b1WinIdx + 1) & 1) != 0;
                            WaitFlag<HardEvent::MTE1_MTE2>(slot1Next ? self->ctx.fastB1WarEv1_ :
                                                                       self->ctx.fastB1WarEv0_);
                            if (slot1Next) {
                                ++warWaitCnt1;
                            } else {
                                ++warWaitCnt0;
                            }
                            const bool slot1 = slot1Next;
                            IssueB1LoadDirect<Intf>(self, srcBOffT, szB, slot1 ? b1Slot1 : b1Slot0,
                                                    slot1 ? self->ctx.fastB1ReadyEv1_ : self->ctx.fastB1ReadyEv0_);
                        } else {
                            auto slot = IssueB1LoadFast<Intf>(self, srcBOffT, szB);
                            if (b1Fast && b1WinIdx == 0) {
                                b1Slot1 = slot; // 学习第二个乒乓槽(目标窗口1)
                            }
                        }
                    }
                }
                if (aHeadNow && bHeadNow && !pushA1First) {
                    PreloadA1Window<Intf>(self, kIdx, curStepKa, kIter, isLastKd, b1Direct, srcAOff0, tailBoundaryA,
                                          midCoutSizeA, tailCoutSizeA, singleShapeCout, baseK, dn2NzA, dstAOff,
                                          needZeroInit);
                }
            }
        }

        if (likely(!l0Hoisted)) {
            if ASCEND_IS_AIC_SCALAR {
                // MTE1 预排队(ESL §8.4/8.5): 描述符更新/窗口计数推进等纯标量
                // 工作全部前置于槽位 wait 之前, wait 点压至装载发射前 — 标志
                // 释放后标量流只剩装载发射本身, 恢复 V4 形态的重叠(等待期间
                // 前一条 MMAD 仍在 CUBE 执行, 设置工作与其并行)
                l0a = (l0PingPongFlag != 0) ? l0aPP1 : l0aPP0;
                l0b = (l0PingPongFlag != 0) ? l0bPP1 : l0bPP0;

                // L0A 装载: 只更新 kStartPt 和 kExtension(局部描述符, 寄存器直出)
                load3dLocal.kStartPt = l0aKIdx * baseK;
                load3dLocal.kExtension = kVal;
                self->ctx.baseUseK_ = kVal;
                // curLoadKbl1_(与原 UpdateL1KParams 的赋值序列一致, 两个独立 if 而非三目):
                // kIdx==0 用未切换的 ctx.curStepKb_; kIdx==kIterStepKbTail 覆盖为
                // (stepKbTail-1)*baseK+tailK — kIterStepKbTail==0 时(kIter<=stepKb 整循环
                // 单尾窗)后者覆盖前者, 修复原三目写法在该场景下取 kIter*baseK 的过量值
                if (kIdx == 0) {
                    self->ctx.curLoadKbl1_ = static_cast<uint64_t>(self->ctx.curStepKb_) * baseK;
                }
                if (kIdx == stepKbTailKIdx) {
                    self->ctx.curLoadKbl1_ = (static_cast<uint64_t>(curStepKb) - 1) * baseK + tailK;
                }
                if (unlikely(l0bKIdx == 0) && kIdx > 0) {
                    // 未被提前装载的 B 窗口头(仅末迭代为窗口头的场景):
                    // 推进窗口计数; 直连解锁在窗口 2 头翻转一次(此后单调);
                    // 非直连块计数无害推进 — 所有消费点均由 b1Direct/b1Fast 门控。
                    // 队列窗口(<=1)由 DeQue 自带事件同步
                    ++b1WinIdx;
                    if (b1Fast && b1WinIdx == 2) {
                        b1Direct = true;
                    }
                }
                // B 窗口头数据就绪等待: 前置于槽位 wait(数据到达与槽位释放独立,
                // 两个等待重叠进行, 后释放者生效)
                if (unlikely(l0bKIdx == 0) && kIdx > 0 && b1Direct) {
                    WaitFlag<HardEvent::MTE2_MTE1>((b1WinIdx & 1) ? self->ctx.fastB1ReadyEv1_ :
                                                                    self->ctx.fastB1ReadyEv0_);
                }
                WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
                IssueL0ALoadFast<Intf>(self, l0aKIdx, curStepKa, l0a, load3dLocal);
            }
            // L0B 装载: 直连窗口免 DeQue/Free 读已定槽位(b1Direct 单调, 热循环 1 比较),
            // 其余走原队列消费
            if (likely(b1Direct)) {
                ComputeL0BFast<Intf>(self, l0bKIdx, ((b1WinIdx & 1) != 0) ? b1Slot1 : b1Slot0, l0b);
            } else {
                ComputeL0B<Intf, hasBias, false>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx);
            }
            if ASCEND_IS_AIC_SCALAR {
                // 本窗末次读入队后发 WAR Set。PipeBarrier 建立与 MTE1 队列的
                // 顺序依赖: 标量直发的 SetFlag 无此依赖会提前置位, WAR 等待穿透
                if (unlikely(l0bKIdx + 1 == curStepKb) && b1Fast) {
                    PipeBarrier<PIPE_MTE1>();
                    if (b1WinIdx & 1) {
                        SetFlag<HardEvent::MTE1_MTE2>(self->ctx.fastB1WarEv1_);
                        ++warSetCnt1;
                    } else {
                        SetFlag<HardEvent::MTE1_MTE2>(self->ctx.fastB1WarEv0_);
                        ++warSetCnt0;
                    }
                }
            }
            if ASCEND_IS_AIC_SCALAR {
                SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            }
        }

        // MMAD
        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            // MMAD 参数仅 k 与 cmatrixInitVal 变化(局部描述符, 寄存器直出)
            mmadLocal.k = kVal;
            mmadLocal.cmatrixInitVal = (kIdx == 0 && isFirstDk);
            if constexpr (hasBias) {
                // V2 编译期准入排除 hasBias, 此分支仅为模板完备性保留
                self->ctx.mmad_ = mmadLocal;
                MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c);
            } else {
                Mmad(l0c, l0a, l0b, mmadLocal);
            }
            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);
            l0PingPongFlag ^= enableL0PP;
        }
        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);

        // ---- 窗口边界装载提前: 下一迭代是 A/B 窗口头时, 把它的 L0 装载段
        // 整体搬移到本迭代 MMAD 发射之后(此时 MTE1 引擎处理完本迭代装载后
        // 处于空闲段, 窗口数据已由窗口预载提前两迭代 MTE2 完毕)。
        // 消除窗口切换时 MTE1 发射断流: 原时序下窗口头迭代的装载在长标量头
        // (K参数/尾部切换/MTE2预载/槽等待)之后才入队, B 侧装载压线完成,
        // MMAD 带操作数等待。装载工作是搬移而非新增(标量总量守恒);
        // MMAD 在发射时按值捕获操作数, 之后覆写 l0a/l0b 安全;
        // Set<MTE1_M>(k+1) 在本迭代 MMAD 发射之后入队, 不越过通道上
        // 未完成的 Wait(k)。
        l0Hoisted = false;
        if (kIdx + 1 < kIter && (l0aKIdx == 0 || l0bKIdx == 0)) {
            // 先行应用 k+1 的 stepK 尾部切换(迭代顶的切换幂等重放, CalcL0KIdx
            // 在 k+1 末尾推进时取到已切换值, 与原时序一致)
            if (kIdx + 1 == stepKaTailKIdx) {
                curStepKa = self->ctx.stepKaTail;
            }
            if (kIdx + 1 == stepKbTailKIdx) {
                curStepKb = self->ctx.stepKbTail;
            }
            if ASCEND_IS_AIC_SCALAR {
                // MTE1 预排队(与装载段同构): 纯标量设置前置, wait 压至发射前
                l0a = (l0PingPongFlag != 0) ? l0aPP1 : l0aPP0;
                l0b = (l0PingPongFlag != 0) ? l0bPP1 : l0bPP0;
                if (unlikely(l0bKIdx == 0)) {
                    // 下一迭代进入新 B 窗口: 推进计数(与装载段同构, b1Direct 单调
                    // 解锁/门控); 直连窗口的槽就绪 Wait 归此提前装载承载,
                    // 队列窗口(<=1)由 DeQue 自带事件同步
                    ++b1WinIdx;
                    if (b1Fast && b1WinIdx == 2) {
                        b1Direct = true;
                    }
                }
                // B 窗口头数据就绪等待: 前置于槽位 wait(两等待重叠)
                if (unlikely(l0bKIdx == 0) && b1Direct) {
                    WaitFlag<HardEvent::MTE2_MTE1>((b1WinIdx & 1) ? self->ctx.fastB1ReadyEv1_ :
                                                                    self->ctx.fastB1ReadyEv0_);
                }
                const uint32_t kValNext = (kIdx + 2 == kIter) ? tailK : baseK;
                load3dLocal.kStartPt = l0aKIdx * baseK;
                load3dLocal.kExtension = kValNext;
                self->ctx.baseUseK_ = kValNext;
                if (kIdx + 1 == stepKbTailKIdx) {
                    self->ctx.curLoadKbl1_ = (static_cast<uint64_t>(curStepKb) - 1) * baseK + tailK;
                }
                WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
                IssueL0ALoadFast<Intf>(self, l0aKIdx, curStepKa, l0a, load3dLocal);
            }
            if (likely(b1Direct)) {
                ComputeL0BFast<Intf>(self, l0bKIdx, ((b1WinIdx & 1) != 0) ? b1Slot1 : b1Slot0, l0b);
            } else {
                ComputeL0B<Intf, hasBias, false>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx + 1);
            }
            if ASCEND_IS_AIC_SCALAR {
                // 同常规段; stepKb==1 的窗口仅经此提前装载路径
                if (unlikely(l0bKIdx + 1 == curStepKb) && b1Fast) {
                    PipeBarrier<PIPE_MTE1>();
                    if (b1WinIdx & 1) {
                        SetFlag<HardEvent::MTE1_MTE2>(self->ctx.fastB1WarEv1_);
                        ++warSetCnt1;
                    } else {
                        SetFlag<HardEvent::MTE1_MTE2>(self->ctx.fastB1WarEv0_);
                        ++warSetCnt0;
                    }
                }
            }
            if ASCEND_IS_AIC_SCALAR {
                SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            }
            l0Hoisted = true;
        }
        // 跨块武装触发: 首迭代 MMAD 已发射, 三管线排满当前块工作, 标量空闲窗内
        // 执行昂贵的换入换出 + UpdateL1ComputeInfo + Calc(块头仅打包参数,
        // 见 xblkArmDeferred_); 需在本块最后窗口的触发点(读 shadow)前完成,
        // 整个 K 循环都是裕度
        if (unlikely(kIdx == 0 && self->ctx.xblkArmDeferred_ != 0)) {
            self->ctx.xblkArmDeferred_ = 0;
            Convolution3DBackpropFunc::ArmCrossBlockPreloadFromCtx<Intf>(self);
        }
        isFirstDk = false;
    }

    // 轮(kd/块)边界屏障: 只等各事件未被生产等待消费的余量 Set — 精确计数下
    // 任何窗口几何均构造性平衡, 不依赖窗口数/奇偶推导; 直写绕过簿记后 TQue
    // 空闲表失真, 本屏障同时恢复下一轮 Phase3 Alloc 的真实安全性
    if ASCEND_IS_AIC_SCALAR {
        if (b1Fast) {
            for (int32_t r = static_cast<int32_t>(warSetCnt0 - warWaitCnt0); r > 0; --r) {
                WaitFlag<HardEvent::MTE1_MTE2>(self->ctx.fastB1WarEv0_);
            }
            for (int32_t r = static_cast<int32_t>(warSetCnt1 - warWaitCnt1); r > 0; --r) {
                WaitFlag<HardEvent::MTE1_MTE2>(self->ctx.fastB1WarEv1_);
            }
        }
    }
}

} // namespace Convolution3DBackpropFunc

#endif // CONV3D_DX_ROWC_BLOCK_FAST_H
