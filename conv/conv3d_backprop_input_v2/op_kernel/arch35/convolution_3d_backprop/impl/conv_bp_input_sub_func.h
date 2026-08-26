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
 * \file conv_bp_input_sub_func.h
 * \brief
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_ADVANCE_H
#define CONV3D_BP_INPUT_SUB_FUNC_ADVANCE_H

#include "conv_bp_input_sub_func_utils.h"
#include "conv_bp_input_sub_func_sync.h"
#include "conv_bp_input_sub_func_index_calc.h"
#include "conv_bp_input_sub_func_vector_intrinsics.h"
#include "conv_bp_input_sub_func_ub_init.h"
#include "conv_bp_input_sub_func_store_l0c_fixpipe.h"
#include "conv_bp_input_sub_func_load_gm_to_l1.h"
#include "conv_bp_input_sub_func_load_l1_to_l0.h"
#include "conv_bp_sub_func_load_gm_to_l1a.h"
#include "conv_bp_input_sub_func_store_l0c.h"
#include "conv_bp_input_sub_func_store_l0c_dispatch.h"
#include "conv_bp_input_sub_func_kernelsplit_hw.h"
#include "conv_bp_input_sub_func_splitk_cast.h"
#include "conv_bp_input_sub_func_group_transdata.h"
#include "conv_bp_input_sub_func_c04_transdata.h"
#include "../../../../inc/macro.h"

using AscendC::DivCeil;
using AscendC::Fixpipe;
using AscendC::FixpipeParamsC310;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::SetAtomicAdd;
using AscendC::SetAtomicNone;

namespace Convolution3DBackpropFunc {
template <class Intf>
static __aicore__ inline void InitMmadParams(Intf* self)
{
    self->ctx.mmad_.m = self->ctx.baseUseM_;
    if (self->ctx.curMIdx_ == self->ctx.mIter_ - 1) {
        // 4用来替换除法运算
        self->ctx.mmad_.m = ((self->ctx.baseUseM_ + BLOCK_CUBE - 1) >> 4) << 4;
    }
    self->ctx.mmad_.k = self->ctx.tiling_->baseK;
    self->ctx.mmad_.n = self->ctx.baseUseN_;
    self->ctx.mmad_.unitFlag = 0;
    self->ctx.mmad_.kDirectionAlign = 0;
    self->ctx.mmad_.cmatrixSource = 0;
    self->ctx.mmad_.cmatrixInitVal = 1;
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
    if constexpr (std::is_same<typename Intf::SrcAT, half>::value) {
        self->ctx.mmad_.fixShiftVal = self->ctx.tiling_->fixedShiftVal;
    }
#endif
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
// TODO(5162): CONV_TO_L1 指令参数配置。
//             本段使用的 ConvKernelParams / ConvFMatrixStepPosParams / ConvStrideParams / ConvFixParams
//             及 SetXxx / GetQuantPre / MapQuantModeToPreQuant 接口来自用户本地 5162 工具链，
//             头文件未上传，**按已确认接口名编写，不做编译验证**。
//             主要待确认项：
//               1) 上述类型所在头文件（如 conv_instr_params.h 等），确认后在此 include（或经
//                  conv3d_bp_impl_base.h 顶部 include，供 ctx.convFixParams_ 字段使用）；
//               2) 类型/接口命名空间（AscendC 或全局），必要时补 using AscendC::ConvFixParams; 等；
//               3) 标注 TODO 的推导公式（h0LoIter / W 步进 / PreReluMode）需按 5162 指令语义核对。

// 循环外（每轮 Iterate 的 ComputeStart）调用一次：配置 CONV_TO_L1 主体参数。
// k 循环内的首/末轮特殊项由 V516ConvToL1Local 按 ctx.curKIdx_ 覆盖。
template <class Intf>
static __aicore__ inline void V516ConvParams(Intf* self)
{
    // ---------- 1. ConvKernelParams：卷积核空间参数（stride / kernel 尺寸 / dilation / 当前 N 块） ----------
    ConvKernelParams kernelParam_;
    kernelParam_.SetWStride(self->ctx.tiling_->strideW);
    kernelParam_.SetHStride(self->ctx.tiling_->strideH);
    kernelParam_.SetWKernelSize(self->ctx.tiling_->wk);
    kernelParam_.SetHKernelSize(self->ctx.tiling_->hk);
    kernelParam_.SetWDilation(self->ctx.tiling_->dilationW); // 直接取 tiling 值（不 -1）
    kernelParam_.SetHDilation(self->ctx.tiling_->dilationH);
    kernelParam_.SetKernelNum(self->ctx.baseUseN_); // nl0|nl0Tail → 当前 N 块
    SetConvKernel(kernelParam_);

    // ---------- 2. ConvFMatrixStepPosParams：A1 窗内(反)卷积步进与起点 ----------
    // 5162 no-split 语义：每轮 Iterate 一个 A1 窗（A 直读 L1），窗高 = curHoSize_（tail 已含）、窗宽 = wo。
    const uint32_t currentHoL0 = self->ctx.curHoSize_; // 当前 A1 窗实际行数（tail 已含）
    // tailing 时若 tiling 提供 woTail 应取 tail 值；当前 tiling 无 woTail 字段，沿用 wo
    const uint32_t currentWoL0 = self->ctx.tiling_->wo; // 当前窗宽（wo；tailing 如有 woTail 用 tail，无则 wo）
    const uint32_t hoL0 = currentHoL0; // hoL0: currentHoL0 的非 tail 值；无独立量时用 currentHoL0

    // h0LoIter: 当前窗在 A 高方向的迭代序号（窗号）。
    // 推导：A1 窗在 dout(Ho) 空间起始行为 curHoIdx_（可为负 → 上侧 padding 窗，窗号按 0 计）；
    //       相邻窗在 Ho 方向每隔 strideH 行取一个 → 窗号 = max(curHoIdx_, 0) / strideH。
    // TODO(5162): 公式基于“no-split 每轮单窗 + Ho 向等距 strideH”假设推导，待 5162 指令语义核对；
    //              若后续按 curMIdx_/curHoSize_ 分窗，需同步修正。
    const int32_t strideH = static_cast<int32_t>(self->ctx.tiling_->strideH);
    const int64_t h0LoIter =
        (self->ctx.curHoIdx_ > 0) ? (static_cast<int64_t>(self->ctx.curHoIdx_) / strideH) : 0;

    ConvFMatrixStepPosParams convFMatrixParams;
    convFMatrixParams.SetHStep((currentHoL0 - 1) * strideH + 1);
    // W 方向步进参照 HStep 形式推导：一个窗覆盖 currentWoL0 个 wo，每步按 strideW 前进
    convFMatrixParams.SetWStep((currentWoL0 - 1) * self->ctx.tiling_->strideW + 1);
    convFMatrixParams.SetHStartPos(h0LoIter * hoL0 * strideH);
    // W 起点：5162 每轮 A1 窗自 wo=0 开始、无 W 向分窗 → 0；若后续 W 分窗需按 w0LoIter 推导（TODO）
    convFMatrixParams.SetWStartPos(0);
    SetConvFMatrixStepPos(convFMatrixParams);

    // ---------- 3. ConvStrideParams：结果(L1Res)循环步长；常规形态（末尾形态在 V516ConvToL1Local 覆盖） ----------
    // L1Res 中间结果为 int32(L0cT)，最终输出为 DstT；步长按 sizeof(L0cT)/sizeof(DstT) 放大
    // 以从 DstT 元素数换算到 L1Res 中间结果的 int32 元素间距（FP16=2, INT8=4）
    ConvStrideParams strideParams;
    const uint32_t resElemRatio = sizeof(typename Intf::L0cT) / sizeof(typename Intf::DstT);
    strideParams.SetLoop3DstStride(currentWoL0 * resElemRatio);
    strideParams.SetLoop4DstStride(currentWoL0 * resElemRatio * currentHoL0);
    SetConvStridePara(strideParams);

    // ---------- 4. ConvFixParams：bias / depend / relu / n / prequant，缓存到 ctx 供循环内修改 ----------
    ConvFixParams convFixParams;
    if (self->ctx.hasBias_) {
        // hasBias：首循环 C 由 BT(C2) bias 广播初始化（ComputeBTBias 已把 bias 搬到 BT）
        convFixParams.SetBiasMatrixInitVal(false);
        convFixParams.SetBiasMatrixBroadcast(true);
    } else {
        // 无 bias：C 清零
        convFixParams.SetBiasMatrixInitVal(true);
        convFixParams.SetBiasMatrixBroadcast(false);
    }
    convFixParams.SetDependEnable(false); // 首循环不依赖前序累加；后续循环在 V516ConvToL1Local 置 true
    // TODO(5162): PreReluMode 需按 hasBias/enRelu(tiling_->enRelu) 推导；conv3d 反传默认无 relu，先置 0
    convFixParams.SetPreReluMode(0);
    convFixParams.SetN(self->ctx.tiling_->baseK / (self->ctx.tiling_->hk * self->ctx.tiling_->wk));
    // preQuantMode：GetQuantPre / MapQuantModeToPreQuant 接口随 5162 工具链提供（本仓库无定义，不做编译验证）
    // TODO(5162): prequant 由 GetQuantPre<..., DstT> 推导（DstT 即最终输出类型）；FmapT/WeightT
    //             （对应 CONV 的 A/B 类型）由 5162 工具链扩展 Intf 后对齐（当前用 SrcAT/SrcBT 代替）。
    auto quantPre = GetQuantPre<Intf, typename Intf::DstT>(self);
    auto preQuantMode = MapQuantModeToPreQuant(quantPre);
    convFixParams.SetPreQuantMode(preQuantMode);
    // 缓存到 ctx：k 循环内 V516ConvToL1Local 直接修改该对象（首/末轮特殊项），避免重复构造
    self->ctx.convFixParams_ = convFixParams;
    // k 循环索引默认置 0（首轮语义）；ComputeForKIter 每轮覆盖为当前 kIdx
    self->ctx.curKIdx_ = 0;
}

// 循环内（ComputeForKIter k 循环；以及 ComputeForBias bias-only 路径）每轮调用：
// 依赖 ctx.curKIdx_（调用方在进入本函数前赋值）处理首/末轮特殊项，并按 5 种形态下发 CONV_TO_L1。
// 结果缓冲为【裸 LocalTensor + 偏移】模型：wholeL1ResTensor_（最终 DstT）/ wholeCl0Tensor_（中间 int32）
// 均指向同一块 256K(l0cBuf_)，以 [offset] 手动切半区（flag 半区，分时复用）。
template <class Intf, bool hasBias>
static __aicore__ inline void V516ConvToL1Local(Intf* self,
                                                const LocalTensor<typename Intf::SrcAT>& l1a,
                                                const LocalTensor<typename Intf::SrcBT>& l0b,
                                                LocalTensor<typename Intf::L0cT>& l1Res)
{
    // ---------- 0. k 循环信息 ----------
    const int64_t curKIdx = static_cast<int64_t>(self->ctx.curKIdx_);
    const bool isFirstK = (curKIdx == 0);
    const bool isLastK = (curKIdx == static_cast<int64_t>(self->ctx.kIter_) - 1);
    // K 全载判定：kIter_ == 1 表示 baseK 一次覆盖整个 K（注意：不是“L1 搬运一次”）
    const bool kFullLoad = (self->ctx.kIter_ == 1);

    // ---------- 1. bias / depend 状态机（沿用上一轮 V516ConvToL1Local 已实现的逻辑） ----------
    // 首轮（curKIdx_ == 0）保留 V516ConvParams 的配置：
    //   hasBias → BiasMatrixBroadcast(true) 由 BT(C2) 读 bias；无 bias → BiasMatrixInitVal(true) 清零
    if (curKIdx > 0) {
        self->ctx.convFixParams_.SetBiasMatrixInitVal(false);
        self->ctx.convFixParams_.SetBiasMatrixBroadcast(false);
        self->ctx.convFixParams_.SetDependEnable(true);
    }

    // ---------- 2. 结果区偏移（flag 半区；全载/不全载单位不同） ----------
    // K 累加双缓冲：l1ResPingPongFlag_ 每 K 循环 ++（ComputeForKIter 中），取低 1 位选半区。
    // tempPreOffset 指向另一半区（上一轮累加结果），硬件要求来回搬。
    // l0cPingPongFlag_（tile 级）仅用于 M_FIX/FIX_M 事件，与此处半区选择分离。
    // 事件 flag 直接用 l1ResPingPongFlag_ & 1（当前 K 的半区），与半区选择统一。
    const uint8_t flag = self->ctx.l1ResPingPongFlag_ & 1;
    constexpr uint32_t halfResBytes = 128 * 1024; // 128K 硬编码半区
    const uint32_t l1ResOffsetFactor =
        sizeof(typename Intf::L0cT) / sizeof(typename Intf::DstT); // 中间 int32 与最终 DstT 的字节比
    uint32_t tempOffset = 0;    // 当前半区偏移（全载：DstT 单位；不全载：L0cT 单位）
    uint32_t tempPreOffset = 0; // 另一半区偏移（上一轮累加结果；L0cT 单位）
    if (kFullLoad) {
        tempOffset = flag * halfResBytes / sizeof(typename Intf::DstT); // 单位 DstT
    } else {
        tempOffset = flag * halfResBytes / sizeof(typename Intf::L0cT); // 单位 L0cT
        tempPreOffset = ((flag + 1) & 1) * halfResBytes / sizeof(typename Intf::L0cT); // 另一半区
    }

    // ---------- 3. A 取块偏移 ----------
    // 当前 k 块（第 curKIdx_ 个 baseK 块）在 A1 窗内的元素偏移：
    //   tempL1CinOffset = curKIdx_ * baseK/(hk*wk) * (curHoSize_ * wiLoadL1)
    //   baseK/(hk*wk) = 每个 (hk,wk) 空间位置覆盖的 K 深度；curHoSize_*wiLoadL1 = 当前 A1 窗元素总数(单 K 片)
    //   wiLoadL1 = tiling_->wo（或 woExpand，用 wo 并 TODO 核对）
    const uint32_t wiLoadL1 = self->ctx.tiling_->wo; // TODO(5162): 若 tiling 提供 woExpand 需核对取 woExpand
    const uint32_t tempL1CinOffset =
        self->ctx.curKIdx_ *
        (self->ctx.tiling_->baseK / (self->ctx.tiling_->hk * self->ctx.tiling_->wk)) *
        (self->ctx.curHoSize_ * wiLoadL1);
    LocalTensor<typename Intf::SrcAT> A = l1a; // 拷贝基址（l1a 为 const 引用）
    A = A[tempL1CinOffset];                    // A 一律取块偏移（全载偏移内 curKIdx_=0 时自然为 0）

    // ---------- 4. CONV 指令（5 种形态） ----------
    // B = bl0（l0b，L0B）；bias = self->ctx.biasBTBuf_（BT）；fix = self->ctx.convFixParams_
    // 最终结果（DstT）写 wholeL1ResTensor_：字段类型为 L0cT，经 ReinterpretCast<DstT> 保持同一字节地址，
    // 偏移按 DstT 单位表达式计算（与 user 确认的公式一致；待工具链核对是否需在 ConvFix 首参内部自行换算）。
    // TODO(5162): ConvFix 接口随 5162 工具链提供（本机无头，签名按正向形态）
    // TODO(5162): Intf 需按 5162 工具链扩展 DstT/FmapT/WeightT（当前 Intf 仅有 SrcAT/SrcBT/DstT/L0cT/BiasT/ScaleT，
    //             类型就位后此处模板参数即对齐；若工具链用 DstT/SrcAT/SrcBT 命名则替换）。
    // 首次 K 循环前：等本半区上一轮搬出（FIX_M）完成，结果区才可覆写
    // TODO(5162): FIX_M 事件名/枚举按 5162 工具链
    if (isFirstK) {
        WaitFlag<HardEvent::FIX_M>(flag);
    }

    if (kFullLoad) {
        // ---- K 全载（kIter_ == 1）：一次 CONV 覆盖全部 K，结果即最终 DstT，无 DB ----
        LocalTensor<typename Intf::DstT> wholeOut =
            self->ctx.wholeL1ResTensor_.template ReinterpretCast<typename Intf::DstT>();
        if (hasBias) {
            // ② K 全载 + 有 bias：BT(C2) bias 广播初始化
            ConvFix<typename Intf::DstT, typename Intf::SrcAT, typename Intf::SrcBT>(
                wholeOut + tempOffset, A, l0b, self->ctx.biasBTBuf_, self->ctx.convFixParams_);
        } else {
            // ① K 全载 + 无 bias：C 清零
            ConvFix<typename Intf::DstT, typename Intf::SrcAT, typename Intf::SrcBT>(
                wholeOut + tempOffset, A, l0b, self->ctx.convFixParams_);
        }
        // K 末次循环后：结果全部就绪，通知 FixPipe 可搬出（kFullLoad 下 kIter_==1，唯一一次 CONV 即末次）
        // TODO(5162): M_FIX 事件名/枚举按 5162 工具链
        SetFlag<HardEvent::M_FIX>(flag);
    } else if (isFirstK) {
        // ---- ③ 不全载-首块：累加起点 = biasBT（BT 广播；无 bias 时由 fix 的 InitVal 清零） ----
        ConvFix<typename Intf::L0cT, typename Intf::SrcAT, typename Intf::SrcBT>(
            self->ctx.wholeCl0Tensor_ + tempOffset, A, l0b, self->ctx.biasBTBuf_,
            self->ctx.convFixParams_);
    } else if (isLastK) {
        // ---- ⑤ 不全载-尾块：从另一半区已累加的中间结果收尾，输出最终 DstT ----
        //     偏移 = tempOffset * l1ResOffsetFactor（DstT 单位，等效字节 = flag*128K，与 Dst 半区一致）
        LocalTensor<typename Intf::DstT> wholeOut =
            self->ctx.wholeL1ResTensor_.template ReinterpretCast<typename Intf::DstT>();
        ConvFix<typename Intf::DstT, typename Intf::SrcAT, typename Intf::SrcBT>(
            wholeOut + tempOffset * l1ResOffsetFactor, A, l0b,
            self->ctx.wholeCl0Tensor_ + tempPreOffset, self->ctx.convFixParams_);
        // K 末次循环后：结果全部就绪，通知 FixPipe 可搬出
        // TODO(5162): M_FIX 事件名/枚举按 5162 工具链
        SetFlag<HardEvent::M_FIX>(flag);
    } else {
        // ---- ④ 不全载-中间：累加（depend 前序累加）到当前半区 ----
        ConvFix<typename Intf::L0cT, typename Intf::SrcAT, typename Intf::SrcBT>(
            self->ctx.wholeCl0Tensor_ + tempOffset, A, l0b,
            self->ctx.wholeCl0Tensor_ + tempPreOffset, self->ctx.convFixParams_);
    }

    // ---------- 5. computeBiasOnce_ 状态（沿用上一轮逻辑） ----------
    // 首轮（curKIdx_ == 0）hasBias 时通过 BT 广播把 bias 加入 C（仅一次）；
    // dk>1 多轮 Compute 间只加一次 bias，由 computeBiasOnce_ 保护（ComputeForNoTilingHWk 据此决定
    // 是否在 k 循环后补跑 ComputeForBias）。
    if (hasBias && curKIdx == 0 && !self->ctx.computeBiasOnce_) {
        self->ctx.computeBiasOnce_ = true; // TODO(5162): 确认首循环（③/② 读 BT bias）下发后置位时机
    }

    // l1Res 参数仅为共享调用签名占位：5162 调用点传入 wholeL1ResTensor_，5 种形态实际寻址见上面
    // self->ctx.wholeL1ResTensor_ / self->ctx.wholeCl0Tensor_（[offset] 手动切分）。
    (void)l1Res;
}
#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)

template <class Intf>
static __aicore__ inline void CalcParamsMmad(Intf* self, uint32_t kPos, bool isFirstDk)
{
    self->ctx.mmad_.cmatrixInitVal = (kPos == 0 && isFirstDk);
}

template <class Intf, bool hasBias>
static __aicore__ inline void MmadLocal(Intf* self, const LocalTensor<typename Intf::SrcAT>& l0a,
                                        const LocalTensor<typename Intf::SrcBT>& l0b,
                                        LocalTensor<typename Intf::L0cT>& l0c)
{
    // eType is bias Class
    if (hasBias) {
        if (self->ctx.mmad_.cmatrixInitVal && !self->ctx.computeBiasOnce_) {
            // bias 通路，C矩阵初始值通过BT（C2）进行初始化
            self->ctx.mmad_.cmatrixInitVal = 0; // 不初始化，使用bias的值
            self->ctx.mmad_.cmatrixSource = 1;  // 第一次mmad，cmatrix值从BT buffer获取
            uint64_t biasOffset = self->ctx.tiling_->isBiasFullLoad ? (self->ctx.curNIdx_ * self->ctx.tiling_->baseN) :
                                                                      0;
            Mmad(l0c, l0a, l0b, self->ctx.biasBTBuf_[biasOffset], self->ctx.mmad_);
            self->ctx.mmad_.cmatrixSource = 0; // 后续值从l0c读取
            self->ctx.computeBiasOnce_ = true;
        } else {
            Mmad(l0c, l0a, l0b, self->ctx.mmad_);
        }
    } else {
        Mmad(l0c, l0a, l0b, self->ctx.mmad_);
    }
}

template <class Intf>
static __aicore__ inline void UpdateL1KParams(Intf* self, const uint64_t kIdx, uint32_t& curStepKa, uint32_t& curStepKb)
{
    if (unlikely(kIdx == 0)) {
        self->ctx.curLoadKbl1_ = self->ctx.curStepKb_ * self->ctx.tiling_->baseK;
        self->ctx.baseUseK_ = self->ctx.tiling_->baseK;
        self->ctx.load3d_.kExtension = self->ctx.tiling_->baseK;
        self->ctx.mmad_.k = self->ctx.tiling_->baseK;
    }

    if (unlikely(kIdx + 1 == self->ctx.kIter_)) {
        self->ctx.baseUseK_ = self->ctx.tailK_;
        self->ctx.load3d_.kExtension = self->ctx.tailK_;
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            self->ctx.mmad_.k = AlignUp(self->ctx.tailK_, self->ctx.tiling_->c0); // C04场景尾块不一定对齐到c0
        } else {
            self->ctx.mmad_.k = self->ctx.tailK_;
        }
    }

    if (unlikely(kIdx == self->ctx.kIterStepKaTail)) {
        curStepKa = self->ctx.stepKaTail;
    }

    if (unlikely(kIdx == self->ctx.kIterStepKbTail)) {
        curStepKb = self->ctx.stepKbTail;
        self->ctx.curLoadKbl1_ = (curStepKb - 1) * self->ctx.tiling_->baseK + self->ctx.tailK_;
    }
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
// 5162：无 L0A，仅清零 L0B（LoadL0Zero 5162 版只保留 L0B 侧）。l0a/baseM 不参与，签名省略。
template <class Intf>
static __aicore__ inline void LoadL0Zero(Intf* self, const LocalTensor<typename Intf::SrcBT>& l0b, uint32_t baseN)
{
    // TODO(5162): 新 CONV 通路若自带 pad 处理，本函数可整体退化为 L0B 清零占位；此处仅保留 L0B 侧 load3dB 清零（L0A 侧 load3dA 移除）。
    LocalTensor<typename Intf::SrcBT> dummyL1B(TPosition::B1, 0, 0);
    constexpr uint8_t k0B = GetDataBlockSizeInBytes() / sizeof(typename Intf::SrcBT);
    LoadData3DParamsV2<typename Intf::SrcBT> load3dB;
    load3dB.filterW = 1;
    load3dB.filterH = 1;

    // 清零10240*255区域
    load3dB.padList[0] = 0;
    load3dB.padList[1] = 0;
    load3dB.padList[2] = 255;
    load3dB.padList[3] = 0;

    load3dB.l1H = 1;
    load3dB.l1W = 32;

    load3dB.channelSize = AlignUp(baseN, BLOCK_CUBE);
    load3dB.kStartPt = 0;
    load3dB.mStartPt = 0;
    load3dB.mExtension = k0B;
    load3dB.kExtension = AlignUp(baseN, BLOCK_CUBE);

#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataRepeatParamWithStride repeat = {};
    repeat.repeatTime = 1;
    // 重置repeat参数
    SetLoadDataRepeatWithStride(repeat);

    LoadDataWithStride(l0b, dummyL1B, load3dB);
#else
    LoadDataRepeatParam repeat = {};
    repeat.repeatTime = 1;
    SetLoadDataRepeat(repeat);

    LoadData(l0b, dummyL1B, load3dB);
#endif
}
#else
template <class Intf>
static __aicore__ inline void LoadL0Zero(Intf* self, const LocalTensor<typename Intf::SrcAT>& l0a, uint32_t baseM,
                                         const LocalTensor<typename Intf::SrcBT>& l0b, uint32_t baseN)
{
    LocalTensor<typename Intf::SrcAT> dummyL1A(TPosition::A1, 0, 0);
    LocalTensor<typename Intf::SrcBT> dummyL1B(TPosition::B1, 0, 0);
    constexpr uint8_t k0A = GetDataBlockSizeInBytes() / sizeof(typename Intf::SrcAT);
    constexpr uint8_t k0B = GetDataBlockSizeInBytes() / sizeof(typename Intf::SrcBT);
    LoadData3DParamsV2<typename Intf::SrcAT> load3dA;
    LoadData3DParamsV2<typename Intf::SrcBT> load3dB;
    load3dA.filterW = 1;
    load3dA.filterH = 1;

    // 清零10240*255区域
    load3dA.padList[0] = 0;
    load3dA.padList[1] = 0;
    load3dA.padList[2] = 255;
    load3dA.padList[3] = 0;

    load3dA.l1H = 1;
    load3dA.l1W = 32;

    load3dA.channelSize = k0A;
    load3dA.kStartPt = 0;
    load3dA.mStartPt = 0;
    load3dA.mExtension = AlignUp(baseM, BLOCK_CUBE);
    load3dA.kExtension = k0A;

    load3dB.filterW = 1;
    load3dB.filterH = 1;

    // 清零10240*255区域
    load3dB.padList[0] = 0;
    load3dB.padList[1] = 0;
    load3dB.padList[2] = 255;
    load3dB.padList[3] = 0;

    load3dB.l1H = 1;
    load3dB.l1W = 32;

    load3dB.channelSize = AlignUp(baseN, BLOCK_CUBE);
    load3dB.kStartPt = 0;
    load3dB.mStartPt = 0;
    load3dB.mExtension = k0B;
    load3dB.kExtension = AlignUp(baseN, BLOCK_CUBE);

#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataRepeatParamWithStride repeat = {};
    repeat.repeatTime = 1;
    // 重置repeat参数
    SetLoadDataRepeatWithStride(repeat);

    LoadDataWithStride(l0a, dummyL1A, load3dA);
    LoadDataWithStride(l0b, dummyL1B, load3dB);
#else
    LoadDataRepeatParam repeat = {};
    repeat.repeatTime = 1;
    SetLoadDataRepeat(repeat);

    LoadData(l0a, dummyL1A, load3dA);
    LoadData(l0b, dummyL1B, load3dB);
#endif
}
#endif

template <class Intf>
__aicore__ inline void FullLoadBias(Intf* self)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    // GM -> L1
    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.biasL1Que_.template AllocTensor<typename Intf::BiasT>();
    uint16_t blockBytes = self->ctx.singleShapeCin_ * sizeof(typename Intf::BiasT);
    // 如果搬运的字节数在pad补齐后，没有64字节对齐，则有可能出现脏数据污染BT，需要主动清零L1BiasBuf
    if (blockBytes == 0 || ((blockBytes - 1) / ONE_BLK_SIZE) % 2 == 0) {
        InitZeroValue<Intf, typename Intf::BiasT>(self, useBiasL1);
    }
    DataCopyParams dataCopyParams(1, blockBytes, 0, 0);
    uint8_t rightPadding = DivCeil(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE / sizeof(typename Intf::BiasT) -
                           self->ctx.singleShapeCin_;
    DataCopyPadParams padParams(true, 0, rightPadding, 0);
#ifndef __CCE_KT_TEST__
    DataCopyPad<typename Intf::BiasT>(useBiasL1, self->ctx.biasGlobal_, dataCopyParams, padParams);
#endif
    self->ctx.biasL1Que_.EnQue(useBiasL1);
    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue<typename Intf::BiasT>();

    // L1 -> BT
    LocalTensor<typename Intf::L0cT> useBT = self->ctx.biasBTQue_.template AllocTensor<typename Intf::L0cT>();
    // BT Buffer 需要64字节对齐
    dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)) || __FIXED_POINT_ONLY_CUBE_TO_L0C__ 
    if constexpr (std::is_same<typename Intf::SrcAT, half>::value && std::is_same<typename Intf::SrcBT, half>::value) {
        dataCopyParams.fixShiftVal = SHIFT_VALUE_LEN - static_cast<uint8_t>(self->ctx.tiling_->fixedShiftVal);
    }
#endif
    DataCopy(useBT, self->ctx.biasL1Buf_, dataCopyParams);
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}

template <class Intf>
__aicore__ inline void LoadBiasToBT(Intf* self)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    uint32_t btCinSize = self->ctx.singleShapeCin_ < self->ctx.baseUseN_ ? self->ctx.singleShapeCin_ :
                                                                           self->ctx.baseUseN_;
    // GM -> L1
    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.biasL1Que_.template AllocTensor<typename Intf::BiasT>();
    uint16_t blockBytes = btCinSize * sizeof(typename Intf::BiasT);
    // 如果搬运的字节数在pad补齐后，没有64字节对齐，则有可能出现脏数据污染BT，需要主动清零L1BiasBuf
    if (blockBytes == 0 || ((blockBytes - 1) / ONE_BLK_SIZE) % 2 == 0) {
        InitZeroValue<Intf, typename Intf::BiasT>(self, useBiasL1);
    }
    DataCopyParams dataCopyParams(1, blockBytes, 0, 0);
    uint8_t rightPadding = DivCeil(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE / sizeof(typename Intf::BiasT) - btCinSize;
    DataCopyPadParams padParams(true, 0, rightPadding, 0);
    uint64_t biasOffset = self->ctx.curCinStartIdx_ + self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
#ifndef __CCE_KT_TEST__
    DataCopyPad<typename Intf::BiasT>(useBiasL1, self->ctx.biasGlobal_[biasOffset], dataCopyParams, padParams);
#endif
    self->ctx.biasL1Que_.EnQue(useBiasL1);
    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue<typename Intf::BiasT>();

    // L1 -> BT
    LocalTensor<typename Intf::L0cT> useBT = self->ctx.biasBTQue_.template AllocTensor<typename Intf::L0cT>();
    // BT Buffer 需要64字节对齐
    dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;
    DataCopy(useBT, self->ctx.biasL1Buf_, dataCopyParams);
    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}

template <class Intf>
__aicore__ inline void FullLoadToScaleL1(Intf* self)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    LocalTensor<typename Intf::ScaleT> useScaleL1 = self->ctx.scaleL1Que_.template AllocTensor<typename Intf::ScaleT>();
    uint16_t blockLen = self->ctx.singleShapeCin_ * sizeof(typename Intf::ScaleT);
    DataCopyParams dataCopyParams(1, blockLen, 0, 0);
    // 4 is B64 data num per block, currently scale is always uint64
    uint8_t rightPadding = DivCeil(self->ctx.singleShapeCin_, 4) * 4 - self->ctx.singleShapeCin_;
    DataCopyPadParams padParams(true, 0, rightPadding, 0);
    DataCopyPad<typename Intf::ScaleT>(useScaleL1, self->ctx.scaleGlobal_, dataCopyParams, padParams);
    self->ctx.scaleL1Que_.EnQue(useScaleL1);
    self->ctx.scaleL1Buf_ = self->ctx.scaleL1Que_.template DeQue<typename Intf::ScaleT>();
}

} // namespace Convolution3DBackpropFunc

#endif
