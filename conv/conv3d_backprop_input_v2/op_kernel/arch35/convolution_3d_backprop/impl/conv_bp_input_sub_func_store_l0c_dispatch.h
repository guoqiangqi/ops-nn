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
 * \file conv_bp_input_sub_func_store_l0c_dispatch.h
 * \brief L0c to Gm dispatch and entry functions for conv3d backprop input
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_STORE_L0C_DISPATCH_H
#define CONV3D_BP_INPUT_SUB_FUNC_STORE_L0C_DISPATCH_H

#include "conv_bp_input_sub_func_utils.h"
#include "conv_bp_input_sub_func_kernelsplit_hw.h"
#include "conv_bp_input_sub_func_splitk_cast.h"
#include "conv_bp_input_sub_func_store_l0c.h"
#include "../../../../inc/macro.h"

namespace Convolution3DBackpropFunc {

template <class Intf>
static __aicore__ inline void FreeTensorC1Buf(Intf* self, LocalTensor<typename Intf::L0cT>& useC1Buf)
{
    if ASCEND_IS_AIC_SCALAR {
        // l0c不搬运数据，需释放l0c的空间，否则会等待卡死
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // 5162: 结果区为裸 LocalTensor（256K l0cBuf_），无 TQue 可 FreeTensor，删除队列释放逻辑；(void) 占位
        (void)useC1Buf;
        // FixPipe 刚读完最后一轮 CONV 的半区 (l1ResPingPongFlag_ - 1) & 1，
        // 将 l1ResPingPongFlag_ 设为此值，使下一 tile K=0 从同一半区开始，
        // WaitFlag<FIX_M> 必定匹配上一 tile 的 SetFlag<FIX_M>（无论是否有 bias-only）
        self->ctx.l1ResPingPongFlag_ = (self->ctx.l1ResPingPongFlag_ - 1) & 1;
#else
        if (self->ctx.l0cPingPongFlag_) {
            self->ctx.l0cPing_.FreeTensor(useC1Buf);
        } else {
            self->ctx.l0cPong_.FreeTensor(useC1Buf);
        }
#endif
        if (self->ctx.tiling_->cl0Pbuffer > 1) {
            self->ctx.l0cPingPongFlag_ = !self->ctx.l0cPingPongFlag_;
        }
    }
}

template <class Intf>
static __aicore__ inline void L0CDeQue(Intf* self, LocalTensor<typename Intf::L0cT>& useC1Buf)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }

    if (self->ctx.l0cPingPongFlag_) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // 5162: 结果区为裸 LocalTensor（256K l0cBuf_），无 TQue 可 DeQue；
        //       useC1Buf = wholeL1ResTensor_（最终结果指针；类型同为 LocalTensor<L0cT>，直接赋值），
        //       半区偏移（(flag&1)*128K）由 V516StoreL1Result 内部按 flag 计算
        useC1Buf = self->ctx.wholeL1ResTensor_;
#else
        useC1Buf = self->ctx.l0cPing_.template DeQue<typename Intf::L0cT>();
#endif
    } else {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // 5162: 同左分支；半区由 V516StoreL1Result 内部按 flag 计算（不在此切偏移）
        useC1Buf = self->ctx.wholeL1ResTensor_;
#else
        useC1Buf = self->ctx.l0cPong_.template DeQue<typename Intf::L0cT>();
#endif
    }
}

template <class Intf>
static __aicore__ inline void SetEnAtomic(Intf* self, uint8_t enAtomic)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
    // TODO(5162): 5162 Cube 结果固定 int32，累加语义待确认（int32 AtomicAdd / None），按 dType 与累加场景核对后再填充
    (void)enAtomic;
    (void)self;
#else
    if constexpr (std::is_same<typename Intf::DstT, float>::value) {
        if (enAtomic == 1) {
            SetAtomicAdd<typename Intf::DstT>();
        }
    } else if constexpr (std::is_same<typename Intf::DstT, bfloat16_t>::value ||
                         std::is_same<typename Intf::DstT, half>::value ||
                         std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                         std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value) {
        if (self->ctx.enableSplitDk_) {
            // 满足此条件时当前Din不是第一次计算，开启累加
            enAtomic = (self->ctx.curDkIdx_ > 0) &&
                       (self->ctx.curDinIdx_ + self->ctx.tiling_->padFront - self->ctx.tiling_->dout + 1 !=
                        self->ctx.curDkIdx_);
            if (enAtomic == 1) {
                SetAtomicAdd<float>();
            }
        }
        if (self->ctx.enableSplitK_ && self->ctx.useUbAccumForSplitK_) {
            if (enAtomic == 1) {
                SetAtomicAdd<float>();
            }
        }
    }
#endif
}

template <class Intf>
static __aicore__ inline void LoadL0c2OutForNz2Dn(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                  LocalTensor<typename Intf::L0cT>& useC1Buf)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        LoadL0c2OutForKernelSplitHW<Intf>(self, useC1Buf);
    } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        LoadL0c2GmDnForKernelSplitH<Intf>(self, output, useC1Buf);
    } else {
        LoadL0c2GmForNz2Dn<Intf>(self, output, useC1Buf);
    }
}

template <class Intf>
static __aicore__ inline void LoadL0c2OutForNz2Nd(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                  LocalTensor<typename Intf::L0cT>& useC1Buf)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        LoadL0c2GmNdForKernelSplitH<Intf>(self, output, useC1Buf);
    } else {
        LoadL0c2GmForNz2Nd<Intf>(self, output, useC1Buf);
    }
}

template <class Intf>
static __aicore__ inline void LoadL0c2Gm(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                         uint8_t enAtomic = 0, bool enSequentialWrite = false)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_HW) {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }
    }

    // 只有当参与了mmad运算时，才进行L0C的出队和拷贝
    if (!self->ctx.needComputeFlag_) {
        return;
    }

    LocalTensor<typename Intf::L0cT> useC1Buf;
    L0CDeQue<Intf>(self, useC1Buf);
    SetEnAtomic<Intf>(self, enAtomic);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
    // TODO(5162): 5162 下 prequant 已在 CONV 阶段（V516ConvToL1Local + ConvFix prequant）完成，
    //             搬出（V516StoreL1Result FixPipe）不再做二次量化 → 跳过 VECTOR_QUANT 的 MTE2_FIX
    //             同步；若工具链确认 FixPipe 仍需量化参数（下发 quantMode）再恢复该段。
#else
    if (self->ctx.tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
        event_t eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::MTE2_FIX));
        SetFlag<HardEvent::MTE2_FIX>(eventId);
        WaitFlag<HardEvent::MTE2_FIX>(eventId);
    }
#endif
    if constexpr (Intf::Config::dType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // TODO(5162): 5162 结果缓冲为裸 LocalTensor（l0cBuf_ 256K，wholeL1ResTensor_ 视角），
        //              经 FixPipe 从 L1 搬出 + prequant，输出 NZ→目标布局
        V516StoreL1Result<Intf>(self, output, useC1Buf, enAtomic, enSequentialWrite);
#else
        LoadL0c2OutForNz2Dn<Intf>(self, output, useC1Buf);
#endif
    } else {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // TODO(5162): 5162 结果缓冲为裸 LocalTensor（l0cBuf_ 256K，wholeL1ResTensor_ 视角），
        //              经 FixPipe 从 L1 搬出 + prequant，输出 NZ→目标布局
        V516StoreL1Result<Intf>(self, output, useC1Buf, enAtomic, enSequentialWrite);
#else
#if !__CUBE_VECTOR_FUSION_ONLY__
        LoadL0c2OutForNz2Nd<Intf>(self, output, useC1Buf);
#endif
#endif
    }
    if constexpr (std::is_same<typename Intf::DstT, float>::value ||
                  std::is_same<typename Intf::DstT, bfloat16_t>::value ||
                  std::is_same<typename Intf::DstT, half>::value) {
        if (enAtomic == 1) {
            SetAtomicNone();
        }
    }
    FreeTensorC1Buf(self, useC1Buf);
}

} // namespace Convolution3DBackpropFunc

#endif
