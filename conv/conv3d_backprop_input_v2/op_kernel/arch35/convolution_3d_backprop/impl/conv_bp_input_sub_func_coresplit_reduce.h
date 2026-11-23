/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_input_sub_func_coresplit_reduce.h
 * \brief 核间切 K（Cout 轴）的 AIV 归约：**v1.4 单轮确定性行段归约**
 *
 * 算法（2.2 v1.4 §7.3.1）：
 *   laneIdx = kIdx×2 + GetSubBlockIdx()；laneNum = 2×kSplit；chunkM 见 §3.3
 *   本 lane 行段 [rowLo, rowHi) = [laneIdx×chunkM, min(sliceM, …))，rowLo ≥ singleCoreM ⇒ idle
 *   ① AIC→AIV handoff（mode4，与 laneActive/idle 无关）
 *   ② **1 次** mode0 全 AIV barrier（含 idle lane，保证所有 kSplit 片已写完）
 *   ③ 片升序 0..kSplit−1 串行读自己行段（每片 1 条 DataCopyPad）并 fp32 精确加
 *   ④ Cast 后各 lane 只写自己行段的 y（每个 y 元素唯一写者，普通写）
 *
 * 确定性：每个元素的加法次序 = sliceIdx 的固定升序，是 tiling 常量的纯函数；无原子、无写回、无 partner。
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_CORESPLIT_REDUCE_H
#define CONV3D_BP_INPUT_SUB_FUNC_CORESPLIT_REDUCE_H

#include "conv_bp_input_sub_func_utils.h"
#include "conv_bp_input_sub_func_sync.h"

using AscendC::GlobalTensor;
using AscendC::LocalTensor;

namespace Convolution3DBackpropFunc {

// mode4：AIC -> AIV0 / AIV1（AIV1 侧硬件按 subblock 自动 +16 映射，等待侧统一用 AIV0 的 flagId）
constexpr uint16_t KSPLIT_AIC2AIV_AIV0 = 10;
constexpr uint16_t KSPLIT_AIC2AIV_AIV1 = 26;
// mode0：全 AIV barrier（v1.4：每次 launch 恒 1 次）
constexpr uint16_t KSPLIT_VEC_BAR = 10;

template <class Intf>
struct CoreKSplitReduceArgs {
    GlobalTensor<typename Intf::DstT> yGlobal; // 本块 y 的输出张量（末步散射用）
    uint64_t sliceBaseElems = 0; // 本片在 fp32 usr workspace 内的元素起始
    uint64_t yOffsetElems = 0;   // 本块 y 的元素起始（cin=0, din=0, m=0）
    uint32_t kIdx = 0;           // 本核在本块内的 K 切片序号
    bool laneActive = false;     // t>=r 的空闲 lane 为 false（只参与 barrier）
    // v1.4 行段认领
    uint32_t chunkM = 0;  // 每 lane 行段行数
    uint32_t laneIdx = 0; // kIdx×2 + subBlockIdx
    uint32_t rowLo = 0;   // 本 lane 行段起点
    uint32_t rowCnt = 0;  // 本 lane 真实行数（按块真实 M 裁剪；0 => idle）
    uint32_t readCnt = 0; // 读行数（按 sliceM 裁剪，≥ rowCnt）
    bool idle = true;     // 不搬不算（仍执行那唯一 1 次 barrier）
    uint32_t realM = 0;   // 本块真实 M（行数），>0；分片循环按它收尾
};

template <class Intf>
__aicore__ inline bool CoreKSplitYIsNdhwc()
{
    return (Intf::Config::dType::format == Convolution3DBackprop::CubeFormat::NDHWC);
}

// 全 AIV barrier（mode0：同步所有 AIV 核，含两个 subblock 与 idle lane）
template <class Intf>
__aicore__ inline void CoreKSplitBarrier(Intf* /*self*/)
{
    // 全 AIV 全局 barrier：同步所有 AIV 核（含两个 subblock 与 idle lane）。
    // 仅用 CrossCoreSetFlag<0>/WaitFlag 的自定义 flag 在 AIV0 上与其 AIC->AIV0 handoff(flag 10)
    // 复用同一 flag 资源，导致 AIV0 的“barrier”被自身 handoff 提前满足 => 读到未写满的切片（竞态）。
    // 改用框架提供的 AIV-only 全局 SyncAll。
    AscendC::SyncAll<true>();
}

// 读某片的本 lane 行段（1 条 DataCopyPad），UB 视图与 GM 视图一致：
//   NCDHW: 片内 [n][m] -> blockCount=singleCoreCin, blockLen=chunkM×4, srcStride=(sliceM-chunkM)×4 (字节)
//   NDHWC: 片内 [m][n] -> blockCount=1, blockLen=chunkM×sCIn×4, srcStride=0
template <class Intf>
__aicore__ inline void CoreKSplitReadRowSeg(Intf* self, uint64_t sliceBaseElems, uint32_t rowLo, uint32_t rows,
                                            const LocalTensor<float>& dst)
{
    const uint32_t sCin = static_cast<uint32_t>(self->ctx.tiling_->singleCoreCin);
    const uint32_t chunkM = rows;
    AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    if (CoreKSplitYIsNdhwc<Intf>()) {
        const uint64_t src = sliceBaseElems + static_cast<uint64_t>(rowLo) * sCin;
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(chunkM * sCin * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad<float, AscendC::PaddingMode::Compact>(dst, self->ctx.kSplitWspGm_[src], params, padParams);
    } else {
        const uint64_t src = sliceBaseElems + static_cast<uint64_t>(rowLo);
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(sCin), static_cast<uint32_t>(chunkM * sizeof(float)),
                                          static_cast<int64_t>((self->ctx.kSplitSliceM_ - chunkM) * sizeof(float)),
                                          0, 0};
        AscendC::DataCopyPad<float, AscendC::PaddingMode::Compact>(dst, self->ctx.kSplitWspGm_[src], params, padParams);
    }
}

// 末步：写 y 的本 lane 行段（UB 内 compact，srcStride 恒 0）
template <class Intf>
__aicore__ inline void CoreKSplitStoreRowSeg(Intf* self, const GlobalTensor<typename Intf::DstT>& yGlobal,
                                             uint64_t yOffsetElems, uint32_t rowLo, uint32_t rows,
                                             const LocalTensor<typename Intf::DstT>& src)
{
    const uint32_t sCin = static_cast<uint32_t>(self->ctx.tiling_->singleCoreCin);
    if (CoreKSplitYIsNdhwc<Intf>()) {
        const uint64_t dst = yOffsetElems + static_cast<uint64_t>(rowLo) * self->ctx.tiling_->cin;
        const uint32_t blockLen = static_cast<uint32_t>(sCin * sizeof(typename Intf::DstT));
        AscendC::DataCopyExtParams params{
            static_cast<uint16_t>(rows), blockLen, 0,
            static_cast<int64_t>(self->ctx.tiling_->cin * sizeof(typename Intf::DstT) - blockLen), 0};
        AscendC::DataCopyPad<typename Intf::DstT, AscendC::PaddingMode::Compact>(yGlobal[dst], src, params);
    } else {
        const uint64_t dst = yOffsetElems + static_cast<uint64_t>(rowLo);
        const uint32_t blockLen = static_cast<uint32_t>(rows * sizeof(typename Intf::DstT));
        AscendC::DataCopyExtParams params{
            static_cast<uint16_t>(sCin), blockLen, 0,
            static_cast<int64_t>(self->ctx.diHiWi_ * sizeof(typename Intf::DstT) - blockLen), 0};
        AscendC::DataCopyPad<typename Intf::DstT, AscendC::PaddingMode::Compact>(yGlobal[dst], src, params);
    }
}

// 归约阶段总入口（AIC/AIV 都会进入；AIC 只发 mode4 handoff）
template <class Intf>
__aicore__ inline void CoreKSplitReducePhase(Intf* self, const CoreKSplitReduceArgs<Intf>& args)
{
    if ASCEND_IS_AIV_SCALAR {
        // ① 等本核 AIC 完成部分和写入（同一 flagId，AIV1 由硬件自动 +16 映射）
        CvCrossCoreWait<Intf, PIPE_FIX, PIPE_MTE2>(self, KSPLIT_AIC2AIV_AIV0);
        // ② 全 AIV 就绪 barrier：恒 1 次，全部 AIV（含 idle / t>=r lane）都必须执行
        CoreKSplitBarrier<Intf>(self);
        if (!args.idle) {
            const uint32_t sCin = static_cast<uint32_t>(self->ctx.tiling_->singleCoreCin);
            const uint32_t kSplit = self->ctx.kSplitNum_;
            const uint32_t laneNum = 2U * kSplit;
            // 本块第 0 片的基址 = 本片基址 - kIdx×stride
            const uint64_t blockBase =
                args.sliceBaseElems - static_cast<uint64_t>(args.kIdx) * self->ctx.kSplitSliceStride_;
            LocalTensor<float> acc = self->ctx.redAccBuf_.template Get<float>();
            LocalTensor<float> peer = self->ctx.redPeerBuf_.template Get<float>();
            LocalTensor<typename Intf::DstT> store = self->ctx.vecBuf_.template Get<typename Intf::DstT>();
            event_t evMV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            event_t evVM = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            event_t evV3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            // ③ 行段循环：UB 兜底会缩小 chunkM，laneNum×chunkM 可能 < 真实 M，
            //    故每 lane 需按 laneNum×chunkM 步长覆盖多个行段（否则尾部行不被归约）。
            const uint64_t step = static_cast<uint64_t>(laneNum) * args.chunkM;
            for (uint64_t seg = args.rowLo; seg < static_cast<uint64_t>(args.realM); seg += step) {
                const uint32_t rows = static_cast<uint32_t>(
                    ((static_cast<uint64_t>(args.realM) - seg) < args.chunkM) ?
                        (static_cast<uint64_t>(args.realM) - seg) : args.chunkM);
                const uint32_t elems = rows * sCin;
                AscendC::Duplicate(acc, 0.0f, static_cast<int32_t>(elems));
                // ④ 片升序 0..kSplit−1：每片 1 条 DataCopyPad 读本行段 + fp32 精确加
                for (uint32_t s = 0; s < kSplit; ++s) {
                    const uint64_t sliceBase = blockBase + static_cast<uint64_t>(s) * self->ctx.kSplitSliceStride_;
                    CoreKSplitReadRowSeg<Intf>(self, sliceBase, static_cast<uint32_t>(seg), rows, peer);
                    AscendC::SetFlag<HardEvent::MTE2_V>(evMV);
                    AscendC::WaitFlag<HardEvent::MTE2_V>(evMV);
                    AscendC::Add(acc, acc, peer, static_cast<int32_t>(elems));
                    AscendC::SetFlag<HardEvent::V_MTE2>(evVM);
                    AscendC::WaitFlag<HardEvent::V_MTE2>(evVM);
                }
                // ⑤ 末步：Cast 后写 y 本行段（唯一写者，普通写）
                AscendC::Cast(store, acc, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(elems));
                AscendC::SetFlag<HardEvent::V_MTE3>(evV3);
                AscendC::WaitFlag<HardEvent::V_MTE3>(evV3);
                CoreKSplitStoreRowSeg<Intf>(self, args.yGlobal, args.yOffsetElems,
                                            static_cast<uint32_t>(seg), rows, store);
            }
        }
    }
}

} // namespace Convolution3DBackpropFunc

#endif // CONV3D_BP_INPUT_SUB_FUNC_CORESPLIT_REDUCE_H
