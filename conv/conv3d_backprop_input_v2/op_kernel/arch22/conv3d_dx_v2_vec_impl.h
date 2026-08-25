/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file conv3d_dx_v2_vec_impl.h
 * \brief Multi-core scalar vector implementation of Conv3DBackpropInput.
 *        Reads gradOutput directly from GM (no workspace expand) — eliminates
 *        all workspace/expand/sync complexity. UB staging (MTE bulk load +
 *        vector accumulation) is a known future optimization.
 */
#ifndef CONV3D_DX_V2_VEC_IMPL_H
#define CONV3D_DX_V2_VEC_IMPL_H

#include "kernel_operator.h"
#include "conv3d_backprop_input_v2_tiling_data.h"
#include <type_traits>

using namespace AscendC;

template <typename T>
__aicore__ inline float VecToFloat(T value)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        return AscendC::ToFloat(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
__aicore__ inline T VecFromFloat(float value)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        return AscendC::Cast(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
class KernelConv3dBackpropInputVecImpl {
public:
    __aicore__ inline KernelConv3dBackpropInputVecImpl() {}

    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR weight, GM_ADDR gradInput,
                                GM_ADDR workspace, const Conv3DBackpropInputV2TilingData* tilingData)
    {
        const auto& dx = tilingData->conv3DDxTiling;
        batch = dx.batch;
        gradOutC = dx.cout;
        gradOutD = dx.dout;
        gradOutH = dx.ho;
        gradOutW = dx.wo;
        gradInC = dx.cin;
        gradInD = dx.di;
        gradInH = dx.hi;
        gradInW = dx.wi;
        kernelD = dx.dk;
        kernelH = dx.hk;
        kernelW = dx.wk;
        // groups>1 时 weight 为 [Cout, Cin/groups, kD,kH,kW] 分组布局，需按组定位
        groups = dx.group == 0 ? 1 : dx.group;
        cinPerGroup = gradInC / groups;
        coutPerGroup = gradOutC / groups;

        strideD = dx.strideD; strideH = dx.strideH; strideW = dx.strideW;
        dilationD = dx.dilationD; dilationH = dx.dilationH; dilationW = dx.dilationW;
        padFront = dx.padFront;
        padHDx = dx.padHDx; padUDx = dx.padUDx; padLDx = dx.padLDx;
        dilatedHk = dx.dilatedHk; dilatedWk = dx.dilatedWk;
        alignedDilatedW = dx.alignedDilatedW;
        dataPerBlock = dx.dataPerBlock == 0 ? static_cast<uint32_t>(32 / sizeof(T)) : dx.dataPerBlock;
        alignedWi = ((gradInW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;

        blockDim = static_cast<uint32_t>(tilingData->params.coreNum);

        uint64_t totalGradOut = static_cast<uint64_t>(batch) * gradOutC * gradOutD * gradOutH * gradOutW;
        uint64_t totalWeight = static_cast<uint64_t>(gradOutC) * cinPerGroup * kernelD * kernelH * kernelW;
        uint64_t totalGradIn = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH * gradInW;

        gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ T*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput, totalGradIn);

        pipe.InitBuffer(tmpBufWeightDilated, dilatedHk * alignedDilatedW * sizeof(T));
        if constexpr (std::is_same<T, bfloat16_t>::value) {
            pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
            pipe.InitBuffer(tmpBufProd, alignedWi * sizeof(float));
            pipe.InitBuffer(tmpBufGradRow, alignedWi * sizeof(T));
            pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
            // F1 fix: 事件 ID 一次性获取、循环内复用。禁止在热循环里反复
            // FetchEventID（EventID 数量有限，且连续 Set 同一 ID 是未定义行为）。
            evtVToMte2_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
            evtMte2ToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
            evtVToMte3_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
            evtMte3ToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
            evtVToS_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
            evtMte2ToS_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
            evtMte3ToS_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = GetBlockIdx();
        if (blockIdx >= blockDim) {
            return;
        }
        PRINTF("[VecConv3dDx] core %u/%u enter, batch=%u, "
               "gradOut=(%u,%u,%u,%u), gradIn=(%u,%u,%u,%u), kernel=(%u,%u,%u)",
               blockIdx, blockDim, batch,
               gradOutC, gradOutD, gradOutH, gradOutW,
               gradInC, gradInD, gradInH, gradInW,
               kernelD, kernelH, kernelW);
        // 行分区：gradInput 的 (n,ci,di,hi) 行扁平化后均分给各核。
        // 行内完整持有 (co,dk) 归约 → 无竞争；gradOutput 只读 → 无需 SyncAll。
        uint64_t totalRows = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH;
        uint64_t start, end;
        Partition(blockIdx, blockDim, totalRows, start, end);
        // 每核打印一次：确认 PRINTF 通路可用 + 核数/分区 + 是否走 BF16 快路径。
        // 注意：AscendC PRINTF 不保证支持 %llu，统一转 uint32 用 %u 打印。
        PRINTF("[VecDx-BF16] core %u/%u rows=[%u,%u) useBf16Vec=%d dumpRow=%u",
               blockIdx, blockDim,
               static_cast<uint32_t>(start), static_cast<uint32_t>(end),
               (std::is_same<T, bfloat16_t>::value && CanUseBf16VecRow()) ? 1 : 0,
               static_cast<uint32_t>(debugRow_));
        for (uint64_t r = start; r < end; r++) {
            if constexpr (std::is_same<T, bfloat16_t>::value) {
                if (CanUseBf16VecRow()) {
                    ComputeRowBf16Vec(r);
                } else {
                    ComputeRow(r);
                }
            } else {
                ComputeRow(r);
            }
        }

        PRINTF("[VecConv3dDx] core %u/%u done", blockIdx, blockDim);
    }

private:
    __aicore__ inline void Partition(uint32_t idx, uint32_t cores, uint64_t total, uint64_t& start,
                                     uint64_t& end) const
    {
        uint64_t per = (total + cores - 1) / cores;
        start = static_cast<uint64_t>(idx) * per;
        end = (start + per < total) ? (start + per) : total;
        if (start > total) start = total;
    }

    // 仅 BF16 使用：strideW=1 时，W 维的错位用 DataCopyPad 的左右零填充在 UB
    // 内构造出来，从而避免逐点 scalar GetValue/SetValue。
    __aicore__ inline bool CanUseBf16VecRow() const
    {
        if (strideW != 1) {
            return false;
        }
        if (padLDx < 0 || padLDx > 255) {
            return false;
        }
        if (dilatedWk > 255 || gradInW == 0 || gradOutW == 0 || dataPerBlock == 0) {
            return false;
        }
        return alignedWi <= 0xFFFFU;
    }

    __aicore__ inline void AccumulateBf16Tap(uint64_t goRowBase, uint32_t dw, float wv,
                                             LocalTensor<float>& rowAcc, LocalTensor<float>& prod,
                                             LocalTensor<T>& gradRow)
    {
        const int32_t delta = static_cast<int32_t>(dw) - padLDx;
        const int32_t first = delta < 0 ? -delta : 0;
        const int64_t endExclusive64 = static_cast<int64_t>(gradOutW) - delta;
        if (endExclusive64 <= first) {
            return;
        }

        uint32_t endExclusive = static_cast<uint32_t>(endExclusive64);
        if (endExclusive > gradInW) {
            endExclusive = gradInW;
        }
        const uint32_t leftPad = static_cast<uint32_t>(first);
        if (leftPad >= endExclusive) {
            return;
        }

        const uint32_t validLen = endExclusive - leftPad;
        if (validLen == 0) {
            return;
        }
        const uint32_t rightPad = gradInW - endExclusive;
        const uint32_t srcStart = delta > 0 ? static_cast<uint32_t>(delta) : 0;
        if (srcStart >= gradOutW) {
            return;
        }

        Duplicate(gradRow, static_cast<T>(0), alignedWi);
        SetFlag<HardEvent::V_MTE2>(evtVToMte2_);
        WaitFlag<HardEvent::V_MTE2>(evtVToMte2_);

        DataCopyExtParams tapParams(1, validLen * sizeof(T), 0, 0, 0);
        DataCopyPadExtParams<T> tapPad(true, static_cast<uint8_t>(leftPad),
                                       static_cast<uint8_t>(rightPad), static_cast<T>(0));
        DataCopyPad<T>(gradRow, gradOutputGm[goRowBase + srcStart], tapParams, tapPad);

        SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);

        // 探针 B：前两个 tap（leftPad=8/7）+ 第一个 leftPad=0 的对齐 tap。
        // 标量读 gradRow 前必须先等 MTE2 写完（MTE2_S），否则读到旧数据。
        if (dumpTapCount_ < 2 || (dumpTapCount_ == 2 && leftPad == 0)) {
            SetFlag<HardEvent::MTE2_S>(evtMte2ToS_);
            WaitFlag<HardEvent::MTE2_S>(evtMte2ToS_);
            PRINTF("[VecDx-BF16] tap#%u gradRow[0..15] (dw=%u delta=%d leftPad=%u validLen=%u wv=%f): "
                   "%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f",
                   dumpTapCount_, dw, delta, leftPad, validLen, wv,
                   VecToFloat(gradRow.GetValue(0)), VecToFloat(gradRow.GetValue(1)),
                   VecToFloat(gradRow.GetValue(2)), VecToFloat(gradRow.GetValue(3)),
                   VecToFloat(gradRow.GetValue(4)), VecToFloat(gradRow.GetValue(5)),
                   VecToFloat(gradRow.GetValue(6)), VecToFloat(gradRow.GetValue(7)),
                   VecToFloat(gradRow.GetValue(8)), VecToFloat(gradRow.GetValue(9)),
                   VecToFloat(gradRow.GetValue(10)), VecToFloat(gradRow.GetValue(11)),
                   VecToFloat(gradRow.GetValue(12)), VecToFloat(gradRow.GetValue(13)),
                   VecToFloat(gradRow.GetValue(14)), VecToFloat(gradRow.GetValue(15)));
            dumpTapCount_++;
        }

        Cast(prod, gradRow, RoundMode::CAST_NONE, alignedWi);
        if (dumpProdOnce_) {
            dumpProdOnce_ = false;
            // 探针 C：标量读 prod 前必须先等向量 Cast 完成（V_S）
            SetFlag<HardEvent::V_S>(evtVToS_);
            WaitFlag<HardEvent::V_S>(evtVToS_);
            PRINTF("[VecDx-BF16] first tap prod[0..15] after Cast: "
                   "%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f",
                   prod.GetValue(0), prod.GetValue(1), prod.GetValue(2), prod.GetValue(3),
                   prod.GetValue(4), prod.GetValue(5), prod.GetValue(6), prod.GetValue(7),
                   prod.GetValue(8), prod.GetValue(9), prod.GetValue(10), prod.GetValue(11),
                   prod.GetValue(12), prod.GetValue(13), prod.GetValue(14), prod.GetValue(15));
        }
        Muls(prod, prod, wv, alignedWi);
        Add(rowAcc, rowAcc, prod, alignedWi);
        if (dumpRowAccOnce_) {
            dumpRowAccOnce_ = false;
            // 调试：等向量 Add 完成后标量读 rowAcc，验证首 tap 的累加
            SetFlag<HardEvent::V_S>(evtVToS_);
            WaitFlag<HardEvent::V_S>(evtVToS_);
            PRINTF("[VecDx-BF16] first tap rowAcc[0..15] after Add: "
                   "%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f",
                   rowAcc.GetValue(0), rowAcc.GetValue(1), rowAcc.GetValue(2), rowAcc.GetValue(3),
                   rowAcc.GetValue(4), rowAcc.GetValue(5), rowAcc.GetValue(6), rowAcc.GetValue(7),
                   rowAcc.GetValue(8), rowAcc.GetValue(9), rowAcc.GetValue(10), rowAcc.GetValue(11),
                   rowAcc.GetValue(12), rowAcc.GetValue(13), rowAcc.GetValue(14), rowAcc.GetValue(15));
        }
    }

    __aicore__ inline void ComputeRowBf16Vec(uint64_t r)
    {
        uint64_t rest = r;
        const uint32_t hi = rest % gradInH; rest /= gradInH;
        const uint32_t diRow = rest % gradInD; rest /= gradInD;
        const uint32_t ci = rest % gradInC; rest /= gradInC;
        const uint32_t n = static_cast<uint32_t>(rest);

        const uint64_t rowBase = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                 static_cast<uint64_t>(diRow) * gradInH * gradInW +
                                 static_cast<uint64_t>(hi) * gradInW;

        LocalTensor<float> rowAcc = tmpBufRowAcc.Get<float>();
        LocalTensor<float> prod = tmpBufProd.Get<float>();
        LocalTensor<T> gradRow = tmpBufGradRow.Get<T>();
        LocalTensor<T> outH = tmpBufOutH.Get<T>();
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();

        if (r == debugRow_ || r == debugRow1_) {
            PRINTF("[VecDx-BF16] row %u enter BF16 vec fast path "
                   "(padLDx=%d dilatedWk=%u alignedWi=%u)",
                   static_cast<uint32_t>(r), padLDx, dilatedWk, alignedWi);
        }

        Duplicate(rowAcc, 0.0f, alignedWi);

        // groups>1：输入行 ci 只归约同组输出通道 [coStart, coEnd)，weight 通道步长为 cinPerGroup
        const uint32_t group = ci / cinPerGroup;
        const uint32_t ciLocal = ci - group * cinPerGroup;
        const uint32_t coStart = group * coutPerGroup;
        const uint32_t coEnd = coStart + coutPerGroup;
        for (uint32_t co = coStart; co < coEnd; co++) {
            for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                for (uint32_t dk = 0; dk < kernelD; dk++) {
                    const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                       static_cast<int32_t>(dk) * dilationD - padFront;
                    if (di != static_cast<int32_t>(diRow)) continue;

                    for (uint32_t i = 0; i < dilatedHk * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, static_cast<T>(0));
                    }
                    const uint64_t wBase = (static_cast<uint64_t>(co) * cinPerGroup + ciLocal) *
                                               kernelD * kernelH * kernelW +
                                           static_cast<uint64_t>(dk) * kernelH * kernelW;
                    for (uint32_t kh = 0; kh < kernelH; kh++) {
                        for (uint32_t kw = 0; kw < kernelW; kw++) {
                            const uint32_t dh = (kernelH - 1 - kh) * dilationH;
                            const uint32_t dw = (kernelW - 1 - kw) * dilationW;
                            weightDilated.SetValue(dh * alignedDilatedW + dw,
                                                   weightGm.GetValue(wBase + kh * kernelW + kw));
                        }
                    }

                    const uint64_t goPlaneBase = (static_cast<uint64_t>(n) * gradOutC + co) *
                                                     gradOutD * gradOutH * gradOutW +
                                                 static_cast<uint64_t>(doIdx) * gradOutH * gradOutW;

                    for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                        const int32_t hoRaw = static_cast<int32_t>(dh + hi) - padUDx;
                        if (hoRaw < 0 || hoRaw % strideH != 0) continue;
                        const int32_t ho = hoRaw / strideH;
                        if (ho >= static_cast<int32_t>(gradOutH)) continue;

                        const uint64_t goRowBase = goPlaneBase + static_cast<uint64_t>(ho) * gradOutW;

                        for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                            const float wv = VecToFloat(
                                weightDilated.GetValue(dh * alignedDilatedW + dw));
                            if (wv == 0.0f) continue;

                            AccumulateBf16Tap(goRowBase, dw, wv, rowAcc, prod, gradRow);
                        }
                    }
                }
            }
        }

        if (r == debugRow_ || r == debugRow1_) {
            // 调试：标量读 rowAcc 前先等向量 Add 全部完成
            SetFlag<HardEvent::V_S>(evtVToS_);
            WaitFlag<HardEvent::V_S>(evtVToS_);
            PRINTF("[VecDx-BF16] row %u rowAcc[0..15] before Cast: "
                   "%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f",
                   static_cast<uint32_t>(r),
                   rowAcc.GetValue(0), rowAcc.GetValue(1), rowAcc.GetValue(2), rowAcc.GetValue(3),
                   rowAcc.GetValue(4), rowAcc.GetValue(5), rowAcc.GetValue(6), rowAcc.GetValue(7),
                   rowAcc.GetValue(8), rowAcc.GetValue(9), rowAcc.GetValue(10), rowAcc.GetValue(11),
                   rowAcc.GetValue(12), rowAcc.GetValue(13), rowAcc.GetValue(14), rowAcc.GetValue(15));
        }

        Cast(outH, rowAcc, RoundMode::CAST_RINT, alignedWi);
        SetFlag<HardEvent::V_MTE3>(evtVToMte3_);
        WaitFlag<HardEvent::V_MTE3>(evtVToMte3_);

        if (r == debugRow_ || r == debugRow1_) {
            // 调试：标量读 outH 前先等向量 Cast 完成
            SetFlag<HardEvent::V_S>(evtVToS_);
            WaitFlag<HardEvent::V_S>(evtVToS_);
            PRINTF("[VecDx-BF16] row %u outH[0..15]: "
                   "%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f",
                   static_cast<uint32_t>(r),
                   VecToFloat(outH.GetValue(0)), VecToFloat(outH.GetValue(1)),
                   VecToFloat(outH.GetValue(2)), VecToFloat(outH.GetValue(3)),
                   VecToFloat(outH.GetValue(4)), VecToFloat(outH.GetValue(5)),
                   VecToFloat(outH.GetValue(6)), VecToFloat(outH.GetValue(7)),
                   VecToFloat(outH.GetValue(8)), VecToFloat(outH.GetValue(9)),
                   VecToFloat(outH.GetValue(10)), VecToFloat(outH.GetValue(11)),
                   VecToFloat(outH.GetValue(12)), VecToFloat(outH.GetValue(13)),
                   VecToFloat(outH.GetValue(14)), VecToFloat(outH.GetValue(15)));
        }

        DataCopyExtParams outParams(1, static_cast<uint32_t>(gradInW) * sizeof(T), 0, 0, 0);
        DataCopyPad<T>(gradInputGm[rowBase], outH, outParams);

        // 等本次 MTE3 读完 outH，下一行的 Cast 才能覆写 outH。
        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);

        if (r == debugRow_ || r == debugRow1_) {
            // 调试：等 MTE3 写 GM 完成后，标量回读校验写盘内容
            SetFlag<HardEvent::MTE3_S>(evtMte3ToS_);
            WaitFlag<HardEvent::MTE3_S>(evtMte3ToS_);
            PRINTF("[VecDx-BF16] row %u GM[rowBase+0..15] after writeback: "
                   "%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f",
                   static_cast<uint32_t>(r),
                   VecToFloat(gradInputGm.GetValue(rowBase + 0)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 1)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 2)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 3)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 4)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 5)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 6)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 7)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 8)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 9)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 10)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 11)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 12)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 13)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 14)),
                   VecToFloat(gradInputGm.GetValue(rowBase + 15)));
        }
    }

    __aicore__ inline void ComputeRow(uint64_t r)
    {
        uint64_t rest = r;
        const uint32_t hi = rest % gradInH; rest /= gradInH;
        const uint32_t diRow = rest % gradInD; rest /= gradInD;
        const uint32_t ci = rest % gradInC; rest /= gradInC;
        const uint32_t n = static_cast<uint32_t>(rest);

        const uint64_t rowBase = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                 static_cast<uint64_t>(diRow) * gradInH * gradInW +
                                 static_cast<uint64_t>(hi) * gradInW;
        for (uint32_t wi = 0; wi < gradInW; wi++) {
            gradInputGm.SetValue(rowBase + wi, T(0));
        }

        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();
        // groups>1：输入行 ci 只归约同组输出通道 [coStart, coEnd)，weight 通道步长为 cinPerGroup
        const uint32_t group = ci / cinPerGroup;
        const uint32_t ciLocal = ci - group * cinPerGroup;
        const uint32_t coStart = group * coutPerGroup;
        const uint32_t coEnd = coStart + coutPerGroup;
        for (uint32_t co = coStart; co < coEnd; co++) {
            for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                for (uint32_t dk = 0; dk < kernelD; dk++) {
                    const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                       static_cast<int32_t>(dk) * dilationD - padFront;
                    if (di != static_cast<int32_t>(diRow)) continue;

                    for (uint32_t i = 0; i < dilatedHk * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, T(0));
                    }
                    const uint64_t wBase = (static_cast<uint64_t>(co) * cinPerGroup + ciLocal) *
                                               kernelD * kernelH * kernelW +
                                           static_cast<uint64_t>(dk) * kernelH * kernelW;
                    for (uint32_t kh = 0; kh < kernelH; kh++) {
                        for (uint32_t kw = 0; kw < kernelW; kw++) {
                            const uint32_t dh = (kernelH - 1 - kh) * dilationH;
                            const uint32_t dw = (kernelW - 1 - kw) * dilationW;
                            weightDilated.SetValue(dh * alignedDilatedW + dw,
                                                   weightGm.GetValue(wBase + kh * kernelW + kw));
                        }
                    }

                    const uint64_t goPlaneBase = (static_cast<uint64_t>(n) * gradOutC + co) *
                                                     gradOutD * gradOutH * gradOutW +
                                                 static_cast<uint64_t>(doIdx) * gradOutH * gradOutW;

                    for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                        const int32_t hoRaw = static_cast<int32_t>(dh + hi) - padUDx;
                        if (hoRaw < 0 || hoRaw % strideH != 0) continue;
                        const int32_t ho = hoRaw / strideH;
                        if (ho >= static_cast<int32_t>(gradOutH)) continue;

                        const uint64_t goRowBase = goPlaneBase + static_cast<uint64_t>(ho) * gradOutW;

                        for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                            const float wv = VecToFloat(
                                weightDilated.GetValue(dh * alignedDilatedW + dw));
                            if (wv == 0.0f) continue;

                            for (uint32_t wi = 0; wi < gradInW; wi++) {
                                const int32_t woRaw = static_cast<int32_t>(dw + wi) - padLDx;
                                if (woRaw < 0 || woRaw % strideW != 0) continue;
                                const int32_t wo = woRaw / strideW;
                                if (wo >= static_cast<int32_t>(gradOutW)) continue;

                                const float gVal = VecToFloat(
                                    gradOutputGm.GetValue(goRowBase + static_cast<uint32_t>(wo)));
                                const float cur = VecToFloat(gradInputGm.GetValue(rowBase + wi));
                                gradInputGm.SetValue(rowBase + wi, VecFromFloat<T>(cur + gVal * wv));
                            }
                        }
                    }
                }
            }
        }
    }

private:
    uint32_t batch, gradOutC, gradOutD, gradOutH, gradOutW;
    uint32_t gradInC, gradInD, gradInH, gradInW;
    uint32_t groups, cinPerGroup, coutPerGroup;
    uint32_t kernelD, kernelH, kernelW;
    int32_t strideD, strideH, strideW;
    uint32_t dilationD, dilationH, dilationW;
    int32_t padFront, padHDx, padUDx, padLDx;
    uint32_t dilatedHk, dilatedWk, alignedDilatedW;
    uint32_t dataPerBlock, alignedWi;
    uint32_t blockDim;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpBufWeightDilated;
    TBuf<QuePosition::VECCALC> tmpBufRowAcc;
    TBuf<QuePosition::VECCALC> tmpBufProd;
    TBuf<QuePosition::VECCALC> tmpBufGradRow;
    TBuf<QuePosition::VECCALC> tmpBufOutH;

    event_t evtVToMte2_;
    event_t evtMte2ToV_;
    event_t evtVToMte3_;
    event_t evtMte3ToV_;
    event_t evtVToS_;
    event_t evtMte2ToS_;
    event_t evtMte3ToS_;
    uint32_t dumpTapCount_ = 0;
    bool dumpProdOnce_ = true;
    bool dumpRowAccOnce_ = true;
    uint64_t debugRow_ = 0;
    uint64_t debugRow1_ = 1;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> gradInputGm;
};

#endif // CONV3D_DX_V2_VEC_IMPL_H
