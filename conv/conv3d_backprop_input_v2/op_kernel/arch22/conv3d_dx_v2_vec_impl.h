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

using namespace AscendC;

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

        strideD = dx.strideD; strideH = dx.strideH; strideW = dx.strideW;
        dilationD = dx.dilationD; dilationH = dx.dilationH; dilationW = dx.dilationW;
        padFront = dx.padFront;
        padHDx = dx.padHDx; padUDx = dx.padUDx; padLDx = dx.padLDx;
        dilatedHk = dx.dilatedHk; dilatedWk = dx.dilatedWk;
        alignedDilatedW = dx.alignedDilatedW;

        dataPerBlock = dx.dataPerBlock == 0 ? static_cast<uint32_t>(32 / sizeof(T)) : dx.dataPerBlock;
        gradOutPadW = dx.gradOutPadW;
        alignedWi = ((gradInW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
        alignedExpandW = ((gradOutPadW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
        useWholeWindow = dx.useWholeWindow;

        blockDim = static_cast<uint32_t>(tilingData->params.coreNum);

        uint64_t totalGradOut = static_cast<uint64_t>(batch) * gradOutC * gradOutD * gradOutH * gradOutW;
        uint64_t totalWeight = static_cast<uint64_t>(gradOutC) * gradInC * kernelD * kernelH * kernelW;
        uint64_t totalGradIn = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH * gradInW;

        gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ T*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput, totalGradIn);

        // weight/expandRow/outH 为 FP16，rowAcc/prod 为 FP32：
        // 归约必须在 FP32 中进行，避免 FP16 大归约精度崩溃。
        pipe.InitBuffer(tmpBufWeightDilated, kernelH * alignedDilatedW * sizeof(T));
        pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
        pipe.InitBuffer(tmpBufProd, alignedWi * sizeof(float));
        pipe.InitBuffer(tmpBufExpandRow, alignedExpandW * sizeof(T));
        pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));

        evtVToS_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
        evtSToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
        evtVToMte2_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
        evtMte2ToS_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
        evtSToMte2_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
        evtVToMte3_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        evtMte3ToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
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
        for (uint64_t r = start; r < end; r++) {
            if (CanUseVecRow()) {
                ComputeRowVec(r);
            } else {
                ComputeRowScalar(r);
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

    __aicore__ inline bool CanUseVecRow() const
    {
        if (useWholeWindow == 0 || gradInW == 0 || gradOutW == 0 || dataPerBlock == 0) {
            return false;
        }
        return gradOutW <= 0xFFFFULL;
    }

    __aicore__ inline void ComputeRowVec(uint64_t r)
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
        LocalTensor<T> expandRow = tmpBufExpandRow.Get<T>();
        LocalTensor<T> outH = tmpBufOutH.Get<T>();
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();

        Duplicate(rowAcc, 0.0f, alignedWi);

        for (uint32_t co = 0; co < gradOutC; co++) {
            for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                for (uint32_t dk = 0; dk < kernelD; dk++) {
                    const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                       static_cast<int32_t>(dk) * dilationD - padFront;
                    if (di != static_cast<int32_t>(diRow)) continue;

                    for (uint32_t i = 0; i < kernelH * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, static_cast<T>(0));
                    }
                    const uint64_t wBase = (static_cast<uint64_t>(co) * gradInC + ci) * kernelD * kernelH * kernelW +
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

                        Duplicate(expandRow, static_cast<T>(0), alignedExpandW);
                        // Duplicate(V) 写 expandRow 之后，DataCopyPad(MTE2) 才能覆写 expandRow。
                        SetFlag<HardEvent::V_MTE2>(evtVToMte2_);
                        WaitFlag<HardEvent::V_MTE2>(evtVToMte2_);

                        // 原始行整体载入 expandRow[0]：UB 基址天然 32B 对齐，
                        // stride/pad 的错位映射在下方 dw/wi 内层用标量索引完成。
                        DataCopyExtParams expandParams(1, static_cast<uint32_t>(gradOutW) * sizeof(T), 0, 0, 0);
                        DataCopyPadExtParams<T> expandPad(true, 0, 0, static_cast<T>(0));
                        DataCopyPad<T>(expandRow, gradOutputGm[goRowBase], expandParams, expandPad);

                        // expandRow 的消费者是标量 GetValue，必须等 MTE2 写完成。
                        SetFlag<HardEvent::MTE2_S>(evtMte2ToS_);
                        WaitFlag<HardEvent::MTE2_S>(evtMte2ToS_);

                        for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                            const float wv = static_cast<float>(
                                weightDilated.GetValue(dh * alignedDilatedW + dw));
                            if (wv == 0.0f) continue;

                            Duplicate(prod, 0.0f, alignedWi);
                            // 标量 SetValue 写 prod 前，先等向量 Duplicate 完成。
                            SetFlag<HardEvent::V_S>(evtVToS_);
                            WaitFlag<HardEvent::V_S>(evtVToS_);

                            for (uint32_t wi = 0; wi < gradInW; wi++) {
                                const int32_t woRaw = static_cast<int32_t>(dw + wi) - padLDx;
                                if (woRaw < 0 || woRaw % strideW != 0) continue;
                                const int32_t wo = woRaw / strideW;
                                if (wo >= static_cast<int32_t>(gradOutW)) continue;
                                prod.SetValue(wi,
                                              static_cast<float>(expandRow.GetValue(static_cast<uint32_t>(wo))));
                            }

                            // 标量 SetValue 写完后，向量 Muls/Add 才能读 prod。
                            SetFlag<HardEvent::S_V>(evtSToV_);
                            WaitFlag<HardEvent::S_V>(evtSToV_);

                            Muls(prod, prod, wv, alignedWi);
                            Add(rowAcc, rowAcc, prod, alignedWi);
                        }

                        // 本 dh 内对 expandRow 的标量读取完成后，下一 dh 的 Duplicate/DataCopyPad
                        // 才能覆写 expandRow；否则会读到被清零/半写的数据。
                        SetFlag<HardEvent::S_MTE2>(evtSToMte2_);
                        WaitFlag<HardEvent::S_MTE2>(evtSToMte2_);
                    }
                }
            }
        }

        // FP32 累加结果转回 FP16，再整体写回 GM
        Cast(outH, rowAcc, RoundMode::CAST_RINT, alignedWi);
        SetFlag<HardEvent::V_MTE3>(evtVToMte3_);
        WaitFlag<HardEvent::V_MTE3>(evtVToMte3_);

        const uint32_t alignedOutElems = (gradInW / dataPerBlock) * dataPerBlock;
        if (alignedOutElems != 0) {
            const uint16_t alignedOutBlocks = static_cast<uint16_t>(alignedOutElems * sizeof(T) / ONE_BLK_SIZE);
            DataCopyParams outParams(1, alignedOutBlocks, 0, 0);
            DataCopy(gradInputGm[rowBase], outH, outParams);
        }
        // 尾块用标量回写：先保证 Cast 已把 outH 写完。
        SetFlag<HardEvent::V_S>(evtVToS_);
        WaitFlag<HardEvent::V_S>(evtVToS_);
        for (uint32_t wi = alignedOutElems; wi < gradInW; wi++) {
            gradInputGm.SetValue(rowBase + wi, outH.GetValue(wi));
        }

        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
    }

    __aicore__ inline void ComputeRowScalar(uint64_t r)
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
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();

        // 标量兜底路径全程走标量队列，FP32 归约避免 FP16 逐项累加的精度饱和。
        for (uint32_t wi = 0; wi < gradInW; wi++) {
            rowAcc.SetValue(wi, 0.0f);
        }

        for (uint32_t co = 0; co < gradOutC; co++) {
            for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                for (uint32_t dk = 0; dk < kernelD; dk++) {
                    const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                       static_cast<int32_t>(dk) * dilationD - padFront;
                    if (di != static_cast<int32_t>(diRow)) continue;

                    for (uint32_t i = 0; i < kernelH * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, T(0));
                    }
                    const uint64_t wBase = (static_cast<uint64_t>(co) * gradInC + ci) * kernelD * kernelH * kernelW +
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
                            const float wv = static_cast<float>(
                                weightDilated.GetValue(dh * alignedDilatedW + dw));
                            if (wv == 0.0f) continue;

                            for (uint32_t wi = 0; wi < gradInW; wi++) {
                                const int32_t woRaw = static_cast<int32_t>(dw + wi) - padLDx;
                                if (woRaw < 0 || woRaw % strideW != 0) continue;
                                const int32_t wo = woRaw / strideW;
                                if (wo >= static_cast<int32_t>(gradOutW)) continue;

                                const float gVal = static_cast<float>(
                                    gradOutputGm.GetValue(goRowBase + static_cast<uint32_t>(wo)));
                                rowAcc.SetValue(wi, rowAcc.GetValue(wi) + gVal * wv);
                            }
                        }
                    }
                }
            }
        }

        // FP32 累加结果一次性转回 FP16 写回 GM。
        for (uint32_t wi = 0; wi < gradInW; wi++) {
            gradInputGm.SetValue(rowBase + wi, T(rowAcc.GetValue(wi)));
        }
    }

private:
    uint32_t batch, gradOutC, gradOutD, gradOutH, gradOutW;
    uint32_t gradInC, gradInD, gradInH, gradInW;
    uint32_t kernelD, kernelH, kernelW;
    int32_t strideD, strideH, strideW;
    uint32_t dilationD, dilationH, dilationW;
    int32_t padFront, padHDx, padUDx, padLDx;
    uint32_t dilatedHk, dilatedWk, alignedDilatedW;
    uint32_t dataPerBlock, alignedWi, alignedExpandW;
    uint32_t gradOutPadW, useWholeWindow;
    uint32_t blockDim;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpBufWeightDilated;
    TBuf<QuePosition::VECCALC> tmpBufRowAcc;
    TBuf<QuePosition::VECCALC> tmpBufProd;
    TBuf<QuePosition::VECCALC> tmpBufExpandRow;
    TBuf<QuePosition::VECCALC> tmpBufOutH;

    event_t evtVToS_;
    event_t evtSToV_;
    event_t evtVToMte2_;
    event_t evtMte2ToS_;
    event_t evtSToMte2_;
    event_t evtVToMte3_;
    event_t evtMte3ToV_;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> gradInputGm;
};

#endif // CONV3D_DX_V2_VEC_IMPL_H
