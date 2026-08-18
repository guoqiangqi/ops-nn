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
        padLeft = dx.padLeft;
        padHDx = dx.padHDx; padUDx = dx.padUDx; padLDx = dx.padLDx;
        dilatedHk = dx.dilatedHk; dilatedWk = dx.dilatedWk;
        alignedDilatedW = dx.alignedDilatedW;

        dataPerBlock = dx.dataPerBlock == 0 ? static_cast<uint32_t>(32 / sizeof(T)) : dx.dataPerBlock;
        alignedWi = ((gradInW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
        prodElems = alignedWi + dataPerBlock;

        blockDim = static_cast<uint32_t>(tilingData->params.coreNum);

        uint64_t totalGradOut = static_cast<uint64_t>(batch) * gradOutC * gradOutD * gradOutH * gradOutW;
        uint64_t totalWeight = static_cast<uint64_t>(gradOutC) * gradInC * kernelD * kernelH * kernelW;
        uint64_t totalGradIn = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH * gradInW;

        gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ T*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput, totalGradIn);

        pipe.InitBuffer(tmpBufWeightDilated, kernelH * alignedDilatedW * sizeof(T));
        pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(T));
        pipe.InitBuffer(tmpBufProd, prodElems * sizeof(T));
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
        if (strideW != 1 || padLeft != 0 || gradInW == 0 || gradOutW == 0 || dataPerBlock == 0 ||
            (gradOutW % dataPerBlock) != 0) {
            return false;
        }
        const uint64_t maxCopyBytes = static_cast<uint64_t>(gradOutW > gradInW ? gradOutW : gradInW) *
                                      static_cast<uint64_t>(sizeof(T));
        return maxCopyBytes <= 0xFFFFULL;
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

        LocalTensor<T> rowAcc = tmpBufRowAcc.Get<T>();
        LocalTensor<T> prod = tmpBufProd.Get<T>();
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();

        Duplicate(rowAcc, static_cast<T>(0), alignedWi);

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

                        for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                            const T wv = weightDilated.GetValue(dh * alignedDilatedW + dw);
                            if (wv == static_cast<T>(0)) continue;

                            const int32_t start = static_cast<int32_t>(dw) - padLDx;
                            const int32_t wiStart = start < 0 ? -start : 0;
                            int32_t wiEnd = static_cast<int32_t>(gradInW);
                            const int32_t woEnd = static_cast<int32_t>(gradOutW) - start;
                            if (woEnd < wiEnd) wiEnd = woEnd;
                            if (wiEnd <= wiStart) continue;

                            const uint32_t len = static_cast<uint32_t>(wiEnd - wiStart);
                            const uint32_t srcStart = static_cast<uint32_t>(start + wiStart);

                            Duplicate(prod, static_cast<T>(0), alignedWi);
                            SetFlag<HardEvent::V_MTE2>(0);
                            WaitFlag<HardEvent::V_MTE2>(0);

                            const uint16_t blockBytes = static_cast<uint16_t>(len * sizeof(T));
                            DataCopyParams copyParams(1, blockBytes, 0, 0);
                            const uint32_t paddedElems = ((static_cast<uint32_t>(blockBytes) + ONE_BLK_SIZE - 1) /
                                                          ONE_BLK_SIZE) * ONE_BLK_SIZE / sizeof(T);
                            const uint8_t rightPadding = static_cast<uint8_t>(paddedElems - len);
                            DataCopyPadParams padParams(true, 0, rightPadding, 0);
                            DataCopyPad<T>(prod[wiStart], gradOutputGm[goRowBase + srcStart], copyParams, padParams);

                            SetFlag<HardEvent::MTE2_V>(0);
                            WaitFlag<HardEvent::MTE2_V>(0);

                            Muls(prod, prod, wv, alignedWi);
                            Add(rowAcc, rowAcc, prod, alignedWi);
                        }
                    }
                }
            }
        }

        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);

        const uint32_t alignedOutElems = (gradInW / dataPerBlock) * dataPerBlock;
        if (alignedOutElems != 0) {
            const uint16_t alignedOutBlocks = static_cast<uint16_t>(alignedOutElems * sizeof(T) / ONE_BLK_SIZE);
            DataCopyParams outParams(1, alignedOutBlocks, 0, 0);
            DataCopy(gradInputGm[rowBase], rowAcc, outParams);
        }
        for (uint32_t wi = alignedOutElems; wi < gradInW; wi++) {
            gradInputGm.SetValue(rowBase + wi, rowAcc.GetValue(wi));
        }

        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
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
        for (uint32_t wi = 0; wi < gradInW; wi++) {
            gradInputGm.SetValue(rowBase + wi, T(0));
        }

        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();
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
                                const float cur = static_cast<float>(gradInputGm.GetValue(rowBase + wi));
                                gradInputGm.SetValue(rowBase + wi, T(cur + gVal * wv));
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
    uint32_t kernelD, kernelH, kernelW;
    int32_t strideD, strideH, strideW;
    uint32_t dilationD, dilationH, dilationW;
    int32_t padFront, padHDx, padUDx, padLDx;
    uint32_t padLeft;
    uint32_t dilatedHk, dilatedWk, alignedDilatedW;
    uint32_t dataPerBlock, alignedWi, prodElems;
    uint32_t blockDim;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpBufWeightDilated;
    TBuf<QuePosition::VECCALC> tmpBufRowAcc;
    TBuf<QuePosition::VECCALC> tmpBufProd;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> gradInputGm;
};

#endif // CONV3D_DX_V2_VEC_IMPL_H
