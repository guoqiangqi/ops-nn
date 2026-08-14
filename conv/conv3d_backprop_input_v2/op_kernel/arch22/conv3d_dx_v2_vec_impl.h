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
 * \file conv3d_dx_v2_vec_impl.h
 * \brief Pure vector implementation of Conv3DBackpropInput for ND format fallback.
 *        This implements a workspace-based sliding-window algorithm using scalar
 *        element-wise operations, suitable when the cube-based path is not viable.
 */

#ifndef CONV3D_DX_V2_VEC_IMPL_H
#define CONV3D_DX_V2_VEC_IMPL_H

#include "kernel_operator.h"
#include "conv3d_backprop_input_v2_tiling_data.h"

using namespace AscendC;

constexpr int32_t VEC_BUF_NUM = 2;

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

        strideD = dx.strideD;
        strideH = dx.strideH;
        strideW = dx.strideW;
        dilationD = dx.dilationD;
        dilationH = dx.dilationH;
        dilationW = dx.dilationW;

        padHDx = dx.padHDx;
        padTDx = dx.padTDx;
        padUDx = dx.padUDx;
        padDDx = dx.padDDx;
        padLDx = dx.padLDx;
        padRDx = dx.padRDx;

        gradOutPadD = dx.gradOutPadD;
        gradOutPadH = dx.gradOutPadH;
        gradOutPadW = dx.gradOutPadW;
        dilatedHk = dx.dilatedHk;
        dilatedWk = dx.dilatedWk;
        useWholeWindow = dx.useWholeWindow;
        alignedWo = dx.alignedWo;
        alignedWoStride = dx.alignedWoStride;
        alignedDilatedW = dx.alignedDilatedW;
        blockDim = static_cast<uint32_t>(tilingData->params.coreNum);
        dtypeBytes = dx.dtypeBytes;

        uint32_t totalGradOut = batch * gradOutC * gradOutD * gradOutH * gradOutW;
        uint32_t totalWeight = gradOutC * gradInC * kernelD * kernelH * kernelW;
        uint32_t totalGradIn = batch * gradInC * gradInD * gradInH * gradInW;
        uint32_t totalWorkspace = batch * gradOutC * gradOutPadD * gradOutPadH * gradOutPadW;

        gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ T*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput, totalGradIn);
        workspaceGm.SetGlobalBuffer((__gm__ T*)workspace, totalWorkspace);

        // UB 资源极其有限：本实现为单核标量兜底，仅保留实际使用的 weightDilated 展开缓冲
        //（原实现按 ho*alignedWo 双缓冲分配 inQueueGradOut 会占满/超出 UB，且 DataCopy blockLen
        //  单位为32B块、gradOutW*2B 常非整数块导致 MTE 越界——搬运已改为纯量化读写，不再需要队列）
        pipe.InitBuffer(tmpBufWeightDilated, kernelH * alignedDilatedW * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = GetBlockIdx();
        if (blockIdx >= blockDim) { // 启动块数==coreNum，防御性保留
            return;
        }
        if (!useWholeWindow) {
            // 膨胀核过大装不进UB的极端场景：保持原单核全量路径，语义不变
            if (blockIdx == 0) {
                LegacyProcess();
            }
            return;
        }

        // Phase A：并行展开 gradOutput -> workspace，按 (n,co,do) 平面分区（各平面独占写，无竞争）
        const uint64_t totalExpand = static_cast<uint64_t>(batch) * gradOutC * gradOutD;
        uint64_t expStart = 0;
        uint64_t expEnd = 0;
        Partition(blockIdx, blockDim, totalExpand, expStart, expEnd);
        for (uint64_t e = expStart; e < expEnd; e++) {
            uint64_t rest = e;
            const uint32_t doIdx = rest % gradOutD;
            rest /= gradOutD;
            const uint32_t co = rest % gradOutC;
            rest /= gradOutC;
            ExpandGradOutputHW(static_cast<uint32_t>(rest), co, doIdx);
        }

        // Phase B：AIV 间栅栏——workspace 全部写完才能进入滑窗读取
        if (blockDim > 1) {
            SyncAll();
        }

        // Phase C：并行滑窗累加，按 gradInput 的 (n,ci,di,hi) 行分区。
        // gradInput 元素对 (co,dk) 的归约完整落在单行内，行间无竞争，无需加锁。
        const uint64_t totalRows = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH;
        uint64_t rowStart = 0;
        uint64_t rowEnd = 0;
        Partition(blockIdx, blockDim, totalRows, rowStart, rowEnd);
        for (uint64_t r = rowStart; r < rowEnd; r++) {
            ComputeRow(r);
        }
    }

private:
    // 将 [0,total) 均分给 cores 个块，返回本块负责的 [start,end)
    __aicore__ inline void Partition(uint32_t idx, uint32_t cores, uint64_t total, uint64_t &start,
                                     uint64_t &end) const
    {
        const uint64_t per = (total + cores - 1) / cores;
        start = static_cast<uint64_t>(idx) * per;
        end = (start + per < total) ? (start + per) : total;
        if (start > total) {
            start = total;
        }
    }

    // 单行计算：行内先清零（顺带修复了旧版清零循环 di>1 时的错误范围），再累加全部 (co,do,dk) 贡献
    __aicore__ inline void ComputeRow(uint64_t r)
    {
        uint64_t rest = r;
        const uint32_t hi = rest % gradInH;
        rest /= gradInH;
        const uint32_t diRow = rest % gradInD;
        rest /= gradInD;
        const uint32_t ci = rest % gradInC;
        rest /= gradInC;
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
                    const int32_t di = static_cast<int32_t>(doIdx) * static_cast<int32_t>(strideD) +
                                       static_cast<int32_t>(dk) * static_cast<int32_t>(dilationD) - padHDx;
                    if (di != static_cast<int32_t>(diRow)) {
                        continue;
                    }

                    for (uint32_t i = 0; i < kernelH * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, T(0));
                    }
                    const uint64_t wBase =
                        (static_cast<uint64_t>(co) * gradInC + ci) * kernelD * kernelH * kernelW +
                        static_cast<uint64_t>(dk) * kernelH * kernelW;
                    for (uint32_t kh = 0; kh < kernelH; kh++) {
                        for (uint32_t kw = 0; kw < kernelW; kw++) {
                            const uint32_t dh = (kernelH - 1 - kh) * dilationH;
                            const uint32_t dw = (kernelW - 1 - kw) * dilationW;
                            weightDilated.SetValue(dh * alignedDilatedW + dw,
                                                   weightGm.GetValue(wBase + kh * kernelW + kw));
                        }
                    }

                    const uint64_t wsBase =
                        (static_cast<uint64_t>(n) * gradOutC + co) * gradOutPadD * gradOutPadH *
                            gradOutPadW +
                        static_cast<uint64_t>(doIdx) * gradOutPadH * gradOutPadW;
                    for (uint32_t wi = 0; wi < gradInW; wi++) {
                        float result = 0.0f;
                        for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                            const uint32_t wsH = dh + hi;
                            if (wsH >= gradOutPadH) {
                                continue;
                            }
                            for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                                const uint32_t wsW = dw + wi;
                                if (wsW >= gradOutPadW) {
                                    continue;
                                }
                                result += static_cast<float>(workspaceGm.GetValue(
                                              wsBase + wsH * gradOutPadW + wsW)) *
                                          static_cast<float>(weightDilated.GetValue(dh * alignedDilatedW + dw));
                            }
                        }
                        if (result != 0.0f) {
                            gradInputGm.SetValue(rowBase + wi,
                                                 T(static_cast<float>(gradInputGm.GetValue(rowBase + wi)) + result));
                        }
                    }
                }
            }
        }
    }

    // 极端场景（useWholeWindow==0）保留的原单核全量路径
    __aicore__ inline void LegacyProcess()
    {
        for (uint32_t ci = 0; ci < gradInC * kernelD; ci++) {
            for (uint32_t ih = 0; ih < gradInH; ih++) {
                for (uint32_t iw = 0; iw < gradInW; iw++) {
                    gradInputGm.SetValue(ci * gradInH * gradInW + ih * gradInW + iw, T(0));
                }
            }
        }

        for (uint32_t n = 0; n < batch; n++) {
            for (uint32_t co = 0; co < gradOutC; co++) {
                for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                    ExpandGradOutputHW(n, co, doIdx);

                    for (uint32_t ci = 0; ci < gradInC; ci++) {
                        for (uint32_t dk = 0; dk < kernelD; dk++) {
                            int32_t di = static_cast<int32_t>(doIdx) * static_cast<int32_t>(strideD)
                                       + static_cast<int32_t>(dk) * static_cast<int32_t>(dilationD)
                                       - padHDx;
                            if (di < 0 || di >= static_cast<int32_t>(gradInD)) {
                                continue;
                            }

                            if (useWholeWindow) {
                                ComputeWholeWindow(n, ci, co, doIdx, dk,
                                                   static_cast<uint32_t>(di));
                            } else {
                                ComputeNRow(n, ci, co, doIdx, dk,
                                           static_cast<uint32_t>(di));
                            }
                        }
                    }
                }
            }
        }
    }

private:
    __aicore__ inline void ExpandGradOutputHW(uint32_t n, uint32_t co, uint32_t doIdx)
    {
        uint32_t wsBase = (n * gradOutC + co) * gradOutPadD * gradOutPadH * gradOutPadW
                        + doIdx * gradOutPadH * gradOutPadW;

        uint32_t goBase = (n * gradOutC + co) * gradOutD * gradOutH * gradOutW
                        + doIdx * gradOutH * gradOutW;

        for (uint32_t ho = 0; ho < gradOutH; ho++) {
            uint32_t srcOff = goBase + ho * gradOutW;
            uint32_t wsH = ho * strideH + padUDx;
            for (uint32_t wo = 0; wo < gradOutW; wo++) {
                T val = gradOutputGm.GetValue(srcOff + wo);
                uint32_t wsW = wo * strideW + padLDx;
                workspaceGm.SetValue(wsBase + wsH * gradOutPadW + wsW, val);
            }
        }
    }

    __aicore__ inline void ComputeWholeWindow(uint32_t n, uint32_t ci, uint32_t co,
                                               uint32_t doIdx, uint32_t dk, uint32_t di)
    {
        uint32_t wBase = (co * gradInC + ci) * kernelD * kernelH * kernelW
                        + dk * kernelH * kernelW;

        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();
        for (uint32_t i = 0; i < kernelH * alignedDilatedW; i++) {
            weightDilated.SetValue(i, T(0));
        }

        for (uint32_t kh = 0; kh < kernelH; kh++) {
            for (uint32_t kw = 0; kw < kernelW; kw++) {
                T wVal = weightGm.GetValue(wBase + kh * kernelW + kw);
                uint32_t dh = (kernelH - 1 - kh) * dilationH;
                uint32_t dw = (kernelW - 1 - kw) * dilationW;
                weightDilated.SetValue(dh * alignedDilatedW + dw, wVal);
            }
        }

        uint32_t wsBase = (n * gradOutC + co) * gradOutPadD * gradOutPadH * gradOutPadW
                        + doIdx * gradOutPadH * gradOutPadW;

        for (uint32_t hi = 0; hi < gradInH; hi++) {
            for (uint32_t wi = 0; wi < gradInW; wi++) {
                float result = 0.0f;

                for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                    int32_t wsH = static_cast<int32_t>(dh) + static_cast<int32_t>(hi);
                    if (wsH < 0 || wsH >= static_cast<int32_t>(gradOutPadH)) continue;

                    for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                        int32_t wsW = static_cast<int32_t>(dw) + static_cast<int32_t>(wi);
                        if (wsW < 0 || wsW >= static_cast<int32_t>(gradOutPadW)) continue;

                        T wsVal = workspaceGm.GetValue(wsBase + wsH * gradOutPadW + wsW);
                        T wVal = weightDilated.GetValue(dh * alignedDilatedW + dw);
                        result = result + static_cast<float>(wsVal) * static_cast<float>(wVal);
                    }
                }

                uint32_t giOffset = (n * gradInC + ci) * gradInD * gradInH * gradInW
                                  + di * gradInH * gradInW + hi * gradInW + wi;
                T current = gradInputGm.GetValue(giOffset);
                float sum = static_cast<float>(current) + result;
                gradInputGm.SetValue(giOffset, T(sum));
            }
        }
    }

    __aicore__ inline void ComputeNRow(uint32_t n, uint32_t ci, uint32_t co,
                                        uint32_t doIdx, uint32_t dk, uint32_t di)
    {
        uint32_t wBase = (co * gradInC + ci) * kernelD * kernelH * kernelW
                        + dk * kernelH * kernelW;

        uint32_t wsBase = (n * gradOutC + co) * gradOutPadD * gradOutPadH * gradOutPadW
                        + doIdx * gradOutPadH * gradOutPadW;

        for (uint32_t kh = 0; kh < kernelH; kh++) {
            uint32_t dh = (kernelH - 1 - kh) * dilationH;

            for (uint32_t wi = 0; wi < gradInW; wi++) {
                uint32_t kw = (kernelW - 1 - wi % kernelW) % kernelW;
                T wVal = weightGm.GetValue(wBase + kh * kernelW + kw);

                int32_t hi = static_cast<int32_t>(dh);
                if (hi < 0 || hi >= static_cast<int32_t>(gradInH)) continue;

                T wsVal = workspaceGm.GetValue(wsBase + hi * gradOutPadW + wi);
                float product = static_cast<float>(wsVal) * static_cast<float>(wVal);

                uint32_t giOffset = (n * gradInC + ci) * gradInD * gradInH * gradInW
                                  + di * gradInH * gradInW + hi * gradInW + wi;
                T current = gradInputGm.GetValue(giOffset);
                float sum = static_cast<float>(current) + product;
                gradInputGm.SetValue(giOffset, T(sum));
            }
        }
    }

private:
    uint32_t batch, gradOutC, gradOutD, gradOutH, gradOutW;
    uint32_t gradInC, gradInD, gradInH, gradInW;
    uint32_t kernelD, kernelH, kernelW;
    uint32_t strideD, strideH, strideW;
    uint32_t dilationD, dilationH, dilationW;
    int32_t padHDx, padTDx, padUDx, padDDx, padLDx, padRDx;
    uint32_t gradOutPadD, gradOutPadH, gradOutPadW;
    uint32_t dilatedHk, dilatedWk;
    uint32_t useWholeWindow;
    uint32_t alignedWo, alignedWoStride, alignedDilatedW;
    uint32_t blockDim;
    uint8_t dtypeBytes;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpBufWeightDilated;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> gradInputGm;
    GlobalTensor<T> workspaceGm;
};

#endif // CONV3D_DX_V2_VEC_IMPL_H
