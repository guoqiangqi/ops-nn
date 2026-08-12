/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_dx_v2_vec_impl.h
 * \brief Pure vector implementation of Conv3DBackpropInput for raw FP16 NCDHW/ND format fallback.
 *        Sliding-window algorithm on a single-plane workspace:
 *          1. ExpandGradOutputHW: 将 (n, co, do) 平面按反向卷积 padding 展开到 workspace
 *          2. ComputeWholeWindow: 对每个 gradInput 像素，用翻转后的权重做窗口内点积累加
 *        Only supports groups == 1 (enforced by Conv3DDXV2VecTiling::IsCapable).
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

        strideD = dx.strideD;
        strideH = dx.strideH;
        strideW = dx.strideW;
        dilationD = dx.dilationD;
        dilationH = dx.dilationH;
        dilationW = dx.dilationW;

        padFront = static_cast<int32_t>(dx.padFront);
        padUDx = dx.padUDx;
        padLDx = dx.padLDx;

        gradOutPadH = dx.gradOutPadH;
        gradOutPadW = dx.gradOutPadW;
        dilatedHk = dx.dilatedHk;
        dilatedWk = dx.dilatedWk;
        alignedDilatedW = dx.alignedDilatedW;

        uint64_t totalGradOut = static_cast<uint64_t>(batch) * gradOutC * gradOutD * gradOutH * gradOutW;
        uint64_t totalWeight = static_cast<uint64_t>(gradOutC) * gradInC * kernelD * kernelH * kernelW;
        uint64_t totalGradIn = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH * gradInW;
        uint64_t totalWorkspace = static_cast<uint64_t>(gradOutPadH) * gradOutPadW;

        gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ T*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput, totalGradIn);
        workspaceGm.SetGlobalBuffer((__gm__ T*)workspace, totalWorkspace);

        // 权重膨胀后的窗口缓冲区（UB），供 ComputeWholeWindow 复用。
        // 行数必须是 dilatedHk（dh 最大为 (kernelH-1)*dilationH），而不是 kernelH
        pipe.InitBuffer(tmpBufWeightDilated, dilatedHk * alignedDilatedW * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        // 清空 gradInput：必须覆盖 batch * cin * di * hi * wi 全部元素
        uint64_t totalGradIn = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH * gradInW;
        for (uint64_t i = 0; i < totalGradIn; i++) {
            gradInputGm.SetValue(i, T(0));
        }

        for (uint32_t n = 0; n < batch; n++) {
            for (uint32_t co = 0; co < gradOutC; co++) {
                for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                    ExpandGradOutputHW(n, co, doIdx);

                    for (uint32_t ci = 0; ci < gradInC; ci++) {
                        for (uint32_t dk = 0; dk < kernelD; dk++) {
                            // 反向卷积 D 轴映射：di = do*strideD - padFront + dk*dilationD
                            int32_t di = static_cast<int32_t>(doIdx) * static_cast<int32_t>(strideD) +
                                         static_cast<int32_t>(dk) * static_cast<int32_t>(dilationD) - padFront;
                            if (di < 0 || di >= static_cast<int32_t>(gradInD)) {
                                continue;
                            }
                            ComputeWholeWindow(n, ci, co, dk, static_cast<uint32_t>(di));
                        }
                    }
                }
            }
        }
    }

private:
    __aicore__ inline void ExpandGradOutputHW(uint32_t n, uint32_t co, uint32_t doIdx)
    {
        // 单平面 workspace 复用：先整体清零，保证 padding 区为 0
        uint64_t planeSize = static_cast<uint64_t>(gradOutPadH) * gradOutPadW;
        for (uint64_t i = 0; i < planeSize; i++) {
            workspaceGm.SetValue(i, T(0));
        }

        uint64_t goBase = (static_cast<uint64_t>(n) * gradOutC + co) * gradOutD * gradOutH * gradOutW +
                          static_cast<uint64_t>(doIdx) * gradOutH * gradOutW;

        for (uint32_t ho = 0; ho < gradOutH; ho++) {
            for (uint32_t wo = 0; wo < gradOutW; wo++) {
                int32_t wsH = static_cast<int32_t>(ho * strideH) + padUDx;
                int32_t wsW = static_cast<int32_t>(wo * strideW) + padLDx;
                if (wsH < 0 || wsH >= static_cast<int32_t>(gradOutPadH) ||
                    wsW < 0 || wsW >= static_cast<int32_t>(gradOutPadW)) {
                    continue;
                }
                T val = gradOutputGm.GetValue(goBase + static_cast<uint64_t>(ho) * gradOutW + wo);
                workspaceGm.SetValue(static_cast<uint64_t>(wsH) * gradOutPadW + static_cast<uint64_t>(wsW), val);
            }
        }
    }

    __aicore__ inline void ComputeWholeWindow(uint32_t n, uint32_t ci, uint32_t co,
                                               uint32_t dk, uint32_t di)
    {
        // 权重布局：[Cout, Cin, kD, kH, kW]，按 (co, ci, dk) 取当前 D 平面
        uint64_t wBase = (static_cast<uint64_t>(co) * gradInC + ci) * kernelD * kernelH * kernelW +
                         static_cast<uint64_t>(dk) * kernelH * kernelW;

        // 将 H/W 权重翻转到膨胀窗口：wFlip[dh][dw] = w[kh][kw]，dh=(kernelH-1-kh)*dilationH
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();
        for (uint32_t i = 0; i < dilatedHk * alignedDilatedW; i++) {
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

        for (uint32_t hi = 0; hi < gradInH; hi++) {
            for (uint32_t wi = 0; wi < gradInW; wi++) {
                float result = 0.0f;

                for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                    int32_t wsH = static_cast<int32_t>(dh) + static_cast<int32_t>(hi);
                    if (wsH < 0 || wsH >= static_cast<int32_t>(gradOutPadH)) {
                        continue;
                    }
                    for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                        int32_t wsW = static_cast<int32_t>(dw) + static_cast<int32_t>(wi);
                        if (wsW < 0 || wsW >= static_cast<int32_t>(gradOutPadW)) {
                            continue;
                        }
                        T wsVal = workspaceGm.GetValue(static_cast<uint64_t>(wsH) * gradOutPadW +
                                                       static_cast<uint64_t>(wsW));
                        T wVal = weightDilated.GetValue(dh * alignedDilatedW + dw);
                        result = result + static_cast<float>(wsVal) * static_cast<float>(wVal);
                    }
                }

                uint64_t giOffset = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                    static_cast<uint64_t>(di) * gradInH * gradInW +
                                    static_cast<uint64_t>(hi) * gradInW + wi;
                T current = gradInputGm.GetValue(giOffset);
                float sum = static_cast<float>(current) + result;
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
    int32_t padFront, padUDx, padLDx;
    uint32_t gradOutPadH, gradOutPadW;
    uint32_t dilatedHk, dilatedWk;
    uint32_t alignedDilatedW;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpBufWeightDilated;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> gradInputGm;
    GlobalTensor<T> workspaceGm;
};

#endif // CONV3D_DX_V2_VEC_IMPL_H
