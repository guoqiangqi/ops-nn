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
 *        Sliding-window algorithm reading gradOutput directly from GM (no workspace dependency):
 *          for each gradInput pixel, accumulate gradOutput * weight over the valid window taps.
 *        The whole loop runs on the AIV core only; the AIC core in the MIX task skips it,
 *        which avoids the AIC/AIV dual-core race on the same GM output buffer.
 *        Only supports groups == 1 and stride == 1 (enforced by tiling/attr checks).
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
        padUp = static_cast<int32_t>(dx.padUp);
        padLeft = static_cast<int32_t>(dx.padLeft);

        uint64_t totalGradOut = static_cast<uint64_t>(batch) * gradOutC * gradOutD * gradOutH * gradOutW;
        uint64_t totalWeight = static_cast<uint64_t>(gradOutC) * gradInC * kernelD * kernelH * kernelW;
        uint64_t totalGradIn = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH * gradInW;

        gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ T*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput, totalGradIn);
    }

    __aicore__ inline void Process()
    {
        // MIX task: AIC core skips the whole scalar loop, AIV core does the computation.
        // This prevents both cores writing the same gradInput buffer concurrently.
        if constexpr (g_coreType == AscendC::AIC) {
            return;
        }

        for (uint32_t n = 0; n < batch; n++) {
            for (uint32_t ci = 0; ci < gradInC; ci++) {
                for (uint32_t di = 0; di < gradInD; di++) {
                    for (uint32_t hi = 0; hi < gradInH; hi++) {
                        for (uint32_t wi = 0; wi < gradInW; wi++) {
                            float acc = 0.0f;
                            for (uint32_t co = 0; co < gradOutC; co++) {
                                for (uint32_t dk = 0; dk < kernelD; dk++) {
                                    int64_t doNum = static_cast<int64_t>(di) + padFront -
                                                    static_cast<int64_t>(dk) * dilationD;
                                    if (doNum < 0 || doNum % strideD != 0) {
                                        continue;
                                    }
                                    int64_t doIdx = doNum / strideD;
                                    if (doIdx >= static_cast<int64_t>(gradOutD)) {
                                        continue;
                                    }
                                    for (uint32_t kh = 0; kh < kernelH; kh++) {
                                        int64_t hoNum = static_cast<int64_t>(hi) + padUp -
                                                        static_cast<int64_t>(kh) * dilationH;
                                        if (hoNum < 0 || hoNum % strideH != 0) {
                                            continue;
                                        }
                                        int64_t hoIdx = hoNum / strideH;
                                        if (hoIdx >= static_cast<int64_t>(gradOutH)) {
                                            continue;
                                        }
                                        for (uint32_t kw = 0; kw < kernelW; kw++) {
                                            int64_t woNum = static_cast<int64_t>(wi) + padLeft -
                                                            static_cast<int64_t>(kw) * dilationW;
                                            if (woNum < 0 || woNum % strideW != 0) {
                                                continue;
                                            }
                                            int64_t woIdx = woNum / strideW;
                                            if (woIdx >= static_cast<int64_t>(gradOutW)) {
                                                continue;
                                            }
                                            uint64_t goOffset = (static_cast<uint64_t>(n) * gradOutC + co) *
                                                                    gradOutD * gradOutH * gradOutW +
                                                                static_cast<uint64_t>(doIdx) * gradOutH * gradOutW +
                                                                static_cast<uint64_t>(hoIdx) * gradOutW + woIdx;
                                            uint64_t wOffset = (static_cast<uint64_t>(co) * gradInC + ci) *
                                                                    kernelD * kernelH * kernelW +
                                                                static_cast<uint64_t>(dk) * kernelH * kernelW +
                                                                static_cast<uint64_t>(kh) * kernelW + kw;
                                            T goVal = gradOutputGm.GetValue(goOffset);
                                            T wVal = weightGm.GetValue(wOffset);
                                            acc += static_cast<float>(goVal) * static_cast<float>(wVal);
                                        }
                                    }
                                }
                            }
                            uint64_t giOffset = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                                static_cast<uint64_t>(di) * gradInH * gradInW +
                                                static_cast<uint64_t>(hi) * gradInW + wi;
                            gradInputGm.SetValue(giOffset, T(acc));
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
    uint32_t strideD, strideH, strideW;
    uint32_t dilationD, dilationH, dilationW;
    int32_t padFront, padUp, padLeft;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> gradInputGm;
};

#endif // CONV3D_DX_V2_VEC_IMPL_H
