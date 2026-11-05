/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_MX_QUANT_NVFP4_PIPELINE_H
#define DYNAMIC_MX_QUANT_NVFP4_PIPELINE_H
#include "dynamic_mx_quant_nvfp4_compute.h"
namespace DynamicMxQuant {
struct Nvfp4VfParams {
    uint16_t elementLoops, scaleLoops;
    uint32_t lastElements, lastBlocks;
};
template <class Batch>
__aicore__ inline Nvfp4VfParams Nvfp4GetVfParams(const Batch& batch)
{
    Nvfp4VfParams params;
    params.elementLoops = (batch.elements - 1) / 128;
    params.lastElements = batch.elements - params.elementLoops * 128;
    params.scaleLoops = (batch.blocks - 1) / 64;
    params.lastBlocks = batch.blocks - params.scaleLoops * 64;
    return params;
}
// Shared buffers and queue lifecycle. Batch planning and scale layout remain
// in the callers; the three numerical VF bodies are unchanged.
template <class T>
class Nvfp4Pipeline {
protected:
    struct ComputeBuffers {
        LocalTensor<T> x;
        LocalTensor<uint8_t> y, scale;
    };
    __aicore__ inline void InitBuffers(GM_ADDR x, GM_ADDR y, GM_ADDR scale, uint32_t blocks, uint32_t scaleSlots)
    {
        pipe_.InitBuffer(xQueue_, BUFFER_COUNT, blocks * 16 * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_COUNT, blocks * 8 * sizeof(uint8_t));
        pipe_.InitBuffer(scaleQueue_, BUFFER_COUNT, scaleSlots * sizeof(uint8_t));
        pipe_.InitBuffer(maximaBuffer_, blocks * sizeof(uint16_t));
        pipe_.InitBuffer(reciprocalBuffer_, blocks * sizeof(float));
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        y_.SetGlobalBuffer(y);
        scale_.SetGlobalBuffer(scale);
    }
    __aicore__ inline void CopyInContiguous(int64_t offset, uint32_t elements)
    {
        auto x = xQueue_.AllocTensor<T>();
        DataCopyPad(x, x_[offset], DataCopyExtParams{1, elements * 2, 0, 0, 0}, DataCopyPadExtParams<T>{true, 0, 0, 0});
        xQueue_.EnQue(x);
    }
    template <int Mode>
    __aicore__ inline ComputeBuffers ComputeValues(const Nvfp4VfParams& params, float low)
    {
        auto x = xQueue_.DeQue<T>();
        auto y = yQueue_.AllocTensor<uint8_t>();
        auto scale = scaleQueue_.AllocTensor<uint8_t>();
        auto maxima = maximaBuffer_.Get<uint16_t>();
        auto inv = reciprocalBuffer_.Get<float>();
        constexpr uint16_t infBits = IsSameType<T, half>::value ? 0x7c00 : 0x7f80;
        constexpr RoundMode roundMode = Mode == 0 ? RoundMode::CAST_ROUND :
                                                    (Mode == 1 ? RoundMode::CAST_FLOOR : RoundMode::CAST_RINT);
        Nvfp4Max<T, infBits>((__ubuf__ T*)x.GetPhyAddr(), (__ubuf__ uint16_t*)maxima.GetPhyAddr(), params.elementLoops,
                             params.lastElements);
        Nvfp4Scale<T>((__ubuf__ uint16_t*)maxima.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                      (__ubuf__ float*)inv.GetPhyAddr(), params.scaleLoops, params.lastBlocks, low);
        Nvfp4Quantize<T, roundMode>((__ubuf__ T*)x.GetPhyAddr(), (__ubuf__ float*)inv.GetPhyAddr(),
                                    (__ubuf__ uint8_t*)y.GetPhyAddr(), params.elementLoops, params.lastElements);
        return {x, y, scale};
    }
    __aicore__ inline void CommitOutputs(ComputeBuffers& buffers)
    {
        xQueue_.FreeTensor(buffers.x);
        yQueue_.EnQue(buffers.y);
        scaleQueue_.EnQue(buffers.scale);
    }
    template <bool CompactScale>
    __aicore__ inline void CopyOut(uint16_t rows, int64_t yOffset, uint32_t yBytes, int64_t scaleOffset,
                                   uint32_t scaleBytes)
    {
        auto y = yQueue_.DeQue<uint8_t>();
        auto scale = scaleQueue_.DeQue<uint8_t>();
        DataCopyPad(y_[yOffset], y, DataCopyExtParams{rows, yBytes, 0, 0, 0});
        if constexpr (CompactScale) {
            DataCopyPad<uint8_t, PaddingMode::Compact>(scale_[scaleOffset], scale,
                                                       DataCopyExtParams{rows, scaleBytes, 0, 0, 0});
        } else {
            DataCopyPad(scale_[scaleOffset], scale, DataCopyExtParams{rows, scaleBytes, 0, 0, 0});
        }
        yQueue_.FreeTensor(y);
        scaleQueue_.FreeTensor(scale);
    }
    static constexpr int32_t BUFFER_COUNT = 2;
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_COUNT> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_COUNT> yQueue_, scaleQueue_;
    TBuf<QuePosition::VECCALC> maximaBuffer_, reciprocalBuffer_;
    GlobalTensor<T> x_;
    GlobalTensor<uint8_t> y_, scale_;
};
} // namespace DynamicMxQuant
#endif
