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
 * \file max_pool_v3_grad_simt.h
 * \brief SIMT kernel implementation for MaxPoolV3Grad.
 *
 * The numerical output path follows the TensorFlow CPU MaxPoolGrad behavior
 * used by the golden:
 *   1. Recompute the window maximum from orig_input.
 *   2. Ignore NaNs when at least one numeric value exists.
 *   3. If every valid value in the window is NaN, route grad to the first
 *      valid input position in row-major order.
 *   4. For equal numeric maxima, route grad to the first maximum.
 *
 * Each SIMT thread owns exactly one out_grad element and gathers all of its
 * contributing output gradients. There are no concurrent writes to the same
 * address, so no AtomicAdd or inter-thread synchronization is required.
 * orig_output is retained by the operator ABI but is not used for routing,
 * because generated functional cases may not contain the real forward output.
 */

#ifndef MAX_POOL_V3_GRAD_SIMT_H_
#define MAX_POOL_V3_GRAD_SIMT_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_simt.h"
#include "simt_api/common_functions.h"

#include "max_pool_v3_grad_tiling_data.h"
#include "max_pool_v3_grad_tiling_key.h"

namespace NsMaxPoolV3Grad {

using namespace AscendC;

constexpr uint32_t THREAD_NUM = 1024;
constexpr uint64_t INVALID_INPUT_OFFSET = static_cast<uint64_t>(-1);

template <typename T>
struct AccTypeSelector {
    using Type = std::conditional_t<std::is_same_v<T, float> || std::is_same_v<T, half> ||
                                        std::is_same_v<T, bfloat16_t>,
                                    float, std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>;
};

template <typename T>
using AccType = typename AccTypeSelector<T>::Type;

template <typename T>
__simt_callee__ inline AccType<T> ToAccType(T value)
{
    if constexpr (std::is_same_v<T, half>) {
        return __half2float(value);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        return static_cast<float>(value);
    } else {
        return static_cast<AccType<T>>(value);
    }
}

template <typename T>
__simt_callee__ inline T FromAccType(AccType<T> value)
{
    if constexpr (std::is_same_v<T, half>) {
        return __float2half(static_cast<float>(value));
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        return static_cast<bfloat16_t>(static_cast<float>(value));
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
__simt_callee__ inline bool IsNanValue(T value)
{
    if constexpr (std::is_same_v<T, half>) {
        const float floatValue = __half2float(value);
        return floatValue != floatValue;
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        const float floatValue = static_cast<float>(value);
        return floatValue != floatValue;
    } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        return value != value;
    } else {
        (void)value;
        return false;
    }
}

template <bool IS_NHWC>
__simt_callee__ inline uint64_t ComputeInputOffset(uint64_t nIndex, uint64_t cIndex, uint64_t inputHIndex,
                                                   uint64_t inputWIndex, uint64_t channel, uint64_t inputWidth,
                                                   uint64_t inputHW)
{
    if constexpr (IS_NHWC) {
        return ((nIndex * inputHW + inputHIndex * inputWidth + inputWIndex) * channel + cIndex);
    } else {
        return ((nIndex * channel + cIndex) * inputHW + inputHIndex * inputWidth + inputWIndex);
    }
}

template <bool IS_NHWC>
__simt_callee__ inline uint64_t ComputeOutputOffset(uint64_t nIndex, uint64_t cIndex, uint64_t outputHIndex,
                                                    uint64_t outputWIndex, uint64_t channel, uint64_t outputWidth,
                                                    uint64_t outputHW)
{
    if constexpr (IS_NHWC) {
        return ((nIndex * outputHW + outputHIndex * outputWidth + outputWIndex) * channel + cIndex);
    } else {
        return ((nIndex * channel + cIndex) * outputHW + outputHIndex * outputWidth + outputWIndex);
    }
}

template <bool IS_NHWC>
__simt_callee__ inline void DecomposeInputIndex(uint64_t inputIndex, uint64_t channel, uint64_t inputHeight,
                                                uint64_t inputWidth, uint64_t magicChannel, uint64_t shiftChannel,
                                                uint64_t magicInputWidth, uint64_t shiftInputWidth,
                                                uint64_t magicInputHeight, uint64_t shiftInputHeight, uint64_t& nIndex,
                                                uint64_t& cIndex, uint64_t& inputHIndex, uint64_t& inputWIndex)
{
    if constexpr (IS_NHWC) {
        const uint64_t nhw = Simt::UintDiv(inputIndex, magicChannel, shiftChannel);
        cIndex = inputIndex - nhw * channel;

        const uint64_t nh = Simt::UintDiv(nhw, magicInputWidth, shiftInputWidth);
        inputWIndex = nhw - nh * inputWidth;

        nIndex = Simt::UintDiv(nh, magicInputHeight, shiftInputHeight);
        inputHIndex = nh - nIndex * inputHeight;
    } else {
        const uint64_t nch = Simt::UintDiv(inputIndex, magicInputWidth, shiftInputWidth);
        inputWIndex = inputIndex - nch * inputWidth;

        const uint64_t nc = Simt::UintDiv(nch, magicInputHeight, shiftInputHeight);
        inputHIndex = nch - nc * inputHeight;

        nIndex = Simt::UintDiv(nc, magicChannel, shiftChannel);
        cIndex = nc - nIndex * channel;
    }
}

__simt_callee__ inline uint64_t ComputePoolStart(uint64_t inputPosition, uint64_t padding, uint64_t kernel,
                                                 uint64_t stride, uint64_t outputSize, uint64_t magicStride,
                                                 uint64_t shiftStride)
{
    const uint64_t paddedPosition = inputPosition + padding;

    uint64_t start = 0;
    if (paddedPosition >= kernel) {
        start = Simt::UintDiv(paddedPosition - kernel, magicStride, shiftStride) + 1;
    }

    return start < outputSize ? start : outputSize;
}

__simt_callee__ inline uint64_t ComputePoolEnd(uint64_t inputPosition, uint64_t padding, uint64_t stride,
                                               uint64_t outputSize, uint64_t magicStride, uint64_t shiftStride)
{
    const uint64_t paddedPosition = inputPosition + padding;
    const uint64_t end = Simt::UintDiv(paddedPosition, magicStride, shiftStride) + 1;

    return end < outputSize ? end : outputSize;
}

template <typename T, bool IS_NHWC>
__simt_callee__ inline bool IsSelectedInputPosition(uint64_t targetInputOffset, uint64_t nIndex, uint64_t cIndex,
                                                    uint64_t outputHIndex, uint64_t outputWIndex, uint64_t channel,
                                                    uint64_t inputHeight, uint64_t inputWidth, uint64_t kernelHeight,
                                                    uint64_t kernelWidth, uint64_t strideHeight, uint64_t strideWidth,
                                                    uint64_t padTop, uint64_t padLeft, uint64_t inputHW,
                                                    const __gm__ T* origInputGm)
{
    const uint64_t heightStartPadded = outputHIndex * strideHeight;
    const uint64_t widthStartPadded = outputWIndex * strideWidth;
    const uint64_t heightEndPadded = heightStartPadded + kernelHeight;
    const uint64_t widthEndPadded = widthStartPadded + kernelWidth;

    uint64_t validHeightStart = heightStartPadded > padTop ? heightStartPadded - padTop : 0;
    uint64_t validWidthStart = widthStartPadded > padLeft ? widthStartPadded - padLeft : 0;
    uint64_t validHeightEnd = heightEndPadded > padTop ? heightEndPadded - padTop : 0;
    uint64_t validWidthEnd = widthEndPadded > padLeft ? widthEndPadded - padLeft : 0;

    validHeightStart = validHeightStart < inputHeight ? validHeightStart : inputHeight;
    validWidthStart = validWidthStart < inputWidth ? validWidthStart : inputWidth;
    validHeightEnd = validHeightEnd < inputHeight ? validHeightEnd : inputHeight;
    validWidthEnd = validWidthEnd < inputWidth ? validWidthEnd : inputWidth;

    bool hasNumericValue = false;
    AccType<T> maxValue = static_cast<AccType<T>>(0);
    uint64_t firstValidOffset = INVALID_INPUT_OFFSET;
    uint64_t firstMaxOffset = INVALID_INPUT_OFFSET;

    for (uint64_t inputHIndex = validHeightStart; inputHIndex < validHeightEnd; ++inputHIndex) {
        for (uint64_t inputWIndex = validWidthStart; inputWIndex < validWidthEnd; ++inputWIndex) {
            const uint64_t inputOffset = ComputeInputOffset<IS_NHWC>(nIndex, cIndex, inputHIndex, inputWIndex, channel,
                                                                     inputWidth, inputHW);
            const T inputValue = origInputGm[inputOffset];

            if (firstValidOffset == INVALID_INPUT_OFFSET) {
                firstValidOffset = inputOffset;
            }

            if (!IsNanValue<T>(inputValue)) {
                const AccType<T> inputAccValue = ToAccType<T>(inputValue);
                if (!hasNumericValue || inputAccValue > maxValue) {
                    hasNumericValue = true;
                    maxValue = inputAccValue;
                    firstMaxOffset = inputOffset;
                }
            }
        }
    }

    // TensorFlow CPU MaxPoolGrad routes an all-NaN window to the first valid
    // input position. Keeping this fallback separate preserves the normal
    // "NaN does not beat a numeric value" rule for mixed windows.
    if (!hasNumericValue) {
        firstMaxOffset = firstValidOffset;
    }

    return firstMaxOffset == targetInputOffset;
}

template <typename T, bool IS_NHWC>
__simt_callee__ inline AccType<T> GatherOneInputGradient(
    uint64_t inputOffset, uint64_t nIndex, uint64_t cIndex, uint64_t inputHIndex, uint64_t inputWIndex,
    uint64_t channel, uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    uint64_t kernelHeight, uint64_t kernelWidth, uint64_t strideHeight, uint64_t strideWidth, uint64_t padTop,
    uint64_t padLeft, uint64_t inputHW, uint64_t outputHW, uint64_t magicStrideH, uint64_t shiftStrideH,
    uint64_t magicStrideW, uint64_t shiftStrideW, const __gm__ T* origInputGm, const __gm__ T* gradGm)
{
    AccType<T> gradient = static_cast<AccType<T>>(0);

    if (outputHeight == 0 || outputWidth == 0) {
        return gradient;
    }

    const uint64_t outputHeightStart = ComputePoolStart(inputHIndex, padTop, kernelHeight, strideHeight, outputHeight,
                                                        magicStrideH, shiftStrideH);
    const uint64_t outputHeightEnd = ComputePoolEnd(inputHIndex, padTop, strideHeight, outputHeight, magicStrideH,
                                                    shiftStrideH);
    const uint64_t outputWidthStart = ComputePoolStart(inputWIndex, padLeft, kernelWidth, strideWidth, outputWidth,
                                                       magicStrideW, shiftStrideW);
    const uint64_t outputWidthEnd = ComputePoolEnd(inputWIndex, padLeft, strideWidth, outputWidth, magicStrideW,
                                                   shiftStrideW);

    for (uint64_t outputHIndex = outputHeightStart; outputHIndex < outputHeightEnd; ++outputHIndex) {
        for (uint64_t outputWIndex = outputWidthStart; outputWIndex < outputWidthEnd; ++outputWIndex) {
            const uint64_t outputOffset = ComputeOutputOffset<IS_NHWC>(nIndex, cIndex, outputHIndex, outputWIndex,
                                                                       channel, outputWidth, outputHW);
            const bool firstSelected = IsSelectedInputPosition<T, IS_NHWC>(
                inputOffset, nIndex, cIndex, outputHIndex, outputWIndex, channel, inputHeight, inputWidth, kernelHeight,
                kernelWidth, strideHeight, strideWidth, padTop, padLeft, inputHW, origInputGm);

            if (firstSelected) {
                gradient += ToAccType<T>(gradGm[outputOffset]);
            }
        }
    }

    return gradient;
}

template <typename T, bool IS_NHWC>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void OpMaxPoolV3GradGatherSimt(
    uint64_t totalInputElements, uint64_t n, uint64_t channel, uint64_t inputHeight, uint64_t inputWidth,
    uint64_t outputHeight, uint64_t outputWidth, uint64_t kernelHeight, uint64_t kernelWidth, uint64_t strideHeight,
    uint64_t strideWidth, uint64_t padTop, uint64_t padLeft, uint64_t inputHW, uint64_t outputHW, uint64_t magicChannel,
    uint64_t shiftChannel, uint64_t magicInputWidth, uint64_t shiftInputWidth, uint64_t magicInputHeight,
    uint64_t shiftInputHeight, uint64_t magicStrideH, uint64_t shiftStrideH, uint64_t magicStrideW,
    uint64_t shiftStrideW, const __gm__ T* origInputGm, const __gm__ T* gradGm, __gm__ T* outGradGm)
{
    (void)n;

    const uint64_t globalThreadIndex = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                                       static_cast<uint64_t>(threadIdx.x);

    const uint64_t globalThreadNum = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t inputOffset = globalThreadIndex; inputOffset < totalInputElements; inputOffset += globalThreadNum) {
        uint64_t nIndex = 0, cIndex = 0, inputHIndex = 0, inputWIndex = 0;

        DecomposeInputIndex<IS_NHWC>(inputOffset, channel, inputHeight, inputWidth, magicChannel, shiftChannel,
                                     magicInputWidth, shiftInputWidth, magicInputHeight, shiftInputHeight, nIndex,
                                     cIndex, inputHIndex, inputWIndex);

        const AccType<T> gradient = GatherOneInputGradient<T, IS_NHWC>(
            inputOffset, nIndex, cIndex, inputHIndex, inputWIndex, channel, inputHeight, inputWidth, outputHeight,
            outputWidth, kernelHeight, kernelWidth, strideHeight, strideWidth, padTop, padLeft, inputHW, outputHW,
            magicStrideH, shiftStrideH, magicStrideW, shiftStrideW, origInputGm, gradGm);

        outGradGm[inputOffset] = FromAccType<T>(gradient);
    }
}

template <typename T, bool IS_NHWC>
__aicore__ inline void Process(GM_ADDR origInput, GM_ADDR origOutput, GM_ADDR grad, GM_ADDR outGrad, GM_ADDR workspace,
                               const MaxPoolV3GradTilingData* tilingData)
{
    (void)workspace;
    (void)origOutput;

    if (tilingData->totalInputElements == 0) {
        return;
    }

    const __gm__ T* origInputGm = reinterpret_cast<const __gm__ T*>(origInput);
    const __gm__ T* gradGm = reinterpret_cast<const __gm__ T*>(grad);
    __gm__ T* outGradGm = reinterpret_cast<__gm__ T*>(outGrad);

    uint64_t magicChannel = 0, shiftChannel = 0;
    uint64_t magicInputWidth = 0, shiftInputWidth = 0;
    uint64_t magicInputHeight = 0, shiftInputHeight = 0;
    uint64_t magicStrideH = 0, shiftStrideH = 0;
    uint64_t magicStrideW = 0, shiftStrideW = 0;

    GetUintDivMagicAndShift(magicChannel, shiftChannel, tilingData->c);
    GetUintDivMagicAndShift(magicInputWidth, shiftInputWidth, tilingData->wIn);
    GetUintDivMagicAndShift(magicInputHeight, shiftInputHeight, tilingData->hIn);
    GetUintDivMagicAndShift(magicStrideH, shiftStrideH, tilingData->sH);
    GetUintDivMagicAndShift(magicStrideW, shiftStrideW, tilingData->sW);

    asc_vf_call<OpMaxPoolV3GradGatherSimt<T, IS_NHWC>>(
        dim3(THREAD_NUM), tilingData->totalInputElements, tilingData->n, tilingData->c, tilingData->hIn,
        tilingData->wIn, tilingData->hOut, tilingData->wOut, tilingData->kH, tilingData->kW, tilingData->sH,
        tilingData->sW, tilingData->padT, tilingData->padL, tilingData->inHW, tilingData->outHW, magicChannel,
        shiftChannel, magicInputWidth, shiftInputWidth, magicInputHeight, shiftInputHeight, magicStrideH, shiftStrideH,
        magicStrideW, shiftStrideW, origInputGm, gradGm, outGradGm);
}

} // namespace NsMaxPoolV3Grad

#endif // MAX_POOL_V3_GRAD_SIMT_H_
