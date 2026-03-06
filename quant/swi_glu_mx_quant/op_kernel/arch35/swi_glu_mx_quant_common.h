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
 * \file swi_glu_mx_quant_common.h
 * \brief Common definitions and utilities for SwiGLU + MX quantization
 */

#ifndef SWI_GLU_MX_QUANT_COMMON_H
#define SWI_GLU_MX_QUANT_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
namespace SwiGluMxQuant {

// Constants
constexpr int64_t BASIC_X = 256;         // Basic block size in -1 axis
constexpr int64_t BASIC_Y = 1;           // Basic block size in -2 axis
constexpr int64_t BLOCK_SIZE = 32;       // Block size for quantization
constexpr int64_t RESERVED_UB_SIZE = 32 * 1024;
constexpr int32_t BYTES_OF_FP16 = 2;
constexpr int32_t BYTES_OF_FP32 = 4;
constexpr int32_t BYTES_OF_FP8 = 1;
constexpr int32_t TILING_KEY_BASE = 100;

// Round mode constants
constexpr int64_t MODE_ROUND = 0;
constexpr int64_t MODE_FLOOR = 1;
constexpr int64_t MODE_RINT = 4;

// Scale algorithm constants
constexpr int64_t SCALE_ALG_OCP = 0;     // OCP/cuBLAS algorithm
constexpr int64_t SCALE_ALG_MAX = 1;     // Max Only algorithm

// SwiGLU computation constants
constexpr float NEG_ONE = -1.0f;
constexpr float ONE = 1.0f;

// Type traits
template <typename Tp, Tp v>
struct IntegralConstant {
    static constexpr Tp value = v;
};
using trueType = IntegralConstant<bool, true>;
using falseType = IntegralConstant<bool, false>;

template <typename, typename>
struct IsSame : public falseType {};
template <typename Tp>
struct IsSame<Tp, Tp> : public trueType {};

// Get round mode from attribute value
__aicore__ inline constexpr AscendC::RoundMode GetRoundMode(int64_t roundMode)
{
    if (roundMode == MODE_ROUND) {
        return AscendC::RoundMode::ROUND;
    } else if (roundMode == MODE_FLOOR) {
        return AscendC::RoundMode::FLOOR;
    } else if (roundMode == MODE_RINT) {
        return AscendC::RoundMode::RINT;
    }
    return AscendC::RoundMode::RINT;  // Default
}

// SwiGLU computation in __VEC_SCOPE__
// Computes: swish = sigmoid(gate) * gate, act = swish * hidden
template <typename T>
__aicore__ inline void ComputeSwigluKernel(
    __local_mem__ T* gate, __local_mem__ T* hidden,
    __local_mem__ T* out, uint32_t count)
{
    using namespace AscendC::MicroAPI;
    using ComputeT = float;

    uint32_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(ComputeT);
    uint16_t loopNum = (count + VL - 1) / VL;
    uint32_t sreg = count;

    __VEC_SCOPE__
    {
        RegTensor<ComputeT> vregGate, vregHidden, vregSigmoid, vregSwish, vregOut;
        RegTensor<T> vregT;
        MaskReg mask;

        for (uint16_t i = 0; i < loopNum; i++) {
            mask = UpdateMask<ComputeT>(sreg);

            // Cast gate to FP32 for sigmoid computation
            DataCopy<T, LoadDist::DIST_UNPACK_B16>(vregT, gate + i * VL);
            Cast<ComputeT, T, CAST_B16_TO_B32>(vregGate, vregT, mask);

            // Compute sigmoid(gate)
            Sigmoid(vregSigmoid, vregGate, mask);

            // Compute swish = sigmoid(gate) * gate
            Mul(vregSwish, vregSigmoid, vregGate, mask);

            // Cast hidden to FP32
            DataCopy<T, LoadDist::DIST_UNPACK_B16>(vregT, hidden + i * VL);
            Cast<ComputeT, T, CAST_B16_TO_B32>(vregHidden, vregT, mask);

            // Compute act = swish * hidden
            Mul(vregOut, vregSwish, vregHidden, mask);

            // Cast back to T and store
            Cast<T, ComputeT, CAST_B32_TO_B16>(vregT, vregOut, mask);
            DataCopy<T, StoreDist::DIST_PACK_B32>(out + i * VL, vregT, mask);
        }
    }
}

// MX Quantization in __VEC_SCOPE__
// Max Only algorithm: using maximum value for scaling
template <typename T, typename DstT, AscendC::RoundMode roundMode>
__aicore__ inline void ComputeMxQuantKernelMax(
    __local_mem__ T* in, __local_mem__ DstT* out,
    __local_mem__ float* scale, __local_mem__ half* reciprocal_scale,
    uint32_t count, uint32_t blockSize)
{
    using namespace AscendC::MicroAPI;
    using ComputeT = float;

    uint32_t numBlocks = (count + blockSize - 1) / blockSize;
    uint32_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(ComputeT);

    // Step 1: Compute scale for each block (max absolute value)
    for (uint32_t blockIdx = 0; blockIdx < numBlocks; blockIdx++) {
        uint32_t blockStart = blockIdx * blockSize;
        uint32_t blockSizeThis = std::min(blockSize, count - blockStart);
        uint32_t sreg = blockSizeThis;

        // Pre-compute pointer offsets for DataCopy (must be done outside __VEC_SCOPE__)
        __ubuf__ T* inBlockAddr = in + blockStart;

        __VEC_SCOPE__
        {
            RegTensor<ComputeT> vregIn, vregAbs, vregMax, vregScale;
            RegTensor<T> vregT;
            MaskReg mask;

            mask = UpdateMask<ComputeT>(sreg);

            // Load block and compute absolute values
            DataCopy(vregIn, inBlockAddr, sreg);

            // Compute max absolute value as scale
            Abs(vregAbs, vregIn, mask);
            ReduceMax(vregMax, vregAbs, mask);

            // Store scale (ReduceMax result is already broadcasted to all lanes)
            Duplicate(vregScale, vregMax, mask);
            DataCopy(scale + blockIdx, &vregScale, 1);
        }
    }

    // Step 2: Compute reciprocal of all scales (stored as FP16 in UB)
    // This is done outside __VEC_SCOPE__ to compute reciprocals in UB
    for (uint32_t i = 0; i < numBlocks; i++) {
        LocalTensor<float> scaleTensor;      // FP32 scale from UB
        scaleTensor.SetAlignedBuffer(scale + i, 1);

        LocalTensor<half> recipTensor;       // FP16 reciprocal
        recipTensor.SetAlignedBuffer(reciprocal_scale + i, 1);

        // Convert scale to FP32, compute reciprocal, then convert back to FP16
        LocalTensor<float> tempTensor;
        tempTensor.SetAlignedBuffer(1);
        Cast(tempTensor, scaleTensor, AscendC::ROUND_MODE_NONE, 1);
        Reciprocal(tempTensor, tempTensor, {1});
        Cast(recipTensor, tempTensor, AscendC::ROUND_MODE_NONE, 1);
    }

    // Step 3: Quantize using pre-computed reciprocal scales
    for (uint32_t blockIdx = 0; blockIdx < numBlocks; blockIdx++) {
        uint32_t blockStart = blockIdx * blockSize;
        uint32_t blockSizeThis = std::min(blockSize, count - blockStart);
        uint32_t sreg = blockSizeThis;

        // Pre-compute pointer offsets for DataCopy (must be done outside __VEC_SCOPE__)
        __ubuf__ T* inBlockAddr = in + blockStart;
        __ubuf__ DstT* outBlockAddr = out + blockStart;

        __VEC_SCOPE__
        {
            RegTensor<ComputeT> vregIn, vregScaleRecip, vregOut;
            RegTensor<T> vregT;
            RegTensor<DstT> vregDst;
            MaskReg mask;

            mask = UpdateMask<ComputeT>(sreg);

            // Load block
            DataCopy(vregIn, inBlockAddr, sreg);

            // Load reciprocal scale from UB (FP16) and convert to FP32
            RegTensor<ComputeT> vregScaleRecipScalar;
            DataCopy(&vregScaleRecipScalar, reciprocal_scale + blockIdx, 1);
            Cast(vregScaleRecip, vregScaleRecipScalar, mask);
            Duplicate(vregScaleRecip, vregScaleRecip, mask);

            // Quantize: in / scale  (implemented as in * (1/scale))
            Mul(vregIn, vregIn, vregScaleRecip, mask);

            // Cast to target type
            constexpr auto castTrait = CastTrait{
                RegLayout::ZERO,
                SatMode::NO_SAT,
                MaskMergeMode::ZEROING,
                roundMode
            };
            Cast<DstT, ComputeT, castTrait>(vregDst, vregIn, mask);

            // Store quantized output
            DataCopy(outBlockAddr, vregDst, sreg);
        }
    }
}

// OCP/cuBLAS algorithm: using max and second-max values for scaling
// TODO: Implement OCP/cuBLAS algorithm in future update
template <typename T, typename DstT, AscendC::RoundMode roundMode>
__aicore__ inline void ComputeMxQuantKernelOCP(
    __local_mem__ T* in, __local_mem__ DstT* out,
    __local_mem__ float* scale, __local_mem__ half* reciprocal_scale,
    uint32_t count, uint32_t blockSize)
{
    // Placeholder implementation - not yet implemented
    // OCP algorithm requires computing both max and second max values
    // This will be implemented in a future update when FP4 support is added
    ASCENDC_ASSERT(false, { "ComputeMxQuantKernelOCP: Not implemented yet. Use Max Only algorithm (scaleAlg=1) instead." });
}

} // namespace SwiGluMxQuant
#endif // SWI_GLU_MX_QUANT_COMMON_H
