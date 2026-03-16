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
 * \file swiglu_mx_quant_mxquant_vf.h
 * \brief VF2: MX (MicroScaling) quantization vector function.
 *        Takes BF16 input, computes block-wise shared exponent (e8m0 scale),
 *        and quantizes to target fp4/fp8 type.
 *        Independent reusable vector function for MX quantization.
 */

#ifndef SWIGLU_MX_QUANT_MXQUANT_VF_H
#define SWIGLU_MX_QUANT_MXQUANT_VF_H

#include "kernel_operator.h"
#include "swiglu_mx_quant_common.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

// CalcElement for FP4 quantization: scale data -> round -> cast -> pack
// Follows DynamicMxQuant::CalcElement pattern adapted for BF16 input domain
// outType must be fp4x2_e2m1_t or fp4x2_e1m2_t (NOT int4b_t, which has no TypeGet specialization)
template <AscendC::RoundMode roundMode, typename outType>
__aicore__ inline void CalcElementBf16(
    AscendC::MicroAPI::RegTensor<bfloat16_t>& in,
    AscendC::MicroAPI::RegTensor<uint16_t>& scaleReciprocal,
    AscendC::MicroAPI::RegTensor<uint16_t>& maxEle,
    AscendC::MicroAPI::RegTensor<uint8_t>& out,
    AscendC::MicroAPI::MaskReg mask)
{
    static constexpr AscendC::MicroAPI::CastTrait castTrait = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};

    AscendC::MicroAPI::RegTensor<outType> y;
    AscendC::MicroAPI::RegTensor<uint16_t> yRegTensor;

    // Multiply data by inverse scale (halfScale)
    AscendC::MicroAPI::Mul(in, in, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)scaleReciprocal, mask);

    // Cast BF16 to target FP4 type
    AscendC::MicroAPI::Cast<outType, bfloat16_t, castTrait>(y, in, mask);

    // Pack: outType (32-bit register) -> uint16_t -> uint8_t
    AscendC::MicroAPI::Pack(yRegTensor, (AscendC::MicroAPI::RegTensor<uint32_t>&)y);
    AscendC::MicroAPI::Pack(out, yRegTensor);
}

/*!
 * \brief VF2: MX Quantization vector function.
 *
 * Three sub-steps:
 *   2a. ComputeMaxExp: Extract BF16 exponent, reduce to block-level max
 *   2b. ComputeScale:  Compute shared exponent and invScale (halfScale)
 *   2c. ComputeData:   Scale data by invScale, cast to target fp4/fp8
 *
 * \tparam U           Output size proxy type (int4b_t for FP4, int8_t for FP8)
 * \tparam toBf16Mode  RoundMode for intermediate BF16 conversion
 * \tparam roundMode   RoundMode for final quantization cast
 *
 * \param srcPtr        UB address of BF16 input data (from VF1)
 * \param outPtr        UB address for quantized output (fp4/fp8)
 * \param mxScalePtr    UB address for MX scale output (e8m0)
 * \param maxExpBuf     UB work buffer for maxExp temporary storage
 * \param halfScaleBuf  UB work buffer for halfScale temporary storage
 * \param totalCount    Total number of BF16 elements
 * \param f4Emax        Target type max exponent in BF16 exponent field
 * \param dstType       Target type enum (35/36/40/41)
 * \param blockSize     MX block size (32)
 * \param dataLen       Number of elements per row (postAxisSize direction)
 * \param blockCount    Number of MX blocks (rows in the block)
 */
template <typename U, AscendC::RoundMode toBf16Mode, AscendC::RoundMode roundMode>
__aicore__ inline void MxQuantVF(
    __ubuf__ bfloat16_t* srcPtr,
    __ubuf__ int8_t* outPtr,
    __ubuf__ uint8_t* mxScalePtr,
    uint32_t dataLen,
    uint32_t blockCount,
    uint16_t f4Emax,
    int64_t dstType,
    int64_t scaleAlg = 0)
{
    // Note: scaleAlg parameter reserved for cuBLAS (scale_alg=1) support.
    // Currently only OCP (scale_alg=0) is implemented in the non-tail-axis path.
    constexpr uint32_t VL_BF16 = AscendC::VECTOR_REG_WIDTH / sizeof(bfloat16_t);
    uint16_t regLoop = static_cast<uint16_t>(dataLen / VL_BF16);
    uint16_t tailVfLen = static_cast<uint16_t>(dataLen % VL_BF16);

    // For FP4 output: output is half the input size (2 elements per byte)
    // For FP8 output: output is same size as input
    constexpr bool isFp4 = IsSame<U, int4b_t>::value;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> xRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> expRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaxRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> maxEleRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> targetMaxExpRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleReciprocal;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> biasRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
        AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
        AscendC::MicroAPI::RegTensor<uint8_t> mxScale;
        AscendC::MicroAPI::RegTensor<uint8_t> outData;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::MaskReg infMask;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;

        // Initialize constant registers
        AscendC::MicroAPI::Duplicate(maxEleRegTensor, BF16_EXP_MASK);
        AscendC::MicroAPI::Duplicate(targetMaxExpRegTensor, f4Emax);
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        AscendC::MicroAPI::Duplicate(biasRegTensor, BF16_EXP_BIAS);
        AscendC::MicroAPI::Duplicate(zeroRegTensor, static_cast<uint16_t>(0));
        AscendC::MicroAPI::Duplicate(nanRegTensor, BF16_NAN_VAL);
        AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        // Main loop over register-width chunks
        for (uint16_t i = 0; i < regLoop; i++) {
            uint32_t pnum = VL_BF16;
            AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::UpdateMask<uint16_t>(pnum);

            // Step 2a: Extract exponent from first block row, then reduce max across all rows
            AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                xRegTensor, srcPtr + i * VL_BF16);
            AscendC::MicroAPI::And(
                expMaxRegTensor, (AscendC::MicroAPI::RegTensor<uint16_t>&)xRegTensor, maxEleRegTensor, p0);

            for (uint16_t j = 1; j < static_cast<uint16_t>(blockCount); j++) {
                AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                    xRegTensor, srcPtr + j * dataLen + i * VL_BF16);
                AscendC::MicroAPI::And(
                    expRegTensor, (AscendC::MicroAPI::RegTensor<uint16_t>&)xRegTensor, maxEleRegTensor, p0);
                AscendC::MicroAPI::Max(expMaxRegTensor, expMaxRegTensor, expRegTensor, p0);
            }

            // Step 2b: Compute scale
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxRegTensor, maxEleRegTensor, p0);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxRegTensor, zeroRegTensor, p0);

            // Clamp: ensure expMax >= f4Emax (only for FP4 E2M1)
            if (dstType == DST_TYPE_FP4_E2M1) {
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(
                    invalidDataMask, expMaxRegTensor, targetMaxExpRegTensor, p0);
                AscendC::MicroAPI::Select<uint16_t>(
                    expMaxRegTensor, targetMaxExpRegTensor, expMaxRegTensor, invalidDataMask);
                AscendC::MicroAPI::Sub(expMaxRegTensor, expMaxRegTensor, targetMaxExpRegTensor, p0);
            } else if (dstType == DST_TYPE_FP8_E4M3FN || dstType == DST_TYPE_FP8_E5M2) {
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(
                    invalidDataMask, expMaxRegTensor, targetMaxExpRegTensor, p0);
                AscendC::MicroAPI::Select<uint16_t>(
                    expMaxRegTensor, targetMaxExpRegTensor, expMaxRegTensor, invalidDataMask);
                AscendC::MicroAPI::Sub(expMaxRegTensor, expMaxRegTensor, targetMaxExpRegTensor, p0);
            }

            // mxScale = expMax >> SHR_NUM_FOR_BF16
            AscendC::MicroAPI::ShiftRights(mxScaleRegTensor, expMaxRegTensor, SHR_NUM_FOR_BF16, p0);
            // INF/NAN -> scale=0xFF, zero -> scale=0
            AscendC::MicroAPI::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, fp8NanRegTensor, infMask);
            AscendC::MicroAPI::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, zeroRegTensor, zeroMask);

            // Pack and store mxScale
            AscendC::MicroAPI::Pack(mxScale, mxScaleRegTensor);
            auto mxScaleDstAddr = mxScalePtr + i * VL_BF16;
            AscendC::MicroAPI::DataCopyUnAlign(mxScaleDstAddr, mxScale, u1, VL_BF16);
            AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleDstAddr, u1, 0);

            // Compute halfScale (inverse scale) = bias - expMax
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxRegTensor, biasRegTensor, p0);
            AscendC::MicroAPI::Sub(scaleReciprocal, biasRegTensor, expMaxRegTensor, p0);
            AscendC::MicroAPI::Select<uint16_t>(scaleReciprocal, scaleReciprocal, nanRegTensor, infMask);
            AscendC::MicroAPI::Select<uint16_t>(scaleReciprocal, scaleReciprocal, zeroRegTensor, zeroMask);
            AscendC::MicroAPI::Select<uint16_t>(
                scaleReciprocal, specialExpRegTensor, scaleReciprocal, specialDataMask);

            // Step 2c: Scale and quantize data
            if constexpr (isFp4) {
                for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                    AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        xRegTensor, srcPtr + j * dataLen + i * VL_BF16);
                    if (dstType == DST_TYPE_FP4_E2M1) {
                        CalcElementBf16<roundMode, fp4x2_e2m1_t>(
                            xRegTensor, scaleReciprocal, maxEleRegTensor, outData, p0);
                    } else {
                        CalcElementBf16<roundMode, fp4x2_e1m2_t>(
                            xRegTensor, scaleReciprocal, maxEleRegTensor, outData, p0);
                    }
                    auto addr = reinterpret_cast<__ubuf__ uint8_t*>(outPtr) +
                                (j * dataLen + i * VL_BF16) / 2;
                    AscendC::MicroAPI::DataCopyUnAlign(addr, outData, u1, VL_BF16 / 2);
                    AscendC::MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
                }
            } else {
                // FP8 path: BF16 -> Mul(halfScale) -> Cast<FP32> -> Cast<FP8> -> Pack -> Store
                // Must use actual FP8 types (fp8_e4m3fn_t / fp8_e5m2_t) for Cast,
                // not int8_t which would do integer conversion instead of FP8 conversion.
                AscendC::MicroAPI::MaskReg maskAll =
                    AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
                static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
                    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

                AscendC::MicroAPI::RegTensor<bfloat16_t> valueRegTensor;
                AscendC::MicroAPI::RegTensor<float> yZero;
                AscendC::MicroAPI::RegTensor<float> yOne;
                AscendC::MicroAPI::RegTensor<uint16_t> yRegTensorZero;
                AscendC::MicroAPI::RegTensor<uint16_t> yRegTensorOne;
                AscendC::MicroAPI::RegTensor<uint8_t> outZero;
                AscendC::MicroAPI::RegTensor<uint8_t> outOne;

                uint32_t loopNum0 = dataLen <= (VL_BF16 / 2) ? VL_BF16 : (VL_BF16 / 2);
                uint32_t loopNum1 = dataLen <= (VL_BF16 / 2) ? 0 : (VL_BF16 - VL_BF16 / 2);

                for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                    AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        xRegTensor, srcPtr + j * dataLen + i * VL_BF16);

                    // BF16 * halfScale(BF16)
                    AscendC::MicroAPI::Mul(
                        valueRegTensor, xRegTensor,
                        (AscendC::MicroAPI::RegTensor<bfloat16_t>&)scaleReciprocal, p0);
                    // Cast BF16 to FP32 (split into zero/one halves)
                    AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, valueRegTensor, maskAll);
                    AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, valueRegTensor, maskAll);
                    // Interleave to restore order
                    AscendC::MicroAPI::Interleave(yZero, yOne, yZero, yOne);
                    // Cast FP32 to FP8 (using actual FP8 types), Pack, Store
                    if (dstType == DST_TYPE_FP8_E4M3FN) {
                        AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> yZeroFP8;
                        AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> yOneFP8;
                        AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                        AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to8>(yOneFP8, yOne, maskAll);
                        AscendC::MicroAPI::Pack(yRegTensorZero, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
                        AscendC::MicroAPI::Pack(outZero, yRegTensorZero);
                        AscendC::MicroAPI::Pack(yRegTensorOne, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
                        AscendC::MicroAPI::Pack(outOne, yRegTensorOne);
                    } else {
                        AscendC::MicroAPI::RegTensor<fp8_e5m2_t> yZeroFP8;
                        AscendC::MicroAPI::RegTensor<fp8_e5m2_t> yOneFP8;
                        AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                        AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to8>(yOneFP8, yOne, maskAll);
                        AscendC::MicroAPI::Pack(yRegTensorZero, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
                        AscendC::MicroAPI::Pack(outZero, yRegTensorZero);
                        AscendC::MicroAPI::Pack(yRegTensorOne, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
                        AscendC::MicroAPI::Pack(outOne, yRegTensorOne);
                    }

                    auto addr0 = reinterpret_cast<__ubuf__ uint8_t*>(outPtr) +
                                 j * dataLen + i * VL_BF16;
                    AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, loopNum0);
                    AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
                    auto addr1 = addr0 + loopNum0;
                    AscendC::MicroAPI::DataCopyUnAlign(addr1, outOne, u1, loopNum1);
                    AscendC::MicroAPI::DataCopyUnAlignPost(addr1, u1, 0);
                }
            }
        }

        // Tail handling
        if (tailVfLen != 0) {
            uint32_t tailPnum = tailVfLen;
            AscendC::MicroAPI::MaskReg p1 = AscendC::MicroAPI::UpdateMask<uint16_t>(tailPnum);

            AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                xRegTensor, srcPtr + regLoop * VL_BF16);
            AscendC::MicroAPI::And(
                expMaxRegTensor, (AscendC::MicroAPI::RegTensor<uint16_t>&)xRegTensor, maxEleRegTensor, p1);

            for (uint16_t j = 1; j < static_cast<uint16_t>(blockCount); j++) {
                AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                    xRegTensor, srcPtr + j * dataLen + regLoop * VL_BF16);
                AscendC::MicroAPI::And(
                    expRegTensor, (AscendC::MicroAPI::RegTensor<uint16_t>&)xRegTensor, maxEleRegTensor, p1);
                AscendC::MicroAPI::Max(expMaxRegTensor, expMaxRegTensor, expRegTensor, p1);
            }

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxRegTensor, maxEleRegTensor, p1);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxRegTensor, zeroRegTensor, p1);

            if (dstType == DST_TYPE_FP4_E2M1) {
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(
                    invalidDataMask, expMaxRegTensor, targetMaxExpRegTensor, p1);
                AscendC::MicroAPI::Select<uint16_t>(
                    expMaxRegTensor, targetMaxExpRegTensor, expMaxRegTensor, invalidDataMask);
                AscendC::MicroAPI::Sub(expMaxRegTensor, expMaxRegTensor, targetMaxExpRegTensor, p1);
            } else if (dstType == DST_TYPE_FP8_E4M3FN || dstType == DST_TYPE_FP8_E5M2) {
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(
                    invalidDataMask, expMaxRegTensor, targetMaxExpRegTensor, p1);
                AscendC::MicroAPI::Select<uint16_t>(
                    expMaxRegTensor, targetMaxExpRegTensor, expMaxRegTensor, invalidDataMask);
                AscendC::MicroAPI::Sub(expMaxRegTensor, expMaxRegTensor, targetMaxExpRegTensor, p1);
            }

            AscendC::MicroAPI::ShiftRights(mxScaleRegTensor, expMaxRegTensor, SHR_NUM_FOR_BF16, p1);
            AscendC::MicroAPI::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, fp8NanRegTensor, infMask);
            AscendC::MicroAPI::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, zeroRegTensor, zeroMask);

            AscendC::MicroAPI::Pack(mxScale, mxScaleRegTensor);
            auto mxScaleTailAddr = mxScalePtr + regLoop * VL_BF16;
            AscendC::MicroAPI::DataCopyUnAlign(mxScaleTailAddr, mxScale, u1, tailVfLen);
            AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleTailAddr, u1, 0);

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxRegTensor, biasRegTensor, p1);
            AscendC::MicroAPI::Sub(scaleReciprocal, biasRegTensor, expMaxRegTensor, p1);
            AscendC::MicroAPI::Select<uint16_t>(
                scaleReciprocal, specialExpRegTensor, scaleReciprocal, specialDataMask);
            AscendC::MicroAPI::Select<uint16_t>(scaleReciprocal, scaleReciprocal, nanRegTensor, infMask);
            AscendC::MicroAPI::Select<uint16_t>(scaleReciprocal, scaleReciprocal, zeroRegTensor, zeroMask);

            if constexpr (isFp4) {
                for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                    AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        xRegTensor, srcPtr + j * dataLen + regLoop * VL_BF16);
                    if (dstType == DST_TYPE_FP4_E2M1) {
                        CalcElementBf16<roundMode, fp4x2_e2m1_t>(
                            xRegTensor, scaleReciprocal, maxEleRegTensor, outData, p1);
                    } else {
                        CalcElementBf16<roundMode, fp4x2_e1m2_t>(
                            xRegTensor, scaleReciprocal, maxEleRegTensor, outData, p1);
                    }
                    auto addr = reinterpret_cast<__ubuf__ uint8_t*>(outPtr) +
                                (j * dataLen + regLoop * VL_BF16) / 2;
                    AscendC::MicroAPI::DataCopyUnAlign(addr, outData, u1, tailVfLen / 2);
                    AscendC::MicroAPI::DataCopyUnAlignPost(addr, u1, 0);
                }
            } else {
                // FP8 tail path: same fix as main loop — use actual FP8 types for Cast
                AscendC::MicroAPI::MaskReg maskAll =
                    AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
                static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
                    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

                AscendC::MicroAPI::RegTensor<bfloat16_t> valueRegTensor;
                AscendC::MicroAPI::RegTensor<float> yZero;
                AscendC::MicroAPI::RegTensor<float> yOne;
                AscendC::MicroAPI::RegTensor<uint16_t> yRegTensorZero;
                AscendC::MicroAPI::RegTensor<uint16_t> yRegTensorOne;
                AscendC::MicroAPI::RegTensor<uint8_t> outZero;
                AscendC::MicroAPI::RegTensor<uint8_t> outOne;

                uint32_t tailLoopNum0 = tailVfLen <= (VL_BF16 / 2) ? tailVfLen : (VL_BF16 / 2);
                uint32_t tailLoopNum1 = tailVfLen <= (VL_BF16 / 2) ? 0 : (tailVfLen - VL_BF16 / 2);

                for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                    AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        xRegTensor, srcPtr + j * dataLen + regLoop * VL_BF16);

                    AscendC::MicroAPI::Mul(
                        valueRegTensor, xRegTensor,
                        (AscendC::MicroAPI::RegTensor<bfloat16_t>&)scaleReciprocal, p1);
                    AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, valueRegTensor, maskAll);
                    AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, valueRegTensor, maskAll);
                    AscendC::MicroAPI::Interleave(yZero, yOne, yZero, yOne);
                    if (dstType == DST_TYPE_FP8_E4M3FN) {
                        AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> yZeroFP8;
                        AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> yOneFP8;
                        AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                        AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to8>(yOneFP8, yOne, maskAll);
                        AscendC::MicroAPI::Pack(yRegTensorZero, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
                        AscendC::MicroAPI::Pack(outZero, yRegTensorZero);
                        AscendC::MicroAPI::Pack(yRegTensorOne, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
                        AscendC::MicroAPI::Pack(outOne, yRegTensorOne);
                    } else {
                        AscendC::MicroAPI::RegTensor<fp8_e5m2_t> yZeroFP8;
                        AscendC::MicroAPI::RegTensor<fp8_e5m2_t> yOneFP8;
                        AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                        AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to8>(yOneFP8, yOne, maskAll);
                        AscendC::MicroAPI::Pack(yRegTensorZero, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
                        AscendC::MicroAPI::Pack(outZero, yRegTensorZero);
                        AscendC::MicroAPI::Pack(yRegTensorOne, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
                        AscendC::MicroAPI::Pack(outOne, yRegTensorOne);
                    }

                    auto addr0 = reinterpret_cast<__ubuf__ uint8_t*>(outPtr) +
                                 j * dataLen + regLoop * VL_BF16;
                    AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, tailLoopNum0);
                    AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
                    if (tailLoopNum1 > 0) {
                        auto addr1 = addr0 + tailLoopNum0;
                        AscendC::MicroAPI::DataCopyUnAlign(addr1, outOne, u1, tailLoopNum1);
                        AscendC::MicroAPI::DataCopyUnAlignPost(addr1, u1, 0);
                    }
                }
            }
        }
    }
}

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_MXQUANT_VF_H
