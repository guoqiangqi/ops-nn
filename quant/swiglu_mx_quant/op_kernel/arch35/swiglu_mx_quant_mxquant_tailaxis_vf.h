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
 * \file swiglu_mx_quant_mxquant_tailaxis_vf.h
 * \brief Tail-axis MX quantization: axis=last case.
 *        Two-pass architecture following DynamicMxQuantTailAxis reference:
 *          Pass 1: ComputeMaxExp + ComputeScale → store mxScale + halfScale
 *          Pass 2: ComputeData → load data + halfScale, quantize, store output
 *        Each pass processes VL_BF16*2 = 256 elements per loop iteration (8 MX blocks).
 */

#ifndef SWIGLU_MX_QUANT_MXQUANT_TAILAXIS_VF_H
#define SWIGLU_MX_QUANT_MXQUANT_TAILAXIS_VF_H

#include "kernel_operator.h"
#include "swiglu_mx_quant_common.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

/*!
 * \brief Tail-axis MX Quantization vector function (two-pass).
 *
 * \param srcPtr        UB BF16 input (from SwiGLU)
 * \param outPtr        UB quantized output (fp4/fp8)
 * \param mxScalePtr    UB MX scale output (e8m0)
 * \param halfScaleBuf  UB work buffer for halfScale (>= loopNum * 16 bytes)
 * \param totalElems    Total BF16 elements (must be multiple of 32)
 * \param f4Emax        Target type max exponent in BF16 exponent field
 * \param dstType       Target type enum (35/36/40/41)
 */
template <typename U, AscendC::RoundMode toBf16Mode, AscendC::RoundMode roundMode>
__aicore__ inline void MxQuantTailAxisVF(
    __ubuf__ bfloat16_t* srcPtr,
    __ubuf__ int8_t* outPtr,
    __ubuf__ uint8_t* mxScalePtr,
    __ubuf__ uint16_t* halfScaleBuf,
    uint32_t totalElems,
    uint16_t f4Emax,
    int64_t dstType,
    int64_t scaleAlg = 0)
{
    constexpr uint32_t VL_BF16 = AscendC::VECTOR_REG_WIDTH / sizeof(bfloat16_t);  // 128
    constexpr uint32_t VL_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);       // 64
    constexpr uint32_t UB_BLOCK_SIZE = 32;
    constexpr uint16_t ELEMENT_AFTER_REDUCE = AscendC::VECTOR_REG_WIDTH / UB_BLOCK_SIZE;  // 8
    constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64;
    constexpr int64_t DIGIT_TWO_L = 2;

    uint16_t loopNum = static_cast<uint16_t>(
        (totalElems + VL_BF16 * 2 - 1) / (VL_BF16 * 2));

    constexpr bool isFp4 = IsSame<U, int4b_t>::value;

    // Determine cuBLAS inv_dtype_max (only used when scaleAlg==1, only for FP8)
    uint32_t invDtypeMaxBits = (dstType == DST_TYPE_FP8_E4M3FN) ? FP8_E4M3_MAX : FP8_E5M2_MAX;

    // ================================================================
    // Pass 1: ComputeMaxExp + ComputeScale
    // OCP (scaleAlg==0): AND(0x7f80) → ReduceMax → BF16 domain scale
    // cuBLAS (scaleAlg==1): AND(0x7fff) → ReduceMax → FP32 domain scale
    // ================================================================
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract1;
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::RegTensor<uint16_t> andMaskReg;
        AscendC::MicroAPI::RegTensor<uint16_t> targetMaxExpReg;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanReg;
        AscendC::MicroAPI::RegTensor<uint16_t> biasReg;
        AscendC::MicroAPI::RegTensor<uint16_t> zeroReg;
        AscendC::MicroAPI::RegTensor<uint16_t> nanReg;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpReg;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleValueReg;
        AscendC::MicroAPI::RegTensor<uint16_t> sharedExpReg;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleReg;
        AscendC::MicroAPI::RegTensor<uint8_t> mxScalePackReg;
        AscendC::MicroAPI::MaskReg dataMask;
        AscendC::MicroAPI::MaskReg scaleMask;
        AscendC::MicroAPI::MaskReg infMask;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::UnalignReg u2;

        // ComputeMaxExp: OCP uses BF16_EXP_MASK (0x7f80), cuBLAS uses ABS_MASK (0x7fff)
        if (scaleAlg == 0) {
            AscendC::MicroAPI::Duplicate(andMaskReg, BF16_EXP_MASK);
        } else {
            AscendC::MicroAPI::Duplicate(andMaskReg, ABS_MASK_FOR_16BIT);
        }
        AscendC::MicroAPI::Duplicate(targetMaxExpReg, f4Emax);
        AscendC::MicroAPI::Duplicate(fp8NanReg, MAX_EXP_FOR_FP8);
        AscendC::MicroAPI::Duplicate(biasReg, BF16_EXP_BIAS);
        AscendC::MicroAPI::Duplicate(zeroReg, static_cast<uint16_t>(0));
        AscendC::MicroAPI::Duplicate(nanReg, BF16_NAN_VAL);
        AscendC::MicroAPI::Duplicate(specialExpReg, SPECIAL_EXP_THRESHOLD);

        // cuBLAS-specific FP32 constant registers
        AscendC::MicroAPI::RegTensor<uint32_t> invMaxReg32;
        AscendC::MicroAPI::RegTensor<uint32_t> manMaskFP32Reg;
        AscendC::MicroAPI::RegTensor<uint32_t> expMaskFP32Reg;
        AscendC::MicroAPI::RegTensor<uint32_t> zeroReg32;
        AscendC::MicroAPI::RegTensor<uint32_t> scaleBias32Reg;
        AscendC::MicroAPI::RegTensor<uint32_t> nanReg32;
        AscendC::MicroAPI::RegTensor<uint32_t> fp8NanReg32;
        if (scaleAlg == 1) {
            AscendC::MicroAPI::Duplicate(invMaxReg32, invDtypeMaxBits);
            AscendC::MicroAPI::Duplicate(manMaskFP32Reg, MAN_MASK_FLOAT);
            AscendC::MicroAPI::Duplicate(expMaskFP32Reg, MAX_EXP_FOR_FP32);
            AscendC::MicroAPI::Duplicate(zeroReg32, NUMBER_ZERO);
            AscendC::MicroAPI::Duplicate(scaleBias32Reg, FP32_EXP_BIAS_CUBLAS);
            AscendC::MicroAPI::Duplicate(nanReg32, NAN_CUSTOMIZATION_PACK);
            AscendC::MicroAPI::Duplicate(fp8NanReg32, MAX_EXP_FOR_FP8_IN_FP32);
        }

        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Float = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        auto srcRead = srcPtr;
        auto mxScaleWrite = mxScalePtr;
        auto halfScaleWrite = halfScaleBuf;

        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t loadCount = VL_BF16 * 2;
            dataMask = AscendC::MicroAPI::UpdateMask<bfloat16_t>(loadCount);

            // Load 256 bf16 → 128 even (vdExp0) + 128 odd (vdExp1)
            AscendC::MicroAPI::DataCopy<bfloat16_t,
                AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcRead, VL_BF16 * 2);

            // AND mask: BF16_EXP_MASK for OCP, ABS_MASK for cuBLAS
            AscendC::MicroAPI::And(
                vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, andMaskReg, dataMask);
            AscendC::MicroAPI::And(
                vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, andMaskReg, dataMask);

            // Max of even and odd
            AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, dataMask);

            // Reduce within 32-byte data block: 128 values → 8 block maxes
            AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, dataMask);

            uint32_t scaleCount = ELEMENT_AFTER_REDUCE;
            scaleMask = AscendC::MicroAPI::UpdateMask<uint16_t>(scaleCount);

            if (scaleAlg == 0) {
                // ===== OCP ComputeScale (BF16 domain) =====
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, vdMaxExp, andMaskReg, scaleMask);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroReg, scaleMask);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(
                    invalidDataMask, vdMaxExp, targetMaxExpReg, scaleMask);
                AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, targetMaxExpReg, vdMaxExp, invalidDataMask);

                AscendC::MicroAPI::Sub(sharedExpReg, vdMaxExp, targetMaxExpReg, scaleMask);
                AscendC::MicroAPI::ShiftRights(scaleValueReg, sharedExpReg, SHR_NUM_FOR_BF16, scaleMask);
                AscendC::MicroAPI::Select<uint16_t>(scaleValueReg, scaleValueReg, fp8NanReg, infMask);
                AscendC::MicroAPI::Select<uint16_t>(scaleValueReg, scaleValueReg, zeroReg, zeroMask);

                AscendC::MicroAPI::Pack(mxScalePackReg, scaleValueReg);
                AscendC::MicroAPI::DataCopyUnAlign<uint8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    mxScaleWrite, mxScalePackReg, u1, ELEMENT_AFTER_REDUCE);

                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(
                    specialDataMask, sharedExpReg, biasReg, scaleMask);
                AscendC::MicroAPI::Sub(halfScaleReg, biasReg, sharedExpReg, scaleMask);
                AscendC::MicroAPI::Select<uint16_t>(halfScaleReg, halfScaleReg, nanReg, infMask);
                AscendC::MicroAPI::Select<uint16_t>(halfScaleReg, halfScaleReg, zeroReg, zeroMask);
                AscendC::MicroAPI::Select<uint16_t>(
                    halfScaleReg, specialExpReg, halfScaleReg, specialDataMask);

                AscendC::MicroAPI::DataCopyUnAlign<uint16_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    halfScaleWrite, halfScaleReg, u2, ELEMENT_AFTER_REDUCE);
            } else {
                // ===== cuBLAS ComputeScale (FP32 domain) =====
                // vdMaxExp holds 8 reduced max absolute BF16 values.
                // Cast to FP32, multiply by inv_dtype_max, extract exp/mantissa,
                // apply conditional rounding.
                // Reference: DynamicMxQuantTailAxisFP8::ComputeScalecuBLAS

                AscendC::MicroAPI::MaskReg preMask32 = AscendC::MicroAPI::CreateMask<uint32_t>();
                AscendC::MicroAPI::MaskReg maskHalf16 = AscendC::MicroAPI::CreateMask<uint16_t>();

                AscendC::MicroAPI::RegTensor<uint32_t> max32;
                AscendC::MicroAPI::RegTensor<uint32_t> exp32;
                AscendC::MicroAPI::RegTensor<uint32_t> man32;
                AscendC::MicroAPI::RegTensor<uint32_t> expAddOne32;
                AscendC::MicroAPI::RegTensor<uint32_t> extractExp;
                AscendC::MicroAPI::RegTensor<uint16_t> expOut;
                AscendC::MicroAPI::RegTensor<uint32_t> halfScale32;
                AscendC::MicroAPI::RegTensor<uint16_t> recExpOut;
                AscendC::MicroAPI::MaskReg cmpResult;
                AscendC::MicroAPI::MaskReg zeroMaskCB;
                AscendC::MicroAPI::MaskReg cbP0;
                AscendC::MicroAPI::MaskReg cbP1;
                AscendC::MicroAPI::MaskReg cbP2;

                // Cast max abs BF16 → FP32
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitHalf2Float>(
                    (AscendC::MicroAPI::RegTensor<float>&)max32,
                    (AscendC::MicroAPI::RegTensor<bfloat16_t>&)vdMaxExp, preMask32);

                // Check INF/NAN and zero in FP32 domain
                AscendC::MicroAPI::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMaskFP32Reg, preMask32);
                AscendC::MicroAPI::Compare<uint32_t, CMPMODE::NE>(zeroMaskCB, max32, zeroReg32, preMask32);

                // Multiply by inv_dtype_max (1/448 or 1/57344)
                AscendC::MicroAPI::Mul(
                    (AscendC::MicroAPI::RegTensor<float>&)max32,
                    (AscendC::MicroAPI::RegTensor<float>&)max32,
                    (AscendC::MicroAPI::RegTensor<float>&)invMaxReg32, preMask32);

                // Extract FP32 exponent and mantissa
                AscendC::MicroAPI::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMask32);
                AscendC::MicroAPI::And(man32, max32, manMaskFP32Reg, preMask32);

                // Conditional rounding:
                // Case 1: exp>0 AND exp<254 AND man>0 → round up
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(cbP0, exp32, NUMBER_ZERO, preMask32);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(cbP1, exp32, NUMBER_TWO_FIVE_FOUR, preMask32);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(cbP2, man32, NUMBER_ZERO, preMask32);
                AscendC::MicroAPI::MaskAnd(cbP0, cbP0, cbP1, preMask32);
                AscendC::MicroAPI::MaskAnd(cbP0, cbP0, cbP2, preMask32);

                // Case 2: exp==0 AND man>0.5 (0x00400000) → round up
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(cbP1, exp32, NUMBER_ZERO, preMask32);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(cbP2, man32, NUMBER_HALF, preMask32);
                AscendC::MicroAPI::MaskAnd(cbP1, cbP1, cbP2, preMask32);
                AscendC::MicroAPI::MaskOr(cbP0, cbP0, cbP1, preMask32);

                // Select: rounded exp
                AscendC::MicroAPI::Adds(expAddOne32, exp32, 1, preMask32);
                AscendC::MicroAPI::Select(extractExp, expAddOne32, exp32, cbP0);

                // Handle INF/NAN → 0xFF, zero → 0
                AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, fp8NanReg32, cmpResult);
                AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, zeroReg32, zeroMaskCB);

                // Pack FP32 scale to uint16 and store mxScale
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
                    expOut, extractExp);
                AscendC::MicroAPI::Pack(mxScalePackReg, expOut);
                AscendC::MicroAPI::DataCopyUnAlign<uint8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    mxScaleWrite, mxScalePackReg, u1, ELEMENT_AFTER_REDUCE);

                // Compute halfScale: scaleBias(0x7f00) - (extractExp << 7)
                AscendC::MicroAPI::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMask32);
                AscendC::MicroAPI::Sub(halfScale32, scaleBias32Reg, extractExp, preMask32);
                AscendC::MicroAPI::Select<uint32_t>(halfScale32, halfScale32, nanReg32, cmpResult);
                AscendC::MicroAPI::Select<uint32_t>(halfScale32, halfScale32, zeroReg32, zeroMaskCB);

                // Pack to uint16 and store halfScale
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
                    recExpOut, halfScale32);
                AscendC::MicroAPI::DataCopyUnAlign<uint16_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    halfScaleWrite, recExpOut, u2, ELEMENT_AFTER_REDUCE);
            }
        }
        // Finalize unaligned writes after loop completes
        AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleWrite, u1, 0);
        AscendC::MicroAPI::DataCopyUnAlignPost(halfScaleWrite, u2, 0);
    }

    // ================================================================
    // Pass 2: ComputeData
    // Re-read source data, apply halfScale broadcast, quantize, store
    // ================================================================
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::MaskReg dataMask;

        auto srcRead = srcPtr;
        auto halfScaleRead = halfScaleBuf;
        auto outWrite = outPtr;

        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t loadCount = VL_BF16 * 2;
            dataMask = AscendC::MicroAPI::UpdateMask<bfloat16_t>(loadCount);

            // Reload data with de-interleave
            AscendC::MicroAPI::DataCopy<bfloat16_t,
                AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcRead, VL_BF16 * 2);

            // Load halfScale with element-to-block broadcast
            AscendC::MicroAPI::DataCopy<uint16_t,
                AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, halfScaleRead, ELEMENT_AFTER_REDUCE);

            // Scale: data * halfScale (as bf16)
            AscendC::MicroAPI::Mul(
                vdExp0, vdExp0,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask);
            AscendC::MicroAPI::Mul(
                vdExp1, vdExp1,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask);

            if constexpr (isFp4) {
                // Interleave back to original element order (only needed for FP4 path,
                // which uses DIST_PACK4_B32 store that expects sequential data).
                // FP8 path uses 4-layout Cast (ZERO/ONE/TWO/THREE) which reconstructs
                // the correct byte order from de-interleaved vdExp0/vdExp1 directly.
                AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                // FP4 path: Cast bf16 → fp4, store with DIST_PACK4_B32
                static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};

                if (dstType == DST_TYPE_FP4_E2M1) {
                    AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdFP4_0;
                    AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdFP4_1;
                    AscendC::MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdFP4_0, vdExp0, dataMask);
                    AscendC::MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdFP4_1, vdExp1, dataMask);

                    AscendC::MicroAPI::DataCopy<int8_t,
                        AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                        outWrite, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_0,
                        OUT_ELE_NUM_ONE_BLK, dataMask);
                    AscendC::MicroAPI::DataCopy<int8_t,
                        AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                        outWrite, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_1,
                        OUT_ELE_NUM_ONE_BLK, dataMask);
                } else {
                    AscendC::MicroAPI::RegTensor<fp4x2_e1m2_t> vdFP4_0;
                    AscendC::MicroAPI::RegTensor<fp4x2_e1m2_t> vdFP4_1;
                    AscendC::MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait>(vdFP4_0, vdExp0, dataMask);
                    AscendC::MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait>(vdFP4_1, vdExp1, dataMask);

                    AscendC::MicroAPI::DataCopy<int8_t,
                        AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                        outWrite, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_0,
                        OUT_ELE_NUM_ONE_BLK, dataMask);
                    AscendC::MicroAPI::DataCopy<int8_t,
                        AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                        outWrite, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_1,
                        OUT_ELE_NUM_ONE_BLK, dataMask);
                }
            } else {
                // FP8 path: bf16 → Mul(halfScale) already done → Cast bf16→fp32→fp8 → Pack → Store
                // Following DynamicMxQuantTailAxisFP8::ComputeData reference pattern:
                //   4-layout Cast (ZERO/ONE/TWO/THREE) to place FP8 bytes at different
                //   byte positions → Add to merge → DIST_NORM_B8 store.
                AscendC::MicroAPI::MaskReg maskAll =
                    AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
                static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
                    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                // 4 CastTraits for FP32→FP8 at byte positions 0,1,2,3
                static constexpr AscendC::MicroAPI::CastTrait castTrait32to80 = {
                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr AscendC::MicroAPI::CastTrait castTrait32to81 = {
                    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr AscendC::MicroAPI::CastTrait castTrait32to82 = {
                    AscendC::MicroAPI::RegLayout::TWO, AscendC::MicroAPI::SatMode::SAT,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr AscendC::MicroAPI::CastTrait castTrait32to83 = {
                    AscendC::MicroAPI::RegLayout::THREE, AscendC::MicroAPI::SatMode::SAT,
                    AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                constexpr int64_t OUT_ALL = AscendC::VECTOR_REG_WIDTH;

                AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
                AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
                AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
                AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;

                // BF16 → FP32 (split into zero/one halves for each of vdExp0, vdExp1)
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp0FP32Zero, vdExp0, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp0FP32One, vdExp0, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp1FP32Zero, vdExp1, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp1FP32One, vdExp1, maskAll);

                // FP32 → FP8 with 4 different byte-position layouts, then Add to merge
                // Each Cast places its FP8 byte at a different position in the register,
                // so Add merges all 4 bytes into one packed register.
                AscendC::MicroAPI::MaskReg dataMaskFP32 =
                    AscendC::MicroAPI::CreateMask<float>();
                if (dstType == DST_TYPE_FP8_E4M3FN) {
                    AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos0;
                    AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos1;
                    AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos2;
                    AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos3;
                    AscendC::MicroAPI::MaskReg dataMaskFP8 =
                        AscendC::MicroAPI::CreateMask<fp8_e4m3fn_t>();

                    AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to80>(
                        fp8Pos0, vdExp0FP32Zero, dataMaskFP32);
                    AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to82>(
                        fp8Pos2, vdExp0FP32One, dataMaskFP32);
                    AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to81>(
                        fp8Pos1, vdExp1FP32Zero, dataMaskFP32);
                    AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to83>(
                        fp8Pos3, vdExp1FP32One, dataMaskFP32);

                    AscendC::MicroAPI::Add(
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos2, dataMaskFP8);
                    AscendC::MicroAPI::Add(
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos1, dataMaskFP8);
                    AscendC::MicroAPI::Add(
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos3, dataMaskFP8);

                    AscendC::MicroAPI::DataCopy<int8_t,
                        AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                        outWrite, (AscendC::MicroAPI::RegTensor<int8_t>&)fp8Pos0,
                        OUT_ALL, dataMaskFP8);
                } else {
                    AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos0;
                    AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos1;
                    AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos2;
                    AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos3;
                    AscendC::MicroAPI::MaskReg dataMaskFP8 =
                        AscendC::MicroAPI::CreateMask<fp8_e5m2_t>();

                    AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to80>(
                        fp8Pos0, vdExp0FP32Zero, dataMaskFP32);
                    AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to82>(
                        fp8Pos2, vdExp0FP32One, dataMaskFP32);
                    AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to81>(
                        fp8Pos1, vdExp1FP32Zero, dataMaskFP32);
                    AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to83>(
                        fp8Pos3, vdExp1FP32One, dataMaskFP32);

                    AscendC::MicroAPI::Add(
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos2, dataMaskFP8);
                    AscendC::MicroAPI::Add(
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos1, dataMaskFP8);
                    AscendC::MicroAPI::Add(
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                        (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos3, dataMaskFP8);

                    AscendC::MicroAPI::DataCopy<int8_t,
                        AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                        outWrite, (AscendC::MicroAPI::RegTensor<int8_t>&)fp8Pos0,
                        OUT_ALL, dataMaskFP8);
                }
            }
        }
    }
}

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_MXQUANT_TAILAXIS_VF_H
