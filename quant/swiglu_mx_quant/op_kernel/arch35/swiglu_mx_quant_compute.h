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
 * \file swiglu_mx_quant_compute.h
 * \brief MX quantization compute functions for SwigluMxQuant.
 *        Contains ComputeMaxExp, ComputeScale, ComputeData, DeletePadData.
 *        Implementation follows DynamicMxQuantTailAxis (FP4) and DynamicMxQuantTailAxisFP8 (FP8).
 *        Input is always bfloat16_t (from SwiGLU VF output).
 */

#ifndef SWIGLU_MX_QUANT_COMPUTE_H
#define SWIGLU_MX_QUANT_COMPUTE_H

#include "kernel_operator.h"
#include "swiglu_mx_quant_common.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

// ============================================================
// ComputeMaxExp (OCP, scale_alg=0)
// Extracts BF16 exponent field, ReduceMax per MX block
// Input: bfloat16_t srcAddr, Output: uint16_t maxExpAddr
// Reference: DynamicMxQuantTailAxis::ComputeMaxExp (bf16 branch)
// ============================================================
__aicore__ inline void ComputeMaxExpOCP(
    __ubuf__ bfloat16_t* srcAddr, __ubuf__ uint16_t* maxExpAddr,
    uint32_t totalCountInUB, uint16_t loopNum,
    uint32_t vlForHalfNumber, uint16_t elementAfterReduce)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract1;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;
        AscendC::MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::MaskReg scaleMask1;
        AscendC::MicroAPI::UnalignReg u1;

        for (uint16_t i = 0; i < loopNum; i++) {
            scaleMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);
            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);

            AscendC::MicroAPI::And(
                vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
            AscendC::MicroAPI::And(
                vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);

            AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
            AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

            AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, u1, elementAfterReduce);
        }
        AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
    }
}

// ============================================================
// ComputeMaxExp (cuBLAS, scale_alg=1)
// Takes absolute value (AND 0x7fff) then ReduceMax
// Reference: DynamicMxQuantTailAxisFP8::ComputeMaxExpcuBLAS
// ============================================================
__aicore__ inline void ComputeMaxExpcuBLAS(
    __ubuf__ bfloat16_t* srcAddr, __ubuf__ uint16_t* maxExpAddr,
    uint32_t totalCountInUB, uint16_t loopNum,
    uint32_t vlForHalfNumber, uint16_t elementAfterReduce)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;
        AscendC::MicroAPI::RegTensor<uint16_t> absMask16Bit;
        AscendC::MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::MaskReg scaleMask1;
        AscendC::MicroAPI::UnalignReg u1;

        for (uint16_t i = 0; i < loopNum; i++) {
            scaleMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);
            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);

            AscendC::MicroAPI::And(
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                absMask16Bit, scaleMask1);
            AscendC::MicroAPI::And(
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1,
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1,
                absMask16Bit, scaleMask1);

            AscendC::MicroAPI::Max(
                vdMaxExp,
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, scaleMask1);
            AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

            AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, u1, elementAfterReduce);
        }
        AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
    }
}

// ============================================================
// ComputeScale (OCP, scale_alg=0)
// BF16 exponent domain scale computation.
// Reference: DynamicMxQuantTailAxis::ComputeScale
// ============================================================
__aicore__ inline void ComputeScaleOCP(
    __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
    __ubuf__ uint16_t* halfScaleLocalAddr,
    uint32_t totalScaleInUB, uint16_t loopNumScale,
    uint32_t vlForHalfNumber, uint16_t f4Emax)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint16_t> expMask;
        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::MaskReg cmpResult;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg preMaskScale;
        AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue;
        AscendC::MicroAPI::Duplicate(maxExpValue, f4Emax);
        AscendC::MicroAPI::RegTensor<uint16_t> sharedExp;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleValue;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleBias;
        AscendC::MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::MicroAPI::RegTensor<uint16_t> halfScale;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
        AscendC::MicroAPI::Duplicate(zeroRegTensor, static_cast<uint16_t>(0));
        AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;
        AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        for (uint16_t i = 0; i < loopNumScale; i++) {
            preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);
            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vlForHalfNumber);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

            AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, scaleValue, vlForHalfNumber / DIGIT_TWO, preMaskScale);

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                halfScaleLocalAddr, halfScale, vlForHalfNumber, preMaskScale);
        }
    }
}

// ============================================================
// ComputeScale (cuBLAS, scale_alg=1)
// FP32 domain scale computation with conditional rounding.
// Reference: DynamicMxQuantTailAxisFP8::ComputeScalecuBLAS
// ============================================================
__aicore__ inline void ComputeScalecuBLAS(
    __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
    __ubuf__ uint16_t* halfScaleLocalAddr,
    uint32_t totalScaleInUB, uint16_t loopNumScale4NV,
    uint32_t vlForFloat32Number, uint32_t dtypeMax)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint16_t> max16;
        AscendC::MicroAPI::RegTensor<uint32_t> max32;
        AscendC::MicroAPI::RegTensor<uint32_t> exp32;
        AscendC::MicroAPI::RegTensor<uint32_t> man32;
        AscendC::MicroAPI::RegTensor<uint32_t> expAddOne32;
        AscendC::MicroAPI::RegTensor<uint32_t> extractExp;
        AscendC::MicroAPI::RegTensor<uint16_t> expOut;
        AscendC::MicroAPI::RegTensor<uint32_t> halfScale;
        AscendC::MicroAPI::RegTensor<uint16_t> recExpOut;

        AscendC::MicroAPI::RegTensor<uint32_t> invMax;
        AscendC::MicroAPI::Duplicate(invMax, dtypeMax);
        AscendC::MicroAPI::RegTensor<uint32_t> manMaskFP32;
        AscendC::MicroAPI::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        AscendC::MicroAPI::RegTensor<uint32_t> expMask;
        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_FP32);
        AscendC::MicroAPI::RegTensor<uint32_t> zeroRegTensor32;
        AscendC::MicroAPI::Duplicate(zeroRegTensor32, static_cast<uint32_t>(0));
        AscendC::MicroAPI::RegTensor<uint32_t> scaleBias;
        AscendC::MicroAPI::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        AscendC::MicroAPI::RegTensor<uint32_t> nanRegTensor;
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
        AscendC::MicroAPI::RegTensor<uint32_t> fp8NanRegTensor;
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);

        AscendC::MicroAPI::MaskReg cmpResult;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg p0;
        AscendC::MicroAPI::MaskReg p1;
        AscendC::MicroAPI::MaskReg p2;
        AscendC::MicroAPI::MaskReg preMaskScale;
        AscendC::MicroAPI::MaskReg maskHalf;
        preMaskScale = AscendC::MicroAPI::CreateMask<uint32_t>();
        maskHalf = AscendC::MicroAPI::CreateMask<uint16_t>();

        static constexpr AscendC::MicroAPI::CastTrait castTraitBf16ToFloat = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < loopNumScale4NV; i++) {
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, vlForFloat32Number);

            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitBf16ToFloat>(
                (AscendC::MicroAPI::RegTensor<float>&)max32,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)max16, preMaskScale);

            AscendC::MicroAPI::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            AscendC::MicroAPI::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

            AscendC::MicroAPI::Mul(
                (AscendC::MicroAPI::RegTensor<float>&)max32,
                (AscendC::MicroAPI::RegTensor<float>&)max32,
                (AscendC::MicroAPI::RegTensor<float>&)invMax, preMaskScale);

            AscendC::MicroAPI::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            AscendC::MicroAPI::And(man32, max32, manMaskFP32, preMaskScale);

            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(
                p0, exp32, static_cast<uint32_t>(NUMBER_ZERO), preMaskScale);
            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(
                p1, exp32, static_cast<uint32_t>(NUMBER_TWO_FIVE_FOUR), preMaskScale);
            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(
                p2, man32, static_cast<uint32_t>(NUMBER_ZERO), preMaskScale);
            AscendC::MicroAPI::MaskAnd(p0, p0, p1, preMaskScale);
            AscendC::MicroAPI::MaskAnd(p0, p0, p2, preMaskScale);

            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(
                p1, exp32, static_cast<uint32_t>(NUMBER_ZERO), preMaskScale);
            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(
                p2, man32, static_cast<uint32_t>(NUMBER_HALF), preMaskScale);
            AscendC::MicroAPI::MaskAnd(p1, p1, p2, preMaskScale);
            AscendC::MicroAPI::MaskOr(p0, p0, p1, preMaskScale);

            AscendC::MicroAPI::Adds(expAddOne32, exp32, static_cast<uint32_t>(1), preMaskScale);
            AscendC::MicroAPI::Select(extractExp, expAddOne32, exp32, p0);
            AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            AscendC::MicroAPI::Pack<uint16_t, uint32_t,
                AscendC::MicroAPI::HighLowPart::LOWEST>(expOut, extractExp);

            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, expOut, vlForFloat32Number / DIGIT_TWO, maskHalf);

            AscendC::MicroAPI::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
            AscendC::MicroAPI::Sub(halfScale, scaleBias, extractExp, preMaskScale);
            AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
            AscendC::MicroAPI::Pack<uint16_t, uint32_t,
                AscendC::MicroAPI::HighLowPart::LOWEST>(recExpOut, halfScale);

            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                halfScaleLocalAddr, recExpOut, vlForFloat32Number, maskHalf);
        }
    }
}

// ============================================================
// ComputeData (FP4 path)
// Loads BF16, multiplies by halfScale, casts to FP4, stores with DIST_PACK4_B32.
// Reference: DynamicMxQuantTailAxis::ComputeData (bf16 branch)
// ============================================================
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void ComputeDataFP4(
    __ubuf__ bfloat16_t* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
    __ubuf__ int8_t* outLocalAddr,
    uint32_t totalCountInUB, uint16_t loopNum,
    uint32_t vlForHalfNumber, uint16_t elementAfterReduce,
    int64_t dstType)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::MaskReg dataMask1;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;

        static constexpr AscendC::MicroAPI::CastTrait castTrait = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};

        for (uint16_t i = 0; i < loopNum; i++) {
            dataMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);
            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, halfScaleLocalAddr, elementAfterReduce);

            // BF16 input: multiply directly, no FP16Convert needed
            AscendC::MicroAPI::Mul(vdExp0, vdExp0,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::MicroAPI::Mul(vdExp1, vdExp1,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);

            if (dstType == DST_TYPE_FP4_E2M1) {
                AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdFP4_0;
                AscendC::MicroAPI::RegTensor<fp4x2_e2m1_t> vdFP4_1;
                AscendC::MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdFP4_0, vdExp0, dataMask1);
                AscendC::MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdFP4_1, vdExp1, dataMask1);

                AscendC::MicroAPI::DataCopy<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_0,
                    OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_1,
                    OUT_ELE_NUM_ONE_BLK, dataMask1);
            } else {
                AscendC::MicroAPI::RegTensor<fp4x2_e1m2_t> vdFP4_0;
                AscendC::MicroAPI::RegTensor<fp4x2_e1m2_t> vdFP4_1;
                AscendC::MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait>(vdFP4_0, vdExp0, dataMask1);
                AscendC::MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait>(vdFP4_1, vdExp1, dataMask1);

                AscendC::MicroAPI::DataCopy<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_0,
                    OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdFP4_1,
                    OUT_ELE_NUM_ONE_BLK, dataMask1);
            }
        }
    }
}

// ============================================================
// ComputeData (FP8 path)
// BF16 -> Mul(halfScale) -> Cast to FP32 (ZERO/ONE layout) -> Cast to FP8 (4-layout) -> Add -> Store
// Reference: DynamicMxQuantTailAxisFP8::ComputeData
// ============================================================
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void ComputeDataFP8(
    __ubuf__ bfloat16_t* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
    __ubuf__ int8_t* outLocalAddr,
    uint32_t totalCountInUB, uint16_t loopNum,
    uint32_t vlForHalfNumber, uint16_t elementAfterReduce,
    int64_t dstType)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::MaskReg dataMask1;
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1;

        static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to80Rint = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to81Rint = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to82Rint = {
            AscendC::MicroAPI::RegLayout::TWO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to83Rint = {
            AscendC::MicroAPI::RegLayout::THREE, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

        AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;

        AscendC::MicroAPI::MaskReg dataMask3 =
            AscendC::MicroAPI::CreateMask<float>();
        AscendC::MicroAPI::MaskReg dataMask5;

        for (uint16_t i = 0; i < loopNum; i++) {
            dataMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(totalCountInUB);
            AscendC::MicroAPI::DataCopy<
                bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, halfScaleLocalAddr, elementAfterReduce);

            AscendC::MicroAPI::Mul(vdExp0, vdExp0,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::MicroAPI::Mul(vdExp1, vdExp1,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);

            // BF16 -> FP32 (split into zero/one halves)
            AscendC::MicroAPI::MaskReg maskAll =
                AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp0FP32Zero, vdExp0, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp0FP32One, vdExp0, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(vdExp1FP32Zero, vdExp1, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(vdExp1FP32One, vdExp1, maskAll);

            if (dstType == DST_TYPE_FP8_E4M3FN) {
                AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos0;
                AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos1;
                AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos2;
                AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> fp8Pos3;
                dataMask5 = AscendC::MicroAPI::CreateMask<fp8_e4m3fn_t>();

                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to80Rint>(fp8Pos0, vdExp0FP32Zero, dataMask3);
                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to82Rint>(fp8Pos2, vdExp0FP32One, dataMask3);
                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to81Rint>(fp8Pos1, vdExp1FP32Zero, dataMask3);
                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTrait32to83Rint>(fp8Pos3, vdExp1FP32One, dataMask3);

                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos2, dataMask5);
                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos1, dataMask5);
                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos3, dataMask5);

                AscendC::MicroAPI::DataCopy<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)fp8Pos0,
                    OUT_ALL, dataMask5);
            } else {
                AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos0;
                AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos1;
                AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos2;
                AscendC::MicroAPI::RegTensor<fp8_e5m2_t> fp8Pos3;
                dataMask5 = AscendC::MicroAPI::CreateMask<fp8_e5m2_t>();

                AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to80Rint>(fp8Pos0, vdExp0FP32Zero, dataMask3);
                AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to82Rint>(fp8Pos2, vdExp0FP32One, dataMask3);
                AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to81Rint>(fp8Pos1, vdExp1FP32Zero, dataMask3);
                AscendC::MicroAPI::Cast<fp8_e5m2_t, float, castTrait32to83Rint>(fp8Pos3, vdExp1FP32One, dataMask3);

                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos2, dataMask5);
                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos1, dataMask5);
                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos0,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)fp8Pos3, dataMask5);

                AscendC::MicroAPI::DataCopy<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)fp8Pos0,
                    OUT_ALL, dataMask5);
            }
        }
    }
}

// ============================================================
// DeletePadData
// Removes padding from quantized output when tail block is not aligned.
// Reference: DynamicMxQuantTailAxis::DeletePadData
// ============================================================
__aicore__ inline void DeletePadData(
    __ubuf__ int8_t* outLocalAddr, __ubuf__ int8_t* outBufferLocalAddr,
    uint16_t loopNum, uint32_t inputUpdateStride, uint32_t outputUpdateStride)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::UnalignReg uIn;
        AscendC::MicroAPI::UnalignReg uOut;
        AscendC::MicroAPI::RegTensor<int8_t> inputRegTensor;
        for (uint16_t i = 0; i < loopNum; i++) {
            AscendC::MicroAPI::DataCopyUnAlignPre(uIn, outBufferLocalAddr);
            AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                inputRegTensor, uIn, outBufferLocalAddr, inputUpdateStride);
            AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                outLocalAddr, inputRegTensor, uOut, outputUpdateStride);
            AscendC::MicroAPI::DataCopyUnAlignPost(outLocalAddr, uOut, 0);
        }
    }
}

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_COMPUTE_H
