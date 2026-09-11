/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

template <typename T0, typename T1, typename T2, bool hasRoundScale = false, bool hasClampValue = false,
          bool hasOutput = false, bool hasTopkWeight = false>
__simd_vf__ inline void VFProcessSwigluGroupQuantVf(__ubuf__ T0* yLocalAddr, __ubuf__ T1* yOriginLocalAddr,
                                                    __ubuf__ T2* scaleLocalAddr, __ubuf__ T1* x0LocalAddr,
                                                    __ubuf__ T1* x1LocalAddr, __ubuf__ float* topkWeightLocalAddr,
                                                    float clampValue, const uint16_t curRowNum, uint32_t curColNumAlign,
                                                    uint32_t dstCurColNumAlign, uint32_t scaleColNum,
                                                    uint16_t loopCountFoldTwo, uint32_t maxValueInt, float fp8Max)
{
    RegTensor<float> weight;
    RegTensor<float> one;
    RegTensor<uint32_t> oneUint32;
    RegTensor<float> zero;
    RegTensor<uint32_t> zeroUint32;
    RegTensor<float> xLeft;
    RegTensor<float> xRight;
    RegTensor<float> x0Left;
    RegTensor<float> x0Right;
    RegTensor<float> x1Left;
    RegTensor<float> x1Right;
    RegTensor<float> xAbsLeft;
    RegTensor<float> xAbsRight;
    RegTensor<float> tmp;
    RegTensor<uint32_t> tmp0;
    RegTensor<uint32_t> tmp1;
    RegTensor<uint32_t> tmp2;
    RegTensor<uint32_t> tmp3;
    RegTensor<int32_t> tmp4;
    RegTensor<float> scale;
    RegTensor<float> clampScale;
    RegTensor<float> invScale;
    RegTensor<float> dupInvScale;
    RegTensor<float> scale0;
    RegTensor<float> scale1;
    RegTensor<uint32_t> scale2;
    RegTensor<uint32_t> scale3;
    RegTensor<int32_t> scale4;
    RegTensor<int32_t> scale5;
    RegTensor<uint32_t> coeff;
    RegTensor<float> invCoeff;
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    MaskReg compareLeft;
    MaskReg compareRight;
    MaskReg compareMask0;
    Duplicate(zero, 0.0f, pregMain);
    Duplicate(zeroUint32, static_cast<uint32_t>(0), pregMain);
    Duplicate(one, 1.0f, pregMain);
    Duplicate(oneUint32, static_cast<uint32_t>(1), pregMain);
    Duplicate(coeff, maxValueInt, pregMerge);
    Duplicate(invCoeff, fp8Max, pregMerge);
    Duplicate(tmp0, FAST_LOG_AND_VALUE1, pregMerge);
    Duplicate(tmp1, FAST_LOG_AND_VALUE2, pregMerge);
    Duplicate(tmp3, static_cast<uint32_t>(127), pregMerge);
    Duplicate(tmp4, static_cast<int32_t>(127), pregMerge);
    for (uint16_t i = 0; i < curRowNum; i++) {
        if constexpr (hasTopkWeight) {
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(weight, topkWeightLocalAddr + i);
        }
        for (uint16_t j = 0; j < loopCountFoldTwo; j++) {
            LoadInputData<T1>(x0Left, x0LocalAddr, pregMain, 2 * j * VL_FP32 + i * curColNumAlign);
            LoadInputData<T1>(x0Right, x0LocalAddr, pregMain, (2 * j + 1) * VL_FP32 + i * curColNumAlign);
            LoadInputData<T1>(x1Left, x1LocalAddr, pregMain, 2 * j * VL_FP32 + i * curColNumAlign);
            LoadInputData<T1>(x1Right, x1LocalAddr, pregMain, (2 * j + 1) * VL_FP32 + i * curColNumAlign);
            if constexpr (hasClampValue) {
                Mins(x0Left, x0Left, clampValue, pregMain);
                Mins(x0Right, x0Right, clampValue, pregMain);
                Maxs(x1Left, x1Left, -clampValue, pregMain);
                Mins(x1Left, x1Left, clampValue, pregMain);
                Maxs(x1Right, x1Right, -clampValue, pregMain);
                Mins(x1Right, x1Right, clampValue, pregMain);
            }
            VFSwiGlu(xLeft, x0Left, x1Left, one, tmp, pregMain);
            VFSwiGlu(xRight, x0Right, x1Right, one, tmp, pregMain);
            if constexpr (hasTopkWeight) {
                Mul(xLeft, xLeft, weight, pregMain);
            }
            Add(xLeft, xLeft, zero, pregMain);
            if constexpr (hasTopkWeight) {
                Mul(xRight, xRight, weight, pregMain);
            }
            Add(xRight, xRight, zero, pregMain);
            if constexpr (hasOutput) {
                StoreOutputData<T1>(yOriginLocalAddr, xLeft, pregMain, 2 * j * VL_FP32 + i * curColNumAlign);
                StoreOutputData<T1>(yOriginLocalAddr, xRight, pregMain, (2 * j + 1) * VL_FP32 + i * curColNumAlign);
            }
            Muls(xAbsLeft, xLeft, 0.0f, pregMain);
            Compare<float, CMPMODE::NE>(compareLeft, xAbsLeft, xAbsLeft, pregMain);
            Not(compareLeft, compareLeft, pregMain);
            Abs(xAbsLeft, xLeft, compareLeft);
            Reduce<ReduceType::MAX>(scale0, xAbsLeft, pregMain);

            Muls(xAbsRight, xRight, 0.0f, pregMain);
            Compare<float, CMPMODE::NE>(compareRight, xAbsRight, xAbsRight, pregMain);
            Not(compareRight, compareRight, pregMain);
            Abs(xAbsRight, xRight, compareRight);
            Reduce<ReduceType::MAX>(scale1, xAbsRight, pregMain);
            Max(scale, scale0, scale1, pregMerge);
            Maxs(clampScale, scale, 0.0001f, pregMerge); // amax

            Mul(scale, clampScale, (RegTensor<float>&)coeff, pregMerge);
            if constexpr (!hasRoundScale) {
                Div(invScale, invCoeff, clampScale, pregMerge);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                    (__ubuf__ float*)scaleLocalAddr + j + i * scaleColNum, scale, pregMerge); // copy out scale
            } else {
                // bits == (RegTensor<uint32_t>&)scale
                ShiftRights(scale2, (RegTensor<uint32_t>&)scale, static_cast<int16_t>(FAST_LOG_SHIFT_BITS), pregMerge);
                And(scale2, scale2, tmp0, pregMerge);                      // exp
                And(scale3, (RegTensor<uint32_t>&)scale, tmp1, pregMerge); // man_bits
                Compare<uint32_t, AscendC::CMPMODE::NE>(compareMask0, scale3, zeroUint32, pregMerge);
                Select(tmp2, oneUint32, zeroUint32, compareMask0); // man_bits != 0
                Sub(scale3, scale2, tmp3, pregMerge);              // exp - 127
                // exp_scale-uint32 = exp - 127 + (man_bits != 0)
                Add((RegTensor<uint32_t>&)scale4, scale3, tmp2, pregMerge);

                Adds(scale5, scale4, 127, pregMerge); // sf_uint32
                ShiftLefts((RegTensor<int32_t>&)scale, scale5, static_cast<int16_t>(23), pregMerge);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                    (__ubuf__ float*)scaleLocalAddr + j + i * scaleColNum, scale, pregMerge); // copy out scale

                Sub(scale5, tmp4, scale4, pregMerge); // 127 - exp_scale
                // ((127 - exp_scale) << 23).view(float32)
                ShiftLefts((RegTensor<int32_t>&)invScale, scale5, static_cast<int16_t>(23), pregMerge);
            }
            Duplicate(dupInvScale, invScale, pregMain);

            Mul(x0Left, xLeft, dupInvScale, pregMain);
            Muls(x1Left, x0Left, 0.0f, pregMain);
            Compare<float, CMPMODE::NE>(compareLeft, x1Left, x1Left, pregMain);
            Select(xLeft, xLeft, x0Left, compareLeft);
            Mul(x0Right, xRight, dupInvScale, pregMain);
            Muls(x1Right, x0Right, 0.0f, pregMain);
            Compare<float, CMPMODE::NE>(compareRight, x1Right, x1Right, pregMain);
            Select(xRight, xRight, x0Right, compareRight);
            StoreOutputData<T0>(yLocalAddr, xLeft, pregMain, 2 * j * VL_FP32 + i * dstCurColNumAlign);
            StoreOutputData<T0>(yLocalAddr, xRight, pregMain, (2 * j + 1) * VL_FP32 + i * dstCurColNumAlign);
        }
    }
}

template <typename T0, typename T1, typename T2, bool hasRoundScale = false, bool hasClampValue = false,
          bool hasOutput = false, bool hasTopkWeight = false>
__aicore__ inline void VFProcessSwigluGroupQuant(const LocalTensor<T0>& yLocal, const LocalTensor<T1>& yOriginLocal,
                                                 const LocalTensor<T2>& scaleLocal, const LocalTensor<T1>& x0Local,
                                                 const LocalTensor<T1>& x1Local,
                                                 const LocalTensor<float>& topkWeightLocal, float clampValue,
                                                 const uint16_t curRowNum, const uint32_t curColNum)
{
    __ubuf__ T0* yLocalAddr = (__ubuf__ T0*)yLocal.GetPhyAddr();
    __ubuf__ T1* yOriginLocalAddr = hasOutput ? (__ubuf__ T1*)yOriginLocal.GetPhyAddr() : nullptr;
    __ubuf__ T2* scaleLocalAddr = (__ubuf__ T2*)scaleLocal.GetPhyAddr();
    __ubuf__ T1* x0LocalAddr = (__ubuf__ T1*)x0Local.GetPhyAddr();
    __ubuf__ T1* x1LocalAddr = (__ubuf__ T1*)x1Local.GetPhyAddr();
    __ubuf__ float* topkWeightLocalAddr = hasTopkWeight ? (__ubuf__ float*)topkWeightLocal.GetPhyAddr() : nullptr;

    uint32_t maxValueInt = 0;
    float fp8Max = 0.0f;
    if constexpr (IsSameType<T0, fp8_e5m2_t>::value) {
        maxValueInt = INV_FP8_E5M2_MAX_VALUE;
        fp8Max = FP8_E5M2_MAX_VALUE;
    } else if constexpr (IsSameType<T0, fp8_e4m3fn_t>::value) {
        maxValueInt = INV_FP8_E4M3_MAX_VALUE;
        fp8Max = FP8_E4M3FN_MAX_VALUE;
    }

    uint16_t loopCount = CeilDiv(curColNum, VL_FP32);
    uint32_t curColNumAlign = RoundUp<T1>(curColNum);
    uint32_t dstCurColNumAlign = RoundUp<T0>(curColNum);
    uint32_t scaleColNum = CeilDiv(curColNum, PER_BLOCK_FP16);
    uint16_t loopCountFoldTwo = loopCount / 2;
    AscendC::VF_CALL<VFProcessSwigluGroupQuantVf<T0, T1, T2, hasRoundScale, hasClampValue, hasOutput, hasTopkWeight>>(
        yLocalAddr, yOriginLocalAddr, scaleLocalAddr, x0LocalAddr, x1LocalAddr, topkWeightLocalAddr, clampValue,
        curRowNum, curColNumAlign, dstCurColNumAlign, scaleColNum, loopCountFoldTwo, maxValueInt, fp8Max);
}

template <typename T0, typename T1, typename T2>
__aicore__ inline void SwigluGroupQuantDispatcher(const LocalTensor<T0>& yLocal, const LocalTensor<T1>& yOriginLocal,
                                                  const LocalTensor<T2>& scaleLocal, const LocalTensor<T1>& x0Local,
                                                  const LocalTensor<T1>& x1Local,
                                                  const LocalTensor<float>& topkWeightLocal, float clampValue,
                                                  const uint16_t curRowNum, const uint32_t curColNum, int32_t maskBit)
{
    if (maskBit == 0b000) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, false, false, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b001) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, false, false, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b010) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, true, false, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b011) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, true, false, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b100) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, false, false, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b101) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, false, false, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b110) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, true, false, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b111) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, true, false, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    }
}

template <typename T0, typename T1, typename T2>
__aicore__ inline void SwigluGroupQuantDispatcherYOrigin(
    const LocalTensor<T0>& yLocal, const LocalTensor<T1>& yOriginLocal, const LocalTensor<T2>& scaleLocal,
    const LocalTensor<T1>& x0Local, const LocalTensor<T1>& x1Local, const LocalTensor<float>& topkWeightLocal,
    float clampValue, const uint16_t curRowNum, const uint32_t curColNum, int32_t maskBit)
{
    if (maskBit == 0b000) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, false, true, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b001) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, false, true, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b010) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, true, true, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b011) {
        VFProcessSwigluGroupQuant<T0, T1, T2, false, true, true, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b100) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, false, true, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b101) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, false, true, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b110) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, true, true, false>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    } else if (maskBit == 0b111) {
        VFProcessSwigluGroupQuant<T0, T1, T2, true, true, true, true>(
            yLocal, yOriginLocal, scaleLocal, x0Local, x1Local, topkWeightLocal, clampValue, curRowNum, curColNum);
    }
}
