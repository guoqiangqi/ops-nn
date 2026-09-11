/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexSmallVf(__ubuf__ T* yLocalAddr, __ubuf__ T* xLocalAddr, uint16_t curColNum,
                                                   uint16_t vlLen, uint16_t loopCount)
{
    RegTensor<T> x;
    RegTensor<T> sum;
    MaskReg pregMain = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(sum, static_cast<T>(0), pregMain);
    uint32_t sreg = curColNum;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = UpdateMask<T>(sreg);
        LoadAlign(x, xLocalAddr + i * vlLen);
        Adds(x, x, static_cast<T>(0), pregLoop);
        Add(sum, sum, x, pregMain);
    }
    Reduce<ReduceType::SUM>(sum, sum, pregMain);
    if (withUbReduce) {
        RegTensor<T> origin;
        LoadAlign(origin, yLocalAddr);
        Add(sum, sum, origin, pregMerge);
    }
    StoreAlign(yLocalAddr, sum, pregMerge);
}

template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexLargeVf(__ubuf__ T* yLocalAddr, __ubuf__ T* xLocalAddr, uint16_t vlLen,
                                                   uint16_t fourLoopCount, uint16_t tailLoopNum, uint32_t tailReminder)
{
    RegTensor<T> x0;
    RegTensor<T> x1;
    RegTensor<T> x2;
    RegTensor<T> x3;
    RegTensor<T> sum0;
    RegTensor<T> sum1;
    RegTensor<T> sum2;
    RegTensor<T> sum3;
    MaskReg pregMain = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(sum0, static_cast<T>(0), pregMain);
    Duplicate(sum1, static_cast<T>(0), pregMain);
    Duplicate(sum2, static_cast<T>(0), pregMain);
    Duplicate(sum3, static_cast<T>(0), pregMain);
    MaskReg pregLoop;
    for (uint16_t i = 0; i < fourLoopCount; i++) {
        LoadAlign(x0, xLocalAddr + i * FOUR_UNFOLD * vlLen);
        Add(sum0, sum0, x0, pregMain);
        LoadAlign(x1, xLocalAddr + (i * FOUR_UNFOLD + 1) * vlLen);
        Add(sum1, sum1, x1, pregMain);
        LoadAlign(x2, xLocalAddr + (i * FOUR_UNFOLD + 2) * vlLen);
        Add(sum2, sum2, x2, pregMain);
        LoadAlign(x3, xLocalAddr + (i * FOUR_UNFOLD + 3) * vlLen);
        Add(sum3, sum3, x3, pregMain);
    }
    uint32_t sreg = tailReminder;
    for (uint16_t i = 0; i < tailLoopNum; i++) {
        pregLoop = UpdateMask<T>(sreg);
        LoadAlign(x0, xLocalAddr + (fourLoopCount * FOUR_UNFOLD + i) * vlLen);
        Adds(x0, x0, static_cast<T>(0), pregLoop);
        Add(sum0, sum0, x0, pregMain);
    }
    Add(sum0, sum0, sum1, pregMain);
    Add(sum2, sum2, sum3, pregMain);
    Add(sum0, sum0, sum2, pregMain);
    Reduce<ReduceType::SUM>(sum0, sum0, pregMain);
    if (withUbReduce) {
        RegTensor<T> origin;
        LoadAlign(origin, yLocalAddr);
        Add(sum0, sum0, origin, pregMerge);
    }
    StoreAlign(yLocalAddr, sum0, pregMerge);
}

template <typename T, bool withUbReduce = false>
__aicore__ inline void VFProcessGroupIndex(const LocalTensor<T>& yLocal, const LocalTensor<T>& xLocal,
                                           uint16_t curColNum)
{
    __ubuf__ T* yLocalAddr = (__ubuf__ T*)yLocal.GetPhyAddr();
    __ubuf__ T* xLocalAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    uint16_t vlLen = REPEAT_SIZE / sizeof(T);
    uint16_t loopCount = CeilDiv(curColNum, vlLen);
    uint16_t fourVecLen = vlLen * FOUR_UNFOLD;
    uint16_t fourLoopCount = curColNum / fourVecLen;
    uint16_t tailLoopNum = loopCount - fourLoopCount * FOUR_UNFOLD;
    uint32_t tailReminder = curColNum - static_cast<uint32_t>(fourLoopCount) * fourVecLen;
    if (fourLoopCount == 0) {
        AscendC::VF_CALL<VFProcessGroupIndexSmallVf<T, withUbReduce>>(yLocalAddr, xLocalAddr, curColNum, vlLen,
                                                                      loopCount);
    } else {
        AscendC::VF_CALL<VFProcessGroupIndexLargeVf<T, withUbReduce>>(yLocalAddr, xLocalAddr, vlLen, fourLoopCount,
                                                                      tailLoopNum, tailReminder);
    }
}

template <typename T0, typename T1, bool hasClampLimit = false, bool hasOutput = false, bool hasWeight = false>
__simd_vf__ inline void VFProcessSwigluMxFp8InvScaleVf(__ubuf__ T0* yOriginLocalAddr, __ubuf__ float* yLocalAddr,
                                                       __ubuf__ uint8_t* scaleLocalAddr,
                                                       __ubuf__ float* invScaleLocalAddr, __ubuf__ T0* x0LocalAddr,
                                                       __ubuf__ T0* x1LocalAddr, __ubuf__ float* weightLocalAddr,
                                                       float clampLimit, const uint16_t curRowNum, uint16_t loopCount,
                                                       uint32_t curColNumAlignT, uint32_t curColNumAlignFloat,
                                                       uint32_t invScaleColNumAlign, uint16_t vlLen,
                                                       uint32_t maxValueInt)
{
    RegTensor<float> weight;
    RegTensor<float> one;
    RegTensor<uint32_t> oneUint32;
    RegTensor<float> zero;
    RegTensor<uint32_t> zeroUint32;
    RegTensor<T0> x0;
    RegTensor<T0> x1;
    RegTensor<float> x0Layout0;
    RegTensor<float> x0Layout1;
    RegTensor<float> x1Layout0;
    RegTensor<float> x1Layout1;
    RegTensor<float> yLayout0; // 奇偶交错 偶数部分
    RegTensor<float> yLayout1; // 奇偶交错 奇数部分
    RegTensor<float> y0;       // 还原交错逻辑 高64位
    RegTensor<float> y1;       // 还原交错逻辑 低64位
    RegTensor<float> yMax0;
    RegTensor<float> yMax1;
    RegTensor<float> yMax1Layout0;
    RegTensor<float> yMax1Layout1;
    RegTensor<float> scale;
    RegTensor<float> clampScale;
    RegTensor<float> invScale;
    RegTensor<float> invScale0;
    RegTensor<float> invScale1;
    RegTensor<float> dupInvScale;
    RegTensor<float> scale0;
    RegTensor<float> scale1;
    RegTensor<uint32_t> scale2;
    RegTensor<uint32_t> scale3;
    RegTensor<int32_t> scale4;
    RegTensor<int32_t> scale5;
    RegTensor<uint8_t> scale6;
    RegTensor<uint16_t> scale7;
    RegTensor<uint32_t> coeff;
    RegTensor<float> tmp;
    RegTensor<uint32_t> tmp0;
    RegTensor<uint32_t> tmp1;
    RegTensor<uint32_t> tmp2;
    RegTensor<uint32_t> tmp3;
    RegTensor<int32_t> tmp4;
    RegTensor<uint8_t> tmp5;
    UnalignRegForStore uReg;
    uint32_t sreg = (REPEAT_SIZE / sizeof(T0)) / 32;
    uint32_t sreg1 = 4 * (REPEAT_SIZE / sizeof(T0)) / 32;
    MaskReg pregMain0 = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMain1 = CreateMask<T0, MaskPattern::ALL>();
    MaskReg pregMerge = UpdateMask<float>(sreg);
    MaskReg pregMerge1 = UpdateMask<float>(sreg1);
    MaskReg compareMask0;
    Duplicate(one, 1.0f, pregMain0);
    Duplicate(zeroUint32, static_cast<uint32_t>(0), pregMain0);
    Duplicate(zero, 0.0f, pregMain0);
    Duplicate(oneUint32, static_cast<uint32_t>(1), pregMain0);
    Duplicate(coeff, maxValueInt, pregMain0);
    Duplicate(tmp0, FAST_LOG_AND_VALUE1, pregMerge);
    Duplicate(tmp1, FAST_LOG_AND_VALUE2, pregMerge);
    Duplicate(tmp3, static_cast<uint32_t>(127), pregMerge);
    Duplicate(tmp4, static_cast<int32_t>(127), pregMerge);
    for (uint16_t i = 0; i < curRowNum; i++) {
        if constexpr (hasWeight) {
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(weight, weightLocalAddr + i);
        }
        for (uint16_t j = 0; j < loopCount; j++) {
            LoadAlign(x0, x0LocalAddr + i * curColNumAlignT + j * vlLen);
            LoadAlign(x1, x1LocalAddr + i * curColNumAlignT + j * vlLen);
            Cast<float, T0, traitB16ToB32Layout0>(x0Layout0, x0, pregMain1);
            Cast<float, T0, traitB16ToB32Layout1>(x0Layout1, x0, pregMain1);
            Cast<float, T0, traitB16ToB32Layout0>(x1Layout0, x1, pregMain1);
            Cast<float, T0, traitB16ToB32Layout1>(x1Layout1, x1, pregMain1);

            if constexpr (hasClampLimit) {
                Mins(x0Layout0, x0Layout0, clampLimit, pregMain0);
                Mins(x0Layout1, x0Layout1, clampLimit, pregMain0);
                Maxs(x1Layout0, x1Layout0, -clampLimit, pregMain0);
                Mins(x1Layout0, x1Layout0, clampLimit, pregMain0);
                Maxs(x1Layout1, x1Layout1, -clampLimit, pregMain0);
                Mins(x1Layout1, x1Layout1, clampLimit, pregMain0);
            }
            VFSwiGlu(yLayout0, x0Layout0, x1Layout0, one, tmp, pregMain0);
            VFSwiGlu(yLayout1, x0Layout1, x1Layout1, one, tmp, pregMain0);
            if constexpr (hasWeight) {
                Mul(yLayout0, yLayout0, weight, pregMain0);
                Mul(yLayout1, yLayout1, weight, pregMain0);
            }
            Add(yLayout0, yLayout0, zero, pregMain0);
            Add(yLayout1, yLayout1, zero, pregMain0);
            // 合并奇偶位置
            Interleave(y0, y1, yLayout0, yLayout1);
            if constexpr (hasOutput) {
                StoreOutputData<T0>(yOriginLocalAddr, y0, pregMain0, 2 * j * VL_FP32 + i * curColNumAlignT);
                StoreOutputData<T0>(yOriginLocalAddr, y1, pregMain0, (2 * j + 1) * VL_FP32 + i * curColNumAlignT);
            }
            StoreOutputData<float>(yLocalAddr, y0, pregMain0, 2 * j * VL_FP32 + i * curColNumAlignFloat);
            StoreOutputData<float>(yLocalAddr, y1, pregMain0, (2 * j + 1) * VL_FP32 + i * curColNumAlignFloat);

            Abs(yLayout0, yLayout0, pregMain0);
            Abs(yLayout1, yLayout1, pregMain0);

            // fp32场景，32个数对应4个Block；先做一次Max，接着ReduceMaxWithBlock
            // 然后DeInterLeave并且Max，得到每4个Block的最大值
            Max(yMax0, yLayout0, yLayout1, pregMain0); // 4 --> 2
            ReduceDataBlock<ReduceType::MAX>(yMax1, yMax0, pregMain0);
            DeInterleave(yMax1Layout0, yMax1Layout1, yMax1, yMax1);

            Max(scale, yMax1Layout0, yMax1Layout1, pregMerge);

            Maxs(clampScale, scale, 0.0001f, pregMerge);                 // amax
            Mul(scale, clampScale, (RegTensor<float>&)coeff, pregMerge); // sf = amax / 448.0

            // 量化逻辑
            ShiftRights(scale2, (RegTensor<uint32_t>&)scale, static_cast<int16_t>(FAST_LOG_SHIFT_BITS), pregMerge);
            And(scale2, scale2, tmp0, pregMerge);                      // exp
            And(scale3, (RegTensor<uint32_t>&)scale, tmp1, pregMerge); // man_bits
            Compare<uint32_t, AscendC::CMPMODE::NE>(compareMask0, scale3, zeroUint32, pregMerge);
            Select(tmp2, oneUint32, zeroUint32, compareMask0); // man_bits != 0
            Sub(scale3, scale2, tmp3, pregMerge);              // exp - 127
            // exp_scale-uint32 = exp - 127 + (man_bits != 0)
            Add((RegTensor<uint32_t>&)scale4, scale3, tmp2, pregMerge);
            Adds(scale5, scale4, 127, pregMerge); // sf_uint32

            Cast<uint8_t, int32_t, castTraitU32toU8Even>(tmp5, scale5, pregMerge);
            Pack(scale7, (RegTensor<uint32_t>&)tmp5);
            Pack(scale6, scale7);
            StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(scaleLocalAddr, scale6, uReg, 4);

            Sub(scale5, tmp4, scale4, pregMerge); // 127 - exp_scale
            // ((127 - exp_scale) << 23).view(float32)
            ShiftLefts((RegTensor<int32_t>&)invScale, scale5, static_cast<int16_t>(23), pregMerge);
            Interleave(invScale0, invScale1, invScale, invScale);
            Interleave(invScale1, invScale, invScale0, invScale0);
            StoreOutputData<float>(invScaleLocalAddr, invScale1, pregMerge1, j * 16 + i * invScaleColNumAlign);
        }
        StoreUnAlignPost(scaleLocalAddr, uReg, 0);
    }
}

template <typename T0, typename T1, bool hasClampLimit = false, bool hasOutput = false, bool hasWeight = false>
__aicore__ inline void VFProcessSwigluMxFp8InvScale(
    const LocalTensor<T0>& yOriginLocal, const LocalTensor<float>& yLocal, const LocalTensor<uint8_t>& scaleLocal,
    const LocalTensor<float>& invScaleLocal, const LocalTensor<T0>& x0Local, const LocalTensor<T0>& x1Local,
    const LocalTensor<float>& weightLocal, float clampLimit, const uint16_t curRowNum, const uint32_t curColNum)
{
    __ubuf__ float* yLocalAddr = (__ubuf__ float*)yLocal.GetPhyAddr();
    __ubuf__ T0* yOriginLocalAddr = hasOutput ? (__ubuf__ T0*)yOriginLocal.GetPhyAddr() : nullptr;
    __ubuf__ uint8_t* scaleLocalAddr = (__ubuf__ uint8_t*)scaleLocal.GetPhyAddr();
    __ubuf__ float* invScaleLocalAddr = (__ubuf__ float*)invScaleLocal.GetPhyAddr();
    __ubuf__ T0* x0LocalAddr = (__ubuf__ T0*)x0Local.GetPhyAddr();
    __ubuf__ T0* x1LocalAddr = (__ubuf__ T0*)x1Local.GetPhyAddr();
    __ubuf__ float* weightLocalAddr = hasWeight ? (__ubuf__ float*)weightLocal.GetPhyAddr() : nullptr;
    uint32_t maxValueInt = 0;
    if constexpr (IsSameType<T1, fp8_e5m2_t>::value) {
        maxValueInt = INV_FP8_E5M2_MAX_VALUE;
    } else if constexpr (IsSameType<T1, fp8_e4m3fn_t>::value) {
        maxValueInt = INV_FP8_E4M3_MAX_VALUE;
    }
    uint16_t vlLen = REPEAT_SIZE / sizeof(T0);
    uint16_t loopCount = CeilDiv(curColNum, vlLen);
    uint32_t curColNumAlignT = RoundUp<T0>(curColNum);
    uint32_t curColNumAlignFloat = RoundUp<float>(curColNum);
    uint32_t invScaleColNumAlign = RoundUp<float>(curColNumAlignT / 8);
    AscendC::VF_CALL<VFProcessSwigluMxFp8InvScaleVf<T0, T1, hasClampLimit, hasOutput, hasWeight>>(
        yOriginLocalAddr, yLocalAddr, scaleLocalAddr, invScaleLocalAddr, x0LocalAddr, x1LocalAddr, weightLocalAddr,
        clampLimit, curRowNum, loopCount, curColNumAlignT, curColNumAlignFloat, invScaleColNumAlign, vlLen,
        maxValueInt);
}

template <typename T>
__simd_vf__ inline void VFProcessSwigluMxFp8QuantVf(__ubuf__ T* yQuantLocalAddr, __ubuf__ float* yLocalAddr,
                                                    __ubuf__ float* scaleLocalAddr, const uint16_t curRowNum,
                                                    uint16_t loopCount, uint32_t curColNumAlign,
                                                    uint32_t dstCurColNumAlign, uint32_t invScaleColNumAlign)
{
    RegTensor<float> y;
    RegTensor<float> invScale;
    RegTensor<float> dupInvScale;
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t i = 0; i < curRowNum; i++) {
        for (uint16_t j = 0; j < loopCount; j++) {
            LoadInputData<float>(y, yLocalAddr, pregMain, i * curColNumAlign + j * VL_FP32);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_E2B_B32>(invScale,
                                                                   scaleLocalAddr + j * 8 + i * invScaleColNumAlign);
            Mul(y, y, invScale, pregMain);
            StoreOutputData<T>(yQuantLocalAddr, y, pregMain, j * VL_FP32 + i * dstCurColNumAlign);
        }
    }
}

template <typename T>
__aicore__ inline void VFProcessSwigluMxFp8Quant(const LocalTensor<T>& yQuantLocal, const LocalTensor<float>& yLocal,
                                                 const LocalTensor<float>& invScaleLocal, const uint16_t curRowNum,
                                                 const uint32_t curColNum)
{
    __ubuf__ T* yQuantLocalAddr = (__ubuf__ T*)yQuantLocal.GetPhyAddr();
    __ubuf__ float* yLocalAddr = (__ubuf__ float*)yLocal.GetPhyAddr();
    __ubuf__ float* scaleLocalAddr = (__ubuf__ float*)invScaleLocal.GetPhyAddr();

    uint16_t loopCount = CeilDiv(curColNum, VL_FP32);
    uint32_t curColNumAlign = RoundUp<float>(curColNum);
    uint32_t dstCurColNumAlign = RoundUp<T>(curColNum);
    uint32_t invScaleColNumAlign = RoundUp<float>(CeilDiv(curColNum, 8));
    AscendC::VF_CALL<VFProcessSwigluMxFp8QuantVf<T>>(yQuantLocalAddr, yLocalAddr, scaleLocalAddr, curRowNum, loopCount,
                                                     curColNumAlign, dstCurColNumAlign, invScaleColNumAlign);
}
