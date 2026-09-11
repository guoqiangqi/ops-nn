/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

template <typename T>
__simd_vf__ inline void VFComputeMaxExpMXFP4Vf(__ubuf__ T* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t scaleNum,
                                               uint32_t onceXNum, uint32_t totalCountInUB, uint16_t loopNum)
{
    AscendC::Reg::RegTensor<T> vdExp0;
    AscendC::Reg::RegTensor<T> vdExp1;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;
    AscendC::Reg::RegTensor<uint16_t> vdExpExtract0;
    AscendC::Reg::RegTensor<uint16_t> vdExpExtract1;
    AscendC::Reg::RegTensor<uint16_t> vdExpSelect0;
    AscendC::Reg::RegTensor<uint16_t> vdExpSelect1;
    AscendC::Reg::RegTensor<uint16_t> expMaskBF16;
    AscendC::Reg::Duplicate(expMaskBF16, BF16_EMASK_AND_INF_VAL_MAXFP4);
    AscendC::Reg::RegTensor<uint16_t> invalidmaskfp16;
    AscendC::Reg::Duplicate(invalidmaskfp16, FP16_EMASK_AND_INF_VAL_MAXFP4);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg scaleMask1;
    AscendC::Reg::MaskReg invalidDataMask0;
    AscendC::Reg::MaskReg invalidDataMask1;
    AscendC::Reg::UnalignRegForStore u1;
    static constexpr AscendC::Reg::CastTrait castTraitHalf2Bf16 = {
        AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        RoundMode::CAST_TRUNC};

    for (uint16_t i = 0; i < loopNum; i++) {
        scaleMask1 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, onceXNum);

        if constexpr (IsSameType<T, half>::value) {
            AscendC::Reg::And(vdExpSelect0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, invalidmaskfp16, scaleMask1);
            AscendC::Reg::And(vdExpSelect1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, invalidmaskfp16, scaleMask1);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidmaskfp16, scaleMask1);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidmaskfp16, scaleMask1);
            AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, scaleMask1);
            AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, scaleMask1);
            AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, scaleMask1);
            AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, scaleMask1);
            AscendC::Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
            AscendC::Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
        } else {
            AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
            AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
        }

        AscendC::Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
        AscendC::Reg::ReduceDataBlock<ReduceType::MAX>(vdMaxExp, vdMaxExp, scaleMask1);

        AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(maxExpAddr, vdMaxExp, u1,
                                                                                          scaleNum);
    }
    AscendC::Reg::StoreUnAlignPost(maxExpAddr, u1, 0);
}

template <typename T>
__aicore__ inline void VFComputeMaxExpMXFP4(const LocalTensor<T>& srcLocal, const LocalTensor<uint16_t>& maxExpLocal,
                                            uint16_t curRowNum, uint32_t curColNum)
{
    __ubuf__ T* srcAddr = (__ubuf__ T*)srcLocal.GetPhyAddr();
    __ubuf__ uint16_t* maxExpAddr = (__ubuf__ uint16_t*)maxExpLocal.GetPhyAddr();
    uint32_t vlForB16 = REPEAT_SIZE / sizeof(T);
    uint32_t scaleNum = REPEAT_SIZE / BLOCK_SIZE;
    uint32_t onceXNum = vlForB16 * DIGIT_TWO;
    uint32_t curColNumAlign = RoundUp<T>(curColNum);
    uint32_t totalCountInUB = static_cast<uint32_t>(curRowNum) * curColNumAlign;
    uint16_t loopNum = CeilDiv(totalCountInUB, onceXNum);
    AscendC::VF_CALL<VFComputeMaxExpMXFP4Vf<T>>(srcAddr, maxExpAddr, scaleNum, onceXNum, totalCountInUB, loopNum);
}

__simd_vf__ inline void VFComputeScaleMXFP4Vf(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
                                              __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
                                              uint16_t loopNumScale, uint16_t f4Emax)
{
    constexpr uint16_t onceNum = REPEAT_SIZE / sizeof(uint16_t); // 128 scales per loop
    constexpr uint16_t onceNumMxScale = 64;                      // e8m0 store stride (uint16 words)
    AscendC::Reg::RegTensor<uint16_t> expMask;
    AscendC::Reg::Duplicate(expMask, BF16_EMASK_AND_INF_VAL_MAXFP4);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;

    AscendC::Reg::MaskReg cmpResult;
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg preMaskScale;
    AscendC::Reg::RegTensor<uint16_t> maxExpValue;
    AscendC::Reg::Duplicate(maxExpValue, f4Emax);
    AscendC::Reg::RegTensor<uint16_t> sharedExp;
    AscendC::Reg::RegTensor<uint16_t> scaleValue;
    AscendC::Reg::RegTensor<uint16_t> scaleBias;
    AscendC::Reg::Duplicate(scaleBias, BF16_EXP_INVSUB_MAXFP4);
    AscendC::Reg::RegTensor<uint16_t> halfScale;
    AscendC::Reg::RegTensor<uint16_t> fp8NanRegTensor;
    AscendC::Reg::Duplicate(fp8NanRegTensor, FP8_E8M0_NAN_VAL);
    AscendC::Reg::RegTensor<uint16_t> zeroRegTensor;
    AscendC::Reg::Duplicate(zeroRegTensor, 0);
    AscendC::Reg::RegTensor<uint16_t> nanRegTensor;
    AscendC::Reg::Duplicate(nanRegTensor, BF16_NAN_VAL_MAXFP4);
    AscendC::Reg::MaskReg invalidDataMask;
    AscendC::Reg::MaskReg specialDataMask;
    AscendC::Reg::RegTensor<uint16_t> specialExpRegTensor;
    AscendC::Reg::Duplicate(specialExpRegTensor, FP8_E8M0_SPECIAL_MIN);
    uint32_t sreg = totalScaleInUB;
    for (uint16_t i = 0; i < loopNumScale; i++) {
        preMaskScale = AscendC::Reg::UpdateMask<uint16_t>(sreg);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, maxExpAddr, onceNum);
        AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
        AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
        AscendC::Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

        AscendC::Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

        AscendC::Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
        AscendC::Reg::ShiftRights(scaleValue, sharedExp, BF16_EXP_SHR_BITS_MAXFP4, preMaskScale);

        AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
        AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, scaleValue, onceNumMxScale,
                                                                         preMaskScale);

        AscendC::Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
        AscendC::Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
        AscendC::Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(halfScaleLocalAddr, halfScale,
                                                                                        onceNum, preMaskScale);
    }
}

__aicore__ inline void VFComputeScaleMXFP4(const LocalTensor<uint16_t>& maxExpLocal,
                                           const LocalTensor<uint16_t>& mxScaleLocal,
                                           const LocalTensor<uint16_t>& halfScaleLocal, uint16_t curRowNum,
                                           uint32_t curColNum, uint16_t f4Emax)
{
    __ubuf__ uint16_t* mxScaleLocalAddr = (__ubuf__ uint16_t*)mxScaleLocal.GetPhyAddr();
    __ubuf__ uint16_t* maxExpAddr = (__ubuf__ uint16_t*)maxExpLocal.GetPhyAddr();
    __ubuf__ uint16_t* halfScaleLocalAddr = (__ubuf__ uint16_t*)halfScaleLocal.GetPhyAddr();
    uint32_t scaleColAlign = RoundUp<uint16_t>(CeilDiv(curColNum, MX_BLOCK_SIZE_MXFP4));
    uint32_t totalScaleInUB = curRowNum * scaleColAlign;
    constexpr uint16_t onceNum = REPEAT_SIZE / sizeof(uint16_t); // 128 scales per loop
    uint16_t loopNumScale = CeilDiv(totalScaleInUB, static_cast<uint32_t>(onceNum));
    AscendC::VF_CALL<VFComputeScaleMXFP4Vf>(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB,
                                            loopNumScale, f4Emax);
}

template <typename T, typename U>
__simd_vf__ inline void VFComputeDataMXFP4Vf(__ubuf__ T* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                             __ubuf__ int8_t* outLocalAddr, uint32_t numUbBlocksPerVReg,
                                             uint32_t onceXNum, uint32_t totalCountInUB, uint16_t loopNum)
{
    AscendC::Reg::MaskReg dataMask1;
    AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
    AscendC::Reg::RegTensor<T> vdExp0;
    AscendC::Reg::RegTensor<T> vdExp1;

    AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;

    AscendC::Reg::RegTensor<U> vdExp0FP4;
    AscendC::Reg::RegTensor<U> vdExp1FP4;

    static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};
    static constexpr AscendC::Reg::CastTrait castTraitHalf2Bf16 = {
        AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_TRUNC};
    for (uint16_t i = 0; i < loopNum; i++) {
        dataMask1 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, onceXNum);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                      numUbBlocksPerVReg);

        if constexpr (IsSameType<T, half>::value) {
            FP16Convert<T, U>(vdExp0, vdExp0, dataMask1);
            FP16Convert<T, U>(vdExp1, vdExp1, dataMask1);
            AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, dataMask1);
            AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, dataMask1);
            AscendC::Reg::Mul(vdExp0BF16, vdExp0BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1BF16, vdExp1BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
            AscendC::Reg::Cast<U, bfloat16_t, castTrait>(vdExp0FP4, vdExp0BF16, dataMask1);
            AscendC::Reg::Cast<U, bfloat16_t, castTrait>(vdExp1FP4, vdExp1BF16, dataMask1);
        } else {
            AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            AscendC::Reg::Cast<U, T, castTrait>(vdExp0FP4, vdExp0, dataMask1);
            AscendC::Reg::Cast<U, T, castTrait>(vdExp1FP4, vdExp1, dataMask1);
        }

        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK_MAXFP4, dataMask1);
        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK_MAXFP4, dataMask1);
    }
}

template <typename T, typename U>
__aicore__ inline void VFComputeDataMXFP4(const LocalTensor<T>& srcLocal, const LocalTensor<uint16_t>& halfScaleLocal,
                                          const LocalTensor<int8_t>& outLocal, uint16_t curRowNum, uint32_t curColNum)
{
    __ubuf__ T* srcAddr = (__ubuf__ T*)srcLocal.GetPhyAddr();
    __ubuf__ uint16_t* halfScaleLocalAddr = (__ubuf__ uint16_t*)halfScaleLocal.GetPhyAddr();
    __ubuf__ int8_t* outLocalAddr = (__ubuf__ int8_t*)outLocal.GetPhyAddr();
    uint32_t vlForB16 = REPEAT_SIZE / sizeof(uint16_t);
    uint32_t numUbBlocksPerVReg = REPEAT_SIZE / BLOCK_SIZE;
    uint32_t onceXNum = vlForB16 * DIGIT_TWO;
    uint32_t curColNumAlign = RoundUp<T>(curColNum);
    uint32_t totalCountInUB = static_cast<uint32_t>(curRowNum) * curColNumAlign;
    uint16_t loopNum = CeilDiv(totalCountInUB, onceXNum);
    AscendC::VF_CALL<VFComputeDataMXFP4Vf<T, U>>(srcAddr, halfScaleLocalAddr, outLocalAddr, numUbBlocksPerVReg,
                                                 onceXNum, totalCountInUB, loopNum);
}

// curColNum must be divisible by 128.
