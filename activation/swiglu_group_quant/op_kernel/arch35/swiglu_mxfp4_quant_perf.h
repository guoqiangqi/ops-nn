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
 * \file swiglu_mx_quant_perf.h
 * \brief
 */

#ifndef SWIGLU_MXFP4_QUANT_PERF_H
#define SWIGLU_MXFP4_QUANT_PERF_H

#include "kernel_operator.h"
#include "swiglu_group_quant_base.h"

namespace SwigluGroupQuant {
using namespace AscendC;
template <typename T0, typename T1, typename T2, bool outputOrigin>
class SwigluMxFp4QuantPerf {
public:
    __aicore__ inline SwigluMxFp4QuantPerf() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR topkWeight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
                                GM_ADDR yOrigin, GM_ADDR workspace, const SwigluGroupQuantTilingData* tilingDataPtr,
                                TPipe* pipePtr)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;

        xGm.SetGlobalBuffer((__gm__ T0*)x);
        // y is packed fp4 (2 values per byte); address it as raw int8 bytes. fp4x2_e2m1_t/fp4x2_e1m2_t
        // have sizeof()==2, so a GlobalTensor<T1> would double every byte offset/length on CopyOut.
        yGm.SetGlobalBuffer((__gm__ int8_t*)y);
        scaleGm.SetGlobalBuffer((__gm__ T2*)scale);

        pipe->InitBufPool(tBufPool, tilingData->ubSize);
        ProcessGroupIndexTiling(groupIndex, tilingData, tBufPool, groupIndexQue, groupIndexSumBuf, groupIndexGm,
                                groupSumLocal, hasGroupIndex_, usedCoreNums, rowOfFormerBlock, rowOfTailBlock,
                                rowLoopOfFormerBlock, rowLoopOfTailBlock, tailRowFactorOfFormerBlock,
                                tailRowFactorOfTailBlock);

        if (topkWeight != nullptr) {
            hasTopkWeight_ = true;
            topkWeightGm.SetGlobalBuffer((__gm__ float*)topkWeight);
            tBufPool.InitBuffer(topkWeightQue, DOUBLE_BUFFER_NUM,
                                RoundUp<float>(tilingData->rowFactor) * sizeof(float));
        }
        if constexpr (outputOrigin) {
            yOriginGm.SetGlobalBuffer((__gm__ T0*)yOrigin);
            tBufPool.InitBuffer(yOriginQue, DOUBLE_BUFFER_NUM,
                                tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        }

        tBufPool.InitBuffer(xQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0) * DIGIT_TWO);
        // fp4 output is packed 2 elements per byte: per-row valid bytes = CeilDiv(dFactor, FP4_PACK_NUM)
        tBufPool.InitBuffer(
            yQue, DOUBLE_BUFFER_NUM,
            tilingData->rowFactor * RoundUp<int8_t>(CeilDiv(tilingData->dFactor, FP4_PACK_NUM)) * sizeof(T1));
        scaleColNum = CeilDiv(tilingData->dFactor, PER_MX_FP16);
        tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM, tilingData->rowFactor * RoundUp<T2>(scaleColNum) * sizeof(T2));

        tBufPool.InitBuffer(swigluBuf, tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        swigluLocal = swigluBuf.Get<T0>();
        tBufPool.InitBuffer(maxExpBuf, tilingData->rowFactor * RoundUp<uint16_t>(scaleColNum) * sizeof(uint16_t));
        tBufPool.InitBuffer(invScaleBuf, tilingData->rowFactor * RoundUp<uint16_t>(scaleColNum) * sizeof(uint16_t));

        maxExpLocal = maxExpBuf.Get<uint16_t>();
        invScaleLocal = invScaleBuf.Get<uint16_t>();

        hasClampValue_ = (tilingData->hasClampLimit == 1);
        clampValue_ = tilingData->clampLimit;
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }

    __aicore__ inline void Process()
    {
        if (tilingData->bs == 0 || tilingData->splitD == 0) {
            // Empty input (zero token count or zero last dim of x): nothing to compute.
            return;
        }
        if (GetBlockIdx() >= usedCoreNums) {
            return;
        }
        SetMaxValue();
        int64_t curBlockIdx = GetBlockIdx();
        int64_t rowOuterLoop = (curBlockIdx == usedCoreNums - 1) ? rowLoopOfTailBlock : rowLoopOfFormerBlock;
        int64_t tailRowFactor = (curBlockIdx == usedCoreNums - 1) ? tailRowFactorOfTailBlock :
                                                                    tailRowFactorOfFormerBlock;
        int64_t x0GmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->d;
        int64_t x1GmBaseOffset = x0GmBaseOffset + tilingData->splitD;
        int64_t yGmBaseOffset = curBlockIdx * rowOfFormerBlock * (tilingData->splitD / FP4_PACK_NUM);
        int64_t scaleGmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->scaleCol;
        int64_t topkWeightGmBaseOffset = curBlockIdx * rowOfFormerBlock;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : tilingData->rowFactor;
            // copy in topkWeight
            if (hasTopkWeight_) {
                topkWeightLocal = topkWeightQue.template AllocTensor<float>();
                CopyIn(topkWeightGm[topkWeightGmBaseOffset + rowOuterIdx * tilingData->rowFactor], topkWeightLocal, 1,
                       curRowFactor);
                topkWeightQue.template EnQue(topkWeightLocal);
                topkWeightLocal = topkWeightQue.template DeQue<float>();
            }
            for (int64_t dLoopIdx = 0; dLoopIdx < tilingData->dLoop; dLoopIdx++) {
                int64_t curDFactor = (dLoopIdx == tilingData->dLoop - 1) ? tilingData->tailDFactor :
                                                                           tilingData->dFactor;
                int64_t scaleDFactor = CeilDiv(curDFactor, PER_MX_FP16);
                int64_t xBaseOffset = rowOuterIdx * tilingData->rowFactor * tilingData->d +
                                      dLoopIdx * tilingData->dFactor;
                xLocal = xQue.template AllocTensor<T0>();
                CopyIn(xGm[x0GmBaseOffset + xBaseOffset], xLocal, curRowFactor, curDFactor, tilingData->d - curDFactor);

                CopyIn(xGm[x1GmBaseOffset + xBaseOffset], xLocal[curRowFactor * RoundUp<T0>(tilingData->dFactor)],
                       curRowFactor, curDFactor, tilingData->d - curDFactor);
                xQue.template EnQue(xLocal);
                xLocal = xQue.template DeQue<T0>();
                // yOrigin keeps the pre-weight swiglu result and is copied out through the queue
                // (VF->MTE3 sync), while quantization always consumes the swiglu result from the
                // dedicated swiglu buffer.
                if constexpr (outputOrigin) {
                    yOriginLocal = yOriginQue.template AllocTensor<T0>();
                }
                if (hasTopkWeight_) {
                    if (hasClampValue_) {
                        VFProcessSwiglu<T0, true, true, outputOrigin>(
                            swigluLocal, yOriginLocal, xLocal, xLocal[curRowFactor * RoundUp<T0>(tilingData->dFactor)],
                            topkWeightLocal, curRowFactor, curDFactor, clampValue_);
                    } else {
                        VFProcessSwiglu<T0, true, false, outputOrigin>(
                            swigluLocal, yOriginLocal, xLocal, xLocal[curRowFactor * RoundUp<T0>(tilingData->dFactor)],
                            topkWeightLocal, curRowFactor, curDFactor, clampValue_);
                    }
                } else {
                    if (hasClampValue_) {
                        VFProcessSwiglu<T0, false, true, outputOrigin>(
                            swigluLocal, yOriginLocal, xLocal, xLocal[curRowFactor * RoundUp<T0>(tilingData->dFactor)],
                            topkWeightLocal, curRowFactor, curDFactor, clampValue_);
                    } else {
                        VFProcessSwiglu<T0, false, false, outputOrigin>(
                            swigluLocal, yOriginLocal, xLocal, xLocal[curRowFactor * RoundUp<T0>(tilingData->dFactor)],
                            topkWeightLocal, curRowFactor, curDFactor, clampValue_);
                    }
                }
                VFComputeMaxExpMXFP4(swigluLocal, maxExpLocal, curRowFactor, curDFactor);
                scaleLocal = scaleQue.template AllocTensor<T2>();
                VFComputeScaleMXFP4(maxExpLocal, scaleLocal.template ReinterpretCast<uint16_t>(), invScaleLocal,
                                    curRowFactor, curDFactor, maxValue);

                scaleQue.template EnQue(scaleLocal);
                scaleLocal = scaleQue.template DeQue<T2>();
                // e8m0 scale is written contiguously (packed, scaleDFactor bytes/row, not 32B-aligned) in UB,
                // so it must be copied out with PaddingMode::Compact (same as the fp8-mx path). Default
                // (Normal) mode assumes each row starts at a 32B UB block boundary and misreads rows > 0.
                CopyOut<T2, AscendC::PaddingMode::Compact>(
                    scaleLocal,
                    scaleGm[scaleGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->scaleCol +
                            dLoopIdx * CeilDiv(tilingData->dFactor, PER_MX_FP16)],
                    curRowFactor, scaleDFactor, tilingData->scaleCol - scaleDFactor);
                scaleQue.template FreeTensor(scaleLocal);

                yLocal = yQue.template AllocTensor<T1>();
                if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value) {
                    VFComputeDataMXFP4<T0, fp4x2_e2m1_t>(swigluLocal, invScaleLocal,
                                                         yLocal.template ReinterpretCast<int8_t>(), curRowFactor,
                                                         curDFactor);
                } else {
                    VFComputeDataMXFP4<T0, fp4x2_e1m2_t>(swigluLocal, invScaleLocal,
                                                         yLocal.template ReinterpretCast<int8_t>(), curRowFactor,
                                                         curDFactor);
                }

                xQue.template FreeTensor(xLocal);
                yQue.template EnQue(yLocal);

                yLocal = yQue.template DeQue<T1>();
                // fp4 output is packed two values per byte: lengths/strides are halved. The GM tensor and
                // CopyOut must be addressed in BYTES (int8): fp4x2_e2m1_t/fp4x2_e1m2_t have sizeof()==2, so
                // indexing yGm as T1 would double every offset/length and overrun adjacent rows. The
                // official swiglu_mx_quant uses a uint8 y GM for exactly this reason.
                CopyOut(yLocal.template ReinterpretCast<int8_t>(),
                        yGm[yGmBaseOffset + rowOuterIdx * tilingData->rowFactor * (tilingData->splitD / FP4_PACK_NUM) +
                            dLoopIdx * (tilingData->dFactor / FP4_PACK_NUM)],
                        curRowFactor, CeilDiv(curDFactor, FP4_PACK_NUM),
                        tilingData->splitD / FP4_PACK_NUM - CeilDiv(curDFactor, FP4_PACK_NUM));
                yQue.template FreeTensor(yLocal);

                // copy yOrigin to gm
                if constexpr (outputOrigin) {
                    int64_t yOriginGmBaseOffset = curBlockIdx * rowOfFormerBlock * tilingData->splitD;
                    yOriginQue.template EnQue(yOriginLocal);
                    yOriginLocal = yOriginQue.template DeQue<T0>();
                    CopyOut(yOriginLocal,
                            yOriginGm[yOriginGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                                      dLoopIdx * tilingData->dFactor],
                            curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                    yOriginQue.template FreeTensor(yOriginLocal);
                }
            }
            if (hasTopkWeight_) {
                topkWeightQue.template FreeTensor(topkWeightLocal);
            }
        }
    }

    __aicore__ inline void SetMaxValue()
    {
        if constexpr (IsSameType<T1, fp4x2_e2m1_t>::value) {
            maxValue = FP4_E2M1_BF16_MAX_EXP;
        } else {
            maxValue = FP4_E1M2_MAX_EXP;
        }
    }

private:
    TPipe* pipe;
    const SwigluGroupQuantTilingData* tilingData;
    GlobalTensor<T0> xGm;
    GlobalTensor<int64_t> groupIndexGm;
    GlobalTensor<int8_t> yGm;
    GlobalTensor<T2> scaleGm;
    GlobalTensor<float> topkWeightGm;
    GlobalTensor<T0> yOriginGm;

    TQue<QuePosition::VECIN, 1> xQue;
    TQue<QuePosition::VECOUT, 1> yQue;
    TQue<QuePosition::VECOUT, 1> scaleQue;
    TQue<QuePosition::VECOUT, 1> yOriginQue;

    TBuf<QuePosition::VECCALC> swigluBuf;
    TBuf<QuePosition::VECCALC> maxExpBuf;
    TBuf<QuePosition::VECCALC> invScaleBuf;
    TQue<QuePosition::VECIN, 1> groupIndexQue;
    TBuf<QuePosition::VECCALC> groupIndexSumBuf;
    TQue<QuePosition::VECIN, 1> topkWeightQue;
    TBufPool<QuePosition::VECCALC, TBUF_POOL_NUM> tBufPool;

    LocalTensor<T0> xLocal;
    LocalTensor<T1> yLocal;
    LocalTensor<T2> scaleLocal;
    LocalTensor<T0> swigluLocal;
    LocalTensor<T0> yOriginLocal;
    LocalTensor<uint16_t> maxExpLocal;
    LocalTensor<uint16_t> invScaleLocal;
    LocalTensor<int64_t> groupIndexLocal;
    LocalTensor<int64_t> groupSumLocal;
    LocalTensor<float> topkWeightLocal;

    uint16_t maxValue = 0;
    int64_t scaleColNum = 0;
    float clampValue_ = 448.0f;
    bool hasClampValue_ = false;
    bool hasGroupIndex_ = false;
    bool hasTopkWeight_ = false;

    int64_t tailRowFactorOfTailBlock = 0;
    int64_t tailRowFactorOfFormerBlock = 0;
    int64_t rowLoopOfTailBlock = 0;
    int64_t rowLoopOfFormerBlock = 0;
    int64_t usedCoreNums = 0;
    int64_t rowOfFormerBlock = 0;
    int64_t rowOfTailBlock = 0;
};

} // namespace SwigluGroupQuant

namespace SwigluGroupQuantWithAttrs {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr uint32_t kFp32MxExpMask = 0x7f800000U;
constexpr int32_t kFp32Bias = 127;
constexpr int32_t kFp32NegativeBias = -127;
constexpr int32_t kFp32NegativeOne = -1;
constexpr int32_t kFp32NegativeZero = static_cast<int32_t>(0x80000000U);
constexpr float kFp4ScaleFactor = 4.0f;
constexpr float kFp4InvScaleFactor = 0.25f;
constexpr uint16_t kFp32ValuesPerReg = 64;
constexpr uint16_t kFp32ValuesPerDoubleReg = 128;
constexpr uint16_t kBlocksPerReg = 8;
constexpr uint16_t kFp4ValuesPerStore = 64;

__simd_vf__ inline void ComputeMaxExpFp32Vf(__ubuf__ float* input, __ubuf__ uint16_t* maxExp,
                                             uint16_t loops)
{
    RegTensor<float> x0;
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<bfloat16_t> b0;
    RegTensor<bfloat16_t> b1;
    RegTensor<bfloat16_t> b2;
    RegTensor<bfloat16_t> b3;
    RegTensor<uint32_t> max01;
    RegTensor<uint32_t> max23;
    RegTensor<uint32_t> maxValue;
    RegTensor<uint32_t> expMask;
    RegTensor<uint16_t> packed;
    MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg allB16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    UnalignRegForStore unaligned;
    static constexpr CastTrait fp32ToBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};
    static constexpr CastTrait bf16ToFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                              RoundMode::UNKNOWN};
    Duplicate(expMask, kFp32MxExpMask, all);
    for (uint16_t loop = 0; loop < loops; ++loop) {
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x0, x1, input, kFp32ValuesPerDoubleReg);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x2, x3, input, kFp32ValuesPerDoubleReg);
        // The V1 FP4 Golden derives the shared exponent from the BF16-rounded
        // amax even when a preceding FP32 row weight keeps U in FP32.
        Cast<bfloat16_t, float, fp32ToBf16>(b0, x0, all);
        Cast<bfloat16_t, float, fp32ToBf16>(b1, x1, all);
        Cast<bfloat16_t, float, fp32ToBf16>(b2, x2, all);
        Cast<bfloat16_t, float, fp32ToBf16>(b3, x3, all);
        Cast<float, bfloat16_t, bf16ToFp32>(x0, b0, allB16);
        Cast<float, bfloat16_t, bf16ToFp32>(x1, b1, allB16);
        Cast<float, bfloat16_t, bf16ToFp32>(x2, b2, allB16);
        Cast<float, bfloat16_t, bf16ToFp32>(x3, b3, allB16);
        DeInterleave(x0, x2, x0, x2);
        DeInterleave(x1, x3, x1, x3);
        And((RegTensor<uint32_t>&)x0, (RegTensor<uint32_t>&)x0, expMask, all);
        And((RegTensor<uint32_t>&)x1, (RegTensor<uint32_t>&)x1, expMask, all);
        And((RegTensor<uint32_t>&)x2, (RegTensor<uint32_t>&)x2, expMask, all);
        And((RegTensor<uint32_t>&)x3, (RegTensor<uint32_t>&)x3, expMask, all);
        Max(max01, (RegTensor<uint32_t>&)x0, (RegTensor<uint32_t>&)x1, all);
        Max(max23, (RegTensor<uint32_t>&)x2, (RegTensor<uint32_t>&)x3, all);
        Max(maxValue, max01, max23, all);
        ReduceDataBlock<ReduceType::MAX>(maxValue, maxValue, all);
        ShiftRights(maxValue, maxValue, static_cast<int16_t>(16), all);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(packed, maxValue);
        StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExp, packed, unaligned, kBlocksPerReg);
    }
    StoreUnAlignPost(maxExp, unaligned, 0);
}

template <typename U>
__simd_callee__ inline void NormalizeFp4Fp32(RegTensor<float>& value)
{
    MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg zeroMask;
    MaskReg negativeMask;
    MaskReg negativeZeroMask;
    RegTensor<int32_t> negativeZero;
    RegTensor<int32_t> positiveZero;
    RegTensor<int32_t> maxExp;
    RegTensor<int32_t> exp0;
    RegTensor<int32_t> exp1;
    Duplicate(negativeZero, kFp32NegativeZero, all);
    Duplicate(positiveZero, 0, all);
    Compare<int32_t, CMPMODE::EQ>(negativeZeroMask, (RegTensor<int32_t>&)value, negativeZero, all);
    if constexpr (IsSameType<U, fp4x2_e1m2_t>::value) {
        Muls(value, value, kFp4ScaleFactor, all);
        Compares<float, CMPMODE::LT>(negativeMask, value, 0.0f, all);
        Truncate<float, RoundMode::CAST_RINT>(value, value, all);
        Muls(value, value, kFp4InvScaleFactor, all);
    } else {
        Duplicate(maxExp, static_cast<int32_t>(kFp32MxExpMask), all);
        And(exp0, (RegTensor<int32_t>&)value, maxExp, all);
        ShiftRights(exp0, exp0, static_cast<int16_t>(23), all);
        Adds(exp0, exp0, kFp32NegativeBias, all);
        Maxs(exp0, exp0, 0, all);
        Adds(exp0, exp0, kFp32NegativeOne, all);
        Muls(exp1, exp0, kFp32NegativeOne, all);
        Adds(exp1, exp1, kFp32Bias, all);
        ShiftLefts(exp1, exp1, static_cast<int16_t>(23), all);
        Mul(value, value, (RegTensor<float>&)exp1, all);
        Adds(exp0, exp0, kFp32Bias, all);
        ShiftLefts(exp0, exp0, static_cast<int16_t>(23), all);
        Compares<float, CMPMODE::LT>(negativeMask, value, 0.0f, all);
        Truncate<float, RoundMode::CAST_RINT>(value, value, all);
        Mul(value, value, (RegTensor<float>&)exp0, all);
    }
    Compares<float, CMPMODE::EQ>(zeroMask, value, 0.0f, all);
    And(zeroMask, negativeMask, zeroMask, all);
    Or(zeroMask, negativeZeroMask, zeroMask, all);
    Select<int32_t>((RegTensor<int32_t>&)value, negativeZero, (RegTensor<int32_t>&)value, zeroMask);
    // Golden canonicalizes an input -0.0 to +0.0, while a genuinely negative
    // non-zero value that rounds down to zero retains its sign bit.
    Select<int32_t>((RegTensor<int32_t>&)value, positiveZero, (RegTensor<int32_t>&)value, negativeZeroMask);
}

template <typename U>
__simd_vf__ inline void QuantizeFp32Vf(__ubuf__ float* input, __ubuf__ uint16_t* reciprocal,
                                        __ubuf__ int8_t* output, uint16_t loops)
{
    RegTensor<uint16_t> reciprocalB16;
    RegTensor<float> reciprocalFp32;
    RegTensor<float> x0;
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<bfloat16_t> b0;
    RegTensor<bfloat16_t> b1;
    RegTensor<bfloat16_t> b2;
    RegTensor<bfloat16_t> b3;
    RegTensor<U> q0;
    RegTensor<U> q1;
    MaskReg allF32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg allB16 = CreateMask<half, MaskPattern::ALL>();
    static constexpr CastTrait b16ToFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                             RoundMode::UNKNOWN};
    static constexpr CastTrait fp32ToB16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                             RoundMode::CAST_TRUNC};
    static constexpr CastTrait b16ToFp4 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    for (uint16_t loop = 0; loop < loops; ++loop) {
        LoadAlign<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
            reciprocalB16, reciprocal, kBlocksPerReg);
        Cast<float, bfloat16_t, b16ToFp32>(reciprocalFp32, (RegTensor<bfloat16_t>&)reciprocalB16, allF32);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x0, x1, input, kFp32ValuesPerDoubleReg);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x2, x3, input, kFp32ValuesPerDoubleReg);
        DeInterleave(x0, x2, x0, x2);
        DeInterleave(x1, x3, x1, x3);
        Mul(x0, x0, reciprocalFp32, allF32);
        Mul(x1, x1, reciprocalFp32, allF32);
        Mul(x2, x2, reciprocalFp32, allF32);
        Mul(x3, x3, reciprocalFp32, allF32);
        NormalizeFp4Fp32<U>(x0);
        NormalizeFp4Fp32<U>(x1);
        NormalizeFp4Fp32<U>(x2);
        NormalizeFp4Fp32<U>(x3);
        Cast<bfloat16_t, float, fp32ToB16>(b0, x0, allF32);
        Cast<bfloat16_t, float, fp32ToB16>(b1, x1, allF32);
        Cast<bfloat16_t, float, fp32ToB16>(b2, x2, allF32);
        Cast<bfloat16_t, float, fp32ToB16>(b3, x3, allF32);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b0, (RegTensor<uint32_t>&)b0);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b1, (RegTensor<uint32_t>&)b1);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b2, (RegTensor<uint32_t>&)b2);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b3, (RegTensor<uint32_t>&)b3);
        Interleave(b0, b2, b0, b2);
        Interleave(b1, b3, b1, b3);
        Interleave(b0, b1, b0, b1);
        Cast<U, bfloat16_t, b16ToFp4>(q0, b0, allB16);
        Cast<U, bfloat16_t, b16ToFp4>(q1, b1, allB16);
        StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            output, (RegTensor<int8_t>&)q0, kFp4ValuesPerStore, allB16);
        StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            output, (RegTensor<int8_t>&)q1, kFp4ValuesPerStore, allB16);
    }
}

template <typename U>
__aicore__ inline void QuantizeFp32(const LocalTensor<float>& input, const LocalTensor<uint16_t>& maxExp,
                                    const LocalTensor<uint16_t>& reciprocal, const LocalTensor<uint8_t>& scale,
                                    const LocalTensor<int8_t>& output, uint32_t totalElements, uint16_t fp4MaxExp)
{
    const uint32_t totalBlocks = totalElements / 32;
    const uint16_t vectorLoops = SwigluGroupQuant::CeilDiv(totalElements, static_cast<uint32_t>(256));
    const uint16_t scaleLoops = SwigluGroupQuant::CeilDiv(totalBlocks, static_cast<uint32_t>(128));
    AscendC::VF_CALL<ComputeMaxExpFp32Vf>((__ubuf__ float*)input.GetPhyAddr(),
                                          (__ubuf__ uint16_t*)maxExp.GetPhyAddr(), vectorLoops);
    AscendC::VF_CALL<SwigluGroupQuant::VFComputeScaleMXFP4Vf>(
        (__ubuf__ uint16_t*)maxExp.GetPhyAddr(), (__ubuf__ uint16_t*)scale.GetPhyAddr(),
        (__ubuf__ uint16_t*)reciprocal.GetPhyAddr(), totalBlocks, scaleLoops, fp4MaxExp);
    if constexpr (IsSameType<U, fp4x2_e2m1_t>::value) {
        AscendC::VF_CALL<QuantizeFp32Vf<fp4x2_e2m1_t>>(
            (__ubuf__ float*)input.GetPhyAddr(), (__ubuf__ uint16_t*)reciprocal.GetPhyAddr(),
            (__ubuf__ int8_t*)output.GetPhyAddr(), vectorLoops);
    } else {
        AscendC::VF_CALL<QuantizeFp32Vf<fp4x2_e1m2_t>>(
            (__ubuf__ float*)input.GetPhyAddr(), (__ubuf__ uint16_t*)reciprocal.GetPhyAddr(),
            (__ubuf__ int8_t*)output.GetPhyAddr(), vectorLoops);
    }
}
} // namespace SwigluGroupQuantWithAttrs

#endif
