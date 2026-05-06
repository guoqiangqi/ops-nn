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
 * \file anti_mx_quant_tail_axis.h
 * \brief Tail-axis dequantization kernel for AntiMxQuant operator.
 * \tparam T  Input dtype: fp8_e4m3fn_t, fp8_e5m2_t, fp4x2_e2m1_t, fp4x2_e1m2_t
 * \tparam U  Output dtype: half, bfloat16_t, float
 */

#ifndef ANTI_MX_QUANT_TAIL_AXIS_H
#define ANTI_MX_QUANT_TAIL_AXIS_H

#include "anti_mx_quant_common.h"

namespace AntiMxQuant {
using namespace AscendC;

/**
 * @brief Tail-axis AntiMxQuant kernel class.
 * @tparam T Input data type (FP4/FP8)
 * @tparam U Output data type (FP16/BF16/FP32)
 */
template <typename T, typename U>
class AntiMxQuantTailAxis {
public:
    __aicore__ inline AntiMxQuantTailAxis() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mxScale, GM_ADDR y,
                                const AntiMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const AntiMxQuantTilingData* tilingData);
    __aicore__ inline void GetGmParams();
    __aicore__ inline void GetUbParams();

    __aicore__ inline void CopyIn(int64_t rowLoopIdx, int64_t colLoopIdx,
                                  int64_t rowNum, int64_t colNum);
    __aicore__ inline void CopyOut(int64_t rowLoopIdx, int64_t colLoopIdx,
                                   int64_t rowNum, int64_t colNum);

    // Main compute: calls ComputeScale then ComputeData
    __aicore__ inline void Compute(int64_t rowBlockNum, int64_t colBlockNum);

    // Step 1: Preprocess mxscale (FP8_E8M0 -> compute type)
    __aicore__ inline void ComputeScale(
        __ubuf__ uint8_t* scaleLocalAddr, __ubuf__ float* scaleBufAddr, int64_t scaleNum);
    __aicore__ inline void ComputeScale(
        __ubuf__ uint8_t* scaleLocalAddr, __ubuf__ bfloat16_t* scaleBufAddr, int64_t scaleNum);

    // Step 2: Dequantization data compute
    __aicore__ inline void ComputeData(
        __ubuf__ T* xLocalAddr, __ubuf__ float* scaleBufAddr, __ubuf__ U* yLocalAddr, uint16_t loopNum2VF);
    __aicore__ inline void ComputeData(
        __ubuf__ T* xLocalAddr, __ubuf__ bfloat16_t* scaleBufAddr, __ubuf__ U* yLocalAddr, uint16_t loopNum2VF);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueueX_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueueScale_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueueY_;

    TBuf<QuePosition::VECCALC> scaleBuffer_;
    TBuf<QuePosition::VECCALC> interleaveBuffer_;

    GlobalTensor<T> xGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<U> yGm_;

    int64_t totalCoreNum_{0};
    int64_t usedCoreNum_{0};
    int64_t rowTileNum_{0};
    int64_t colTileNum_{0};
    int64_t rowNum_{1};
    int64_t colNum_{1};
    int64_t colNormalBlockNum_{0};
    int64_t colTailLen_{0};
    int64_t rowNormalBlockNum_{0};
    int64_t rowTailLen_{0};
    int64_t maxUbBlockNum_{0};
    int64_t dstType_{0};

    int64_t coreIdx_{0};
    int64_t coreColIdx_{0};
    int64_t coreRowIdx_{0};
    int64_t xGmOffset_{0};
    int64_t scaleGmOffset_{0};
    int64_t scaleColNum_{0};

    int64_t ubFactorColBlockNum_{0};
    int64_t ubFactorColNum_{0};
    int64_t ubFactorRowNum_{0};
    int64_t ubFactorColLoopNum_{0};
    int64_t ubFactorRowLoopNum_{0};
    int64_t ubFactorColNormalBlockNum_{0};
    int64_t ubFactorColTailBlockNum_{0};
    int64_t ubFactorColNormalLen_{0};
    int64_t ubFactorColTailLen_{0};
    int64_t ubFactorRowNormalNum_{0};
    int64_t ubFactorRowTailNum_{0};
};

// ========================================================================
// Init
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::Init(
    GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, const AntiMxQuantTilingData* tilingData)
{
    ParseTilingData(tilingData);
    GetGmParams();
    GetUbParams();

    int64_t xBufSize = 0;
    int64_t scaleBufSize = 0;
    int64_t yBufSize = 0;
    int64_t scaleComputeBufSize = 0;

    if constexpr (IsFp8Type<T>()) {
        xBufSize = maxUbBlockNum_ * SPLIT_N * sizeof(uint8_t);
        scaleBufSize = maxUbBlockNum_ * DIGIT_SIXTEEN * sizeof(uint8_t);
        yBufSize = maxUbBlockNum_ * SPLIT_N * sizeof(U);
        scaleComputeBufSize = maxUbBlockNum_ * DIGIT_SIXTEEN * sizeof(float);
    } else {
        xBufSize = maxUbBlockNum_ * SPLIT_N / 2;
        scaleBufSize = maxUbBlockNum_ * DIGIT_SIXTEEN * sizeof(uint8_t);
        yBufSize = maxUbBlockNum_ * SPLIT_N * sizeof(U);
        scaleComputeBufSize = maxUbBlockNum_ * DIGIT_SIXTEEN * sizeof(bfloat16_t);
    }

    pipe_.InitBuffer(inQueueX_, DB_BUFFER, xBufSize);
    pipe_.InitBuffer(inQueueScale_, DB_BUFFER, scaleBufSize);
    pipe_.InitBuffer(outQueueY_, DB_BUFFER, yBufSize);
    pipe_.InitBuffer(scaleBuffer_, scaleComputeBufSize);
    if constexpr (IsFp4Type<T>()) {
        pipe_.InitBuffer(interleaveBuffer_, maxUbBlockNum_ * SPLIT_N / 2);
    }

    xGm_.SetGlobalBuffer((__gm__ T*)x + xGmOffset_);
    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale + scaleGmOffset_);
    yGm_.SetGlobalBuffer((__gm__ U*)y + xGmOffset_);
}

// ========================================================================
// ParseTilingData / GetGmParams / GetUbParams
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::ParseTilingData(
    const AntiMxQuantTilingData* tilingData)
{
    totalCoreNum_ = tilingData->totalCoreNum;
    usedCoreNum_ = tilingData->usedCoreNum;
    rowTileNum_ = tilingData->rowTileNum;
    colTileNum_ = tilingData->colTileNum;
    rowNum_ = tilingData->rowNum;
    colNum_ = tilingData->colNum;
    colNormalBlockNum_ = tilingData->colNormalBlockNum;
    colTailLen_ = tilingData->colTailLen;
    rowNormalBlockNum_ = tilingData->rowNormalBlockNum;
    rowTailLen_ = tilingData->rowTailLen;
    maxUbBlockNum_ = tilingData->maxUbBlockNum;
    dstType_ = tilingData->dstType;
}

template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::GetGmParams()
{
    coreIdx_ = GetBlockIdx();
    coreColIdx_ = coreIdx_ % colTileNum_;
    coreRowIdx_ = coreIdx_ / colTileNum_;
    xGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * colNum_ +
                 coreColIdx_ * colNormalBlockNum_ * SPLIT_N;
    scaleColNum_ = (ops::CeilDiv(ops::CeilDiv(colNum_, BLOCK_SIZE), DIGIT_TWO) * DIGIT_TWO);
    scaleGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * scaleColNum_ * DIGIT_TWO +
                     coreColIdx_ * colNormalBlockNum_ * DIGIT_SIXTEEN;
}

template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::GetUbParams()
{
    if (coreColIdx_ == colTileNum_ - 1) {
        ubFactorColBlockNum_ = ops::CeilDiv(colTailLen_, SPLIT_N);
        ubFactorColNum_ = colTailLen_;
    } else {
        ubFactorColBlockNum_ = colNormalBlockNum_;
        ubFactorColNum_ = ubFactorColBlockNum_ * SPLIT_N;
    }

    if (coreRowIdx_ == rowTileNum_ - 1) {
        ubFactorRowNum_ = rowTailLen_;
    } else {
        ubFactorRowNum_ = rowNormalBlockNum_;
    }

    ubFactorColLoopNum_ = ops::CeilDiv(ubFactorColBlockNum_, maxUbBlockNum_);
    ubFactorColNormalBlockNum_ = ops::CeilDiv(ubFactorColBlockNum_, ubFactorColLoopNum_);
    ubFactorColTailBlockNum_ = ubFactorColBlockNum_ -
                                (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockNum_;
    ubFactorColNormalLen_ = ubFactorColNormalBlockNum_ * SPLIT_N;
    ubFactorColTailLen_ = ubFactorColNum_ -
                          (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalLen_;

    ubFactorRowNormalNum_ = ops::CeilDiv(ubFactorRowNum_, ubFactorRowLoopNum_);
    ubFactorRowLoopNum_ = ops::CeilDiv(ubFactorRowNum_, ubFactorRowNormalNum_);
    ubFactorRowNormalNum_ = ops::CeilDiv(ubFactorRowNum_, ubFactorRowLoopNum_);
    ubFactorRowTailNum_ = ubFactorRowNum_ -
                          (ubFactorRowLoopNum_ - DIGIT_ONE) * ubFactorRowNormalNum_;
}

// ========================================================================
// Process
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::Process()
{
    if (coreIdx_ >= usedCoreNum_) {
        return;
    }

    int64_t rowLoopIdx = 0;
    int64_t colLoopIdx = 0;

    for (rowLoopIdx = 0; rowLoopIdx < ubFactorRowLoopNum_ - 1; rowLoopIdx++) {
        for (colLoopIdx = 0; colLoopIdx < ubFactorColLoopNum_ - 1; colLoopIdx++) {
            CopyIn(rowLoopIdx, colLoopIdx, ubFactorRowNormalNum_, ubFactorColNormalLen_);
            Compute(ubFactorRowNormalNum_, ubFactorColNormalBlockNum_);
            CopyOut(rowLoopIdx, colLoopIdx, ubFactorRowNormalNum_, ubFactorColNormalLen_);
        }
        CopyIn(rowLoopIdx, colLoopIdx, ubFactorRowNormalNum_, ubFactorColTailLen_);
        Compute(ubFactorRowNormalNum_, ubFactorColTailBlockNum_);
        CopyOut(rowLoopIdx, colLoopIdx, ubFactorRowNormalNum_, ubFactorColTailLen_);
    }

    for (colLoopIdx = 0; colLoopIdx < ubFactorColLoopNum_ - 1; colLoopIdx++) {
        CopyIn(rowLoopIdx, colLoopIdx, ubFactorRowTailNum_, ubFactorColNormalLen_);
        Compute(ubFactorRowTailNum_, ubFactorColNormalBlockNum_);
        CopyOut(rowLoopIdx, colLoopIdx, ubFactorRowTailNum_, ubFactorColNormalLen_);
    }
    CopyIn(rowLoopIdx, colLoopIdx, ubFactorRowTailNum_, ubFactorColTailLen_);
    Compute(ubFactorRowTailNum_, ubFactorColTailBlockNum_);
    CopyOut(rowLoopIdx, colLoopIdx, ubFactorRowTailNum_, ubFactorColTailLen_);
}

// ========================================================================
// CopyIn
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::CopyIn(
    int64_t rowLoopIdx, int64_t colLoopIdx, int64_t rowNum, int64_t colNum)
{
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    int64_t xOffset = rowLoopIdx * ubFactorRowNormalNum_ * colNum_ +
                      colLoopIdx * ubFactorColNormalLen_;

    if constexpr (IsFp8Type<T>()) {
        DataCopyExtParams copyInParamX = {
            static_cast<uint16_t>(rowNum),
            static_cast<uint32_t>(colNum * sizeof(uint8_t)),
            static_cast<uint32_t>((colNum_ - colNum) * sizeof(uint8_t)),
            0, 0};
        DataCopyPad(xLocal, xGm_[xOffset], copyInParamX);
    } else {
        DataCopyExtParams copyInParamX = {
            static_cast<uint16_t>(rowNum),
            static_cast<uint32_t>(colNum / 2),
            static_cast<uint32_t>((colNum_ - colNum) / 2),
            0, 0};
        DataCopyPad(xLocal, xGm_[xOffset], copyInParamX);
    }
    inQueueX_.EnQue(xLocal);

    LocalTensor<uint8_t> scaleLocal = inQueueScale_.AllocTensor<uint8_t>();
    int64_t colBlockNum = ops::CeilDiv(colNum, SPLIT_N);
    int64_t scaleNum = colBlockNum * DIGIT_SIXTEEN;
    int64_t scaleOffset = rowLoopIdx * ubFactorRowNormalNum_ * scaleColNum_ * DIGIT_TWO +
                          colLoopIdx * ubFactorColNormalBlockNum_ * DIGIT_SIXTEEN;

    DataCopyExtParams copyInParamScale = {
        static_cast<uint16_t>(rowNum),
        static_cast<uint32_t>(scaleNum),
        static_cast<uint32_t>((scaleColNum_ * DIGIT_TWO - scaleNum)),
        0, 0};
    DataCopyPad(scaleLocal, mxScaleGm_[scaleOffset], copyInParamScale);
    inQueueScale_.EnQue(scaleLocal);
}

// ========================================================================
// CopyOut
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::CopyOut(
    int64_t rowLoopIdx, int64_t colLoopIdx, int64_t rowNum, int64_t colNum)
{
    LocalTensor<U> yLocal = outQueueY_.DeQue<U>();
    int64_t yOffset = rowLoopIdx * ubFactorRowNormalNum_ * colNum_ +
                      colLoopIdx * ubFactorColNormalLen_;

    DataCopyExtParams copyOutParamY = {
        static_cast<uint16_t>(rowNum),
        static_cast<uint32_t>(colNum * sizeof(U)),
        static_cast<uint32_t>((colNum_ - colNum) * sizeof(U)),
        0, 0};
    DataCopyPad(yGm_[yOffset], yLocal, copyOutParamY);
    outQueueY_.FreeTensor(yLocal);
}

// ========================================================================
// Compute (main framework)
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::Compute(
    int64_t rowBlockNum, int64_t colBlockNum)
{
    int64_t totalScaleNum = rowBlockNum * colBlockNum * DIGIT_SIXTEEN;
    uint32_t totalBlockNum = rowBlockNum * colBlockNum;
    uint16_t loopNum2VF = ops::CeilDiv(static_cast<uint16_t>(totalBlockNum), elementAfterReduce_);

    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    LocalTensor<uint8_t> scaleLocal = inQueueScale_.DeQue<uint8_t>();
    LocalTensor<U> yLocal = outQueueY_.AllocTensor<U>();

    auto xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
    auto yLocalAddr = reinterpret_cast<__ubuf__ U*>(yLocal.GetPhyAddr());
    auto scaleLocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr());

    if constexpr (IsFp8Type<T>()) {
        auto scaleBufAddr = reinterpret_cast<__ubuf__ float*>(scaleBuffer_.Get<float>().GetPhyAddr());
        ComputeScale(scaleLocalAddr, scaleBufAddr, totalScaleNum);
        ComputeData(xLocalAddr, scaleBufAddr, yLocalAddr, loopNum2VF);
    } else {
        auto scaleBufAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(
            scaleBuffer_.Get<bfloat16_t>().GetPhyAddr());
        ComputeScale(scaleLocalAddr, scaleBufAddr, totalScaleNum);
        ComputeData(xLocalAddr, scaleBufAddr, yLocalAddr, loopNum2VF);
    }

    inQueueX_.FreeTensor(xLocal);
    inQueueScale_.FreeTensor(scaleLocal);
    outQueueY_.EnQue(yLocal);
}

// ========================================================================
// ComputeScale (FP8 input: FP8_E8M0 -> BF16 -> FP32)
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::ComputeScale(
    __ubuf__ uint8_t* scaleLocalAddr, __ubuf__ float* scaleBufAddr, int64_t scaleNum)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint8_t> vdScale;
        Reg::RegTensor<bfloat16_t> vdScaleBf16_0, vdScaleBf16_1;
        Reg::RegTensor<float> vdScaleFp32_0_0, vdScaleFp32_0_1;
        Reg::RegTensor<float> vdScaleFp32_1_0, vdScaleFp32_1_1;
        Reg::UnalignReg ureg;

        uint16_t loopNum = ops::CeilDiv(static_cast<uint16_t>(scaleNum), vfLen8);
        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t remainScale = (i == loopNum - 1) ?
                (scaleNum - i * vfLen8) : vfLen8;
            Reg::MaskReg scaleMask = Reg::UpdateMask<uint8_t>(remainScale);

            Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdScale, scaleLocalAddr, vfLen8, scaleMask);

            // Step 1: 256 FP8_E8M0 -> 2 BF16 registers (ZERO/ONE layout)
            Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_0>(
                vdScaleBf16_0, vdScale, maskAll);
            Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_1>(
                vdScaleBf16_1, vdScale, maskAll);

            // Step 2: Interleave to restore BF16 order
            // vdScaleBf16_0=[s0,s2,s4,...], vdScaleBf16_1=[s1,s3,s5,...]
            // -> vdScaleBf16_0=[s0,s1,...,s127], vdScaleBf16_1=[s128,s129,...,s255]
            Reg::Interleave(vdScaleBf16_0, vdScaleBf16_1, vdScaleBf16_0, vdScaleBf16_1);

            // Step 3: BF16 -> FP32 (each 128-bf16 produces 2x64-fp32)
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                vdScaleFp32_0_0, vdScaleBf16_0, maskAll);
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                vdScaleFp32_0_1, vdScaleBf16_0, maskAll);
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                vdScaleFp32_1_0, vdScaleBf16_1, maskAll);
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                vdScaleFp32_1_1, vdScaleBf16_1, maskAll);

            // Step 4: Interleave to restore FP32 order within each pair
            Reg::Interleave(vdScaleFp32_0_0, vdScaleFp32_0_1, vdScaleFp32_0_0, vdScaleFp32_0_1);
            Reg::Interleave(vdScaleFp32_1_0, vdScaleFp32_1_1, vdScaleFp32_1_0, vdScaleFp32_1_1);

            // Step 5: Store 4 FP32 registers to UB (order restored)
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleFp32_0_0, ureg, vfLen32);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleFp32_0_1, ureg, vfLen32);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleFp32_1_0, ureg, vfLen32);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleFp32_1_1, ureg, vfLen32);
        }
        Reg::StoreUnAlignPost(scaleBufAddr, ureg, 0);
    }
}

// ========================================================================
// ComputeScale (FP4 input: FP8_E8M0 -> BF16)
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::ComputeScale(
    __ubuf__ uint8_t* scaleLocalAddr, __ubuf__ bfloat16_t* scaleBufAddr, int64_t scaleNum)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint8_t> vdScale;
        Reg::RegTensor<bfloat16_t> vdScaleBf16_0, vdScaleBf16_1;
        Reg::UnalignReg ureg;

        uint16_t loopNum = ops::CeilDiv(static_cast<uint16_t>(scaleNum), vfLen8);
        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t remainScale = (i == loopNum - 1) ?
                (scaleNum - i * vfLen8) : vfLen8;
            Reg::MaskReg scaleMask = Reg::UpdateMask<uint8_t>(remainScale);

            Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdScale, scaleLocalAddr, vfLen8, scaleMask);

            // Step 1: 256 FP8_E8M0 -> 2 BF16 registers (ZERO/ONE layout)
            Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_0>(
                vdScaleBf16_0, vdScale, maskAll);
            Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_1>(
                vdScaleBf16_1, vdScale, maskAll);

            // Step 2: Interleave to restore BF16 order
            Reg::Interleave(vdScaleBf16_0, vdScaleBf16_1, vdScaleBf16_0, vdScaleBf16_1);

            // Step 3: Store 2 BF16 registers to UB (order restored)
            Reg::StoreUnAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleBf16_0, ureg, vfLen16);
            Reg::StoreUnAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleBf16_1, ureg, vfLen16);
        }
        Reg::StoreUnAlignPost(scaleBufAddr, ureg, 0);
    }
}

// ========================================================================
// ComputeData (FP8 input)
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::ComputeData(
    __ubuf__ T* xLocalAddr, __ubuf__ float* scaleBufAddr, __ubuf__ U* yLocalAddr, uint16_t loopNum2VF)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskFp32 = Reg::CreateMask<float>();

        Reg::RegTensor<T> vdFp8_0, vdFp8_1;
        Reg::RegTensor<float> vdFp32_0_0, vdFp32_0_1, vdFp32_0_2, vdFp32_0_3;
        Reg::RegTensor<float> vdFp32_1_0, vdFp32_1_1, vdFp32_1_2, vdFp32_1_3;
        Reg::RegTensor<float> vdScale_0, vdScale_1;

        for (uint16_t i = 0; i < loopNum2VF; i++) {
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE,
                           Reg::LoadDist::DIST_DINTLV_B16>(
                vdFp8_0, vdFp8_1, xLocalAddr, vfLen16Double);

            Reg::Cast<float, T, castTraitFp8ToFp32_0>(vdFp32_0_0, vdFp8_0, maskFp32);
            Reg::Cast<float, T, castTraitFp8ToFp32_1>(vdFp32_0_1, vdFp8_0, maskFp32);
            Reg::Cast<float, T, castTraitFp8ToFp32_2>(vdFp32_0_2, vdFp8_0, maskFp32);
            Reg::Cast<float, T, castTraitFp8ToFp32_3>(vdFp32_0_3, vdFp8_0, maskFp32);
            Reg::Cast<float, T, castTraitFp8ToFp32_0>(vdFp32_1_0, vdFp8_1, maskFp32);
            Reg::Cast<float, T, castTraitFp8ToFp32_1>(vdFp32_1_1, vdFp8_1, maskFp32);
            Reg::Cast<float, T, castTraitFp8ToFp32_2>(vdFp32_1_2, vdFp8_1, maskFp32);
            Reg::Cast<float, T, castTraitFp8ToFp32_3>(vdFp32_1_3, vdFp8_1, maskFp32);

            Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                           Reg::LoadDist::DIST_E2B_B32>(
                vdScale_0, scaleBufAddr, vfLen32);
            Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                           Reg::LoadDist::DIST_E2B_B32>(
                vdScale_1, scaleBufAddr + vfLen32, vfLen32);

            Reg::Mul(vdFp32_0_0, vdFp32_0_0, vdScale_0, maskFp32);
            Reg::Mul(vdFp32_0_1, vdFp32_0_1, vdScale_0, maskFp32);
            Reg::Mul(vdFp32_0_2, vdFp32_0_2, vdScale_0, maskFp32);
            Reg::Mul(vdFp32_0_3, vdFp32_0_3, vdScale_0, maskFp32);
            Reg::Mul(vdFp32_1_0, vdFp32_1_0, vdScale_1, maskFp32);
            Reg::Mul(vdFp32_1_1, vdFp32_1_1, vdScale_1, maskFp32);
            Reg::Mul(vdFp32_1_2, vdFp32_1_2, vdScale_1, maskFp32);
            Reg::Mul(vdFp32_1_3, vdFp32_1_3, vdScale_1, maskFp32);

            // First-level Interleave (uint32/float granularity):
            // Merge layout pairs: (0,1) and (2,3).
            // After this: _0_0 has 01 pairs, _0_2 has 23 pairs.
            Reg::Interleave(vdFp32_0_0, vdFp32_0_1, vdFp32_0_0, vdFp32_0_1);
            Reg::Interleave(vdFp32_0_2, vdFp32_0_3, vdFp32_0_2, vdFp32_0_3);
            Reg::Interleave(vdFp32_1_0, vdFp32_1_1, vdFp32_1_0, vdFp32_1_1);
            Reg::Interleave(vdFp32_1_2, vdFp32_1_3, vdFp32_1_2, vdFp32_1_3);

            // Second-level Interleave (uint64 granularity):
            // Merge (01) pairs with (23) pairs to get full sequential 0123... order.
            // After this:
            //   _0_0: floats [0..63],   _0_2: floats [64..127]
            //   _0_1: floats [128..191], _0_3: floats [192..255]
            //   _1_0: floats [256..319], _1_2: floats [320..383]
            //   _1_1: floats [384..447], _1_3: floats [448..511]
            Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_0_0, (Reg::RegTensor<uint64_t>&)vdFp32_0_2,
                            (Reg::RegTensor<uint64_t>&)vdFp32_0_0, (Reg::RegTensor<uint64_t>&)vdFp32_0_2);
            Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_0_1, (Reg::RegTensor<uint64_t>&)vdFp32_0_3,
                            (Reg::RegTensor<uint64_t>&)vdFp32_0_1, (Reg::RegTensor<uint64_t>&)vdFp32_0_3);
            Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_1_0, (Reg::RegTensor<uint64_t>&)vdFp32_1_2,
                            (Reg::RegTensor<uint64_t>&)vdFp32_1_0, (Reg::RegTensor<uint64_t>&)vdFp32_1_2);
            Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_1_1, (Reg::RegTensor<uint64_t>&)vdFp32_1_3,
                            (Reg::RegTensor<uint64_t>&)vdFp32_1_1, (Reg::RegTensor<uint64_t>&)vdFp32_1_3);

            if constexpr (IsFp32Type<U>()) {
                // Store order matches post-interleave register contents.
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_0, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_2, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_1, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_3, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_0, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_2, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_1, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_3, vfLen32, maskFp32);
            } else if constexpr (IsBf16Type<U>()) {
                // FP32 -> BF16 via multi-layout Cast + Add merge.
                // Each 64-float register: ZERO layout writes even slots, ONE layout
                // writes odd slots (with ZEROING mask). Add merges both halves into
                // sequential 64 bf16s.
                Reg::RegTensor<bfloat16_t> vdBf16_z, vdBf16_o;

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_0_0, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_0_0, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_0_2, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_0_2, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_0_1, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_0_1, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_0_3, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_0_3, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_1_0, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_1_0, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_1_2, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_1_2, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_1_1, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_1_1, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_1_3, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_1_3, maskAll);
                Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdBf16_z, vfLen16, maskAll);
            } else {
                // FP32 -> FP16 via multi-layout Cast + Add merge.
                Reg::RegTensor<half> vdFp16_z, vdFp16_o;

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_0_0, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_0_0, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_0_2, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_0_2, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_0_1, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_0_1, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_0_3, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_0_3, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_1_0, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_1_0, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_1_2, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_1_2, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_1_1, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_1_1, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);

                Reg::Cast<half, float, castTraitFp32ToFp16_0>(vdFp16_z, vdFp32_1_3, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16_1>(vdFp16_o, vdFp32_1_3, maskAll);
                Reg::Add(vdFp16_z, vdFp16_z, vdFp16_o, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_z, vfLen16, maskAll);
            }
        }
    }
}

// ========================================================================
// ComputeData (FP4 input)
// ========================================================================
template <typename T, typename U>
__aicore__ inline void AntiMxQuantTailAxis<T, U>::ComputeData(
    __ubuf__ T* xLocalAddr, __ubuf__ bfloat16_t* scaleBufAddr, __ubuf__ U* yLocalAddr, uint16_t loopNum2VF)
{
    // FP4: each VF loop processes 256 bytes = 512 FP4 values = 1 block.
    // loopNum2VF is computed for FP8 granularity (8 blocks per loop via DIST_DINTLV_B16).
    // FP4 uses plain LoadAlign<uint8_t> (1 block per loop), so multiply by 8.
    uint16_t fp4LoopNum = loopNum2VF * elementAfterReduce_;
    auto xU8Addr = reinterpret_cast<__ubuf__ uint8_t*>(xLocalAddr);

    __VEC_SCOPE__
    {
        Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskBf16 = Reg::CreateMask<bfloat16_t>();

        // uint8 registers for FP4 interleave+shift
        Reg::RegTensor<uint8_t> vdFp4U8;
        Reg::RegTensor<uint8_t> vdZero;
        Reg::RegTensor<uint8_t> vdInter0, vdInter1;

        // BF16 registers: low 4bit cast, high 4bit cast, and merged results
        Reg::RegTensor<bfloat16_t> vdLow0, vdLow1;
        Reg::RegTensor<bfloat16_t> vdHigh0, vdHigh1;
        Reg::RegTensor<bfloat16_t> vdMerged0, vdMerged1, vdMerged2, vdMerged3;
        Reg::RegTensor<bfloat16_t> vdScale0, vdScale1;

        Reg::Duplicate(vdZero, 0);

        for (uint16_t i = 0; i < fp4LoopNum; i++) {
            // Load 256 bytes of FP4 raw data
            Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdFp4U8, xU8Addr, vfLen8);

            // Step 1: Interleave with uint8(0)
            Reg::Interleave(vdInter0, vdInter1, vdZero, vdFp4U8);

            // Step 2: Cast low 4bit (UNKNOWN layout takes low 4bit of each 16bit)
            Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(
                vdLow0, (Reg::RegTensor<uint16_t>&)vdInter0, maskBf16);
            Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(
                vdLow1, (Reg::RegTensor<uint16_t>&)vdInter1, maskBf16);

            // Step 3: Shift right 4 to move high 4bit to low 4bit position
            Reg::ShiftRights(
                (Reg::RegTensor<uint16_t>&)vdInter0,
                (Reg::RegTensor<uint16_t>&)vdInter0, 4, maskAll16);
            Reg::ShiftRights(
                (Reg::RegTensor<uint16_t>&)vdInter1,
                (Reg::RegTensor<uint16_t>&)vdInter1, 4, maskAll16);

            // Step 4: Cast high 4bit (now at low 4bit position after shift)
            Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(
                vdHigh0, (Reg::RegTensor<uint16_t>&)vdInter0, maskBf16);
            Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(
                vdHigh1, (Reg::RegTensor<uint16_t>&)vdInter1, maskBf16);

            // Step 5: Interleave low and high results to restore original order
            Reg::Interleave(vdMerged0, vdMerged1, vdLow0, vdHigh0);
            Reg::Interleave(vdMerged2, vdMerged3, vdLow1, vdHigh1);

            // Step 6: Load scale (BF16) and multiply
            Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                           Reg::LoadDist::DIST_E2B_B16>(
                vdScale0, scaleBufAddr, vfLen16);
            Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                           Reg::LoadDist::DIST_E2B_B16>(
                vdScale1, scaleBufAddr, vfLen16);

            Reg::Mul(vdMerged0, vdMerged0, vdScale0, maskBf16);
            Reg::Mul(vdMerged1, vdMerged1, vdScale0, maskBf16);
            Reg::Mul(vdMerged2, vdMerged2, vdScale1, maskBf16);
            Reg::Mul(vdMerged3, vdMerged3, vdScale1, maskBf16);

            // Step 7: Output based on destination type
            if constexpr (IsFp32Type<U>()) {
                // 128 BF16 -> 2 FP32 registers per Cast (data expansion)
                // Cast with multi-layout then Interleave to restore order
                Reg::RegTensor<float> vdFp32_0_0, vdFp32_0_1;
                Reg::RegTensor<float> vdFp32_1_0, vdFp32_1_1;

                // First group: vdMerged0 / vdMerged1
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    vdFp32_0_0, vdMerged0, maskAll16);
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    vdFp32_0_1, vdMerged0, maskAll16);
                Reg::Interleave(vdFp32_0_0, vdFp32_0_1, vdFp32_0_0, vdFp32_0_1);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_0, vfLen32, maskAll16);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_1, vfLen32, maskAll16);

                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    vdFp32_1_0, vdMerged1, maskAll16);
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    vdFp32_1_1, vdMerged1, maskAll16);
                Reg::Interleave(vdFp32_1_0, vdFp32_1_1, vdFp32_1_0, vdFp32_1_1);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_0, vfLen32, maskAll16);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_1, vfLen32, maskAll16);

                // Second group: vdMerged2 / vdMerged3
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    vdFp32_0_0, vdMerged2, maskAll16);
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    vdFp32_0_1, vdMerged2, maskAll16);
                Reg::Interleave(vdFp32_0_0, vdFp32_0_1, vdFp32_0_0, vdFp32_0_1);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_0, vfLen32, maskAll16);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_1, vfLen32, maskAll16);

                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    vdFp32_1_0, vdMerged3, maskAll16);
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    vdFp32_1_1, vdMerged3, maskAll16);
                Reg::Interleave(vdFp32_1_0, vdFp32_1_1, vdFp32_1_0, vdFp32_1_1);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_0, vfLen32, maskAll16);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_1, vfLen32, maskAll16);
            } else if constexpr (IsBf16Type<U>()) {
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdMerged0, vfLen16, maskAll16);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdMerged1, vfLen16, maskAll16);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdMerged2, vfLen16, maskAll16);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdMerged3, vfLen16, maskAll16);
            } else {
                Reg::RegTensor<half> vdFp16_0, vdFp16_1;

                Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(
                    vdFp16_0, vdMerged0, maskAll16);
                Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(
                    vdFp16_1, vdMerged1, maskAll16);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_0, vfLen16, maskAll16);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_1, vfLen16, maskAll16);

                Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(
                    vdFp16_0, vdMerged2, maskAll16);
                Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(
                    vdFp16_1, vdMerged3, maskAll16);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_0, vfLen16, maskAll16);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_1, vfLen16, maskAll16);
            }
        }
    }
}

} // namespace AntiMxQuant

#endif // ANTI_MX_QUANT_TAIL_AXIS_H
