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
        xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
        scaleBufAddr = reinterpret_cast<__ubuf__ float*>(scaleBuffer_.Get<float>().GetPhyAddr());
        ComputeData(xLocalAddr, scaleBufAddr, yLocalAddr, loopNum2VF);
    } else {
        auto scaleBufAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(
            scaleBuffer_.Get<bfloat16_t>().GetPhyAddr());
        ComputeScale(scaleLocalAddr, scaleBufAddr, totalScaleNum);
        xLocalAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
        scaleBufAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(
            scaleBuffer_.Get<bfloat16_t>().GetPhyAddr());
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
        Reg::RegTensor<bfloat16_t> vdScaleBf16;
        Reg::RegTensor<float> vdScaleFp32;
        Reg::UnalignReg ureg;

        uint16_t loopNum = ops::CeilDiv(static_cast<uint16_t>(scaleNum), vfLen8);
        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t remainScale = (i == loopNum - 1) ?
                (scaleNum - i * vfLen8) : vfLen8;
            Reg::MaskReg scaleMask = Reg::UpdateMask<uint8_t>(remainScale);

            Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdScale, scaleLocalAddr, vfLen8, scaleMask);
            Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16>(
                vdScaleBf16, vdScale, maskAll);
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(
                vdScaleFp32, vdScaleBf16, maskAll);
            Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleFp32, ureg, vfLen32);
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
        Reg::RegTensor<bfloat16_t> vdScaleBf16;
        Reg::UnalignReg ureg;

        uint16_t loopNum = ops::CeilDiv(static_cast<uint16_t>(scaleNum), vfLen8);
        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t remainScale = (i == loopNum - 1) ?
                (scaleNum - i * vfLen8) : vfLen8;
            Reg::MaskReg scaleMask = Reg::UpdateMask<uint8_t>(remainScale);

            Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdScale, scaleLocalAddr, vfLen8, scaleMask);
            Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16>(
                vdScaleBf16, vdScale, maskAll);
            Reg::StoreUnAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                scaleBufAddr, vdScaleBf16, ureg, vfLen16);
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

            if constexpr (IsFp32Type<U>()) {
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_0, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_1, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_2, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_0_3, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_0, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_1, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_2, vfLen32, maskFp32);
                Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B32>(
                    yLocalAddr, vdFp32_1_3, vfLen32, maskFp32);
            } else if constexpr (IsBf16Type<U>()) {
                Reg::RegTensor<bfloat16_t> vdBf16_0_0, vdBf16_0_1, vdBf16_0_2, vdBf16_0_3;
                Reg::RegTensor<bfloat16_t> vdBf16_1_0, vdBf16_1_1, vdBf16_1_2, vdBf16_1_3;

                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_0_0, vdFp32_0_0, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_0_1, vdFp32_0_1, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_0_2, vdFp32_0_2, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_0_3, vdFp32_0_3, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_1_0, vdFp32_1_0, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_1_1, vdFp32_1_1, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_1_2, vdFp32_1_2, maskAll);
                Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16>(vdBf16_1_3, vdFp32_1_3, maskAll);

                Reg::RegTensor<uint16_t> vdPack0, vdPack1;
                Reg::Pack(vdPack0, (Reg::RegTensor<uint32_t>&)vdBf16_0_0,
                         (Reg::RegTensor<uint32_t>&)vdBf16_0_1);
                Reg::Pack(vdPack1, (Reg::RegTensor<uint32_t>&)vdBf16_0_2,
                         (Reg::RegTensor<uint32_t>&)vdBf16_0_3);
                Reg::Add(vdPack0, vdPack0, vdPack1, maskAll);

                Reg::RegTensor<uint16_t> vdPack2, vdPack3;
                Reg::Pack(vdPack2, (Reg::RegTensor<uint32_t>&)vdBf16_1_0,
                         (Reg::RegTensor<uint32_t>&)vdBf16_1_1);
                Reg::Pack(vdPack3, (Reg::RegTensor<uint32_t>&)vdBf16_1_2,
                         (Reg::RegTensor<uint32_t>&)vdBf16_1_3);
                Reg::Add(vdPack2, vdPack2, vdPack3, maskAll);

                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdPack0, vfLen16Double, maskAll);
                Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdPack2, vfLen16Double, maskAll);
            } else {
                Reg::RegTensor<half> vdFp16_0_0, vdFp16_0_1, vdFp16_0_2, vdFp16_0_3;
                Reg::RegTensor<half> vdFp16_1_0, vdFp16_1_1, vdFp16_1_2, vdFp16_1_3;

                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_0_0, vdFp32_0_0, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_0_1, vdFp32_0_1, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_0_2, vdFp32_0_2, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_0_3, vdFp32_0_3, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_1_0, vdFp32_1_0, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_1_1, vdFp32_1_1, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_1_2, vdFp32_1_2, maskAll);
                Reg::Cast<half, float, castTraitFp32ToFp16>(vdFp16_1_3, vdFp32_1_3, maskAll);

                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_0_0, vfLen16, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_0_1, vfLen16, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_0_2, vfLen16, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_0_3, vfLen16, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_1_0, vfLen16, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_1_1, vfLen16, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_1_2, vfLen16, maskAll);
                Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                                Reg::StoreDist::DIST_NORM_B16>(
                    yLocalAddr, vdFp16_1_3, vfLen16, maskAll);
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
    __VEC_SCOPE__
    {
        Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskBf16 = Reg::CreateMask<bfloat16_t>();

        Reg::RegTensor<T> vdFp4;
        Reg::RegTensor<bfloat16_t> vdBf16_0, vdBf16_1, vdBf16_2, vdBf16_3;
        Reg::RegTensor<bfloat16_t> vdScale_0, vdScale_1;

        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(
            vdFp4, xLocalAddr, vfLen16);

        Reg::Cast<bfloat16_t, T, castTraitFp4ToBf16>(vdBf16_0, vdFp4, maskBf16);

        Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                       Reg::LoadDist::DIST_E2B_B16>(
            vdScale_0, scaleBufAddr, vfLen16);
        Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                       Reg::LoadDist::DIST_E2B_B16>(
            vdScale_1, scaleBufAddr + vfLen16, vfLen16);

        Reg::Mul(vdBf16_0, vdBf16_0, vdScale_0, maskBf16);
        Reg::Mul(vdBf16_1, vdBf16_1, vdScale_0, maskBf16);
        Reg::Mul(vdBf16_2, vdBf16_2, vdScale_1, maskBf16);
        Reg::Mul(vdBf16_3, vdBf16_3, vdScale_1, maskBf16);

        if constexpr (IsFp32Type<U>()) {
            Reg::RegTensor<float> vdFp32_0, vdFp32_1, vdFp32_2, vdFp32_3;
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(vdFp32_0, vdBf16_0, maskAll);
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(vdFp32_1, vdBf16_1, maskAll);
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(vdFp32_2, vdBf16_2, maskAll);
            Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(vdFp32_3, vdBf16_3, maskAll);

            Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B32>(
                yLocalAddr, vdFp32_0, vfLen32, maskAll);
            Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B32>(
                yLocalAddr, vdFp32_1, vfLen32, maskAll);
            Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B32>(
                yLocalAddr, vdFp32_2, vfLen32, maskAll);
            Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B32>(
                yLocalAddr, vdFp32_3, vfLen32, maskAll);
        } else if constexpr (IsBf16Type<U>()) {
            Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdBf16_0, vfLen16Double, maskAll);
            Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdBf16_1, vfLen16Double, maskAll);
            Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdBf16_2, vfLen16Double, maskAll);
            Reg::StoreAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdBf16_3, vfLen16Double, maskAll);
        } else {
            Reg::RegTensor<half> vdFp16_0, vdFp16_1, vdFp16_2, vdFp16_3;
            Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(vdFp16_0, vdBf16_0, maskAll);
            Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(vdFp16_1, vdBf16_1, maskAll);
            Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(vdFp16_2, vdBf16_2, maskAll);
            Reg::Cast<half, bfloat16_t, castTraitFp32ToFp16>(vdFp16_3, vdBf16_3, maskAll);

            Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdFp16_0, vfLen16Double, maskAll);
            Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdFp16_1, vfLen16Double, maskAll);
            Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdFp16_2, vfLen16Double, maskAll);
            Reg::StoreAlign<half, Reg::PostLiteral::POST_MODE_UPDATE,
                            Reg::StoreDist::DIST_NORM_B16>(
                yLocalAddr, vdFp16_3, vfLen16Double, maskAll);
        }
    }
}

} // namespace AntiMxQuant

#endif // ANTI_MX_QUANT_TAIL_AXIS_H
