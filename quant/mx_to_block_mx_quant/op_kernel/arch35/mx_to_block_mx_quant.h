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
 * \file mx_to_block_mx_quant.h
 * \brief MxToBlockMxQuant kernel class: converts MX-format (FP4+mxscale) to Block-MX (FP8+scale1+scale2).
 * \tparam T  Input dtype: fp4x2_e2m1_t, fp4x2_e1m2_t
 * \tparam U  Output dtype: fp8_e5m2_t, fp8_e4m3fn_t
 * \tparam rowMode  Template param: 0=row aligned to 64, 1=not aligned (has tail rows)
 */

#ifndef MX_TO_BLOCK_MX_QUANT_H
#define MX_TO_BLOCK_MX_QUANT_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "mx_to_block_mx_quant_common.h"

namespace MxToBlockMxQuantNs {
using namespace AscendC;

template <typename T, typename U, uint64_t rowMode>
class MxToBlockMxQuant {
public:
    __aicore__ inline MxToBlockMxQuant() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mxScale, GM_ADDR y,
                                GM_ADDR scale1, GM_ADDR scale2,
                                const MxToBlockMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const MxToBlockMxQuantTilingData* tilingData);
    __aicore__ inline void GetGmParams();
    __aicore__ inline void GetUbParams();

    __aicore__ inline void CopyIn(int64_t rowLoopIdx, int64_t colLoopIdx,
                                  int64_t ubFactorRowNum, int64_t ubFactorColNum);
    __aicore__ inline void Compute(int64_t ubFactorRowNum, int64_t ubFactorColNum);
    __aicore__ inline void CopyOut(int64_t rowLoopIdx, int64_t colLoopIdx,
                                   int64_t ubFactorRowNum, int64_t ubFactorColNum);

private:
    TPipe pipe_;
    // Input queues
    TQue<QuePosition::VECIN, DB_BUFFER> inQueueX_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueueMxScale_;
    // Output queues
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueueY_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueueScale1_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueueScale2_;
    // Temporary compute buffer
    TBuf<QuePosition::VECCALC> scaleTmpBuffer_;
    TBuf<QuePosition::VECCALC> tmpBuffer_;
    TBuf<QuePosition::VECCALC> scale2InterleaveBuffer_;

    // Global memory tensors
    GlobalTensor<uint8_t> xGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> scale1Gm_;
    GlobalTensor<uint8_t> scale2Gm_;

    // Tiling parameters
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
    int64_t colScaleNum_{0};
    int64_t dstType_{0};

    // Core-level parameters
    int64_t coreIdx_{0};
    int64_t coreColIdx_{0};
    int64_t coreRowIdx_{0};
    int64_t xGmOffset_{0};
    int64_t mxScaleGmOffset_{0};
    int64_t yGmOffset_{0};
    int64_t scale1GmOffset_{0};
    int64_t scale2GmOffset_{0};

    // UB factor parameters
    int64_t ubFactorColBlockNum_{0};
    int64_t ubFactorRowBlockNum_{0};
    int64_t ubFactorColNum_{0};
    int64_t ubFactorRowNum_{0};
    // int64_t ubFactorColLoopNum_{0};
    // int64_t ubFactorRowLoopNum_{0};
    // int64_t ubFactorColNormalBlockNum_{0};
    // int64_t ubFactorColTailBlockNum_{0};
    int64_t ubFactorColNormalLen_{0};
    int64_t ubFactorColTailLen_{0};
    int64_t ubFactorRowNormalNum_{0};
    // int64_t ubFactorRowTailNum_{0};

    // const
    uint8_t maxOffset{6};   // T fp4_e2m1 U fp8_e4m3_fn
    static constexpr uint32_t DIGIT_EIGHT = 8;
    
    static constexpr AscendC::Reg::CastTrait castTraitFp8E8M0ToBf16 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    static constexpr AscendC::Reg::CastTrait castTraitFp4ToBf16 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    static constexpr AscendC::Reg::CastTrait castTraitUint8ToUint16 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    static constexpr AscendC::Reg::CastTrait castTraitBf16ToFp32_0 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::Reg::CastTrait castTraitBf16ToFp32_1 = {
        AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::SAT,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    static constexpr Reg::CastTrait castTrait32to80 = {
        Reg::RegLayout::ZERO, Reg::SatMode::SAT,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTrait32to81 = {
        Reg::RegLayout::ONE, Reg::SatMode::SAT,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTrait32to82 = {
        Reg::RegLayout::TWO, Reg::SatMode::SAT,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTrait32to83 = {
        Reg::RegLayout::THREE, Reg::SatMode::SAT,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
};

// ============================================================================
// Init
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::Init(
    GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    const MxToBlockMxQuantTilingData* tilingData)
{
#if (__NPU_ARCH__ == 3510)
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    ParseTilingData(tilingData);
    GetGmParams();
    GetUbParams();

    if constexpr (IsSame<T, fp4x2_e1m2_t>::value && IsSame<U, fp8_e4m3fn_t>::value) {
        maxOffset = 8;
    } else if constexpr (IsSame<T, fp4x2_e1m2_t>::value && IsSame<U, fp8_e5m2_t>::value) {
        maxOffset = 15;
    } else if constexpr (IsSame<T, fp4x2_e2m1_t>::value && IsSame<U, fp8_e5m2_t>::value) {
        maxOffset = 13;
    }

    int64_t xBufSize = DIGIT_ONE * SPLIT_M * SPLIT_N / DIGIT_TWO;  // FP4 is 0.5 byte
    int64_t mxScaleBufSize = DIGIT_ONE * SPLIT_M * MXSCALE_NUM_ALIGN32;
    int64_t yBufSize = DIGIT_ONE * SPLIT_M * SPLIT_N * sizeof(uint8_t);
    int64_t scale1BufSize = DIGIT_ONE * SPLIT_M * MXSCALE_NUM_ALIGN32;
    int64_t scale2BufSize = DIGIT_ONE * (SPLIT_M / BLOCK_SIZE) * SPLIT_N;
    int64_t scaleTmpBufSize = DIGIT_ONE * SPLIT_M * BLOCK_SIZE * DIGIT_TWO * sizeof(uint8_t);
    int64_t tmpBufSize = DIGIT_ONE * SCALE_TMP_SIZE * sizeof(uint8_t);
    int64_t scale2InterleaveBufSize = DIGIT_ONE * (SPLIT_M / BLOCK_SIZE) * SPLIT_N * sizeof(uint8_t);

    pipe_.InitBuffer(inQueueX_, DB_BUFFER, xBufSize);
    pipe_.InitBuffer(inQueueMxScale_, DB_BUFFER, mxScaleBufSize);
    pipe_.InitBuffer(outQueueY_, DB_BUFFER, yBufSize);
    pipe_.InitBuffer(outQueueScale1_, DB_BUFFER, scale1BufSize);
    pipe_.InitBuffer(outQueueScale2_, DB_BUFFER, scale2BufSize);
    pipe_.InitBuffer(scaleTmpBuffer_, scaleTmpBufSize);
    pipe_.InitBuffer(tmpBuffer_, tmpBufSize);
    pipe_.InitBuffer(scale2InterleaveBuffer_, scale2InterleaveBufSize);

    // Set global memory addresses with core offsets
    xGm_.SetGlobalBuffer((__gm__ uint8_t*)x + xGmOffset_);
    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale + mxScaleGmOffset_);
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + yGmOffset_);
    scale1Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale1 + scale1GmOffset_);
    scale2Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale2 + scale2GmOffset_);
}

// ============================================================================
// ParseTilingData
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::ParseTilingData(
    const MxToBlockMxQuantTilingData* tilingData)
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
    colScaleNum_ = tilingData->colScaleNum;
    dstType_ = tilingData->dstType;
}

// ============================================================================
// GetGmParams
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::GetGmParams()
{
    coreIdx_ = GetBlockIdx();
    coreColIdx_ = coreIdx_ % colTileNum_;
    coreRowIdx_ = coreIdx_ / colTileNum_;

    // x offset: FP4 packed (0.5 byte per element)
    xGmOffset_ = (coreRowIdx_ * rowNormalBlockNum_ * SPLIT_M * colNum_ +
                  coreColIdx_ * colNormalBlockNum_ * SPLIT_N) / DIGIT_TWO;

    // mxscale offset
    mxScaleGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * SPLIT_M * colScaleNum_ +
                       coreColIdx_ * colNormalBlockNum_ * DIGIT_SIXTEEN;

    // y offset: FP8 (1 byte per element)
    yGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * SPLIT_M * colNum_ +
                 coreColIdx_ * colNormalBlockNum_ * SPLIT_N;

    // scale1 and scale2 offsets (computed based on output shape layout)
    scale1GmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * SPLIT_M * colScaleNum_ + 
                      coreColIdx_ * colNormalBlockNum_ * DIGIT_SIXTEEN;
    scale2GmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * DIGIT_TWO * colNum_ + 
                      coreColIdx_ * colNormalBlockNum_ * SPLIT_N;
}

// ============================================================================
// GetUbParams
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::GetUbParams()
{
    // Column factor: number of SPLIT_N (512) blocks assigned to this core
    if (coreColIdx_ == colTileNum_ - 1) {
        ubFactorColNum_ = colTailLen_;
        ubFactorColBlockNum_ = ops::CeilDiv(colTailLen_, SPLIT_N);
    } else {
        ubFactorColBlockNum_ = colNormalBlockNum_;
        ubFactorColNum_ = ubFactorColBlockNum_ * SPLIT_N;
    }

    // Row factor: number of SPLIT_M (64) rows assigned to this core
    if (coreRowIdx_ == rowTileNum_ - 1) {
        ubFactorRowNum_ = rowTailLen_;
        ubFactorRowBlockNum_ = ops::CeilDiv(rowTailLen_, SPLIT_M);
    } else {
        ubFactorRowNum_ = rowNormalBlockNum_ * SPLIT_M;
        ubFactorRowBlockNum_ = rowNormalBlockNum_;
    }

    ubFactorColNormalLen_ = SPLIT_N;
    ubFactorColTailLen_ = ubFactorColNum_ - (ubFactorColBlockNum_ - 1) * SPLIT_N;

    ubFactorRowNormalNum_ = SPLIT_M; // process one SPLIT_M row block at a time
}

// ============================================================================
// Process
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::Process()
{
    if (coreIdx_ >= usedCoreNum_) {
        return;
    }

    for (int64_t rowLoopIdx = 0; rowLoopIdx < ubFactorRowBlockNum_; rowLoopIdx++) {
        int64_t curRowNum = ubFactorRowNormalNum_;
        for (int64_t colLoopIdx = 0; colLoopIdx < ubFactorColBlockNum_; colLoopIdx++) {
            int64_t curColNum = (colLoopIdx < ubFactorColBlockNum_ - 1) ?
                                ubFactorColNormalLen_ : ubFactorColTailLen_;
            CopyIn(rowLoopIdx, colLoopIdx, curRowNum, curColNum);
            Compute(curRowNum, curColNum);
            CopyOut(rowLoopIdx, colLoopIdx, curRowNum, curColNum);
        }
    }
}

// ============================================================================
// CopyIn (stub - implementation to be filled)
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::CopyIn(
    int64_t rowLoopIdx, int64_t colLoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum)
{
    // TODO: implement data copy from GM to UB
    // - Copy x (FP4 packed) from xGm_ to inQueueX_
    LocalTensor<uint8_t> xLocal = inQueueX_.AllocTensor<uint8_t>();
    int64_t xOffset = (rowLoopIdx * ubFactorRowNormalNum_ * colNum_ +
                        colLoopIdx * ubFactorColNormalLen_) / DIGIT_TWO;
    int64_t anotherStride = (SPLIT_N - ubFactorColNum) / DIGIT_TWO / UBBlockSize_;      // 补齐到 512 个数，既 256 Bytes
    int64_t xPad = ubFactorColNum % BLOCK_SIZE == 0 ? 0 : (BLOCK_SIZE - ubFactorColNum % BLOCK_SIZE) / DIGIT_TWO;

    DataCopyExtParams copyInParamX = {
        static_cast<uint16_t>(ubFactorRowNum),
        static_cast<uint32_t>(ubFactorColNum / DIGIT_TWO * sizeof(uint8_t)),
        static_cast<uint32_t>((colNum_ - ubFactorColNum) / DIGIT_TWO * sizeof(uint8_t)),
        static_cast<uint32_t>(anotherStride), 0};
    DataCopyPadExtParams<uint8_t> xPadParams{true, 0, static_cast<uint8_t>(xPad), 0};
    DataCopyPad(xLocal, xGm_[xOffset], copyInParamX, xPadParams);
    inQueueX_.EnQue(xLocal);

    // - Copy mxscale (FP8_E8M0) from mxScaleGm_ to inQueueMxScale_
    LocalTensor<uint8_t> scaleLocal = inQueueMxScale_.AllocTensor<uint8_t>();
    int64_t ubFactorColBlockNum = ops::CeilDiv(ubFactorColNum, BLOCK_SIZE);
    int64_t scaleNum = ops::CeilDiv(ubFactorColBlockNum, DIGIT_TWO) * DIGIT_TWO;
    int64_t scaleOffset = rowLoopIdx * ubFactorRowNormalNum_ * colScaleNum_ + colLoopIdx * DIGIT_SIXTEEN;
    int64_t scalePad = UBBlockSize_ - scaleNum;

    DataCopyExtParams copyInParamScale = {
        static_cast<uint16_t>(ubFactorRowNum),
        static_cast<uint32_t>(scaleNum),
        static_cast<uint32_t>((colScaleNum_ - scaleNum)),
        0, 0};
    DataCopyPadExtParams<uint8_t> scalePadParams{true, 0, static_cast<uint8_t>(scalePad), 0};
    DataCopyPad<uint8_t>(scaleLocal, mxScaleGm_[scaleOffset], copyInParamScale, scalePadParams);
    inQueueMxScale_.EnQue(scaleLocal);
}

// ============================================================================
// Compute (stub - implementation to be filled)
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::Compute(
    int64_t ubFactorRowNum, int64_t ubFactorColNum)
{
    // TODO: implement quantization computation
    // - Dequant FP4 x with mxscale to intermediate value
    // - Requant to FP8 (E5M2 or E4M3FN) with block-level scaling
    // - Produce y, scale1, scale2
    LocalTensor<uint8_t> xLocal = inQueueX_.DeQue<uint8_t>();
    LocalTensor<uint8_t> scaleLocal = inQueueMxScale_.DeQue<uint8_t>();
    LocalTensor<uint8_t> yLocal = outQueueY_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> scale1Local = outQueueScale1_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> scale2Local = outQueueScale2_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> scale2InterLeaveBuf = scale2InterleaveBuffer_.Get<uint8_t>();

    auto xLocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(xLocal.GetPhyAddr());
    auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr());
    auto yLocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(yLocal.GetPhyAddr());
    auto scale1LocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(scale1Local.GetPhyAddr());
    auto scale2LocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(scale2Local.GetPhyAddr());

    auto scaleTmpBufAddr = reinterpret_cast<__ubuf__ uint32_t*>(scaleTmpBuffer_.Get<uint32_t>().GetPhyAddr());
    auto tmpBufAddr = reinterpret_cast<__ubuf__ uint32_t*>(tmpBuffer_.Get<uint32_t>().GetPhyAddr());
    auto scale2InterleaveBufAddr = reinterpret_cast<__ubuf__ uint8_t*>(scale2InterLeaveBuf.GetPhyAddr());
    
    auto scaleTmpBackBufAddr = scaleTmpBufAddr;
    auto scale2InterleaveBackBufAddr = scale2InterleaveBufAddr;

    uint16_t loopNum = ops::CeilDiv(ubFactorRowNum, BLOCK_SIZE);           // 2
    uint16_t loopNumBlock = static_cast<uint16_t>(BLOCK_SIZE);
    uint16_t scaleLoopStep = static_cast<uint16_t>(BLOCK_SIZE);
    uint16_t scale1OutLoopNum = static_cast<uint16_t>(4);

    __VEC_SCOPE__
    {
        Reg::MaskReg scaleMask = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg scaleStoreMask = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL16>();
        Reg::MaskReg mulMask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        
        Reg::RegTensor<uint8_t> maxScale;
        Reg::RegTensor<uint8_t> vdMaxOffset;
        // Reg::RegTensor<uint8_t> vdMaxRegTensor;
        Reg::RegTensor<int16_t> zeroRegTensor;
        Reg::RegTensor<uint8_t> preBroadCastScale, preBroadCastScale2x, preBroadCastScale4x;
        Reg::RegTensor<uint8_t> vdScale, vdScale2x, vdScale4x, vdScaleTmp;
        Reg::RegTensor<uint8_t> vdScale2One, vdScale2Two;
        Reg::RegTensor<uint8_t> vdScaleOne, vdScaleTwo;
        Reg::RegTensor<bfloat16_t> vdScaleOneBf16, vdScaleTwoBf16;
        Reg::RegTensor<bfloat16_t> vdScaleBf16_0_0, vdScaleBf16_0_1, vdScaleBf16_0_2, vdScaleBf16_0_3, vdScaleBf16_1_0, vdScaleBf16_1_1, vdScaleBf16_1_2, vdScaleBf16_1_3;
        Reg::RegTensor<bfloat16_t> vdFp4U8_0, vdFp4U8_1, vdFp4U8_2, vdFp4U8_3;
        Reg::MaskReg invalidMask;
        Reg::MaskReg zeroMask_0;
        Reg::MaskReg zeroMask_1;

        Reg::Duplicate(vdMaxOffset, maxOffset);
        Reg::Duplicate(zeroRegTensor, 0);

        for (uint16_t i = 0; i < loopNum; i++) {
            Reg::Duplicate(maxScale, 0);
            // Reg::Duplicate(vdMaxRegTensor, 254);
            for (uint16_t j = 0; j < loopNumBlock; j++) {
                Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_BLK>(
                        vdScale, mxScaleLocalAddr, scaleLoopStep);
                Reg::Max(maxScale, maxScale, vdScale, scaleMask);
                Reg::Interleave(vdScale2x, vdScaleTmp, vdScale, vdScale);
                Reg::Interleave(vdScale4x, vdScaleTmp, vdScale2x, vdScale2x);
                Reg::StoreAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                        scaleTmpBufAddr, (Reg::RegTensor<uint32_t>&)vdScale4x, DIGIT_SIXTEEN, scaleStoreMask);
            }

            // Reg::CompareScalar<uint8_t, CMPMODE::NE>(invalidMask, maxScale, 0, scaleMask); // INF/NAN
            // Reg::Sub(preBroadCastScale, maxScale, vdMaxOffset, invalidMask);
            Reg::Compare<uint8_t, CMPMODE::LE>(invalidMask, maxScale, vdMaxOffset, scaleMask);
            Reg::Select(maxScale, vdMaxOffset, maxScale, invalidMask);
            Reg::Sub(preBroadCastScale, maxScale, vdMaxOffset, scaleMask);
            for (uint16_t k = 0; k < scale1OutLoopNum; k++) {
                Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                        scale1LocalAddr, preBroadCastScale, vfLen8, scaleMask);
            }
            Reg::Interleave(preBroadCastScale2x, vdScaleTmp, preBroadCastScale, preBroadCastScale);
            Reg::Interleave(preBroadCastScale4x, vdScaleTmp, preBroadCastScale2x, preBroadCastScale2x);
            Reg::StoreAlign<uint32_t>(tmpBufAddr, (Reg::RegTensor<uint32_t>&)preBroadCastScale4x, scaleStoreMask);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_E2B_B32>((Reg::RegTensor<uint32_t>&)vdScale2One, tmpBufAddr);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_E2B_B32>((Reg::RegTensor<uint32_t>&)vdScale2Two, tmpBufAddr + DIGIT_EIGHT);    // + 8
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(scale2InterleaveBufAddr, vdScale2One, vfLen8, scaleMask);
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(scale2InterleaveBufAddr, vdScale2Two, vfLen8, scaleMask);
            Reg::Cast<uint16_t, uint8_t, castTraitUint8ToUint16>((Reg::RegTensor<uint16_t>&)vdScale2One, (Reg::RegTensor<uint8_t>&)vdScale2One, scaleMask);      // uint8 无法直接转 int16，先转uint16再用int16进行解析
            Reg::Cast<uint16_t, uint8_t, castTraitUint8ToUint16>((Reg::RegTensor<uint16_t>&)vdScale2Two, (Reg::RegTensor<uint8_t>&)vdScale2Two, scaleMask);
            // Reg::Duplicate(vdMaxRegTensor, 127);

            for (uint16_t j = 0; j < loopNumBlock; j++) {
                // Load 256 bytes of FP4 raw data
                Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK4_B8>(
                    (Reg::RegTensor<uint8_t>&)vdFp4U8_0, xLocalAddr, vfLen32);        // 01 00 00 00 23 00 00 00 45 00 00 00 ......
                Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK4_B8>(
                    (Reg::RegTensor<uint8_t>&)vdFp4U8_1, xLocalAddr, vfLen32);        // 128129 00 00 00 130131 00 00 00 ......
                Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK4_B8>(
                    (Reg::RegTensor<uint8_t>&)vdFp4U8_2, xLocalAddr, vfLen32);        // 256257 00 00 00 258259 00 00 00 ......
                Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK4_B8>(
                    (Reg::RegTensor<uint8_t>&)vdFp4U8_3, xLocalAddr, vfLen32);        // 384385 00 00 00 386387 00 00 00 ......
                
                Reg::LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B32>(
                    (Reg::RegTensor<uint32_t>&)vdScaleOne, scaleTmpBackBufAddr, DIGIT_EIGHT);   // + 8
                Reg::LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B32>(
                    (Reg::RegTensor<uint32_t>&)vdScaleTwo, scaleTmpBackBufAddr, DIGIT_EIGHT);    // + 8


                // scale = 130(2**3) max_scale = 150(2**123)     130-(150-6)=-14   ===> 2**-14  ====> 130    144->254-144=110  130+110-127=113
                // scale = -10 117 max_scale = 128 255 117 - (255 - 6) = -132   ==> 249->254-249=5   117+5-127 = -5 -> 0   =====>scale 2**-127  * 1.5 = 0
                // scale = 
                // x/2^(z-y-6)=x*2^(y-z+6)
                // x = 1.5 (32*64)  y = 2**3  130  (32*2)   z = 2**10   137   (1*2)
                // 1.5*2**3   1.5*2**3/2**10=1.5*2**(3-10)  -->1.5*2**(3-10+6)  2**(10-6) 

                // 假设存在 x = 1.5 scale = -10(e8m0) 117(uint8) max_scale = 128/nan(e8m0) 255(uint8)  exp_offset = 6
                // 若没有下面的 compare select
                // scale_muti = -10 - (128 - 6) = -132    uint8 => 117 - 249 => -132(uint8 回绕变成 124) => 124 + 127(bias) = 251 ===> y = 1.5 * 2**(251-127) =>fp8e4m3 = 448.0     (这里计算的指数位为251-127，是不对的)
                // 加上下面的 compare select
                // scale_muti = -10 < (128-6) ? (128-6):-10 ==> (128-6)-(128-6) = 0 ==> 
                

                Reg::Cast<uint16_t, uint8_t, castTraitUint8ToUint16>((Reg::RegTensor<uint16_t>&)vdScaleOne, (Reg::RegTensor<uint8_t>&)vdScaleOne, scaleMask);      // uint8 无法直接转 int16，先转uint16再用int16进行解析
                Reg::Cast<uint16_t, uint8_t, castTraitUint8ToUint16>((Reg::RegTensor<uint16_t>&)vdScaleTwo, (Reg::RegTensor<uint8_t>&)vdScaleTwo, scaleMask);
                Reg::Sub((Reg::RegTensor<int16_t>&)vdScaleOne, (Reg::RegTensor<int16_t>&)vdScaleOne, (Reg::RegTensor<int16_t>&)vdScale2One, scaleMask);
                Reg::Sub((Reg::RegTensor<int16_t>&)vdScaleTwo, (Reg::RegTensor<int16_t>&)vdScaleTwo, (Reg::RegTensor<int16_t>&)vdScale2Two, scaleMask);
                Reg::Adds((Reg::RegTensor<int16_t>&)vdScaleOne, (Reg::RegTensor<int16_t>&)vdScaleOne, 127, scaleMask);
                Reg::Adds((Reg::RegTensor<int16_t>&)vdScaleTwo, (Reg::RegTensor<int16_t>&)vdScaleTwo, 127, scaleMask);
                Reg::Compare<int16_t, CMPMODE::LE>(zeroMask_0, (Reg::RegTensor<int16_t>&)vdScaleOne, zeroRegTensor, scaleMask);
                Reg::Compare<int16_t, CMPMODE::LE>(zeroMask_1, (Reg::RegTensor<int16_t>&)vdScaleTwo, zeroRegTensor, scaleMask);
                Reg::Select((Reg::RegTensor<int16_t>&)vdScaleOne, zeroRegTensor, (Reg::RegTensor<int16_t>&)vdScaleOne, zeroMask_0);
                Reg::Select((Reg::RegTensor<int16_t>&)vdScaleTwo, zeroRegTensor, (Reg::RegTensor<int16_t>&)vdScaleTwo, zeroMask_1);

                
                // Reg::Add(vdScaleOne, vdScaleOne, vdScale2One, scaleMask);
                // Reg::Add(vdScaleTwo, vdScaleTwo, vdScale2Two, scaleMask);
                // Reg::Compare<uint8_t, CMPMODE::LE>(zeroMask_0, vdScaleOne, vdMaxRegTensor, scaleMask);
                // Reg::Compare<uint8_t, CMPMODE::LE>(zeroMask_1, vdScaleTwo, vdMaxRegTensor, scaleMask);
                // Reg::Sub(vdScaleOne, vdScaleOne, vdMaxRegTensor, scaleMask);
                // Reg::Sub(vdScaleTwo, vdScaleTwo, vdMaxRegTensor, scaleMask);
                // Reg::Select(vdScaleOne, zeroRegTensor, vdScaleOne, zeroMask_0);
                // Reg::Select(vdScaleTwo, zeroRegTensor, vdScaleTwo, zeroMask_1);

                // Reg::Compare<uint8_t, CMPMODE::LE>(zeroMask_0, vdScaleOne, vdScale2One, scaleMask);
                // Reg::Compare<uint8_t, CMPMODE::LE>(zeroMask_1, vdScaleTwo, vdScale2Two, scaleMask);
                // Reg::Select(vdScaleOne, vdScale2One, vdScaleOne, zeroMask_0);
                // Reg::Select(vdScaleTwo, vdScale2Two, vdScaleTwo, zeroMask_1);
                // Reg::Sub(vdScaleOne, vdScaleOne, vdScale2One, scaleMask);
                // Reg::Sub(vdScaleTwo, vdScaleTwo, vdScale2Two, scaleMask);
                // Reg::Adds(vdScaleOne, vdScaleOne, 127, scaleMask);
                // Reg::Adds(vdScaleTwo, vdScaleTwo, 127, scaleMask);

                Reg::Cast<bfloat16_t, T, castTraitFp4ToBf16>(
                    vdFp4U8_0, (Reg::RegTensor<T>&)vdFp4U8_0, scaleMask);  // 0 - 127
                Reg::Cast<bfloat16_t, T, castTraitFp4ToBf16>(
                    vdFp4U8_1, (Reg::RegTensor<T>&)vdFp4U8_1, scaleMask);  // 128 - 255
                Reg::Cast<bfloat16_t, T, castTraitFp4ToBf16>(
                    vdFp4U8_2, (Reg::RegTensor<T>&)vdFp4U8_2, scaleMask);  // 256 - 383
                Reg::Cast<bfloat16_t, T, castTraitFp4ToBf16>(
                    vdFp4U8_3, (Reg::RegTensor<T>&)vdFp4U8_3, scaleMask);  // 384 - 511

                Reg::ShiftLefts((Reg::RegTensor<uint16_t>&)vdScaleOneBf16, (Reg::RegTensor<uint16_t>&)vdScaleOne, SHR_NUM_FOR_BF16, mulMask);
                Reg::ShiftLefts((Reg::RegTensor<uint16_t>&)vdScaleTwoBf16, (Reg::RegTensor<uint16_t>&)vdScaleTwo, SHR_NUM_FOR_BF16, mulMask);
                Reg::Interleave((Reg::RegTensor<uint16_t>&)vdScaleBf16_0_0, (Reg::RegTensor<uint16_t>&)vdScaleBf16_0_1, (Reg::RegTensor<uint16_t>&)vdScaleOneBf16, (Reg::RegTensor<uint16_t>&)vdScaleOneBf16);
                Reg::Interleave((Reg::RegTensor<uint16_t>&)vdScaleBf16_1_0, (Reg::RegTensor<uint16_t>&)vdScaleBf16_1_1, (Reg::RegTensor<uint16_t>&)vdScaleTwoBf16, (Reg::RegTensor<uint16_t>&)vdScaleTwoBf16);

                Reg::Mul(vdFp4U8_0, vdFp4U8_0, vdScaleBf16_0_0, mulMask); // 0-127
                Reg::Mul(vdFp4U8_1, vdFp4U8_1, vdScaleBf16_0_1, mulMask); // 128-255
                Reg::Mul(vdFp4U8_2, vdFp4U8_2, vdScaleBf16_1_0, mulMask); // 256-383
                Reg::Mul(vdFp4U8_3, vdFp4U8_3, vdScaleBf16_1_1, mulMask); // 384-511

                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    (Reg::RegTensor<float>&)vdScaleBf16_0_0, vdFp4U8_0, scaleMask);      
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    (Reg::RegTensor<float>&)vdScaleBf16_0_1, vdFp4U8_0, scaleMask); 
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    (Reg::RegTensor<float>&)vdScaleBf16_0_2, vdFp4U8_1, scaleMask);      
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    (Reg::RegTensor<float>&)vdScaleBf16_0_3, vdFp4U8_1, scaleMask); 
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    (Reg::RegTensor<float>&)vdScaleBf16_1_0, vdFp4U8_2, scaleMask);      
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    (Reg::RegTensor<float>&)vdScaleBf16_1_1, vdFp4U8_2, scaleMask); 
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(
                    (Reg::RegTensor<float>&)vdScaleBf16_1_2, vdFp4U8_3, scaleMask);      
                Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(
                    (Reg::RegTensor<float>&)vdScaleBf16_1_3, vdFp4U8_3, scaleMask); 
                
                Reg::Cast<U, float, castTrait32to80>(
                    (Reg::RegTensor<U>&)vdScaleBf16_0_0, (Reg::RegTensor<float>&)vdScaleBf16_0_0, scaleMask);
                Reg::Cast<U, float, castTrait32to81>(
                    (Reg::RegTensor<U>&)vdScaleBf16_0_1, (Reg::RegTensor<float>&)vdScaleBf16_0_1, scaleMask);
                Reg::Cast<U, float, castTrait32to80>(
                    (Reg::RegTensor<U>&)vdScaleBf16_0_2, (Reg::RegTensor<float>&)vdScaleBf16_0_2, scaleMask);
                Reg::Cast<U, float, castTrait32to81>(
                    (Reg::RegTensor<U>&)vdScaleBf16_0_3, (Reg::RegTensor<float>&)vdScaleBf16_0_3, scaleMask);
                Reg::Cast<U, float, castTrait32to82>(
                    (Reg::RegTensor<U>&)vdScaleBf16_1_0, (Reg::RegTensor<float>&)vdScaleBf16_1_0, scaleMask);
                Reg::Cast<U, float, castTrait32to83>(
                    (Reg::RegTensor<U>&)vdScaleBf16_1_1, (Reg::RegTensor<float>&)vdScaleBf16_1_1, scaleMask);
                Reg::Cast<U, float, castTrait32to82>(
                    (Reg::RegTensor<U>&)vdScaleBf16_1_2, (Reg::RegTensor<float>&)vdScaleBf16_1_2, scaleMask);
                Reg::Cast<U, float, castTrait32to83>(
                    (Reg::RegTensor<U>&)vdScaleBf16_1_3, (Reg::RegTensor<float>&)vdScaleBf16_1_3, scaleMask);

                Reg::Add((Reg::RegTensor<uint8_t>&)vdScaleBf16_0_0, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_0, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_1, scaleMask);
                Reg::Add((Reg::RegTensor<uint8_t>&)vdScaleBf16_0_2, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_2, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_3, scaleMask);
                Reg::Add((Reg::RegTensor<uint8_t>&)vdScaleBf16_1_0, (Reg::RegTensor<uint8_t>&)vdScaleBf16_1_0, (Reg::RegTensor<uint8_t>&)vdScaleBf16_1_1, scaleMask);
                Reg::Add((Reg::RegTensor<uint8_t>&)vdScaleBf16_1_2, (Reg::RegTensor<uint8_t>&)vdScaleBf16_1_2, (Reg::RegTensor<uint8_t>&)vdScaleBf16_1_3, scaleMask);
                Reg::Add((Reg::RegTensor<uint8_t>&)vdScaleBf16_0_0, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_0, (Reg::RegTensor<uint8_t>&)vdScaleBf16_1_0, scaleMask);
                Reg::Add((Reg::RegTensor<uint8_t>&)vdScaleBf16_0_2, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_2, (Reg::RegTensor<uint8_t>&)vdScaleBf16_1_2, scaleMask);

                Reg::DeInterleave((Reg::RegTensor<uint16_t>&)vdScaleBf16_0_0, (Reg::RegTensor<uint16_t>&)vdScaleBf16_0_2, (Reg::RegTensor<uint16_t>&)vdScaleBf16_0_0, (Reg::RegTensor<uint16_t>&)vdScaleBf16_0_2);
                
                Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(yLocalAddr, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_0, vfLen8, scaleMask);
                Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(yLocalAddr, (Reg::RegTensor<uint8_t>&)vdScaleBf16_0_2, vfLen8, scaleMask);
            }
        }

        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();        // 不加这个MemBar，scale2 会出现偶现的精度问题
        for (uint16_t i = 0; i < loopNum; i++) {
            Reg::LoadAlign<uint8_t>(vdScale2One, scale2InterleaveBackBufAddr + 0 * vfLen8 * 2 + i * vfLen8);
            Reg::LoadAlign<uint8_t>(vdScale2Two, scale2InterleaveBackBufAddr + 1 * vfLen8 * 2 + i * vfLen8);
            Reg::Interleave(vdScale2One, vdScale2Two, vdScale2One, vdScale2Two);
            Reg::StoreAlign<uint8_t>(scale2LocalAddr + i * vfLen8 * 2 + 0 * vfLen8, vdScale2One, scaleMask);
            Reg::StoreAlign<uint8_t>(scale2LocalAddr + i * vfLen8 * 2 + 1 * vfLen8, vdScale2Two, scaleMask);
        }
    }

    inQueueX_.FreeTensor(xLocal);
    inQueueMxScale_.FreeTensor(scaleLocal);
    outQueueY_.EnQue(yLocal);
    outQueueScale1_.EnQue(scale1Local);
    outQueueScale2_.EnQue(scale2Local);
}

// ============================================================================
// CopyOut (stub - implementation to be filled)
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::CopyOut(
    int64_t rowLoopIdx, int64_t colLoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum)
{
    // TODO: implement data copy from UB to GM    
    // - Copy y (FP8) from outQueueY_ to yGm_
    LocalTensor<uint8_t> yLocal = outQueueY_.DeQue<uint8_t>();
    int64_t yOffset = rowLoopIdx * ubFactorRowNormalNum_ * colNum_ + colLoopIdx * ubFactorColNormalLen_;
    int64_t anotherStride = (SPLIT_N - ubFactorColNum) * sizeof(uint8_t) / UBBlockSize_;      // 补齐到 512 个数，既 512 Bytes
    DataCopyExtParams copyOutParamY = {
        static_cast<uint16_t>(ubFactorRowNum),
        static_cast<uint32_t>(ubFactorColNum * sizeof(uint8_t)),
        static_cast<uint32_t>(anotherStride),
        static_cast<uint32_t>((colNum_ - ubFactorColNum) * sizeof(uint8_t)), 0};
    DataCopyPad(yGm_[yOffset], yLocal, copyOutParamY);
    outQueueY_.FreeTensor(yLocal);

    // - Copy scale1 (FP8_E8M0) from outQueueScale1_ to scale1Gm_   -2轴上BroadCast
    int64_t ubFactorColBlockNum = ops::CeilDiv(ubFactorColNum, BLOCK_SIZE);
    int64_t ubFactorColScaleNum = ops::CeilDiv(ubFactorColBlockNum, DIGIT_TWO) * DIGIT_TWO;
    LocalTensor<uint8_t> scale1Local = outQueueScale1_.DeQue<uint8_t>();
    int64_t scale1Offset = rowLoopIdx * ubFactorRowNormalNum_ * colScaleNum_ +
                            colLoopIdx * DIGIT_ONE * DIGIT_SIXTEEN;
    DataCopyExtParams copyOutParamScale1 = {
        static_cast<uint16_t>(ubFactorRowNum),
        static_cast<uint32_t>(ubFactorColScaleNum * sizeof(uint8_t)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((colScaleNum_ - ubFactorColScaleNum) * sizeof(uint8_t)), 0};
    DataCopyPad(scale1Gm_[scale1Offset], scale1Local, copyOutParamScale1);
    outQueueScale1_.FreeTensor(scale1Local);

    // - Copy scale2 (FP8_E8M0) from outQueueScale2_ to scale2Gm_
    LocalTensor<uint8_t> scale2Local = outQueueScale2_.DeQue<uint8_t>();
    int64_t scale2Offset = rowLoopIdx * DIGIT_TWO * colNum_ +
                            colLoopIdx * DIGIT_ONE * DIGIT_SIXTEEN * BLOCK_SIZE;
    DataCopyExtParams copyOutParamScale2 = {
        static_cast<uint16_t>(DIGIT_TWO),
        static_cast<uint32_t>(ubFactorColNum * sizeof(uint8_t)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((colNum_ - ubFactorColNum) * sizeof(uint8_t)), 0};
    DataCopyPad<uint8_t, PaddingMode::Compact>(scale2Gm_[scale2Offset], scale2Local, copyOutParamScale2);
    outQueueScale2_.FreeTensor(scale2Local);
}

} // namespace MxToBlockMxQuantNs

// Expose kernel class at global scope for the entry file
template <typename T, typename U, uint64_t rowMode>
using MxToBlockMxQuant = MxToBlockMxQuantNs::MxToBlockMxQuant<T, U, rowMode>;

#endif // MX_TO_BLOCK_MX_QUANT_H
