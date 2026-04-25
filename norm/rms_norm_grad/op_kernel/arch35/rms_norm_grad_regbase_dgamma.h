/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_regbase_dgamma.h
 * \brief RmsNorm regbase dgamma
 */

#ifndef RMS_NORM_GRAD_REGBASE_DGAMMA_H
#define RMS_NORM_GRAD_REGBASE_DGAMMA_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "rms_norm_grad_dgamma_regbase_helper.h"

namespace RmsNormGrad {
using namespace AscendC;
template <typename DY_TYPE, typename X_TYPE, typename RSTD_TYPE, int32_t TILING_KEY, int32_t BUFFER_NUM = 2>
class RegbaseDgamma {
public:
    __aicore__ inline RegbaseDgamma(TPipe* pipe, const RmsNormGradRegbaseTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(
        __gm__ uint8_t* dy, __gm__ uint8_t* x, __gm__ uint8_t* rstd, __gm__ uint8_t* gamma, __gm__ uint8_t* dx,
        __gm__ uint8_t* dgamma, __gm__ uint8_t* workspace)
    {
        coreIdx_ = AscendC::GetBlockIdx();
        if (coreIdx_ >= tiling_->usedCoreNumDG) {
            return;
        }
        blockSize_ = tiling_->blockSize;
        vlFp32_ = VECTOR_REG_WIDTH / sizeof(float);
        colsPerUB_ = vlFp32_;
        cols_ = tiling_->dxTilingData.cols;
        rows_ = tiling_->dxTilingData.rows;
        binaryAddK_ = tiling_->binaryAddKDG;
        colsPerCore_ = tiling_->colsPerCoreDG;
        rowsPerUB_ = tiling_->rowsPerUBDG;
        gmOffset_ = colsPerCore_ * coreIdx_;
        colsUbLoopCount_ = CEIL_DIV(colsPerCore_, colsPerUB_);
        dyGm_.SetGlobalBuffer((__gm__ DY_TYPE*)dy);
        xGm_.SetGlobalBuffer((__gm__ X_TYPE*)x);
        rstdGm_.SetGlobalBuffer((__gm__ RSTD_TYPE*)rstd);
        dgammaGm_.SetGlobalBuffer((__gm__ float*)dgamma);

        colsPerLoopAlign_ = BLOCK_ALIGN(colsPerUB_ * sizeof(float), blockSize_) / sizeof(float);
        int64_t rowsPerUbAligned = BLOCK_ALIGN(rowsPerUB_ * sizeof(float), blockSize_) / sizeof(float);
        Ppipe_->InitBuffer(rstdQueue_, BUFFER_NUM, (rowsPerUbAligned * sizeof(float)));
        Ppipe_->InitBuffer(dyQueue_, BUFFER_NUM, (rowsPerUB_ * colsPerLoopAlign_ * sizeof(float)));
        Ppipe_->InitBuffer(xQueue_, BUFFER_NUM, (rowsPerUB_ * colsPerLoopAlign_ * sizeof(float)));
        Ppipe_->InitBuffer(dgammaQueue_, BUFFER_NUM, ((rowsPerUB_ + 1) * colsPerLoopAlign_ * sizeof(float)));

        if (TILING_KEY == 7001) {
            Ppipe_->InitBuffer(
                binaryAddCacheQueue_, BUFFER_NUM,
                ((tiling_->binaryAddKDG + RESERVESIZE) * colsPerLoopAlign_ * sizeof(float)));
            Ppipe_->InitBuffer(dgammaQueue1_, BUFFER_NUM, ((rowsPerUB_ + 1) * colsPerLoopAlign_ * sizeof(float)));
        }

        // Quant
        dxGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dx));
        dxQuantGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace));
        mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace));

        int64_t inBufferSize_ = BLOCK_ALIGN(
            static_cast<int64_t>(colsPerUB_ * rowsPerUB_ * sizeof(DY_TYPE)),
            static_cast<int64_t>(32));
        int64_t mxScaleBufferSize_ = BLOCK_ALIGN(
            static_cast<int64_t>(
                colsPerUB_ * ((rowsPerUB_ + DIGIT_TWO * tilingData_.blockSize - 1) /
                             (DIGIT_TWO * tilingData_.blockSize) * DIGIT_TWO)),
            static_cast<int64_t>(32));
        int64_t outBufferSize_ = BLOCK_ALIGN(
            static_cast<int64_t>(colsPerUB_ * rowsPerUB_), static_cast<int64_t>(32));
        int64_t tmpBufferSize_ = BLOCK_ALIGN(
            static_cast<int64_t>(
                colsPerUB_ *
                ((rowsPerUB_ + DIGIT_TWO * tilingData_.blockSize - 1) / (DIGIT_TWO * tilingData_.blockSize) *
                 DIGIT_TWO) *
                sizeof(DY_TYPE)),
            static_cast<int64_t>(32));
        int64_t tmpScaleBufferSize_ = BLOCK_ALIGN(
            static_cast<int64_t>(
                colsPerUB_ * ((rowsPerUB_ + DIGIT_TWO * tilingData_.blockSize - 1) /
                             (DIGIT_TWO * tilingData_.blockSize) * DIGIT_TWO)),
            static_cast<int64_t>(32));

        Ppipe_->InitBuffer(dxQueue_, BUFFER_NUM, inBufferSize_);
        Ppipe_->InitBuffer(mxScaleQueue_, BUFFER_NUM, mxScaleBufferSize_);
        Ppipe_->InitBuffer(dxQuantQueue_, BUFFER_NUM, outBufferSize_);
        Ppipe_->InitBuffer(tmpBuf, tmpBufferSize_);
        Ppipe_->InitBuffer(tmpScaleBuf, tmpScaleBufferSize_);

        // Align for fp16, fp8, fp4
        dataLen16Align_ = (colsPerUB_ + 15) / 16 * 16;
        dataLen32Align_ = (colsPerUB_ + 31) / 32 * 32;
        dataLen64Align_ = (colsPerUB_ + 63) / 64 * 64;

        calcBlockLoop_ = (rowsPerUB_ + tilingData_.blockSize - 1) / tilingData_.blockSize;
        calcBlockTail_ = rowsPerUB_ % tilingData_.blockSize;
    }

    __aicore__ inline void CopyInputsToUB(
        LocalTensor<DY_TYPE> dyLocal, LocalTensor<X_TYPE> xLocal, LocalTensor<RSTD_TYPE> rstdLocal, int64_t inputOffset,
        int32_t copyLen, int32_t curRowsNum, int32_t rstdOffset)
    {
        // Datacopy Params for input_x & input_dy
        DataCopyPadExtParams<X_TYPE> padParams_x;
        padParams_x.isPad = false;
        DataCopyExtParams dataCopyParams_x;
        dataCopyParams_x.blockCount = curRowsNum;
        dataCopyParams_x.blockLen = copyLen * sizeof(X_TYPE);
        dataCopyParams_x.srcStride = (cols_ - copyLen) * sizeof(X_TYPE);
        dataCopyParams_x.dstStride = (colsPerUB_ - copyLen) * sizeof(X_TYPE) / blockSize_;
        // Datacopy Params for input_rstd
        DataCopyPadExtParams<RSTD_TYPE> padParams_rstd;
        padParams_rstd.isPad = false;
        DataCopyExtParams dataCopyParams_rstd;
        dataCopyParams_rstd.blockCount = 1;
        dataCopyParams_rstd.blockLen = curRowsNum * sizeof(RSTD_TYPE);
        dataCopyParams_rstd.srcStride = 0;
        dataCopyParams_rstd.dstStride = 0;

        DataCopyPad(xLocal, xGm_[inputOffset], dataCopyParams_x, padParams_x);
        DataCopyPad(dyLocal, dyGm_[inputOffset], dataCopyParams_x, padParams_x);
        DataCopyPad(rstdLocal, rstdGm_[rstdOffset], dataCopyParams_rstd, padParams_rstd);
    }

    __aicore__ inline void CopyInputsToUBWithQuant(
        LocalTensor<DY_TYPE> dyLocal, LocalTensor<X_TYPE> xLocal, LocalTensor<RSTD_TYPE> rstdLocal, LocalTensor<DY_TYPE> dx, int64_t inputOffset,
        int32_t copyLen, int32_t curRowsNum, int32_t rstdOffset)
    {
        // Datacopy Params for input_x & input_dy
        DataCopyPadExtParams<X_TYPE> padParams_x;
        padParams_x.isPad = false;
        DataCopyExtParams dataCopyParams_x;
        dataCopyParams_x.blockCount = curRowsNum;
        dataCopyParams_x.blockLen = copyLen * sizeof(X_TYPE);
        dataCopyParams_x.srcStride = (cols_ - copyLen) * sizeof(X_TYPE);
        dataCopyParams_x.dstStride = (colsPerUB_ - copyLen) * sizeof(X_TYPE) / blockSize_;
        // Datacopy Params for input_rstd
        DataCopyPadExtParams<RSTD_TYPE> padParams_rstd;
        padParams_rstd.isPad = false;
        DataCopyExtParams dataCopyParams_rstd;
        dataCopyParams_rstd.blockCount = 1;
        dataCopyParams_rstd.blockLen = curRowsNum * sizeof(RSTD_TYPE);
        dataCopyParams_rstd.srcStride = 0;
        dataCopyParams_rstd.dstStride = 0;

        DataCopyPad(xLocal, xGm_[inputOffset], dataCopyParams_x, padParams_x);
        DataCopyPad(dyLocal, dyGm_[inputOffset], dataCopyParams_x, padParams_x);
        DataCopyPad(dx, dxGm_[inputOffset], dataCopyParams_x, padParams_x);
        DataCopyPad(rstdLocal, rstdGm_[rstdOffset], dataCopyParams_rstd, padParams_rstd);
    }

    __aicore__ inline void CopyDgammaToGm(
        LocalTensor<float> outLocal, uint32_t dgammaGmOffset, int32_t curCols, int32_t dgammaUBOffset)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = curCols * sizeof(float);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(dgammaGm_[dgammaGmOffset], outLocal[dgammaUBOffset], dataCopyParams);
    }

    __aicore__ inline void CopyOutQuant(
        int64_t yOffset, int64_t scaleOutOffset, int64_t blockCount, int64_t dataLen)
    {
        uint16_t outBurst = 0;
        uint32_t outBlockLen = 0;
        uint32_t srcStride = 0;
        uint32_t dstStride = 0;
        int64_t YOffset = yOffset;
        uint32_t scaleSrcStride = DIGIT_TWO * ((dataLen + 31) / 32) - (DIGIT_TWO * dataLen + 31) / 32;

        if constexpr (IsSameType<fp8_e4m3fn_t, fp4x2_e2m1_t>::value || IsSameType<fp8_e4m3fn_t, fp4x2_e1m2_t>::value) {
            outBurst = blockCount;
            outBlockLen = dataLen / DIGIT_TWO * sizeof(uint8_t);
            srcStride = 0;
            dstStride = (tilingData_.postAxisSize - dataLen) / DIGIT_TWO * sizeof(uint8_t);
            YOffset = yOffset / DIGIT_TWO;
        } else {
            outBurst = blockCount;
            outBlockLen = dataLen * sizeof(uint8_t);
            srcStride = 0;
            dstStride = (tilingData_.postAxisSize - dataLen) * sizeof(uint8_t);
            YOffset = yOffset;
        }
        DataCopyExtParams yCopyOutParams = {
            static_cast<uint16_t>(outBurst), static_cast<uint32_t>(outBlockLen), static_cast<uint32_t>(srcStride),
            static_cast<uint32_t>(dstStride), static_cast<uint32_t>(0)};

        DataCopyExtParams scaleCopyOutParams = {
            static_cast<uint16_t>(
                (blockCount + DIGIT_TWO * tilingData_.blockSize - 1) / (DIGIT_TWO * tilingData_.blockSize)),
            static_cast<uint32_t>(dataLen * DIGIT_TWO * sizeof(uint8_t)), static_cast<uint32_t>(scaleSrcStride),
            static_cast<uint32_t>(DIGIT_TWO * (tilingData_.postAxisSize - dataLen) * sizeof(uint8_t)),
            static_cast<uint32_t>(0)};

        LocalTensor<uint8_t> yLocal = dxQuantQueue_.template DeQue<uint8_t>();
        DataCopyPad(dxQuantGm_[YOffset], yLocal, yCopyOutParams);
        dxQuantQueue_.FreeTensor(yLocal);

        LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.template DeQue<uint8_t>();
        DataCopyPad(mxScaleGm_[scaleOutOffset], mxScaleLocal, scaleCopyOutParams);
        mxScaleQueue_.FreeTensor(mxScaleLocal);
    }

    __aicore__ inline void VFCalcPreDgamma(
        __local_mem__ DY_TYPE* dyAddr, __local_mem__ X_TYPE* xAddr, __local_mem__ RSTD_TYPE* rstdAddr,
        __local_mem__ float* dgammaOutAddr, uint16_t curUBLoopColsCount, int32_t curRowsNum)
    {
        uint16_t colsRegLoopCount = CEIL_DIV(curUBLoopColsCount, vlFp32_);
        uint32_t colsPerLoop = colsPerUB_;
        uint32_t colsPerLoopAlign = colsPerLoopAlign_;

        __VEC_SCOPE__
        {
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            // 计算二分累加前的乘法计算
            for (uint16_t k = 0; k < static_cast<uint16_t>(curRowsNum); k++) {
                CalcMulRes<DY_TYPE, X_TYPE, RSTD_TYPE, TILING_KEY>(
                    dyAddr, xAddr, rstdAddr, dgammaOutAddr, pregMain, (k * colsRegLoopCount) * vlFp32_, k);
            }
        }
    }

    __aicore__ inline void VFDuplicateRows(__local_mem__ float* srcAddr, uint32_t padRowsLen, uint64_t rowsBoundLine)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> tempReg;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            uint32_t sreg0 = padRowsLen;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            // 填充数据
            AscendC::MicroAPI::Duplicate(tempReg, 0);
            AscendC::MicroAPI::DataCopy(srcAddr + static_cast<uint32_t>(rowsBoundLine), tempReg, pregLoop);
        }
    }

    __aicore__ inline void VFBinaryReduceSumWithoutTail(
        __local_mem__ float* dgammaOutAddr, uint16_t curUbLoopColsCount, int64_t rows)
    {
        uint32_t BinaryAddNumLevel2 = rows / REDUCEBY8ELENUM;
        uint32_t BinaryAddNumLevel1 = BinaryAddNumLevel2 <= REDUCEBY8ELENUM ? 1 : BinaryAddNumLevel2 / 16;
        if (rows <= REDUCEBY8ELENUM) {
            BinaryAddNumLevel1 = 0;
        }
        __VEC_SCOPE__
        {
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            // 计算二分累加level2
            for (uint16_t i = 0; i < static_cast<uint16_t>(BinaryAddNumLevel2); i++) {
                reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32_, i * vlFp32_);
            }
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
            // 计算二分累加level1
            if (BinaryAddNumLevel1 == 1) {
                if (BinaryAddNumLevel2 == REDUCEBY8ELENUM) {
                    reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32_, 0);
                } else if (BinaryAddNumLevel2 == REDUCEBY4ELENUM) {
                    reduceSumCompressedBy4(dgammaOutAddr, pregMain, vlFp32_, 0);
                } else if (BinaryAddNumLevel2 == REDUCEBY2ELENUM) {
                    reduceSumCompressedBy2(dgammaOutAddr, pregMain, vlFp32_, 0);
                } else if (BinaryAddNumLevel2 == REDUCEBY1ELENUM) {
                    reduceSumCompressedBy1(dgammaOutAddr, pregMain, vlFp32_);
                }
            } else {
                for (uint16_t i = 0; i < BinaryAddNumLevel1; i++) {
                    reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32_, i * vlFp32_);
                }
                // 计算二分累加level0
                if (BinaryAddNumLevel1 == REDUCEBY8ELENUM) {
                    reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32_, 0);
                } else if (BinaryAddNumLevel1 == REDUCEBY4ELENUM) {
                    reduceSumCompressedBy4(dgammaOutAddr, pregMain, vlFp32_, 0);
                } else if (BinaryAddNumLevel1 == REDUCEBY2ELENUM) {
                    reduceSumCompressedBy2(dgammaOutAddr, pregMain, vlFp32_, 0);
                } else if (BinaryAddNumLevel1 == REDUCEBY1ELENUM) {
                    reduceSumCompressedBy1(dgammaOutAddr, pregMain, vlFp32_);
                }
            }
            if (rows == REDUCEBY4ELENUM) {
                reduceSumCompressedBy4(dgammaOutAddr, pregMain, vlFp32_, 0);
            } else if (rows == REDUCEBY2ELENUM) {
                reduceSumCompressedBy2(dgammaOutAddr, pregMain, vlFp32_, 0);
            } else if (rows == REDUCEBY1ELENUM) {
                reduceSumCompressedBy1(dgammaOutAddr, pregMain, vlFp32_);
            }
        }
    }

    __aicore__ inline void VFHandleTailRows(
        __local_mem__ float* dgammaOutAddr, uint16_t rowsTail, uint64_t tailDataOffset)
    {
        uint32_t BinaryAddTailNum = (rowsTail + COMPRESSBY8ELENUM - 1) / COMPRESSBY8ELENUM;

        __VEC_SCOPE__
        {
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            uint64_t rowsBoundLine = rows_ * vlFp32_;
            for (uint16_t i = 0; i < static_cast<uint16_t>(BinaryAddTailNum - 1); i++) {
                reduceSumCompressedBy8WithOutPad(
                    dgammaOutAddr, dgammaOutAddr + tailDataOffset, pregMain, i * vlFp32_ * COMPRESSBY8ELENUM, vlFp32_);
            }
            reduceSumCompressedBy8WithPad(
                dgammaOutAddr, dgammaOutAddr, pregMain, (BinaryAddTailNum - 1) * vlFp32_ * COMPRESSBY8ELENUM,
                rowsBoundLine, vlFp32_, tailDataOffset);
        }
    }

    __aicore__ inline void VFHandleTailRowsWithTwoBuffer(
        __local_mem__ float* dgammaOutAddr, __local_mem__ float* dgammaOutAddr1, uint64_t tailRowsNum)
    {
        uint32_t BinaryAddTailNum = (tailRowsNum + COMPRESSBY8ELENUM - 1) / COMPRESSBY8ELENUM;
        uint32_t tailDataOffset = 0;

        __VEC_SCOPE__
        {
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            uint64_t rowsBoundLine = tailRowsNum * vlFp32_;
            for (uint16_t i = 0; i < static_cast<uint16_t>(BinaryAddTailNum - 1); i++) {
                reduceSumCompressedBy8WithOutPad(
                    dgammaOutAddr, dgammaOutAddr1, pregMain, i * vlFp32_ * COMPRESSBY8ELENUM, vlFp32_);
            }
            reduceSumCompressedBy8WithPad(
                dgammaOutAddr, dgammaOutAddr1, pregMain, (BinaryAddTailNum - 1) * vlFp32_ * COMPRESSBY8ELENUM,
                rowsBoundLine, vlFp32_, tailDataOffset);
        }
    }

    __aicore__ inline void CalcDgamma(uint32_t inputOffset, uint32_t currentCols, bool isWithPad)
    {
        LocalTensor<RSTD_TYPE> rstdLocal = rstdQueue_.template AllocTensor<RSTD_TYPE>();
        LocalTensor<DY_TYPE> dyLocal = dyQueue_.template AllocTensor<DY_TYPE>();
        LocalTensor<X_TYPE> xLocal = xQueue_.template AllocTensor<X_TYPE>();
        LocalTensor<float> dgammaOutLocal = dgammaQueue_.template AllocTensor<float>();

        CopyInputsToUB(dyLocal, xLocal, rstdLocal, inputOffset, currentCols, rowsPerUB_, 0);
        xQueue_.EnQue(xLocal);
        rstdQueue_.EnQue(rstdLocal);
        dyQueue_.EnQue(dyLocal);

        dyLocal = dyQueue_.template DeQue<DY_TYPE>();
        xLocal = xQueue_.template DeQue<X_TYPE>();
        rstdLocal = rstdQueue_.template DeQue<RSTD_TYPE>();

        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal[0].GetPhyAddr();
        __local_mem__ X_TYPE* xAddr = (__local_mem__ X_TYPE*)xLocal[0].GetPhyAddr();
        __local_mem__ RSTD_TYPE* rstdAddr = (__local_mem__ RSTD_TYPE*)rstdLocal[0].GetPhyAddr();
        __local_mem__ float* dgammaOutAddr = (__local_mem__ float*)dgammaOutLocal[0].GetPhyAddr();

        VFCalcPreDgamma(dyAddr, xAddr, rstdAddr, dgammaOutAddr, currentCols, rowsPerUB_);
        dyQueue_.FreeTensor(dyLocal);
        xQueue_.FreeTensor(xLocal);
        rstdQueue_.FreeTensor(rstdLocal);
        if (isWithPad) {
            uint32_t mainRows = rows_ - tiling_->rowsTailDG;
            VFDuplicateRows(dgammaOutAddr, vlFp32_, rows_ * vlFp32_);
            tailDataOffset_ = mainRows * vlFp32_;
            VFHandleTailRows(dgammaOutAddr, tiling_->rowsTailDG, tailDataOffset_);
            VFBinaryReduceSumWithoutTail(dgammaOutAddr, currentCols, mainRows);
        } else {
            VFBinaryReduceSumWithoutTail(dgammaOutAddr, currentCols, rows_);
        }

        dgammaQueue_.EnQue(dgammaOutLocal);
        dgammaOutLocal = dgammaQueue_.template DeQue<float>();
        CopyDgammaToGm(dgammaOutLocal, inputOffset, currentCols, 0);

        dgammaQueue_.FreeTensor(dgammaOutLocal);
    }

    __aicore__ inline void CalcLargeRowsDgammaWithQuant(
        uint32_t inputOffset, uint32_t currentCols, uint32_t i, LocalTensor<float> binaryAddCacheLocal,
        LocalTensor<DY_TYPE> dx, LocalTensor<uint8_t> dxQuant, LocalTensor<uint8_t> mxScale, LocalTensor<uint8_t> tmpScaleLocal,
        LocalTensor<uint16_t> tmpLocal)
    {
        LocalTensor<RSTD_TYPE> rstdLocal = rstdQueue_.template AllocTensor<RSTD_TYPE>();
        LocalTensor<DY_TYPE> dyLocal = dyQueue_.template AllocTensor<DY_TYPE>();
        LocalTensor<X_TYPE> xLocal = xQueue_.template AllocTensor<X_TYPE>();
        LocalTensor<float> dgammaOutLocal = dgammaQueue_.template AllocTensor<float>();
        int64_t cacheID = GetCacheID(i);
        uint32_t rstdOffset = i * rowsPerUB_;

        CopyInputsToUBWithQuant(dyLocal, xLocal, rstdLocal, dx, inputOffset, currentCols, rowsPerUB_, rstdOffset);
        xQueue_.EnQue(xLocal);
        rstdQueue_.EnQue(rstdLocal);
        dyQueue_.EnQue(dyLocal);

        dyLocal = dyQueue_.template DeQue<DY_TYPE>();
        xLocal = xQueue_.template DeQue<X_TYPE>();
        rstdLocal = rstdQueue_.template DeQue<RSTD_TYPE>();

        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal[0].GetPhyAddr();
        __local_mem__ X_TYPE* xAddr = (__local_mem__ X_TYPE*)xLocal[0].GetPhyAddr();
        __local_mem__ RSTD_TYPE* rstdAddr = (__local_mem__ RSTD_TYPE*)rstdLocal[0].GetPhyAddr();
        __local_mem__ float* dgammaOutAddr = (__local_mem__ float*)dgammaOutLocal[0].GetPhyAddr();

        // Quant
        dxQueue_.EnQue(dx);
        dx = dxQueue_.template DeQue<DY_TYPE>();
        auto dxAddr = (__ubuf__ DY_TYPE*)dx.GetPhyAddr();
        auto dxQuantAddr = (__ubuf__ uint8_t*)dxQuant.GetPhyAddr();
        auto mxTmpScaleAddr = (__ubuf__ uint8_t*)tmpScaleLocal.GetPhyAddr();
        auto tmpAddr = (__ubuf__ uint16_t*)tmpLocal.GetPhyAddr();

        int64_t dxOffset = 0;
        int64_t dxQuantOffset = 0;
        int64_t scaleUbOffset = 0;
        int64_t tmpOffset = 0;

        VFCalcPreDgamma(dyAddr, xAddr, rstdAddr, dgammaOutAddr, currentCols, rowsPerUB_);

        // Quant
        int64_t calcLoop = rowsPerUB_ / 32;
        for (int64_t i = 0; i < calcLoop; i++) {
            dxOffset = i * tilingData_.blockSize * dataLen16Align_;
            if constexpr ((IsSameType<fp8_e4m3fn_t, float8_e4m3_t>::value) || (IsSameType<fp8_e4m3fn_t, float8_e5m2_t>::value)) {
                dxQuantOffset = i * tilingData_.blockSize * dataLen32Align_;
            } else {
                dxQuantOffset = i * tilingData_.blockSize * dataLen64Align_ / DIGIT_TWO;
            }
            scaleUbOffset = i * dataLen32Align_;
            tmpOffset = i * dataLen16Align_;
            if constexpr (calcMode == ModeTwo || calcMode == ModeOne) {
                ComputeScaleCuBlas<calcMode>(
                    rowsPerUB_, blockSize_, dxAddr + dxOffset, mxTmpScaleAddr + scaleUbOffset, tmpAddr + tmpOffset);
            }
            ComputeYVf(rowsPerUB_, blockSize_, dxAddr + dxOffset, tmpAddr + tmpOffset, dxQuantAddr + dxQuantOffset);
        }
        if (calcBlockTail_ != 0) {
            dxOffset = calcLoop * tilingData_.blockSize * dataLen16Align_;
            if constexpr ((IsSameType<fp8_e4m3fn_t, float8_e4m3_t>::value) || (IsSameType<fp8_e4m3fn_t, float8_e5m2_t>::value)) {
                dxQuantOffset = calcLoop * tilingData_.blockSize * dataLen32Align_;
            } else {
                dxQuantOffset = calcLoop * tilingData_.blockSize * dataLen64Align_ / DIGIT_TWO;
            }
            scaleUbOffset = calcLoop * dataLen32Align_;
            tmpOffset = calcLoop * dataLen16Align_;
            if constexpr (calcMode == ModeTwo || calcMode == ModeOne) {
                ComputeScaleCuBlas<calcMode>(
                    rowsPerUB_, static_cast<uint16_t>(calcBlockTail_), dxAddr + dxOffset, mxTmpScaleAddr + scaleUbOffset,
                    tmpAddr + tmpOffset);
            }
            ComputeYVf(
                rowsPerUB_, static_cast<uint16_t>(calcBlockTail_), dxAddr + dxOffset, tmpAddr + tmpOffset, dxQuantAddr + dxQuantOffset);
        }
        // 交织
        for (int64_t i = 0; i < ((calcBlockLoop_ + 1) / DIGIT_TWO * DIGIT_TWO); i++) {
            if (i % DIGIT_TWO == 1) {
                Interleave(
                    mxScale[(i - 1) * dataLen32Align_], mxScale[i * dataLen32Align_],
                    tmpScaleLocal[(i - 1) * dataLen32Align_], tmpScaleLocal[i * dataLen32Align_], dataLen32Align_);
            }
        }
        mxScaleQueue_.template EnQue(mxScale); // 搬运时出队
        dxQuantQueue_.template EnQue(dxQuant);
        dxQueue_.template FreeTensor(dx);

        dyQueue_.FreeTensor(dyLocal);
        xQueue_.FreeTensor(xLocal);
        rstdQueue_.FreeTensor(rstdLocal);

        VFBinaryReduceSumWithoutTail(dgammaOutAddr, currentCols, rowsPerUB_);
        UpdateCache(binaryAddCacheLocal, dgammaOutAddr, cacheID, vlFp32_);
        dgammaQueue_.FreeTensor(dgammaOutLocal);
    }

    __aicore__ inline void CalcLargeRowsDgamma(
        uint32_t inputOffset, uint32_t currentCols, uint32_t i, LocalTensor<float> binaryAddCacheLocal)
    {
        LocalTensor<RSTD_TYPE> rstdLocal = rstdQueue_.template AllocTensor<RSTD_TYPE>();
        LocalTensor<DY_TYPE> dyLocal = dyQueue_.template AllocTensor<DY_TYPE>();
        LocalTensor<X_TYPE> xLocal = xQueue_.template AllocTensor<X_TYPE>();
        LocalTensor<float> dgammaOutLocal = dgammaQueue_.template AllocTensor<float>();
        int64_t cacheID = GetCacheID(i);
        uint32_t rstdOffset = i * rowsPerUB_;

        CopyInputsToUB(dyLocal, xLocal, rstdLocal, inputOffset, currentCols, rowsPerUB_, rstdOffset);
        xQueue_.EnQue(xLocal);
        rstdQueue_.EnQue(rstdLocal);
        dyQueue_.EnQue(dyLocal);

        dyLocal = dyQueue_.template DeQue<DY_TYPE>();
        xLocal = xQueue_.template DeQue<X_TYPE>();
        rstdLocal = rstdQueue_.template DeQue<RSTD_TYPE>();

        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal[0].GetPhyAddr();
        __local_mem__ X_TYPE* xAddr = (__local_mem__ X_TYPE*)xLocal[0].GetPhyAddr();
        __local_mem__ RSTD_TYPE* rstdAddr = (__local_mem__ RSTD_TYPE*)rstdLocal[0].GetPhyAddr();
        __local_mem__ float* dgammaOutAddr = (__local_mem__ float*)dgammaOutLocal[0].GetPhyAddr();

        VFCalcPreDgamma(dyAddr, xAddr, rstdAddr, dgammaOutAddr, currentCols, rowsPerUB_);
        dyQueue_.FreeTensor(dyLocal);
        xQueue_.FreeTensor(xLocal);
        rstdQueue_.FreeTensor(rstdLocal);

        VFBinaryReduceSumWithoutTail(dgammaOutAddr, currentCols, rowsPerUB_);
        UpdateCache(binaryAddCacheLocal, dgammaOutAddr, cacheID, vlFp32_);
        dgammaQueue_.FreeTensor(dgammaOutLocal);
    }

    __aicore__ inline void CalcLargeRowsDgammaWithPad(
        uint32_t inputOffset, uint32_t tailDyXOffset, uint32_t tailRstdOffset, uint32_t currentCols, uint32_t i,
        LocalTensor<float> binaryAddCacheLocal)
    {
        LocalTensor<RSTD_TYPE> rstdLocal = rstdQueue_.template AllocTensor<RSTD_TYPE>();
        LocalTensor<DY_TYPE> dyLocal = dyQueue_.template AllocTensor<DY_TYPE>();
        LocalTensor<X_TYPE> xLocal = xQueue_.template AllocTensor<X_TYPE>();
        LocalTensor<float> dgammaOutLocal = dgammaQueue_.template AllocTensor<float>();
        int64_t cacheID = GetCacheID(i);
        uint32_t rstdOffset = i * rowsPerUB_;

        CopyInputsToUB(dyLocal, xLocal, rstdLocal, inputOffset, currentCols, rowsPerUB_, rstdOffset);
        xQueue_.EnQue(xLocal);
        rstdQueue_.EnQue(rstdLocal);
        dyQueue_.EnQue(dyLocal);

        dyLocal = dyQueue_.template DeQue<DY_TYPE>();
        xLocal = xQueue_.template DeQue<X_TYPE>();
        rstdLocal = rstdQueue_.template DeQue<RSTD_TYPE>();

        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyLocal[0].GetPhyAddr();
        __local_mem__ X_TYPE* xAddr = (__local_mem__ X_TYPE*)xLocal[0].GetPhyAddr();
        __local_mem__ RSTD_TYPE* rstdAddr = (__local_mem__ RSTD_TYPE*)rstdLocal[0].GetPhyAddr();
        __local_mem__ float* dgammaOutAddr = (__local_mem__ float*)dgammaOutLocal[0].GetPhyAddr();

        VFCalcPreDgamma(dyAddr, xAddr, rstdAddr, dgammaOutAddr, currentCols, rowsPerUB_);
        dyQueue_.FreeTensor(dyLocal);
        xQueue_.FreeTensor(xLocal);
        rstdQueue_.FreeTensor(rstdLocal);

        // 处理累加的尾块
        LocalTensor<RSTD_TYPE> rstdLocal1 = rstdQueue_.template AllocTensor<RSTD_TYPE>();
        LocalTensor<DY_TYPE> dyLocal1 = dyQueue_.template AllocTensor<DY_TYPE>();
        LocalTensor<X_TYPE> xLocal1 = xQueue_.template AllocTensor<X_TYPE>();
        LocalTensor<float> dgammaOutLocal1 = dgammaQueue1_.template AllocTensor<float>();
        int32_t tailRowsNum = i == tiling_->tailBlockCountWithoutPadDG ? rows_ % rowsPerUB_ : rowsPerUB_;
        CopyInputsToUB(dyLocal1, xLocal1, rstdLocal1, tailDyXOffset, currentCols, tailRowsNum, tailRstdOffset);
        xQueue_.EnQue(xLocal1);
        rstdQueue_.EnQue(rstdLocal1);
        dyQueue_.EnQue(dyLocal1);

        dyLocal1 = dyQueue_.template DeQue<DY_TYPE>();
        xLocal1 = xQueue_.template DeQue<X_TYPE>();
        rstdLocal1 = rstdQueue_.template DeQue<RSTD_TYPE>();

        __local_mem__ DY_TYPE* dyAddr1 = (__local_mem__ DY_TYPE*)dyLocal1[0].GetPhyAddr();
        __local_mem__ X_TYPE* xAddr1 = (__local_mem__ X_TYPE*)xLocal1[0].GetPhyAddr();
        __local_mem__ RSTD_TYPE* rstdAddr1 = (__local_mem__ RSTD_TYPE*)rstdLocal1[0].GetPhyAddr();
        __local_mem__ float* dgammaOutAddr1 = (__local_mem__ float*)dgammaOutLocal1[0].GetPhyAddr();

        VFCalcPreDgamma(dyAddr1, xAddr1, rstdAddr1, dgammaOutAddr1, currentCols, rowsPerUB_);
        dyQueue_.FreeTensor(dyLocal1);
        xQueue_.FreeTensor(xLocal1);
        rstdQueue_.FreeTensor(rstdLocal1);

        if (i == tiling_->tailBlockCountWithoutPadDG) {
            VFDuplicateRows(dgammaOutAddr1, vlFp32_, tailRowsNum * vlFp32_);
            VFHandleTailRowsWithTwoBuffer(dgammaOutAddr, dgammaOutAddr1, tailRowsNum);
        } else {
            VFHandleTailRowsWithTwoBuffer(dgammaOutAddr, dgammaOutAddr1, rowsPerUB_);
        }
        dgammaQueue1_.FreeTensor(dgammaOutLocal1);

        VFBinaryReduceSumWithoutTail(dgammaOutAddr, currentCols, rowsPerUB_);
        UpdateCache(binaryAddCacheLocal, dgammaOutAddr, cacheID, vlFp32_);
        dgammaQueue_.FreeTensor(dgammaOutLocal);
    }

    __aicore__ inline void HandlingLargeRows2KAlign(uint32_t startOffset, uint32_t currentCols)
    {
        LocalTensor<float> binaryAddCacheLocal = binaryAddCacheQueue_.template AllocTensor<float>();
        // Quant
        LocalTensor<DY_TYPE> dx = dxQueue_.template AllocTensor<DY_TYPE>();
        LocalTensor<uint8_t> mxScale = mxScaleQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> dxQuant = dxQuantQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> tmpScaleLocal = tmpScaleBuf.Get<uint8_t>();
        LocalTensor<uint16_t> tmpLocal = tmpBuf.Get<uint16_t>();

        for (int32_t i = 0; i < tiling_->mainBlockCountDG; i++) {
            uint32_t inputOffset = startOffset + i * cols_ * rowsPerUB_;
            CalcLargeRowsDgammaWithQuant(inputOffset, currentCols, i, binaryAddCacheLocal, dx, dxQuant, mxScale, tmpScaleLocal, tmpLocal);
            CopyOutQuant(startOffset, startOffset, currentCols, rowsPerUB_);
        }

        binaryAddCacheQueue_.EnQue(binaryAddCacheLocal);
        binaryAddCacheLocal = binaryAddCacheQueue_.template DeQue<float>();
        CopyDgammaToGm(binaryAddCacheLocal, startOffset, currentCols, binaryAddK_ * vlFp32_);
        binaryAddCacheQueue_.FreeTensor(binaryAddCacheLocal);
    }

    __aicore__ inline void HandlingLargeRows2KUnAlign(uint32_t startOffset, uint32_t currentCols)
    {
        LocalTensor<float> binaryAddCacheLocal = binaryAddCacheQueue_.template AllocTensor<float>();
        // 处理row对齐尾块
        for (uint32_t i = 0; i < tiling_->tailBlockCountWithoutPadDG; i++) {
            uint32_t loopOffset = i * cols_ * rowsPerUB_;
            uint32_t inputOffset = startOffset + loopOffset;
            uint32_t tailDyXOffset = inputOffset + tiling_->powerOfTwoBlockCountDG * rowsPerUB_ * cols_;
            uint32_t tailRstdOffset = i * rowsPerUB_ + tiling_->powerOfTwoBlockCountDG * rowsPerUB_;
            CalcLargeRowsDgammaWithPad(inputOffset, tailDyXOffset, tailRstdOffset, currentCols, i, binaryAddCacheLocal);
        }
        // 处理row不对齐尾块
        for (uint32_t i = tiling_->tailBlockCountWithoutPadDG;
             i < tiling_->tailBlockCountWithoutPadDG + tiling_->tailBlockCountwithPadDG; i++) {
            uint32_t loopOffset = i * cols_ * rowsPerUB_;
            uint32_t inputOffset = startOffset + loopOffset;
            uint32_t tailDyXOffset = startOffset + tiling_->mainBlockCountDG * rowsPerUB_ * cols_;
            uint32_t tailRstdOffset = tiling_->mainBlockCountDG * rowsPerUB_;
            CalcLargeRowsDgammaWithPad(inputOffset, tailDyXOffset, tailRstdOffset, currentCols, i, binaryAddCacheLocal);
        }
        // 处理正常主块
        for (uint32_t i = tiling_->tailBlockCountWithoutPadDG + tiling_->tailBlockCountwithPadDG;
             i < tiling_->powerOfTwoBlockCountDG; i++) {
            uint32_t loopOffset = i * cols_ * rowsPerUB_;
            uint32_t inputOffset = startOffset + loopOffset;
            CalcLargeRowsDgamma(inputOffset, currentCols, i, binaryAddCacheLocal);
        }
        binaryAddCacheQueue_.EnQue(binaryAddCacheLocal);
        binaryAddCacheLocal = binaryAddCacheQueue_.template DeQue<float>();
        CopyDgammaToGm(binaryAddCacheLocal, startOffset, currentCols, binaryAddK_ * vlFp32_);
        binaryAddCacheQueue_.FreeTensor(binaryAddCacheLocal);
    }

    __aicore__ inline void Process()
    {
        if (coreIdx_ >= tiling_->usedCoreNumDG) {
            return;
        }
        int64_t inputOffset = 0;
        curCols_ = colsPerUB_;
        if ((coreIdx_ == tiling_->usedCoreNumDG - 1) && !tiling_->isMultiColset) {
            curCols_ = tiling_->colsPerTailCoreDG;
        }
        // main core calc
        bool isWithPad = tiling_->rowsTailDG == 0 ? false : true;
        for (int64_t curLoop = 0; curLoop < colsUbLoopCount_; curLoop++) {
            inputOffset = curLoop * colsPerUB_ + gmOffset_;
            CalcDgamma(inputOffset, curCols_, isWithPad);
        }
        // Handle tail
        inputOffset = tiling_->usedCoreNumDG * colsPerCore_ + coreIdx_ * vlFp32_;
        if (coreIdx_ < tiling_->tailCoreNumDG - 1 && tiling_->isMultiColset) {
            CalcDgamma(inputOffset, curCols_, isWithPad);
        } else if (coreIdx_ == tiling_->tailCoreNumDG - 1 && tiling_->isMultiColset) {
            CalcDgamma(inputOffset, tiling_->colsLastCoreDG, isWithPad);
        }
    }

    __aicore__ inline void ProcessWithLargeRows()
    {
        if (coreIdx_ >= tiling_->usedCoreNumDG) {
            return;
        }
        curCols_ = colsPerUB_;
        if ((coreIdx_ == tiling_->usedCoreNumDG - 1) && !tiling_->isMultiColset) {
            curCols_ = tiling_->colsPerTailCoreDG;
        }
        int64_t inputOffset = 0;
        int64_t outputOffset = 0;
        bool isPowerofTwoRows =
            (tiling_->tailBlockCountwithPadDG + tiling_->tailBlockCountWithoutPadDG) == 0 ? true : false;
        if (isPowerofTwoRows) {
            for (uint32_t curLoop = 0; curLoop < colsUbLoopCount_; curLoop++) {
                outputOffset = curLoop * colsPerUB_ + gmOffset_;
                HandlingLargeRows2KAlign(outputOffset, curCols_);
            }
            outputOffset = tiling_->usedCoreNumDG * colsPerCore_ + coreIdx_ * vlFp32_;
            if (coreIdx_ < tiling_->tailCoreNumDG - 1 && tiling_->isMultiColset) {
                HandlingLargeRows2KAlign(outputOffset, curCols_);
            } else if (coreIdx_ == tiling_->tailCoreNumDG - 1 && tiling_->isMultiColset) {
                HandlingLargeRows2KAlign(outputOffset, tiling_->colsLastCoreDG);
            }
        } else {
            // 核间累加，2k不对齐场景
            for (uint32_t curLoop = 0; curLoop < colsUbLoopCount_; curLoop++) {
                uint32_t startOffset = curLoop * colsPerUB_ + gmOffset_;
                HandlingLargeRows2KUnAlign(startOffset, curCols_);
            }
            uint32_t startOffset = tiling_->usedCoreNumDG * colsPerCore_ + coreIdx_ * vlFp32_;
            if (coreIdx_ < tiling_->tailCoreNumDG - 1 && tiling_->isMultiColset) {
                HandlingLargeRows2KUnAlign(startOffset, curCols_);
            } else if (coreIdx_ == tiling_->tailCoreNumDG - 1 && tiling_->isMultiColset) {
                HandlingLargeRows2KUnAlign(startOffset, tiling_->colsLastCoreDG);
            }
        }
    }

    template <const int64_t calcMode>
    __aicore__ inline void ComputeScaleCuBlas(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ DY_TYPE* xAddr, __ubuf__ uint8_t* mxScaleAddr,
        __ubuf__ uint16_t* tmpAddr)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<DY_TYPE> xRegTensor;
            AscendC::MicroAPI::RegTensor<bfloat16_t> xBF16RegTensor;
            AscendC::MicroAPI::RegTensor<uint16_t> absRegTensor;        // x绝对值
            AscendC::MicroAPI::RegTensor<uint16_t> maxRegTensor;        // 绝对值最大值
            AscendC::MicroAPI::RegTensor<uint16_t> mxScale16RegTensor;  // 16位指数
            AscendC::MicroAPI::RegTensor<uint16_t> mxScale16RegTensor0; // 奇数位16位指数
            // AscendC::MicroAPI::RegTensor<uint16_t> mxScale16RegTensor1; // 偶数位16位指数
            AscendC::MicroAPI::RegTensor<uint16_t> maxEleRegTensorFP16;
            AscendC::MicroAPI::RegTensor<uint32_t> manAbsFP32RegTensor0; // 尾数与指数加1
            // AscendC::MicroAPI::RegTensor<uint32_t> manAbsFP32RegTensor1;
            AscendC::MicroAPI::RegTensor<uint32_t> mxScaleFP32RegTensor0; // 指数
            // AscendC::MicroAPI::RegTensor<uint32_t> mxScaleFP32RegTensor1;
            AscendC::MicroAPI::RegTensor<uint16_t> reversedShareExpRegTensor; // 1/scale
            AscendC::MicroAPI::RegTensor<uint8_t> mxScale;

            AscendC::MicroAPI::RegTensor<uint32_t> manForFP32;
            AscendC::MicroAPI::RegTensor<uint16_t> biasRegTensor;
            AscendC::MicroAPI::RegTensor<uint16_t> maxEleRegTensor;
            AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
            AscendC::MicroAPI::RegTensor<uint32_t> invMax;
            AscendC::MicroAPI::RegTensor<uint16_t> absForX;
            AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
            AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;
            AscendC::MicroAPI::RegTensor<float> dstTypeMaxReg;

            AscendC::MicroAPI::MaskReg p0;
            AscendC::MicroAPI::MaskReg p1;
            AscendC::MicroAPI::MaskReg p2;
            AscendC::MicroAPI::MaskReg p3;
            AscendC::MicroAPI::MaskReg pregAll8 =
                AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::H>(); // 改为64
            AscendC::MicroAPI::MaskReg pregAll16 =
                AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::H>();// 改为64
            AscendC::MicroAPI::MaskReg pregAll32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::H>();

            static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

            AscendC::MicroAPI::Duplicate(absForX, ABS_FOR_UINT16);
            AscendC::MicroAPI::Duplicate(maxEleRegTensorFP16, HALF_INF);
            AscendC::MicroAPI::Duplicate(manForFP32, MAN_FOR_FP32);
            AscendC::MicroAPI::Duplicate(invMax, INV_DTYPE_MAX);
            AscendC::MicroAPI::Duplicate(dstTypeMaxReg, invDstTypeMax_);
            AscendC::MicroAPI::Duplicate(maxRegTensor, 0);
            AscendC::MicroAPI::Duplicate(maxEleRegTensor, MAX_EXP_FOR_BF16);
            AscendC::MicroAPI::Duplicate(biasRegTensor, BF16_EXP_BIAS);
            AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);
            AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
            AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

            for (uint16_t j = 0; j < blockCount; j++) {
                DataCopy(xRegTensor, xAddr + j * dataLen16Align_);
                AscendC::MicroAPI::And(
                    absRegTensor, (AscendC::MicroAPI::RegTensor<uint16_t>&)xRegTensor, absForX, pregAll16);
                AscendC::MicroAPI::Max(maxRegTensor, maxRegTensor, absRegTensor, pregAll16);
            }

            AscendC::MicroAPI::Cast<float, DY_TYPE, castTraitZero>(
                (AscendC::MicroAPI::RegTensor<float>&)manAbsFP32RegTensor0,
                (AscendC::MicroAPI::RegTensor<DY_TYPE>&)maxRegTensor, pregAll16);
            if constexpr (calcMode == ModeOne) {
                AscendC::MicroAPI::Mul(
                    (AscendC::MicroAPI::RegTensor<float>&)manAbsFP32RegTensor0,
                    (AscendC::MicroAPI::RegTensor<float>&)manAbsFP32RegTensor0,
                    (AscendC::MicroAPI::RegTensor<float>&)invMax, pregAll32);
            } else {
                AscendC::MicroAPI::Mul(
                    (AscendC::MicroAPI::RegTensor<float>&)manAbsFP32RegTensor0,
                    (AscendC::MicroAPI::RegTensor<float>&)manAbsFP32RegTensor0, dstTypeMaxReg, pregAll32);
            }

            AscendC::MicroAPI::ShiftRights(mxScaleFP32RegTensor0, manAbsFP32RegTensor0, SHR_NUM_FOR_FP32, pregAll32);
            AscendC::MicroAPI::And(manAbsFP32RegTensor0, manAbsFP32RegTensor0, manForFP32,
                                   pregAll32); // 提取尾数

            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, mxScaleFP32RegTensor0, NUMBER_ZERO, pregAll32);
            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(
                p0, mxScaleFP32RegTensor0, NUMBER_TWO_FIVE_FOUR, p0);
            AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, manAbsFP32RegTensor0, NUMBER_ZERO, p0);

            if constexpr (calcMode == ModeOne) {
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(
                    p1, mxScaleFP32RegTensor0, NUMBER_ZERO, pregAll32);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p1, manAbsFP32RegTensor0, NUMBER_HALF, p1);
                AscendC::MicroAPI::MaskXor(p0, p0, p1, pregAll32);
            }

            AscendC::MicroAPI::Adds(manAbsFP32RegTensor0, mxScaleFP32RegTensor0, 1, p0);
            AscendC::MicroAPI::Select(mxScaleFP32RegTensor0, manAbsFP32RegTensor0, mxScaleFP32RegTensor0, p0);

            AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
                (AscendC::MicroAPI::RegTensor<uint16_t>&)mxScale16RegTensor0, mxScaleFP32RegTensor0);

            DataCopy(mxScaleAddr, mxScale, pregAll8);

            // 求1/scale
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(p0, mxScale16RegTensor, maxEleRegTensor, pregAll16);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(p1, mxScale16RegTensor, biasRegTensor, pregAll16);
            AscendC::MicroAPI::Sub(reversedShareExpRegTensor, biasRegTensor, mxScale16RegTensor, pregAll16);
            AscendC::MicroAPI::Select<uint16_t>(reversedShareExpRegTensor, reversedShareExpRegTensor, nanRegTensor, p0);
            AscendC::MicroAPI::Select<uint16_t>(
                reversedShareExpRegTensor, specialExpRegTensor, reversedShareExpRegTensor, p1);
            DataCopy(tmpAddr, reversedShareExpRegTensor, pregAll16);
        }
    }

    __aicore__ inline void ComputeYVf(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ DY_TYPE* xAddr, __ubuf__ uint16_t* tmpAddr,
        __ubuf__ uint8_t* yAddr)
    {
        if constexpr (IsSameType<DY_TYPE, half>::value) {
            ComputeYFromHalf(dataLen, blockCount, xAddr, tmpAddr, yAddr);
        }
    }

    __aicore__ inline void ComputeYFromHalf(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ DY_TYPE* xAddr, __ubuf__ uint16_t* tmpAddr,
        __ubuf__ uint8_t* yAddr)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<DY_TYPE> xRegTensor;
            AscendC::MicroAPI::RegTensor<bfloat16_t> xBF16RegTensor0;
            AscendC::MicroAPI::RegTensor<bfloat16_t> xBF16RegTensor1;
            AscendC::MicroAPI::RegTensor<float> xFP32RegTensor0;
            AscendC::MicroAPI::RegTensor<float> xFP32RegTensor1;
            AscendC::MicroAPI::RegTensor<uint16_t> reversedShareExpRegTensor;
            AscendC::MicroAPI::RegTensor<float> reversedShareExpFP32RegTensor0;
            AscendC::MicroAPI::RegTensor<float> reversedShareExpFP32RegTensor1;
            AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> yZeroFP8;
            AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> yOneFP8;
            AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> yZeroFP4;

            AscendC::MicroAPI::MaskReg pregAll8 =
                AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::H>(); // 64
            AscendC::MicroAPI::MaskReg pregAll16 =
                AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::H>(); // 64
            AscendC::MicroAPI::MaskReg pregAll32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::H>();

            static constexpr AscendC::MicroAPI::CastTrait castTraitBf16toFp4 = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr AscendC::MicroAPI::CastTrait castTraitXdtypetoFp32Zero = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTraitXdtypetoFp32One = {
                AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTraitFp32toBf16 = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr AscendC::MicroAPI::CastTrait castTraitFp32toYdtype = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

            AscendC::MicroAPI::DataCopy<uint16_t, MicroAPI::LoadDist::DIST_NORM>(reversedShareExpRegTensor, tmpAddr);

            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
                reversedShareExpFP32RegTensor0, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpRegTensor,
                pregAll16);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32One>(
                reversedShareExpFP32RegTensor1, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpRegTensor,
                pregAll16);

            for (uint16_t j = 0; j < blockCount; j++) {
                AscendC::MicroAPI::DataCopy<DY_TYPE, MicroAPI::LoadDist::DIST_NORM>(
                    xRegTensor, xAddr + j * dataLen16Align_);

                AscendC::MicroAPI::Cast<float, DY_TYPE, castTraitXdtypetoFp32Zero>(
                    xFP32RegTensor0, xRegTensor, pregAll16);
                AscendC::MicroAPI::Cast<float, DY_TYPE, castTraitXdtypetoFp32One>(
                    xFP32RegTensor1, xRegTensor, pregAll16);

                AscendC::MicroAPI::Mul(xFP32RegTensor0, xFP32RegTensor0, reversedShareExpFP32RegTensor0, pregAll32);
                AscendC::MicroAPI::Mul(xFP32RegTensor1, xFP32RegTensor1, reversedShareExpFP32RegTensor1, pregAll32);

                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTraitFp32toYdtype>(
                    yZeroFP8, (AscendC::MicroAPI::RegTensor<float>&)xFP32RegTensor0, pregAll32);
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)yZeroFP8,
                    (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);

                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, castTraitFp32toYdtype>(
                    yOneFP8, (AscendC::MicroAPI::RegTensor<float>&)xFP32RegTensor1, pregAll32);
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)yOneFP8, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);

                AscendC::MicroAPI::Interleave(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)yZeroFP8, (AscendC::MicroAPI::RegTensor<uint16_t>&)yOneFP8,
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)yZeroFP8,
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)yOneFP8);

                AscendC::MicroAPI::Pack<uint8_t, uint16_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)yZeroFP8,
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)yZeroFP8);

                DataCopy(yAddr + (j * dataLen32Align_), (AscendC::MicroAPI::RegTensor<uint8_t>&)yZeroFP8, pregAll8);
            }
        }
    }

private:
    TQue<QuePosition::VECIN, 1> dyQueue_;
    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECIN, 1> rstdQueue_;
    TQue<QuePosition::VECOUT, 1> dgammaQueue_;
    TQue<QuePosition::VECOUT, 1> dgammaQueue1_;
    TQue<QuePosition::VECOUT, 1> binaryAddCacheQueue_;

    GlobalTensor<DTYPE_DY> dyGm_;
    GlobalTensor<DTYPE_X> xGm_;
    GlobalTensor<DTYPE_RSTD> rstdGm_;
    GlobalTensor<float> dgammaGm_;

    // Quant
    TQue<QuePosition::VECIN, 1> dxQueue_;
    TQue<QuePosition::VECOUT, 1> dxQuantQueue_;
    TQue<QuePosition::VECOUT, 1> mxScaleQueue_;
    TBuf<TPosition::VECCALC> tmpScaleBuf;
    TBuf<TPosition::VECCALC> tmpBuf;

    GlobalTensor<DTYPE_DY> dxGm_;
    GlobalTensor<uint8_t> dxQuantGm_;
    GlobalTensor<uint8_t> mxScaleGm_;

    int64_t dataLen16Align_ = 0;
    int64_t dataLen32Align_ = 0;
    int64_t dataLen64Align_ = 0;
    int64_t calcBlockLoop_ = 0;
    int64_t calcBlockTail_ = 0;
    float invDstTypeMax_ = 0.16;
    const DynamicMxQuant4OptimizeTilingData tilingData_;

    uint32_t blockSize_;
    uint32_t vlFp32_;
    uint32_t coreIdx_;
    int64_t cols_;
    int64_t rows_;
    uint32_t colsPerUB_;
    uint32_t colsPerCore_;
    uint32_t rowsPerUB_;
    uint32_t colsUbLoopCount_;
    uint32_t colsPerLoopAlign_;
    uint32_t binaryAddK_;
    uint32_t tailDataOffset_;
    uint64_t gmOffset_;
    uint32_t curCols_;
    TPipe* Ppipe_ = nullptr;

    const RmsNormGradRegbaseTilingData* tiling_;
};
} // namespace RmsNormGrad
#endif // RMS_NORM_GRAD_REGBASE_DGAMMA_H