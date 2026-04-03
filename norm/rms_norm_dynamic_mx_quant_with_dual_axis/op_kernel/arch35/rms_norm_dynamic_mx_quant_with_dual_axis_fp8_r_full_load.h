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
 * \file rms_norm_dynamic_mx_quant_with_dual_axis_fp8_r_full_load.h
 * \brief
 */
#ifndef RMS_NORM_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_FP8_R_FULL_LOAD_H
#define RMS_NORM_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_FP8_R_FULL_LOAD_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "rms_norm_dynamic_mx_quant_with_dual_axis_common.h"

namespace RmsNormDynamicMxQuantWithDualAxis {

template <typename T_X, typename T_GAMMA, typename T_Y>
class RmsNormDynamicMxQuantWithDualAxisFP8RFullLoad {
private:
    TPipe* pPipe = nullptr;

    // RmsNorm queues and buffers
    TQue<QuePosition::VECIN, 1> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGammabeta;
    TQue<QuePosition::VECOUT, 1> normQueueY;
    TQue<QuePosition::VECOUT, 1> outQueueRstd;
    TBuf<TPosition::VECCALC> xReduceBuff;
    // TBuf<TPosition::VECCALC> xFp32Buff;
    TBuf<TPosition::VECCALC> binaryAddBuf;

    // MxQuant buffers
    // TBuf<TPosition::VECCALC> maxExpBuff;
    // TBuf<TPosition::VECCALC> halfScaleBuff;
    // TQue<QuePosition::VECOUT, 1> outQueueQuantY;
    // TQue<QuePosition::VECOUT, 1> mxScaleQueue;

    TQue<QuePosition::VECOUT, 1> outQueue1;
    TQue<QuePosition::VECOUT, 1> outQueue2;
    TQue<QuePosition::VECOUT, 1> mxScaleQueue1;
    TQue<QuePosition::VECOUT, 1> mxScaleQueue2;
    TBuf<TPosition::VECCALC> mxScale1ReciprocalBuf;
    TBuf<TPosition::VECCALC> mxScale2ReciprocalBuf;

    LocalTensor<T_GAMMA> gammaLocal;
    LocalTensor<T_GAMMA> betaLocal;

    // GM tensors
    GlobalTensor<T_X> xGm;
    GlobalTensor<T_GAMMA> gammaGm;
    GlobalTensor<T_GAMMA> betaGm;
    GlobalTensor<float> rstdGm;
    GlobalTensor<uint8_t> yGm1_;
    GlobalTensor<uint8_t> mxScaleGm1_;
    GlobalTensor<uint8_t> yGm2_;
    GlobalTensor<uint8_t> mxScaleGm2_;

    // tiling parameters
    uint64_t numRow_;
    uint64_t numCol_;
    uint64_t numColAlign_;
    uint64_t blockFactor_;
    uint64_t rowFactor_;
    uint64_t binAddQuotient_;
    float epsilon_;
    float avgFactor_;
    uint64_t rowWork{1};
    uint64_t roundMode_;
    uint64_t mxBlockSize_;
    int64_t scaleAlg_;
    uint64_t blockNumInColAxis_;
    uint64_t dstStrideUbBlocks_;
    uint64_t mxScaleSize_;
    uint32_t betaFlag_;
    uint32_t rstdFlag_;

    uint16_t f8Emax;
    uint32_t vlForHalfNumber;
    uint32_t vlForFloat32Number;
    uint32_t dtypeMax;
    uint16_t elementAfterReduce;
    uint32_t zeroForAll = 0x00000000;
    uint32_t Exp254 = 0x000000fe;
    uint32_t halfForMan = 0x00400000;
    int64_t ubRowLen_ = 256;
    int64_t ubRowCount_ = 64;
    int64_t blockSize_ = 32;
    int64_t UBBlockSize_ = platform::GetUbBlockSize();
    int64_t oneBlockCountB16_ = UBBlockSize_ / sizeof(T_X);
    int64_t oneBlockCountB8_ = UBBlockSize_ / sizeof(uint8_t);
    uint16_t dtypeYMaxExp_ = 0;

public:
    __aicore__ inline RmsNormDynamicMxQuantWithDualAxisFP8RFullLoad(TPipe* pipe)
    {
        pPipe = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
        GM_ADDR y1, GM_ADDR mxscale1, GM_ADDR y2, GM_ADDR mxscale2, GM_ADDR rstd,
        const RmsNormDynamicMxQuantWithDualAxisTilingData* tiling)
    {
    #if (__NPU_ARCH__ == 3510)
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    #endif
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");

        numRow_ = tiling->numRow;
        numCol_ = tiling->numCol;
        blockFactor_ = tiling->blockFactor;
        binAddQuotient_ = tiling->binAddQuotient;
        rowFactor_ = tiling->rowFactor;
        epsilon_ = tiling->epsilon;
        numColAlign_ = tiling->numColAlign;
        avgFactor_ = tiling->avgFactor;
        rowWork = (GetBlockIdx() < GetBlockNum() - 1) ? blockFactor_
                                                       : numRow_ - (GetBlockNum() - 1) * blockFactor_;
        roundMode_ = tiling->roundMode;
        mxBlockSize_ = tiling->mxBlockSize;
        scaleAlg_ = tiling->scaleAlg;
        blockNumInColAxis_ = tiling->blockNumInColAxis;
        dstStrideUbBlocks_ = tiling->dstStrideUbBlocks;
        mxScaleSize_ = tiling->mxScaleSize;
        betaFlag_ = tiling->betaFlag;
        rstdFlag_ = tiling->rstdFlag;

        vlForHalfNumber = platform::GetVRegSize() / sizeof(T_X);      // VL in T_X elements
        vlForFloat32Number = platform::GetVRegSize() / sizeof(float); // VL in float elements = 64
        elementAfterReduce = platform::GetVRegSize() / UB_BLOCK_SIZE; // 8

        if constexpr (IsSame<T_Y, fp8_e4m3fn_t>::value) {
            f8Emax = MX_FP8_E4M3_MAX_EXP;
            dtypeMax = MX_FP8_E4M3_MAX;
        } else {
            f8Emax = MX_FP8_E5M2_MAX_EXP;
            dtypeMax = MX_FP8_E5M2_MAX;
        }

        if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            dtypeYMaxExp_ = FP8_E4M3_MAX_EXP;
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            dtypeYMaxExp_ = FP8_E5M2_MAX_EXP;
        } else if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value) {
            dtypeYMaxExp_ = FP4_E2M1_BF16_MAX_EXP;
        } else {
            dtypeYMaxExp_ = 0;
        }

        // === Setup GM tensors ===
        uint64_t blockOffset = GetBlockIdx() * 64 * 256;

        xGm.SetGlobalBuffer((__gm__ T_X*)x + blockOffset);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, 256);
        if (betaFlag_ != 0) {
            betaGm.SetGlobalBuffer((__gm__ T_GAMMA*)beta, 256);
        }
        // xOutGm.SetGlobalBuffer((__gm__ T_X*)x + blockOffset, rowWork * numCol_);
        if (rstdFlag_ != 0) {
            rstdGm.SetGlobalBuffer((__gm__ float*)rstd + GetBlockIdx() * 64, 64);
        }

        yGm1_.SetGlobalBuffer((__gm__ uint8_t*)y1);
        mxScaleGm1_.SetGlobalBuffer((__gm__ uint8_t*)mxscale1);
        yGm2_.SetGlobalBuffer((__gm__ uint8_t*)y2);
        mxScaleGm2_.SetGlobalBuffer((__gm__ uint8_t*)mxscale2);
            
        // === Compute buffer sizes ===
        uint64_t rstdUbSizeAlignSize = 64 * sizeof(float);
        uint32_t binaryAddQuotientLoop = CeilDiv(binAddQuotient_, VL_F32);
        uint32_t binaryAddBufLen = 32 * 64;

        // MxQuant buffer sizes
        uint64_t maxExpBufSize = CeilAlign(blockNumInColAxis_ * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor_;
        uint64_t halfScaleBufSize = maxExpBufSize;

        // outQueueQuantY
        uint64_t quantYBufSize = CeilAlign(CeilDiv(numColAlign_ * rowFactor_, MX_STEP_PROCESS_NUM), DIGIT_FOUR) * MX_STEP_PROCESS_NUM;

        // MxScale output
        uint64_t scaleBufPerIter = CeilAlign(mxScaleSize_ * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor_;

        // === Init buffers ===
        // RmsNorm buffers
        pPipe->InitBuffer(inQueueX, DOUBLE_BUFFER_NUM, 64 * 256 * sizeof(T_X));
        if (betaFlag_ != 0) {
            pPipe->InitBuffer(inQueueGammabeta, 1, DIGIT_TWO * 256 * sizeof(T_GAMMA));
        } else {
            pPipe->InitBuffer(inQueueGammabeta, 1, 256 * sizeof(T_GAMMA));
        }

        pPipe->InitBuffer(normQueueY, DOUBLE_BUFFER_NUM, 64 * 256 * sizeof(T_X));

        pPipe->InitBuffer(outQueueRstd, DOUBLE_BUFFER_NUM, rstdUbSizeAlignSize);
        pPipe->InitBuffer(xReduceBuff, rstdUbSizeAlignSize);

        // pPipe->InitBuffer(xFp32Buff, 256 * sizeof(float) * 64);

        pPipe->InitBuffer(binaryAddBuf, binaryAddBufLen);

        // MxQuant buffers
        // pPipe->InitBuffer(maxExpBuff, maxExpBufSize);
        // pPipe->InitBuffer(halfScaleBuff, halfScaleBufSize);

        // pPipe->InitBuffer(outQueueQuantY, DOUBLE_BUFFER_NUM, quantYBufSize);
        // pPipe->InitBuffer(mxScaleQueue, DOUBLE_BUFFER_NUM, scaleBufPerIter);

        int64_t mxScale1BufferSize_ = 64 * 32;
        int64_t mxScale2BufferSize_ = 256 * 2;
        int64_t outBufferSize = 256 * 64;
        int64_t tmpScale1BufferSize_ = mxScale1BufferSize_;
        int64_t tmpScale2BufferSize_ = 256 * 2 * sizeof(T_X);

        pPipe->InitBuffer(mxScaleQueue1, DOUBLE_BUFFER_NUM, mxScale1BufferSize_);
        pPipe->InitBuffer(mxScaleQueue2, DOUBLE_BUFFER_NUM, mxScale2BufferSize_);
        pPipe->InitBuffer(outQueue1, DOUBLE_BUFFER_NUM, outBufferSize);
        pPipe->InitBuffer(outQueue2, DOUBLE_BUFFER_NUM, outBufferSize);
        pPipe->InitBuffer(mxScale1ReciprocalBuf, tmpScale1BufferSize_);
        pPipe->InitBuffer(mxScale2ReciprocalBuf, tmpScale2BufferSize_);
    }

    __aicore__ inline void Process()
    {
        LocalTensor<uint8_t> gammabetaLocal = inQueueGammabeta.AllocTensor<uint8_t>();
        CopyInGammabeta(gammabetaLocal);
        inQueueGammabeta.EnQue(gammabetaLocal);
        inQueueGammabeta.DeQue<uint8_t>();

        uint32_t repeatTimes = CeilDiv(rowWork, rowFactor_);
        // for (uint32_t repeat = 0; repeat < repeatTimes; repeat++) {
        //     uint64_t offset = repeat * rowFactor_ * numCol_;
        //     uint32_t curRows = Min(rowWork - repeat * rowFactor_, rowFactor_);
        //     Compute(repeat, curRows, offset);
        // }
        Compute(0, 64, 0);
        inQueueGammabeta.FreeTensor(gammabetaLocal);
    }

private:
    __aicore__ inline void Compute(
        uint32_t rowRepeat, uint32_t curRows, uint64_t offset)
    {
        // Phase 1: RmsNorm
        // --- CopyIn x1, x2 ---

        CopyInXMultiMoveAlign(offset, curRows);
        LocalTensor<T_X> xLocal1 = inQueueX.DeQue<T_X>();

        // --- ReduceSum(x^2) ---
        LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
        LocalTensor<float> xReduceLocal = xReduceBuff.Get<float>();
        CalculateSquareReduceSum(xLocal1, xReduceLocal, curRows);
        inQueueX.FreeTensor(xLocal1);

        // --- Rstd = 1/sqrt(mean + epsilon_) ---
        CalculateRstd(xReduceLocal, rstdLocal, curRows);
        outQueueRstd.EnQue<float>(rstdLocal);

        // --- CopyOut rstd ---
        rstdLocal = outQueueRstd.DeQue<float>();
        if (rstdFlag_ != 0) {
            DataCopyExtParams rstdCopyParams{1, static_cast<uint32_t>(curRows * sizeof(float)), 0, 0, 0};
            DataCopyPad(rstdGm[0], rstdLocal, rstdCopyParams);
        }

        // --- Y = x * rstd * gamma + beta ---
        LocalTensor<T_X> yLocal = normQueueY.AllocTensor<T_X>();
        if (numCol_ != numColAlign_) {
            Duplicate<T_X>(yLocal, static_cast<T_X>(0), curRows * numColAlign_);
            PipeBarrier<PIPE_V>();
        }
        if (betaFlag_ == 1) {
            CalculateY<true>(xLocal1, yLocal, rstdLocal, curRows);
        } else {
            CalculateY<false>(xLocal1, yLocal, rstdLocal, curRows);
        }
        outQueueRstd.FreeTensor(rstdLocal);

        normQueueY.EnQue<T_X>(yLocal);
        // CopyOutY(offset, curRows);
        // // event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        // // SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        // // WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        // SyncAll();

        // CopyInY(offset, curRows);
        yLocal = normQueueY.DeQue<T_X>();

        // Phase 2: MxQuant FP8
        DynamicMxQuantPhase(yLocal, curRows);
        normQueueY.FreeTensor(yLocal);

        // CopyOut FP8 quantized Y and mxscale
        // 由本次ub计算的block块数推导列数
        int64_t blockOffset_ = GetBlockIdx() * 1;
        int64_t i = 0;
        int64_t calcCol = ubRowLen_;
        // 本次ub计算的行数
        int64_t calcRow = ubRowCount_;
        int64_t blockCountPerPage_ = 64;
        // 单batch偏移+单行偏移+单列偏移
        int64_t xUbOffset = (blockOffset_ + i) / blockCountPerPage_ * 256 * 4096 +
                            (blockOffset_ + i) % blockCountPerPage_ / 1 * ubRowCount_ *
                                256 +
                            (blockOffset_ + i) % blockCountPerPage_ % 1 * ubRowLen_;

        int64_t dimNeg2ScaleNum_ = 128;
        int64_t splitBlockH = 64;
        // -2轴偏移
        int64_t scale2Offset =
            (blockOffset_ + i) / blockCountPerPage_ * dimNeg2ScaleNum_ * 256 +
            (blockOffset_ + i) % blockCountPerPage_ / 1 * splitBlockH /
                mxBlockSize_ * 256 +
            (blockOffset_ + i) % blockCountPerPage_ % 1 * ubRowLen_ * DIGIT_TWO;

        int64_t dimNeg1ScaleNum_ = 8;
        // -1轴偏移
        int64_t scale1Offset =
            (blockOffset_ + i) / blockCountPerPage_ * dimNeg1ScaleNum_ * 4096 +
            (blockOffset_ + i) % blockCountPerPage_ / 1 * splitBlockH *
                dimNeg1ScaleNum_ +
            (blockOffset_ + i) % blockCountPerPage_ % 1 * ubRowLen_ / mxBlockSize_;
        CopyOut(xUbOffset, scale1Offset, scale2Offset, calcRow, calcCol);
    }

    __aicore__ inline void CopyOutY(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<T_X> xLocal = normQueueY.DeQue<T_X>();
        uint32_t srcStride = (numColAlign_ - numCol_) * sizeof(T_X) / UB_BLOCK_SIZE;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol_ * sizeof(T_X)),
            static_cast<uint32_t>(srcStride),
            static_cast<uint32_t>(0),
            0
        };
        DataCopyPad(xGm[offset], xLocal, copyParams);
        normQueueY.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyInY(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<T_X> xLocal1 = normQueueY.AllocTensor<T_X>();
        
        DataCopyExtParams extParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol_ * sizeof(T_X)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(dstStrideUbBlocks_),
            0
        };
        DataCopyPadExtParams<T_X> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T_X>(0.0)};

        DataCopyPad(xLocal1, xGm[offset], extParams, padParams);
        normQueueY.EnQue(xLocal1);
    }

    __aicore__ inline void CopyOut(
        int64_t yOffset, int64_t scale1OutOffset, int64_t scale2OutOffset, int64_t blockCount, int64_t dataLen)
    {
        uint16_t outBurst = 0;
        uint32_t outBlockLen = 0;
        uint32_t srcStride = 0;
        uint32_t dstStride = 0;
        int64_t YOffset = yOffset;
        // -2轴两行交织搬，考虑32对齐,计算偏移
        uint32_t scaleSrcStride =
            DIGIT_TWO * CeilDiv(dataLen, UBBlockSize_) - CeilDiv(DIGIT_TWO * dataLen, UBBlockSize_);

        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            outBurst = blockCount;
            outBlockLen = dataLen / DIGIT_TWO * sizeof(uint8_t);
            srcStride = ((ubRowLen_ - dataLen) / DIGIT_TWO * sizeof(uint8_t) / UBBlockSize_);
            dstStride = (256 - dataLen) / DIGIT_TWO * sizeof(uint8_t);
            YOffset = yOffset / DIGIT_TWO;
        } else {
            outBurst = blockCount;
            outBlockLen = dataLen * sizeof(uint8_t);
            srcStride = ((ubRowLen_ - dataLen) * sizeof(T_Y) / UBBlockSize_);
            dstStride = (256 - dataLen) * sizeof(uint8_t);
            YOffset = yOffset;
        }
        DataCopyExtParams yCopyOutParams = {
            static_cast<uint16_t>(outBurst), static_cast<uint32_t>(outBlockLen), static_cast<uint32_t>(srcStride),
            static_cast<uint32_t>(dstStride), static_cast<uint32_t>(0)};

        uint32_t dataLenReduce = static_cast<uint32_t>(CeilDiv(dataLen, blockSize_));
        uint32_t scale1OutLen = dataLenReduce % 2 == 1 ? dataLenReduce + 1 : dataLenReduce;

        DataCopyExtParams scale1CopyOutParams = {
            static_cast<uint16_t>(outBurst), static_cast<uint32_t>(scale1OutLen * sizeof(uint8_t)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(
                CeilAlign(256, blockSize_ * DIGIT_TWO) / blockSize_ -
                CeilAlign(dataLen, blockSize_ * DIGIT_TWO) / blockSize_),
            static_cast<uint32_t>(0)};

        DataCopyExtParams scale2CopyOutParams = {
            static_cast<uint16_t>(CeilDiv(blockCount, DIGIT_TWO * blockSize_)),
            static_cast<uint32_t>(dataLen * DIGIT_TWO * sizeof(uint8_t)), static_cast<uint32_t>(scaleSrcStride),
            static_cast<uint32_t>(DIGIT_TWO * (256 - dataLen) * sizeof(uint8_t)),
            static_cast<uint32_t>(0)};

        LocalTensor<uint8_t> y1Local = outQueue1.template DeQue<uint8_t>();
        DataCopyPad(yGm1_[YOffset], y1Local, yCopyOutParams);
        outQueue1.FreeTensor(y1Local);

        LocalTensor<uint8_t> y2Local = outQueue2.template DeQue<uint8_t>();
        DataCopyPad(yGm2_[YOffset], y2Local, yCopyOutParams);
        outQueue2.FreeTensor(y2Local);

        LocalTensor<uint8_t> mxScale1Local = mxScaleQueue1.template DeQue<uint8_t>();
        DataCopyPad(mxScaleGm1_[scale1OutOffset], mxScale1Local, scale1CopyOutParams);
        mxScaleQueue1.FreeTensor(mxScale1Local);

        LocalTensor<uint8_t> mxScale2Local = mxScaleQueue2.template DeQue<uint8_t>();
        DataCopyPad(mxScaleGm2_[scale2OutOffset], mxScale2Local, scale2CopyOutParams);
        mxScaleQueue2.FreeTensor(mxScale2Local);
    }

    __aicore__ inline void CalculateXAdd(
        LocalTensor<T_X>& xLocal1, LocalTensor<T_X>& xLocal2, LocalTensor<T_X>& xOutLocal, LocalTensor<float>& xFp32Local,
        uint32_t curRows)
    {
        __local_mem__ T_X* x1InUb = (__local_mem__ T_X*)xLocal1.GetPhyAddr();
        __local_mem__ T_X* x2InUb = (__local_mem__ T_X*)xLocal2.GetPhyAddr();
        __local_mem__ T_X* xOutInUb = (__local_mem__ T_X*)xOutLocal.GetPhyAddr();
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();

        uint32_t sreg = curRows * numColAlign_;
        uint16_t loopCount = (sreg + VL_F32 - 1) / VL_F32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1, x2, xSum;
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_F32;
                pregLoop = UpdateMask<float>(sreg);
                LoadTensorForDtypeTIn<T_X>(x1InUb, x1, pregLoop, offset);
                LoadTensorForDtypeTIn<T_X>(x2InUb, x2, pregLoop, offset);
                AscendC::MicroAPI::Add(xSum, x1, x2, pregLoop);
                StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
                AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSum, pregLoop);
            }
        }
    }

    template <bool hasBeta>
    __aicore__ inline void CalculateY(LocalTensor<T_X>& xFp32Local, LocalTensor<T_X>& yLocal, LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        uint32_t numColAlign = static_cast<uint32_t>(numColAlign_);
        uint32_t numCol = static_cast<uint32_t>(numCol_);
        __local_mem__ T_X* xFp32Tmp = (__local_mem__ T_X*)xFp32Local.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaInUb = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_X* yInUb = (__local_mem__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaInUb;
        if constexpr(hasBeta) {
            betaInUb = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }

        uint16_t loopRows = static_cast<uint16_t>(curRows);
        uint16_t loopCols = static_cast<uint16_t>((numCol + VL_F32 - 1) / VL_F32);
        uint16_t loopRowsFold = loopRows / 2;
        uint16_t loopRowsHasLast = loopRows % 2;

        __VEC_SCOPE__ {
            RegTensor<float> x1Reg, x2Reg, gammaReg, betaReg, rstd1Reg, rstd2Reg, mul1Reg, mul1UnrollReg, mul2Reg, mul2UnrollReg;

            for (uint16_t i = 0; i < loopRowsFold; ++i) {
                uint32_t sregCount = numCol;
                AscendC::MicroAPI::DataCopy<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + 2 * i);
                AscendC::MicroAPI::DataCopy<float, LoadDist::DIST_BRC_B32>(rstd2Reg, rstdInUb + (2 * i + 1));
                for (uint16_t r = 0; r < loopCols; ++r) {
                    uint32_t offset1 = (2 * i) * numColAlign + r * VL_F32;
                    uint32_t offset2 = (2 * i + 1) * numColAlign + r * VL_F32;
                    MaskReg regCurLoop = UpdateMask<float>(sregCount);
                    LoadTensorForDtypeTIn<T_X>(xFp32Tmp, x1Reg, regCurLoop, offset1);
                    LoadTensorForDtypeTIn<T_X>(xFp32Tmp, x2Reg, regCurLoop, offset2);
                    AscendC::MicroAPI::Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
                    AscendC::MicroAPI::Mul(mul1UnrollReg, x2Reg, rstd2Reg, regCurLoop);
                    LoadTensorForDtypeTIn<T_GAMMA>(gammaInUb, gammaReg, regCurLoop, r * VL_F32);
                    AscendC::MicroAPI::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
                    AscendC::MicroAPI::Mul(mul2UnrollReg, mul1UnrollReg, gammaReg, regCurLoop);
                    if constexpr(hasBeta) {
                        LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaReg, regCurLoop, r * VL_F32);
                        AscendC::MicroAPI::Add(mul2Reg, mul2Reg, betaReg, regCurLoop);
                        AscendC::MicroAPI::Add(mul2UnrollReg, mul2UnrollReg, betaReg, regCurLoop);
                    }
                    StoreTensorForDtypeTOut<T_X>(yInUb, mul2Reg, regCurLoop, offset1);
                    StoreTensorForDtypeTOut<T_X>(yInUb, mul2UnrollReg, regCurLoop, offset2);
                }
            }
            for (uint16_t i = 0; i < loopRowsHasLast; ++i) {
                uint32_t sregCount = numCol;
                AscendC::MicroAPI::DataCopy<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + 2 * loopRowsFold);
                for (uint16_t r = 0; r < loopCols; ++r) {
                    uint32_t offset = (2 * loopRowsFold) * numColAlign + r * VL_F32;
                    MaskReg regCurLoop = UpdateMask<float>(sregCount);
                    LoadTensorForDtypeTIn<T_X>(xFp32Tmp, x1Reg, regCurLoop, offset);
                    AscendC::MicroAPI::Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
                    LoadTensorForDtypeTIn<T_GAMMA>(gammaInUb, gammaReg, regCurLoop, r * VL_F32);
                    AscendC::MicroAPI::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
                    if constexpr(hasBeta) {
                        LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaReg, regCurLoop, r * VL_F32);
                        AscendC::MicroAPI::Add(mul2Reg, mul2Reg, betaReg, regCurLoop);
                    }
                    StoreTensorForDtypeTOut<T_X>(yInUb, mul2Reg, regCurLoop, offset);
                }
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<T_X> xLocal, LocalTensor<float>& xReduceLocal, uint32_t curRows)
    {
        LocalTensor<float> binaryAddBuffTmp = binaryAddBuf.Get<float>();
        __local_mem__ float* xReduceUb = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        __local_mem__ float* tmpUb = (__local_mem__ float*)binaryAddBuffTmp.GetPhyAddr();
        // __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();

        if (numCol_ <= VL_F32) {
            CalculateSquareReduceSumLessThanVL(xLocalAddr, xReduceUb, curRows);
        } else if (numCol_ <= VL_F32 + VL_F32) {
            CalculateSquareReduceSumLessThanTwoVL(xLocalAddr, xReduceUb, curRows);
        } else if (numCol_ <= VL_F32 * VL_F32 * DIGIT_TWO) {
            CalculateSquareReduceSumCommon<DIGIT_ONE>(xLocalAddr, xReduceUb, tmpUb, curRows);
        } else {
            CalculateSquareReduceSumCommon<DIGIT_TWO>(xLocalAddr, xReduceUb, tmpUb, curRows);
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanVL(
        __local_mem__ T_X* xLocalAddr, __local_mem__ float* xReduceUb, uint16_t curRows)
    {
        uint32_t numCol = static_cast<uint32_t>(numCol_);
        __VEC_SCOPE__
        {
            RegTensor<float> x, vMean, onesReg;
            uint32_t sreg0 = numCol;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::MicroAPI::Duplicate(onesReg, float(1.0), pregOne);

            for (uint16_t i = 0; i < curRows; i++) {
                LoadTensorForDtypeTIn(xLocalAddr, x, pregLoop, i * numColAlign_);
                AscendC::MicroAPI::Mul(x, x, x, pregLoop);
                AscendC::MicroAPI::ReduceSum(vMean, x, pregLoop);
                AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanTwoVL(
        __local_mem__ T_X* xLocalAddr, __local_mem__ float* xReduceUb, uint16_t curRows)
    {
        uint32_t tailLen = static_cast<uint32_t>(numCol_) - VL_F32;
        __VEC_SCOPE__
        {
            RegTensor<float> x, xFold, sumReg, vMean, onesReg;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregTail = UpdateMask<float>(tailLen);
            AscendC::MicroAPI::Duplicate(onesReg, float(1.0), pregOne);

            for (uint16_t i = 0; i < curRows; ++i) {
                LoadTensorForDtypeTIn(xLocalAddr, x, pregFull, i * numColAlign_);
                LoadTensorForDtypeTIn(xLocalAddr + VL_F32, xFold, pregTail, i * numColAlign_);
                AscendC::MicroAPI::Mul(x, x, x, pregFull);
                AscendC::MicroAPI::Mul(xFold, xFold, xFold, pregTail);
                AscendC::MicroAPI::ShiftLefts(
                    (RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregTail);
                AscendC::MicroAPI::Add(sumReg, x, xFold, pregFull);
                AscendC::MicroAPI::ReduceSum(vMean, sumReg, pregFull);
                AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
            }
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateSquareReduceSumCommon(
        __local_mem__ T_X* xLocalAddr, __local_mem__ float* xReduceUb, __local_mem__ float* tmpUb, uint16_t curRows)
    {
        uint32_t binaryAddQuotient = static_cast<uint32_t>(binAddQuotient_);
        uint16_t binaryAddQuotientLoop = (binaryAddQuotient + VL_F32 - 1) / VL_F32;

        uint32_t lastBinaryAddNum = binaryAddQuotient / VL_F32;
        uint32_t lastBinaryAddNumAlign = (binaryAddQuotientLoop + BLOCK_F32_ALIGN_NUM - 1) / BLOCK_F32_ALIGN_NUM * BLOCK_F32_ALIGN_NUM;

        uint32_t binaryAddRemainder = static_cast<uint32_t>(numCol_) - binaryAddQuotient;
        uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_F32 - 1) / VL_F32;
        uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_F32;
        __VEC_SCOPE__
        {
            RegTensor<float> x, xFold, sumReg, vMean, onesReg;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;
            AscendC::MicroAPI::Duplicate(onesReg, float(1.0), pregOne);

            for (uint16_t i = 0; i < curRows; ++i) {
                uint32_t baseOffset = i * numColAlign_;
                for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                    uint32_t off = r * VL_F32 + baseOffset;
                    LoadTensorForDtypeTIn(xLocalAddr, x, pregFull, off);
                    LoadTensorForDtypeTIn(xLocalAddr + binaryAddQuotient, xFold, pregFull, off);
                    AscendC::MicroAPI::Mul(x, x, x, pregFull);
                    AscendC::MicroAPI::Mul(xFold, xFold, xFold, pregFull);
                    AscendC::MicroAPI::Add(sumReg, x, xFold, pregFull);
                    AscendC::MicroAPI::ReduceSum(vMean, sumReg, pregFull);
                    AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + r), vMean, pregOne);
                }
                uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * VL_F32;
                for (uint16_t r = 0;
                     r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
                    uint16_t off = baseOffset;
                    pregLoop = UpdateMask<float>(sregRemainder);
                    LoadTensorForDtypeTIn(xLocalAddr + binaryAddRemainderFloorLoop * VL_F32, x, pregFull, off);
                    LoadTensorForDtypeTIn(
                        xLocalAddr + binaryAddRemainderFloorLoop * VL_F32 + binaryAddQuotient, xFold, pregLoop, off);
                    AscendC::MicroAPI::Mul(x, x, x, pregFull);
                    AscendC::MicroAPI::Mul(xFold, xFold, xFold, pregLoop);
                    AscendC::MicroAPI::ShiftLefts(
                        (RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLoop);
                    AscendC::MicroAPI::Add(sumReg, x, xFold, pregFull);
                    AscendC::MicroAPI::ReduceSum(vMean, sumReg, pregFull);
                    AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), vMean,
                        pregOne);
                }
                for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop);
                     r++) {
                    uint32_t off = r * VL_F32 + baseOffset;
                    LoadTensorForDtypeTIn(xLocalAddr + binaryAddRemainderCeilLoop * VL_F32, x, pregFull, off);
                    AscendC::MicroAPI::Mul(x, x, x, pregFull);
                    AscendC::MicroAPI::ReduceSum(vMean, x, pregFull);
                    AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r),
                        vMean, pregOne);
                }
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            if constexpr (LAST_LOOP_NUMS == 1) {
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    AscendC::MicroAPI::DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    AscendC::MicroAPI::ReduceSum(vMean, x, pregLast);
                    AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
                }
            } else if constexpr (LAST_LOOP_NUMS == 2) {
                lastBinaryAddNum -= VL_F32;
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    AscendC::MicroAPI::DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    AscendC::MicroAPI::DataCopy(
                        xFold, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + VL_F32));
                    AscendC::MicroAPI::ShiftLefts(
                        (RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLast);
                    AscendC::MicroAPI::Add(sumReg, x, xFold, pregFull);
                    AscendC::MicroAPI::ReduceSum(vMean, sumReg, pregFull);
                    AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
                }
            }
        }
    }

    __aicore__ inline void CalculateRstd(
        LocalTensor<float>& xReduceLocal, LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        static constexpr float POS_INF = 3.40282366920938E+38;
        static constexpr float SCALAR1 = -0.5;
        static constexpr float SCALAR2 = 1.5;
        static constexpr float SCALAR3 = 0.5;
        static constexpr float SCALAR0 = -99.99;

        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* xReduceUb = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        uint16_t loopRows = static_cast<uint16_t>((curRows + VL_F32 - 1) / VL_F32);
        __VEC_SCOPE__
        {
            RegTensor<float> var, rstd, r, y, s, t, one, scalar1;
            RegTensor<float> t1, t2, t3, t4, scalarInf, scalarZero;
            MaskReg cmpRegZero;
            MaskReg cmpRegInf;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;

            uint32_t sreg = static_cast<uint32_t>(curRows);
            for (uint16_t i = 0; i < loopRows; ++i) {
                pregLoop = UpdateMask<float>(sreg);
                AscendC::MicroAPI::Duplicate(scalarInf, POS_INF, pregLoop);
                AscendC::MicroAPI::Duplicate(scalarZero, float(0.0), pregLoop);
                AscendC::MicroAPI::Duplicate(one, float(1.0), pregLoop);
                AscendC::MicroAPI::Duplicate(scalar1, SCALAR3, pregLoop);
                AscendC::MicroAPI::Duplicate(t1, SCALAR2, pregLoop);
                AscendC::MicroAPI::Duplicate(s, float(1.0), pregLoop);
                // rstd computation
                AscendC::MicroAPI::DataCopy(var, xReduceUb + i * VL_F32);
                AscendC::MicroAPI::Muls(var, var, avgFactor_, pregLoop);
                AscendC::MicroAPI::Adds(var, var, epsilon_, pregLoop);
                AscendC::MicroAPI::Maxs(var, var, SCALAR0, pregLoop);
                AscendC::MicroAPI::Div(r, one, var, pregLoop);
                AscendC::MicroAPI::Sqrt(y, r, pregLoop);
                AscendC::MicroAPI::Muls(t, var, SCALAR1, pregLoop);
                AscendC::MicroAPI::Mul(t, t, y, pregLoop);
                AscendC::MicroAPI::Mula(t1, t, y, pregLoop);
                AscendC::MicroAPI::Mul(rstd, y, t1, pregLoop);
                AscendC::MicroAPI::Muls(t3, var, float(-1.0), pregLoop);
                AscendC::MicroAPI::Mula(s, t3, r, pregLoop);
                AscendC::MicroAPI::Muls(t4, rstd, float(-1.0), pregLoop);
                AscendC::MicroAPI::Mula(r, t4, rstd, pregLoop);
                AscendC::MicroAPI::Mula(s, var, r, pregLoop);
                AscendC::MicroAPI::Mul(s, s, rstd, pregLoop);
                AscendC::MicroAPI::Mula(rstd, s, scalar1, pregLoop);
                AscendC::MicroAPI::CompareScalar(cmpRegZero, var, POS_INF, pregLoop);
                AscendC::MicroAPI::Select(rstd, scalarZero, rstd, cmpRegZero);
                AscendC::MicroAPI::CompareScalar(cmpRegInf, var, float(0.0), pregLoop);
                AscendC::MicroAPI::Select(rstd, scalarInf, rstd, cmpRegInf);
                AscendC::MicroAPI::DataCopy(rstdInUb + i * VL_F32, rstd, pregLoop);
            }
        }
    }

    __aicore__ inline void DynamicMxQuantPhase(LocalTensor<T_X>& yLocal, uint32_t curRows)
    {
        LocalTensor<uint8_t> mxScale1 = mxScaleQueue1.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mxScale2 = mxScaleQueue2.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> y1 = outQueue1.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> y2 = outQueue2.template AllocTensor<uint8_t>();
        LocalTensor<uint16_t> mxScale1ReciprocalLocal = mxScale1ReciprocalBuf.Get<uint16_t>();
        LocalTensor<uint16_t> mxScale2ReciprocalLocal = mxScale2ReciprocalBuf.Get<uint16_t>();

        auto xAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        auto y1Addr = (__ubuf__ uint8_t*)y1.GetPhyAddr();
        auto y2Addr = (__ubuf__ uint8_t*)y2.GetPhyAddr();
        auto mxScale1Addr = (__ubuf__ uint8_t*)mxScale1.GetPhyAddr();
        auto mxScale2Addr = (__ubuf__ uint8_t*)mxScale2.GetPhyAddr();
        // 1/scale
        auto mxScale1ReciprocalAddr = (__ubuf__ uint16_t*)mxScale1ReciprocalLocal.GetPhyAddr();
        auto mxScale2ReciprocalAddr = (__ubuf__ uint16_t*)mxScale2ReciprocalLocal.GetPhyAddr();

        int64_t xOffset = 0;
        int64_t yOffset = 0;
        int64_t scale1UbOffset = 0;
        int64_t scale2UbOffset = 0;
        int64_t scale1ReciprocalOffset = 0;
        int64_t scale2ReciprocalOffset = 0;

        // -2轴有多少个block块循环
        int64_t calcBlockLoop = 2;
        int64_t calcBlockTail = 0;
        int64_t calcLoop = calcBlockTail == 0 ? calcBlockLoop : (calcBlockLoop - 1);
        int64_t dataLen = 256;
        // block循环
        for (int64_t i = 0; i < calcLoop; i++) {
            xOffset = i * blockSize_ * ubRowLen_;
            if constexpr ((IsSameType<T_Y, fp8_e4m3fn_t>::value) || (IsSameType<T_Y, fp8_e5m2_t>::value)) {
                yOffset = i * blockSize_ * ubRowLen_;
            } else {
                // 两个fp4合成一个fp8输出，所以要/2
                yOffset = i * blockSize_ * ubRowLen_ / DIGIT_TWO;
            }
            scale1UbOffset = i * blockSize_ * CeilAlign(ubRowLen_ / blockSize_, oneBlockCountB8_);
            scale2UbOffset = i * ubRowLen_;
            scale1ReciprocalOffset = i * blockSize_ * CeilAlign(ubRowLen_ / blockSize_, oneBlockCountB16_);
            scale2ReciprocalOffset = i * ubRowLen_;
            ComputeScaleOcp(
                dataLen, blockSize_, xAddr + xOffset, mxScale1Addr + scale1UbOffset,
                mxScale1ReciprocalAddr + scale1ReciprocalOffset, mxScale2Addr + scale2UbOffset,
                mxScale2ReciprocalAddr + scale2ReciprocalOffset);

            ComputeYVf(
                dataLen, blockSize_, xAddr + xOffset, mxScale1ReciprocalAddr + scale1ReciprocalOffset,
                mxScale2ReciprocalAddr + scale2ReciprocalOffset, y1Addr + yOffset, y2Addr + yOffset);
        }
        if (calcBlockTail != 0) {
            xOffset = calcLoop * blockSize_ * ubRowLen_;
            if constexpr ((IsSameType<T_Y, fp8_e4m3fn_t>::value) || (IsSameType<T_Y, fp8_e5m2_t>::value)) {
                yOffset = calcLoop * blockSize_ * ubRowLen_;
            } else {
                yOffset = calcLoop * blockSize_ * ubRowLen_ / DIGIT_TWO;
            }
            scale1UbOffset = calcLoop * blockSize_ * CeilAlign(ubRowLen_ / blockSize_, oneBlockCountB8_);
            scale2UbOffset = calcLoop * ubRowLen_;
            scale1ReciprocalOffset = calcLoop * blockSize_ * CeilAlign(ubRowLen_ / blockSize_, oneBlockCountB16_);
            scale2ReciprocalOffset = calcLoop * ubRowLen_;
            ComputeScaleOcp(
                dataLen, static_cast<uint16_t>(calcBlockTail), xAddr + xOffset, mxScale1Addr + scale1UbOffset,
                mxScale1ReciprocalAddr + scale1ReciprocalOffset, mxScale2Addr + scale2UbOffset,
                mxScale2ReciprocalAddr + scale2ReciprocalOffset);
            ComputeYVf(
                dataLen, static_cast<uint16_t>(calcBlockTail), xAddr + xOffset,
                mxScale1ReciprocalAddr + scale1ReciprocalOffset, mxScale2ReciprocalAddr + scale2ReciprocalOffset,
                y1Addr + yOffset, y2Addr + yOffset);
        }

        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);

        // -2轴的scale交织处理
        for (int64_t i = 1; i < ((calcBlockLoop + 1) / DIGIT_TWO * DIGIT_TWO); i = i + 2) {
            Interleave(
                mxScale2[(i - 1) * ubRowLen_], mxScale2[i * ubRowLen_], mxScale2[(i - 1) * ubRowLen_],
                mxScale2[i * ubRowLen_], ubRowLen_);
        }

        mxScaleQueue1.template EnQue(mxScale1);
        outQueue1.template EnQue(y1);
        mxScaleQueue2.template EnQue(mxScale2);
        outQueue2.template EnQue(y2);
        return;
    }

    __aicore__ inline void ComputeScaleOcp(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ T_X* xAddr, __ubuf__ uint8_t* mxScale1Addr,
        __ubuf__ uint16_t* mxScale1ReciprocalAddr, __ubuf__ uint8_t* mxScale2Addr,
        __ubuf__ uint16_t* mxScale2ReciprocalAddr)
    {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T_X> x0;
            MicroAPI::RegTensor<T_X> x1;
            MicroAPI::RegTensor<uint16_t> x0ExpFP16;
            MicroAPI::RegTensor<uint16_t> x1ExpFP16;
            MicroAPI::RegTensor<bfloat16_t> x0BF16;
            MicroAPI::RegTensor<bfloat16_t> x1BF16;
            MicroAPI::RegTensor<uint16_t> x0ExpBF16;
            MicroAPI::RegTensor<uint16_t> x1ExpBF16;
            MicroAPI::RegTensor<uint16_t> expMaskBF16;
            MicroAPI::RegTensor<uint16_t> expMaskFP16;
            MicroAPI::RegTensor<uint16_t> expMaxDim1;
            MicroAPI::RegTensor<uint16_t> expMax1Dim2;
            MicroAPI::RegTensor<uint16_t> expMax2Dim2;
            MicroAPI::RegTensor<uint16_t> yMaxExp;
            MicroAPI::RegTensor<uint16_t> nanE8M0;
            MicroAPI::RegTensor<uint16_t> biasE8M0;
            MicroAPI::RegTensor<uint16_t> zero;
            MicroAPI::RegTensor<uint16_t> nanBF16;
            MicroAPI::RegTensor<uint16_t> specialExp;
            MicroAPI::RegTensor<uint16_t> mxScale1B16;
            MicroAPI::RegTensor<uint8_t> mxScale1B8;
            MicroAPI::RegTensor<uint16_t> reversedShareExp1;

            MicroAPI::RegTensor<uint16_t> mxScale2ZeroB16;
            MicroAPI::RegTensor<uint8_t> mxScale2ZeroB8;
            MicroAPI::RegTensor<uint16_t> reversedShareExp2Zero;
            MicroAPI::RegTensor<uint16_t> mxScale2OneB16;
            MicroAPI::RegTensor<uint8_t> mxScale2OneB8;
            MicroAPI::RegTensor<uint16_t> reversedShareExp2One;

            MicroAPI::MaskReg infMask;
            MicroAPI::MaskReg zeroMask;
            MicroAPI::MaskReg invalidDataMask;
            MicroAPI::MaskReg infNanDataMask0;
            MicroAPI::MaskReg infNanDataMask1;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<T_X, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg maskB8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg maskReduceB8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::VL8>();
            MicroAPI::MaskReg maskReduceB16 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::VL16>();

            MicroAPI::Duplicate(expMaskBF16, EXP_MASK_BF16);
            MicroAPI::Duplicate(expMaskFP16, EXP_MASK_FP16);
            MicroAPI::Duplicate(expMax1Dim2, 0);
            MicroAPI::Duplicate(expMax2Dim2, 0);
            MicroAPI::Duplicate(yMaxExp, dtypeYMaxExp_);
            MicroAPI::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
            MicroAPI::Duplicate(biasE8M0, BF16_EXP_BIAS);
            MicroAPI::Duplicate(zero, 0);
            MicroAPI::Duplicate(nanBF16, NAN_CUSTOMIZATION);
            MicroAPI::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);

            for (uint16_t i = 0; i < blockCount; i++) {
                // 交织搬运，一次搬256个B16
                MicroAPI::DataCopy<T_X, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    x0, x1, xAddr, vlForHalfNumber * DIGIT_TWO);
                if constexpr (IsSameType<T_X, half>::value) {
                    // 提取指数位
                    MicroAPI::And(x0ExpFP16, (MicroAPI::RegTensor<uint16_t>&)x0, expMaskFP16, maskAll);
                    MicroAPI::And(x1ExpFP16, (MicroAPI::RegTensor<uint16_t>&)x1, expMaskFP16, maskAll);
                    // 比较INF/NAN数据
                    MicroAPI::Compare<uint16_t, CMPMODE::NE>(infNanDataMask0, x0ExpFP16, expMaskFP16, maskAll);
                    MicroAPI::Compare<uint16_t, CMPMODE::NE>(infNanDataMask1, x1ExpFP16, expMaskFP16, maskAll);
                    // 原始数据转成bf16
                    MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2BF16>(x0BF16, x0, maskAll);
                    MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2BF16>(x1BF16, x1, maskAll);
                    // 提取指数位
                    MicroAPI::And(x0ExpBF16, (MicroAPI::RegTensor<uint16_t>&)x0BF16, expMaskBF16, maskAll);
                    MicroAPI::And(x1ExpBF16, (MicroAPI::RegTensor<uint16_t>&)x1BF16, expMaskBF16, maskAll);
                    // 选择数据，INF/NAN数据时设成BF的INF/NAN
                    MicroAPI::Select<uint16_t>(x0ExpBF16, x0ExpBF16, expMaskBF16, infNanDataMask0);
                    MicroAPI::Select<uint16_t>(x1ExpBF16, x1ExpBF16, expMaskBF16, infNanDataMask1);
                } else {
                    // 提取指数位
                    MicroAPI::And(x0ExpBF16, (MicroAPI::RegTensor<uint16_t>&)x0, expMaskBF16, maskAll);
                    MicroAPI::And(x1ExpBF16, (MicroAPI::RegTensor<uint16_t>&)x1, expMaskBF16, maskAll);
                }
                // 计算x0和x1的最大值，相当于计算原始相邻两个数据的最大值
                MicroAPI::Max(expMaxDim1, x0ExpBF16, x1ExpBF16, maskAll);
                // ReduceMax一个block，即16个数，配合上一步，可以计算出每32个数的最大值，一共256/32个
                MicroAPI::ReduceMaxWithDataBlock(expMaxDim1, expMaxDim1, maskAll);
                // 二分性能更高，待定
                MicroAPI::Max(expMax1Dim2, expMax1Dim2, x0ExpBF16, maskAll);
                MicroAPI::Max(expMax2Dim2, expMax2Dim2, x1ExpBF16, maskAll);

                // 计算-1轴的scale和1/scale
                // inf/nan值单独处理，结果为E8M0的nan
                MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxDim1, expMaskBF16, maskAll);
                // 0值单独处理，结果为0
                MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxDim1, zero, maskAll);
                // 指数位不足被量化类型的ele_max时，为subnormal场景，结果为0
                MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxDim1, yMaxExp, maskAll);
                MicroAPI::Select<uint16_t>(expMaxDim1, yMaxExp, expMaxDim1, invalidDataMask);
                // 指数位减去expMax，按照BF16的格式处理，例：E5M2的expMax为15，即需要减去0 00001111 0000000
                MicroAPI::Sub(expMaxDim1, expMaxDim1, yMaxExp, maskAll);
                // 右移7位，BF16的指数位移到了末8位
                MicroAPI::ShiftRights(mxScale1B16, expMaxDim1, SHR_NUM_FOR_BF16, maskAll);
                MicroAPI::Select<uint16_t>(mxScale1B16, mxScale1B16, nanE8M0, infMask);
                MicroAPI::Select<uint16_t>(mxScale1B16, mxScale1B16, zero, zeroMask);

                MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(mxScale1B8, mxScale1B16);
                MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    mxScale1Addr, mxScale1B8, UBBlockSize_ / sizeof(uint8_t), maskReduceB8);

                // 公式中的1/X
                // 只有在E1M2时，yMaxExp=0，expMaxDim1可能会等于biasE8M0
                MicroAPI::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, expMaxDim1, biasE8M0, maskAll);

                MicroAPI::Sub(reversedShareExp1, biasE8M0, expMaxDim1, maskAll);
                MicroAPI::Select<uint16_t>(reversedShareExp1, reversedShareExp1, nanBF16, infMask);
                MicroAPI::Select<uint16_t>(reversedShareExp1, reversedShareExp1, zero, zeroMask);
                MicroAPI::Select<uint16_t>(reversedShareExp1, specialExp, reversedShareExp1, invalidDataMask);
                MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    mxScale1ReciprocalAddr, reversedShareExp1, UBBlockSize_ / sizeof(uint16_t), maskReduceB16);
            }
            // 计算-2轴的scale2和1/scale2 交织第一部分
            // inf/nan值单独处理，结果为E8M0的nan
            MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMax1Dim2, expMaskBF16, maskAll);
            // 0值单独处理，结果为0
            MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMax1Dim2, zero, maskAll);
            // 指数位不足被量化类型的ele_max时，为subnormal场景，结果为0
            MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMax1Dim2, yMaxExp, maskAll);
            MicroAPI::Select<uint16_t>(expMax1Dim2, yMaxExp, expMax1Dim2, invalidDataMask);
            // 指数位减去expMax，按照BF16的格式处理，例：E5M2的expMax为15，即需要减去0 00001111 0000000
            MicroAPI::Sub(expMax1Dim2, expMax1Dim2, yMaxExp, maskAll);
            // 右移7位，BF16的指数位移到了末8位
            MicroAPI::ShiftRights(mxScale2ZeroB16, expMax1Dim2, SHR_NUM_FOR_BF16, maskAll);
            MicroAPI::Select<uint16_t>(mxScale2ZeroB16, mxScale2ZeroB16, nanE8M0, infMask);
            MicroAPI::Select<uint16_t>(mxScale2ZeroB16, mxScale2ZeroB16, zero, zeroMask);

            MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(mxScale2ZeroB8, mxScale2ZeroB16);

            // 公式中的1/X
            // 只有在E1M2时，yMaxExp=0，expMax1Dim2可能会等于biasE8M0
            MicroAPI::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, expMax1Dim2, biasE8M0, maskAll);

            MicroAPI::Sub(reversedShareExp2Zero, biasE8M0, expMax1Dim2, maskAll);
            MicroAPI::Select<uint16_t>(reversedShareExp2Zero, reversedShareExp2Zero, nanBF16, infMask);
            MicroAPI::Select<uint16_t>(reversedShareExp2Zero, reversedShareExp2Zero, zero, zeroMask);
            MicroAPI::Select<uint16_t>(reversedShareExp2Zero, specialExp, reversedShareExp2Zero, invalidDataMask);

            // 计算-2轴的scale和1/scale 交织第二部分
            // inf/nan值单独处理，结果为E8M0的nan
            MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMax2Dim2, expMaskBF16, maskAll);
            // 0值单独处理，结果为0
            MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMax2Dim2, zero, maskAll);
            // 指数位不足被量化类型的ele_max时，为subnormal场景，结果为0
            MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMax2Dim2, yMaxExp, maskAll);
            MicroAPI::Select<uint16_t>(expMax2Dim2, yMaxExp, expMax2Dim2, invalidDataMask);
            // 指数位减去expMax，按照BF16的格式处理，例：E5M2的expMax为15，即需要减去0 00001111 0000000
            MicroAPI::Sub(expMax2Dim2, expMax2Dim2, yMaxExp, maskAll);
            // 右移7位，BF16的指数位移到了末8位
            MicroAPI::ShiftRights(mxScale2OneB16, expMax2Dim2, SHR_NUM_FOR_BF16, maskAll);
            MicroAPI::Select<uint16_t>(mxScale2OneB16, mxScale2OneB16, nanE8M0, infMask);
            MicroAPI::Select<uint16_t>(mxScale2OneB16, mxScale2OneB16, zero, zeroMask);

            MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(mxScale2OneB8, mxScale2OneB16);
            // 公式中的1/X
            // 只有在E1M2时，yMaxExp=0，expMax2Dim2可能会等于biasE8M0
            MicroAPI::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, expMax2Dim2, biasE8M0, maskAll);
            MicroAPI::Sub(reversedShareExp2One, biasE8M0, expMax2Dim2, maskAll);
            MicroAPI::Select<uint16_t>(reversedShareExp2One, reversedShareExp2One, nanBF16, infMask);
            MicroAPI::Select<uint16_t>(reversedShareExp2One, reversedShareExp2One, zero, zeroMask);
            MicroAPI::Select<uint16_t>(reversedShareExp2One, specialExp, reversedShareExp2One, invalidDataMask);
            // 交织搬出mxScale和1/scale
            MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_INTLV_B8>(
                mxScale2Addr, mxScale2ZeroB8, mxScale2OneB8, maskB8);
            MicroAPI::DataCopy<uint16_t, MicroAPI::StoreDist::DIST_INTLV_B16>(
                mxScale2ReciprocalAddr, reversedShareExp2Zero, reversedShareExp2One, maskAll);
        }
    }

    __aicore__ inline void ComputeYVf(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ T_X* xAddr, __ubuf__ uint16_t* mxScale1ReciprocalAddr,
        __ubuf__ uint16_t* mxScale2ReciprocalAddr, __ubuf__ uint8_t* y1Addr, __ubuf__ uint8_t* y2Addr)
    {
        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            // 算Y1是交织处理
            ComputeY1ToFP4(dataLen, blockCount, xAddr, mxScale1ReciprocalAddr, y1Addr);
            // 算y2是按单VF处理，基本块是两个VF长度，所以需要算两次
            ComputeY2ToFP4(dataLen, blockCount, xAddr, mxScale2ReciprocalAddr, y2Addr);
            ComputeY2ToFP4(
                dataLen, blockCount, xAddr + vlForHalfNumber, mxScale2ReciprocalAddr + vlForHalfNumber,
                y2Addr + vlForHalfNumber / 2);
        } else {
            ComputeY1ToFP8(dataLen, blockCount, xAddr, mxScale1ReciprocalAddr, y1Addr);
            ComputeY2ToFP8(dataLen, blockCount, xAddr, mxScale2ReciprocalAddr, y2Addr);
            ComputeY2ToFP8(
                dataLen, blockCount, xAddr + vlForHalfNumber, mxScale2ReciprocalAddr + vlForHalfNumber,
                y2Addr + vlForHalfNumber);
        }
    }

    __aicore__ inline void ComputeY1ToFP4(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ T_X* xAddr, __ubuf__ uint16_t* mxScale1ReciprocalAddr,
        __ubuf__ uint8_t* y1Addr)
    {
        __VEC_SCOPE__
        {
            MicroAPI::MaskReg dataMaskB8 = MicroAPI::CreateMask<uint8_t>();
            MicroAPI::MaskReg dataMaskB16 = MicroAPI::CreateMask<half>();
            MicroAPI::MaskReg dataMaskB32 = MicroAPI::CreateMask<float>();
            MicroAPI::RegTensor<uint16_t> scaleForMulFP16;
            MicroAPI::RegTensor<T_X> x0;
            MicroAPI::RegTensor<T_X> x1;

            MicroAPI::RegTensor<float> x0ZeroFP32;
            MicroAPI::RegTensor<float> x0OneFP32;
            MicroAPI::RegTensor<float> x1ZeroFP32;
            MicroAPI::RegTensor<float> x1OneFP32;
            MicroAPI::RegTensor<float> scaleForMulZeroFP32;
            MicroAPI::RegTensor<float> scaleForMulOneFP32;

            MicroAPI::RegTensor<bfloat16_t> x0ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> x0OneBF16;
            MicroAPI::RegTensor<bfloat16_t> x1ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> x1OneBF16;

            MicroAPI::RegTensor<T_Y> x0FP4;
            MicroAPI::RegTensor<T_Y> x1FP4;

            for (uint16_t i = 0; i < blockCount; i++) {
                MicroAPI::DataCopy<T_X, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    x0, x1, xAddr, vlForHalfNumber * DIGIT_TWO);
                MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_E2B_B16>(
                    scaleForMulFP16, mxScale1ReciprocalAddr, UBBlockSize_ / sizeof(uint16_t));

                if constexpr (IsSameType<T_X, half>::value) {
                    MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
                        scaleForMulZeroFP32, (MicroAPI::RegTensor<bfloat16_t>&)scaleForMulFP16, dataMaskB16);

                    // x0 cast to bf16
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(x0ZeroFP32, x0, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x0OneFP32, x0, dataMaskB16);

                    MicroAPI::Mul(x0ZeroFP32, scaleForMulZeroFP32, x0ZeroFP32, dataMaskB32);
                    MicroAPI::Mul(x0OneFP32, scaleForMulZeroFP32, x0OneFP32, dataMaskB32);
                    ComputeFP4FromHalf(x0ZeroFP32);
                    ComputeFP4FromHalf(x0OneFP32);
                    MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(x0ZeroBF16, x0ZeroFP32, dataMaskB32);
                    MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(x0OneBF16, x0OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)x0ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)x0ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)x0OneBF16, (MicroAPI::RegTensor<uint32_t>&)x0OneBF16);
                    MicroAPI::Interleave(x0ZeroBF16, x0OneBF16, x0ZeroBF16, x0OneBF16);

                    // x1 cast to bf16
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(x1ZeroFP32, x1, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x1OneFP32, x1, dataMaskB16);

                    MicroAPI::Mul(x1ZeroFP32, scaleForMulZeroFP32, x1ZeroFP32, dataMaskB32);
                    MicroAPI::Mul(x1OneFP32, scaleForMulZeroFP32, x1OneFP32, dataMaskB32);
                    ComputeFP4FromHalf(x1ZeroFP32);
                    ComputeFP4FromHalf(x1OneFP32);
                    MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(x1ZeroBF16, x1ZeroFP32, dataMaskB32);
                    MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(x1OneBF16, x1OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)x1ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)x1ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)x1OneBF16, (MicroAPI::RegTensor<uint32_t>&)x1OneBF16);
                    MicroAPI::Interleave(x1ZeroBF16, x1OneBF16, x1ZeroBF16, x1OneBF16);

                    // interleave x0 and x1
                    MicroAPI::Interleave(x0ZeroBF16, x1ZeroBF16, x0ZeroBF16, x1ZeroBF16);
                    MicroAPI::Cast<T_Y, bfloat16_t, castTraitBF16toFp4>(x0FP4, x0ZeroBF16, dataMaskB16);
                    MicroAPI::Cast<T_Y, bfloat16_t, castTraitBF16toFp4>(x1FP4, x1ZeroBF16, dataMaskB16);
                } else {
                    MicroAPI::Mul(x0, x0, (MicroAPI::RegTensor<T_X>&)scaleForMulFP16, dataMaskB16);
                    MicroAPI::Mul(x1, x1, (MicroAPI::RegTensor<T_X>&)scaleForMulFP16, dataMaskB16);
                    MicroAPI::Interleave(x0, x1, x0, x1);
                    MicroAPI::Cast<T_Y, T_X, castTraitBF16toFp4>(x0FP4, x0, dataMaskB16);
                    MicroAPI::Cast<T_Y, T_X, castTraitBF16toFp4>(x1FP4, x1, dataMaskB16);
                }

                // copy to ub
                MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    y1Addr, (MicroAPI::RegTensor<uint8_t>&)x0FP4, OUT_ELE_NUM_ONE_BLK, dataMaskB8);
                MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    y1Addr, (MicroAPI::RegTensor<uint8_t>&)x1FP4, OUT_ELE_NUM_ONE_BLK, dataMaskB8);
            }
        }
        return;
    }

    __aicore__ inline void ComputeY1ToFP8(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ T_X* xAddr, __ubuf__ uint16_t* mxScale1ReciprocalAddr,
        __ubuf__ uint8_t* y1Addr)
    {
        __VEC_SCOPE__
        {
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::RegTensor<uint16_t> scaleForMulFP16;
            MicroAPI::RegTensor<float> scaleForMulFP32;
            MicroAPI::RegTensor<T_X> x0;
            MicroAPI::RegTensor<T_X> x1;
            MicroAPI::RegTensor<bfloat16_t> x0BF16;
            MicroAPI::RegTensor<bfloat16_t> x1BF16;
            MicroAPI::RegTensor<float> x0ZeroFP32;
            MicroAPI::RegTensor<float> x0OneFP32;
            MicroAPI::RegTensor<float> x1ZeroFP32;
            MicroAPI::RegTensor<float> x1OneFP32;
            MicroAPI::RegTensor<T_Y> x0ZeroFP8;
            MicroAPI::RegTensor<T_Y> x0OneFP8;
            MicroAPI::RegTensor<T_Y> x1ZeroFP8;
            MicroAPI::RegTensor<T_Y> x1OneFP8;

            for (uint16_t i = 0; i < blockCount; i++) {
                MicroAPI::DataCopy<T_X, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    x0, x1, xAddr, vlForHalfNumber * DIGIT_TWO);
                MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_E2B_B16>(
                    scaleForMulFP16, mxScale1ReciprocalAddr, UBBlockSize_ / sizeof(uint16_t));
                if constexpr (IsSameType<T_X, half>::value) {
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(
                        x0ZeroFP32, x0, maskAll);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x0OneFP32, x0, maskAll);
                    MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
                        scaleForMulFP32, (MicroAPI::RegTensor<bfloat16_t>&)scaleForMulFP16, maskAll);
                    MicroAPI::Mul(x0ZeroFP32, x0ZeroFP32, scaleForMulFP32, maskAll);
                    MicroAPI::Mul(x0OneFP32, x0OneFP32, scaleForMulFP32, maskAll);
                    MicroAPI::Interleave(x0ZeroFP32, x0OneFP32, x0ZeroFP32, x0OneFP32);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(x1ZeroFP32, x1, maskAll);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x1OneFP32, x1, maskAll);
                    MicroAPI::Mul(x1ZeroFP32, x1ZeroFP32, scaleForMulFP32, maskAll);
                    MicroAPI::Mul(x1OneFP32, x1OneFP32, scaleForMulFP32, maskAll);
                    MicroAPI::Interleave(x1ZeroFP32, x1OneFP32, x1ZeroFP32, x1OneFP32);
                    MicroAPI::Interleave(x0ZeroFP32, x1ZeroFP32, x0ZeroFP32, x1ZeroFP32);
                    MicroAPI::Interleave(x0OneFP32, x1OneFP32, x0OneFP32, x1OneFP32);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x0ZeroFP8, x0ZeroFP32, maskAll);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x0OneFP8, x1ZeroFP32, maskAll);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x1ZeroFP8, x0OneFP32, maskAll);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x1OneFP8, x1OneFP32, maskAll);
                } else {
                    MicroAPI::Mul(x0, x0, (MicroAPI::RegTensor<T_X>&)scaleForMulFP16, maskAll);
                    MicroAPI::Mul(x1, x1, (MicroAPI::RegTensor<T_X>&)scaleForMulFP16, maskAll);
                    MicroAPI::Interleave(x0, x1, x0, x1);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(x0ZeroFP32, x0, maskAll);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x0OneFP32, x0, maskAll);
                    MicroAPI::Interleave(x0ZeroFP32, x0OneFP32, x0ZeroFP32, x0OneFP32);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x0ZeroFP8, x0ZeroFP32, maskAll);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x0OneFP8, x0OneFP32, maskAll);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(x1ZeroFP32, x1, maskAll);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x1OneFP32, x1, maskAll);
                    MicroAPI::Interleave(x1ZeroFP32, x1OneFP32, x1ZeroFP32, x1OneFP32);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x1ZeroFP8, x1ZeroFP32, maskAll);
                    MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(x1OneFP8, x1OneFP32, maskAll);
                }
                MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    y1Addr, (MicroAPI::RegTensor<uint8_t>&)x0ZeroFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
                MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    y1Addr, (MicroAPI::RegTensor<uint8_t>&)x0OneFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
                MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    y1Addr, (MicroAPI::RegTensor<uint8_t>&)x1ZeroFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
                MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    y1Addr, (MicroAPI::RegTensor<uint8_t>&)x1OneFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
            }
        }
        return;
    }

    __aicore__ inline void ComputeY2ToFP4(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ T_X* xAddr, __ubuf__ uint16_t* mxScale2ReciprocalAddr,
        __ubuf__ uint8_t* y2Addr)
    {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T_X> x;
            MicroAPI::RegTensor<bfloat16_t> x0BF16;
            MicroAPI::RegTensor<bfloat16_t> x1BF16;
            MicroAPI::RegTensor<bfloat16_t> xBF16;
            MicroAPI::RegTensor<float> x0FP32;
            MicroAPI::RegTensor<float> x1FP32;
            MicroAPI::RegTensor<uint16_t> reversedShareExp;
            MicroAPI::RegTensor<float> reversedShareExp0FP32;
            MicroAPI::RegTensor<float> reversedShareExp1FP32;
            MicroAPI::RegTensor<T_Y> yZeroFP8;
            MicroAPI::RegTensor<T_Y> yOneFP8;
            MicroAPI::RegTensor<T_Y> yZeroFP4;
            MicroAPI::MaskReg zeroMask;
            MicroAPI::MaskReg specialMask;
            MicroAPI::MaskReg negInfMask;

            MicroAPI::RegTensor<int32_t> negZero;
            MicroAPI::RegTensor<int32_t> maxExpFP32;
            MicroAPI::RegTensor<int32_t> exp0FP32;
            MicroAPI::RegTensor<int32_t> exp1FP32;

            MicroAPI::Duplicate(negZero, NEG_ZERO);

            MicroAPI::MaskReg pregAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg pregAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg pregAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

            MicroAPI::DataCopy<uint16_t, MicroAPI::LoadDist::DIST_NORM>(reversedShareExp, mxScale2ReciprocalAddr);

            for (uint16_t j = 0; j < blockCount; j++) {
                MicroAPI::DataCopy<T_X, MicroAPI::LoadDist::DIST_NORM>(x, xAddr + j * ubRowLen_);
                if constexpr (IsSameType<T_X, half>::value) {
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(x0FP32, x, pregAll16);
                    MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x1FP32, x, pregAll16);
                    MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
                        reversedShareExp0FP32, (MicroAPI::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
                    MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32One>(
                        reversedShareExp1FP32, (MicroAPI::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
                    MicroAPI::Mul(x0FP32, x0FP32, reversedShareExp0FP32, pregAll32);
                    MicroAPI::Mul(x1FP32, x1FP32, reversedShareExp1FP32, pregAll32);

                    ComputeFP4FromHalf(x0FP32);
                    ComputeFP4FromHalf(x1FP32);

                    MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        (MicroAPI::RegTensor<bfloat16_t>&)x0BF16, x0FP32, pregAll32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)x0BF16, (MicroAPI::RegTensor<uint32_t>&)x0BF16);

                    MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        (MicroAPI::RegTensor<bfloat16_t>&)x1BF16, x1FP32, pregAll32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)x1BF16, (MicroAPI::RegTensor<uint32_t>&)x1BF16);
                    MicroAPI::Interleave(x0BF16, x1BF16, x0BF16, x1BF16);
                    MicroAPI::Cast<T_Y, bfloat16_t, castTraitBF16toFp4>(
                        yZeroFP4, (MicroAPI::RegTensor<bfloat16_t>&)x0BF16, pregAll16);
                } else {
                    MicroAPI::Mul(xBF16, x, (MicroAPI::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
                    MicroAPI::Cast<T_Y, bfloat16_t, castTraitBF16toFp4>(yZeroFP4, xBF16, pregAll16);
                }
                DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    y2Addr + (j * ubRowLen_ / DIGIT_TWO), (MicroAPI::RegTensor<uint8_t>&)yZeroFP4, pregAll8);
            }
        }
    }

    __aicore__ inline void ComputeY2ToFP8(
        uint16_t dataLen, uint16_t blockCount, __ubuf__ T_X* xAddr, __ubuf__ uint16_t* mxScale2ReciprocalAddr,
        __ubuf__ uint8_t* y2Addr)
    {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T_X> x;
            MicroAPI::RegTensor<float> x0FP32;
            MicroAPI::RegTensor<float> x1FP32;
            MicroAPI::RegTensor<uint16_t> reversedShareExp;
            MicroAPI::RegTensor<float> reversedShareExp0FP32;
            MicroAPI::RegTensor<float> reversedShareExp1FP32;
            MicroAPI::RegTensor<T_Y> yZeroFP8;
            MicroAPI::RegTensor<T_Y> yOneFP8;

            MicroAPI::MaskReg pregAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg pregAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg pregAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

            MicroAPI::DataCopy<uint16_t, MicroAPI::LoadDist::DIST_NORM>(reversedShareExp, mxScale2ReciprocalAddr);
            MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
                reversedShareExp0FP32, (MicroAPI::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
            MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32One>(
                reversedShareExp1FP32, (MicroAPI::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
            for (uint16_t j = 0; j < blockCount; j++) {
                MicroAPI::DataCopy<T_X, MicroAPI::LoadDist::DIST_NORM>(x, xAddr + j * ubRowLen_);
                MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32Zero>(x0FP32, x, pregAll16);
                MicroAPI::Cast<float, T_X, castTraitXdtypetoFp32One>(x1FP32, x, pregAll16);

                MicroAPI::Mul(x0FP32, x0FP32, reversedShareExp0FP32, pregAll32);
                MicroAPI::Mul(x1FP32, x1FP32, reversedShareExp1FP32, pregAll32);

                MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(
                    yZeroFP8, (MicroAPI::RegTensor<float>&)x0FP32, pregAll32);
                MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                    (MicroAPI::RegTensor<uint16_t>&)yZeroFP8, (MicroAPI::RegTensor<uint32_t>&)yZeroFP8);

                MicroAPI::Cast<T_Y, float, castTraitFp32toYdtype>(
                    yOneFP8, (MicroAPI::RegTensor<float>&)x1FP32, pregAll32);
                MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                    (MicroAPI::RegTensor<uint16_t>&)yOneFP8, (MicroAPI::RegTensor<uint32_t>&)yOneFP8);

                MicroAPI::Interleave(
                    (MicroAPI::RegTensor<uint16_t>&)yZeroFP8, (MicroAPI::RegTensor<uint16_t>&)yOneFP8,
                    (MicroAPI::RegTensor<uint16_t>&)yZeroFP8, (MicroAPI::RegTensor<uint16_t>&)yOneFP8);

                MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(
                    (MicroAPI::RegTensor<uint8_t>&)yZeroFP8, (MicroAPI::RegTensor<uint16_t>&)yZeroFP8);

                DataCopy(y2Addr + (j * ubRowLen_), (MicroAPI::RegTensor<uint8_t>&)yZeroFP8, pregAll8);
            }
        }
    }

    __aicore__ inline void ComputeFP4FromHalf(
        MicroAPI::RegTensor<float>& Reg)
    {
        MicroAPI::MaskReg pregAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg zeroMask;
        MicroAPI::MaskReg specialMask;
        MicroAPI::MaskReg negInfMask;

        MicroAPI::RegTensor<int32_t> negZero;
        MicroAPI::RegTensor<int32_t> maxExpFP32;
        MicroAPI::RegTensor<int32_t> exp0FP32;
        MicroAPI::RegTensor<int32_t> exp1FP32;

        MicroAPI::Duplicate(negZero, NEG_ZERO);

        MicroAPI::Compare<int32_t, CMPMODE::EQ>(negInfMask, (MicroAPI::RegTensor<int32_t>&)Reg, negZero, pregAll32);
        if constexpr (IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            MicroAPI::Muls(Reg, Reg, FOUR, pregAll32);
            MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
            MicroAPI::Truncate<float, RoundMode::CAST_RINT>(Reg, Reg, pregAll32);
            MicroAPI::Muls(Reg, Reg, ONE_FOURTH, pregAll32);
        } else {
            // fp4x2_e2m1
            MicroAPI::Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
            MicroAPI::And(exp0FP32, (MicroAPI::RegTensor<int32_t>&)Reg, maxExpFP32, pregAll32);
            MicroAPI::ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
            MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
            MicroAPI::Maxs(exp0FP32, exp0FP32, 0, pregAll32);
            MicroAPI::Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
            MicroAPI::Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
            MicroAPI::Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
            MicroAPI::ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

            MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp1FP32, pregAll32);
            MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
            MicroAPI::ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
            MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
            MicroAPI::Truncate<float, RoundMode::CAST_RINT>(Reg, Reg, pregAll32);
            MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp0FP32, pregAll32);
        }
        MicroAPI::CompareScalar<float, CMPMODE::EQ>(zeroMask, Reg, 0, pregAll32);
        MicroAPI::MaskAnd(zeroMask, specialMask, zeroMask, pregAll32);
        MicroAPI::MaskOr(zeroMask, negInfMask, zeroMask, pregAll32);
        MicroAPI::Select<int32_t>(
            (MicroAPI::RegTensor<int32_t>&)Reg, negZero, (MicroAPI::RegTensor<int32_t>&)Reg, zeroMask);
    }

    __aicore__ inline void MxQuantComputeMaxExpOCP(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpSelect0;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpSelect1;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract1;
            AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;
            AscendC::MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
            AscendC::MicroAPI::RegTensor<uint16_t> invalidMaskFP16;
            AscendC::MicroAPI::Duplicate(invalidMaskFP16, INVALID_FLOAT16);
            AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
            AscendC::MicroAPI::MaskReg scaleMask1;
            AscendC::MicroAPI::MaskReg scaleMask2;
            AscendC::MicroAPI::MaskReg invalidDataMask0;
            AscendC::MicroAPI::MaskReg invalidDataMask1;
            AscendC::MicroAPI::UnalignReg u1;
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
            for (uint16_t i = 0; i < loopNum; i++) {
                scaleMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                scaleMask2 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
                if constexpr (IsSame<T_X, half>::value) {
                    AscendC::MicroAPI::And(
                        vdExpSelect0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpSelect1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                        invalidDataMask0, vdExpSelect0, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                        invalidDataMask1, vdExpSelect1, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, scaleMask1);
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, scaleMask1);
                    AscendC::MicroAPI::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                    AscendC::MicroAPI::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
                } else {
                    AscendC::MicroAPI::And(
                        vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
                }

                AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
                AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

                AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    maxExpAddr, vdMaxExp, u1, elementAfterReduce);
            }
            AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
        }
        return;
    }
    
    __aicore__ inline void MxQuantComputeScaleOCP(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint16_t> expMask;
            AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
            AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;

            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;

            AscendC::MicroAPI::MaskReg cmpResult;
            AscendC::MicroAPI::MaskReg zeroMask;
            AscendC::MicroAPI::MaskReg cmpResultSub;
            AscendC::MicroAPI::MaskReg preMaskScale;
            AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue;
            AscendC::MicroAPI::Duplicate(maxExpValue, f8Emax);
            AscendC::MicroAPI::RegTensor<uint16_t> sharedExp;
            AscendC::MicroAPI::RegTensor<uint16_t> scaleValue;
            AscendC::MicroAPI::RegTensor<uint16_t> scaleBias;
            AscendC::MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
            AscendC::MicroAPI::RegTensor<uint16_t> halfScale;
            AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
            AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
            AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
            AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);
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
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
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
        return;
    }

    __aicore__ inline void MxQuantComputeMaxExpcuBLAS(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<uint16_t> absMask16Bit;
            AscendC::MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
            AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
            AscendC::MicroAPI::MaskReg scaleMask1;
            AscendC::MicroAPI::UnalignReg u1;
            for (uint16_t i = 0; i < loopNum; i++) {
                scaleMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
                AscendC::MicroAPI::And(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                    absMask16Bit, scaleMask1);
                AscendC::MicroAPI::And(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1,
                    absMask16Bit, scaleMask1);
                AscendC::MicroAPI::Max(
                    vdMaxExp, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, scaleMask1);
                AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);
                AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    maxExpAddr, vdMaxExp, u1, elementAfterReduce);
            }
            AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
        }
        return;
    }

    __aicore__ inline void MxQuantComputeScalecuBLAS(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale4NV)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint16_t> max16;
            AscendC::MicroAPI::RegTensor<uint32_t> max32;
            AscendC::MicroAPI::RegTensor<uint32_t> exp32;
            AscendC::MicroAPI::RegTensor<uint32_t> man32;
            AscendC::MicroAPI::RegTensor<uint32_t> normalExp32;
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
            AscendC::MicroAPI::Duplicate(zeroRegTensor32, 0);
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
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Float = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            for (uint16_t i = 0; i < loopNumScale4NV; i++) {
                // preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, vlForFloat32Number);

                AscendC::MicroAPI::Cast<float, T_X, castTraitHalf2Float>(
                    (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<T_X>&)max16, preMaskScale);
                AscendC::MicroAPI::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
                AscendC::MicroAPI::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

                AscendC::MicroAPI::Mul(
                    (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<float>&)max32,
                    (AscendC::MicroAPI::RegTensor<float>&)invMax, preMaskScale);
                AscendC::MicroAPI::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
                AscendC::MicroAPI::And(man32, max32, manMaskFP32, preMaskScale);

                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, exp32, zeroForAll, preMaskScale);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p1, exp32, Exp254, preMaskScale);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, zeroForAll, preMaskScale);
                AscendC::MicroAPI::MaskAnd(p0, p0, p1, preMaskScale);
                AscendC::MicroAPI::MaskAnd(p0, p0, p2, preMaskScale);

                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(p1, exp32, zeroForAll, preMaskScale);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, halfForMan, preMaskScale);
                AscendC::MicroAPI::MaskAnd(p1, p1, p2, preMaskScale);
                AscendC::MicroAPI::MaskOr(p0, p0, p1, preMaskScale);

                AscendC::MicroAPI::Adds(expAddOne32, exp32, 1, preMaskScale);
                AscendC::MicroAPI::Select(extractExp, expAddOne32, exp32, p0);
                AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(expOut, extractExp);

                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                    mxScaleLocalAddr, expOut, vlForFloat32Number / DIGIT_TWO, maskHalf);

                AscendC::MicroAPI::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
                AscendC::MicroAPI::Sub(halfScale, scaleBias, extractExp, preMaskScale);
                AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(recExpOut, halfScale);

                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    halfScaleLocalAddr, recExpOut, vlForFloat32Number, maskHalf);
            }
        }
        return;
    }

    __aicore__ inline void MxQuantComputeData(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB,
        uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::MaskReg dataMask2;
            AscendC::MicroAPI::MaskReg dataMask3;
            AscendC::MicroAPI::MaskReg dataMask4;
            AscendC::MicroAPI::MaskReg dataMask5;
            AscendC::MicroAPI::MaskReg maskAll =
                AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<float> floatScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;
            AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
            AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
            AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
            AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP8Zero;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP8One;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP8Zero;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP8One;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;
            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
            static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
                AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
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
            dataMask1 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask2 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask3 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask4 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask5 = AscendC::MicroAPI::CreateMask<T_Y>();
            for (uint16_t i = 0; i < loopNum; i++) {
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce);
                if constexpr (IsSame<T_X, half>::value) {
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(
                        floatScaleForMul, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
                    AscendC::MicroAPI::Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, dataMask3);
                    AscendC::MicroAPI::Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, dataMask4);

                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask1);
                    AscendC::MicroAPI::Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatScaleForMul, dataMask3);
                    AscendC::MicroAPI::Mul(vdExp1FP32One, vdExp1FP32One, floatScaleForMul, dataMask4);
                } else {
                    AscendC::MicroAPI::Mul(vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);

                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
                }  
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMask3);
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMask4);
            
                AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8One, dataMask5);
                AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8Zero, dataMask5);
                AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8One, dataMask5);

                AscendC::MicroAPI::DataCopy<
                int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8Zero, OUT_ALL, dataMask5);
            }
        }
        return;
    }

    __aicore__ inline void MxQuantDeletePadData(
        __ubuf__ int8_t* outLocalAddr, __ubuf__ int8_t* outBufferLocalAddr, uint16_t loopNum, uint32_t inputUpdateStride,
        uint32_t outputUpdateStride)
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
        return;
    }

    __aicore__ inline void CopyInXMultiMoveAlign(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<T_X> xLocal1 = inQueueX.AllocTensor<T_X>();
        
        DataCopyExtParams extParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol_ * sizeof(T_X)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(dstStrideUbBlocks_),
            0
        };
        DataCopyPadExtParams<T_X> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T_X>(0.0)};

        DataCopyPad(xLocal1, xGm[offset], extParams, padParams);
        inQueueX.EnQue(xLocal1);
    }

    __aicore__ inline void CopyInGammabeta(LocalTensor<uint8_t> gammabetaLocal)
    {
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(numCol_ * sizeof(T_GAMMA)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0),
            0
        };
        DataCopyPadExtParams<T_GAMMA> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T_GAMMA>(0.0)};
        gammaLocal = gammabetaLocal.ReinterpretCast<T_GAMMA>();
        DataCopyPad<T_GAMMA>(gammaLocal, gammaGm, copyParams, padParams);
        if (betaFlag_ != 0) {
            betaLocal = gammabetaLocal[CeilAlign(numCol_, UB_BLOCK_SIZE / sizeof(T_GAMMA)) * sizeof(T_GAMMA)].ReinterpretCast<T_GAMMA>();
            DataCopyPad<T_GAMMA>(betaLocal, betaGm, copyParams, padParams);
        }
    }

    // __aicore__ inline void CopyOutX(uint64_t offset, uint32_t curRows)
    // {
    //     LocalTensor<T_X> xLocal = normQueueY.DeQue<T_X>();
    //     uint32_t srcStride = (numColAlign_ - numCol_) * sizeof(T_X) / UB_BLOCK_SIZE;
    //     DataCopyExtParams copyParams{
    //         static_cast<uint16_t>(curRows),
    //         static_cast<uint32_t>(numCol_ * sizeof(T_X)),
    //         static_cast<uint32_t>(srcStride),
    //         static_cast<uint32_t>(0),
    //         0
    //     };
    //     DataCopyPad(xOutGm[offset], xLocal, copyParams);
    //     normQueueY.FreeTensor(xLocal);
    // }

    // __aicore__ inline void CopyOutQuantY(uint64_t gmOffset, uint32_t curRows)
    // {
    //     LocalTensor<uint8_t> quantYLocal = outQueueQuantY.DeQue<uint8_t>();
    //     // FP8 output
    //     uint32_t srcStride = (numColAlign_ - numCol_) * sizeof(uint8_t) / UB_BLOCK_SIZE;
    //     DataCopyExtParams copyParams{
    //         static_cast<uint16_t>(curRows),
    //         static_cast<uint32_t>(numCol_),
    //         static_cast<uint32_t>(srcStride),
    //         static_cast<uint32_t>(0),
    //         0
    //     };
    //     DataCopyPad<uint8_t>(yFp8Gm[gmOffset], quantYLocal, copyParams);
    //     outQueueQuantY.FreeTensor(quantYLocal);
    // }

    // __aicore__ inline void CopyOutMxScale(uint32_t rowRepeat, uint32_t curRows)
    // {
    //     LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue.DeQue<uint8_t>();
    //     DataCopyExtParams copyParams{
    //         static_cast<uint16_t>(curRows),
    //         static_cast<uint32_t>(mxScaleSize_),
    //         static_cast<uint32_t>(0),
    //         static_cast<uint32_t>(0),
    //         0
    //     };
    //     DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm[rowRepeat * rowFactor_ * mxScaleSize_], mxScaleLocal, copyParams);
    //     mxScaleQueue.FreeTensor(mxScaleLocal);
    // }
};
} // namespace RmsNormDynamicMxQuantWithDualAxis
#endif // RMS_NORM_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_FP8_R_FULL_LOAD_H
