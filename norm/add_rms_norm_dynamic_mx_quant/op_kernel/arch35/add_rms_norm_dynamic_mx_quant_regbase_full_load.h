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
 * \file add_rms_norm_dynamic_mx_quant_regbase_full_load.h
 * \brief Full-load kernel: entire hidden_size fits in UB
 *        Template: T=input dtype, U=output quant type (fp8 or fp4x2), CeilExp=quant_alg==1
 */
#ifndef ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_FULL_LOAD_H
#define ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_FULL_LOAD_H

#include "add_rms_norm_dynamic_mx_quant_regbase_common.h"

namespace AddRmsNormDynamicMxQuant {
using namespace AscendC;

template <typename T, typename U, bool CeilExp>
class KernelFullLoad {
public:
    __aicore__ inline KernelFullLoad(TPipe* pipe) : pPipe(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
        GM_ADDR y, GM_ADDR mxscale, GM_ADDR xOut,
        const AddRmsNormDynamicMxQuantFullLoadTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        numColAlign = tiling->numColAlign;
        blockFactor = tiling->blockFactor;
        rowFactor = tiling->rowFactor;
        binAddQuotient = tiling->binAddQuotient;
        scaleNum = tiling->scaleNum;
        scaleNumAlign = tiling->scaleNumAlign;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avgFactor;
        isFp4 = tiling->isFp4;
        roundMode = tiling->roundMode;
        hasBeta = tiling->hasBeta;

        rowWork = (GetBlockIdx() < GetBlockNum() - 1) ? blockFactor : numRow - (GetBlockNum() - 1) * blockFactor;

        // Determine output element size: FP4 = 0.5 bytes, FP8 = 1 byte
        uint32_t yElemBytes = isFp4 ? 1 : 1; // For GM addressing, FP4 uses uint8 with half the count

        xGm1.SetGlobalBuffer((__gm__ T*)x1 + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma, numCol);
        if (hasBeta) {
            betaGm.SetGlobalBuffer((__gm__ T*)beta, numCol);
        }

        if (isFp4) {
            // FP4: y stores numCol/2 bytes per row
            yGm.SetGlobalBuffer((__gm__ uint8_t*)y + GetBlockIdx() * blockFactor * (numCol / 2),
                rowWork * (numCol / 2));
        } else {
            yGm.SetGlobalBuffer((__gm__ uint8_t*)y + GetBlockIdx() * blockFactor * numCol,
                rowWork * numCol);
        }
        mxscaleGm.SetGlobalBuffer((__gm__ uint8_t*)mxscale + GetBlockIdx() * blockFactor * scaleNumAlign,
            rowWork * scaleNumAlign);
        xOutGm.SetGlobalBuffer((__gm__ T*)xOut + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);

        uint64_t rstdUbSize = CeilDiv(rowFactor, static_cast<uint64_t>(VL_FP32)) * VL_FP32 * sizeof(float);
        uint16_t binAddQuotientLoop = (binAddQuotient + VL_FP32 - 1) / VL_FP32;
        uint32_t binAddBufLen = (binAddQuotientLoop + BLK_B32 - 1) / BLK_B32 * BLK_B32 * sizeof(float);

        // y buffer size per row depends on FP4 vs FP8.
        // For FP4: vfComputeDataFP4 uses DIST_PACK4_B32 DataCopy which writes a minimum of
        // 2 * OUT_ELE_NUM_ONE_BLK = 128 bytes per VF-loop iteration (2 calls x 64 bytes each).
        // When numColAlign/2 < 128 (e.g., numCol=96 -> numColAlign/2=48), the actual UB bytes
        // written per row exceed the nominal stride, corrupting adjacent rows' y data.
        // Fix: use the actual write stride as the y UB stride per row.
        // Note: normOut is always bfloat16_t in this kernel, so vlForT = VL_SIZE/2.
        uint64_t yBufPerRow;
        if (isFp4) {
            uint32_t vlForBF16 = VL_SIZE / sizeof(bfloat16_t);
            uint16_t dataLoopNum = static_cast<uint16_t>((numCol + vlForBF16 * 2 - 1) / (vlForBF16 * 2));
            uint64_t fp4WriteStride = static_cast<uint64_t>(dataLoopNum) * 2 * OUT_ELE_NUM_ONE_BLK;
            uint64_t fp4NominalStride = numColAlign / 2;
            yBufPerRow = (fp4WriteStride > fp4NominalStride) ? fp4WriteStride : fp4NominalStride;
        } else {
            yBufPerRow = numColAlign;
        }
        // Store yUbStride for MxQuantize and CopyOutY.
        yUbStride = yBufPerRow;

        pPipe->InitBuffer(inQueueX1, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(inQueueX2, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(inQueueGamma, BUFFER_NUM, numColAlign * sizeof(T));
        if (hasBeta) {
            pPipe->InitBuffer(inQueueBeta, BUFFER_NUM, numColAlign * sizeof(T));
        }
        pPipe->InitBuffer(outQueueY, DOUBLE_BUFFER_NUM, yBufPerRow * rowFactor);
        pPipe->InitBuffer(outQueueYScale, DOUBLE_BUFFER_NUM,
            CeilDiv(scaleNumAlign, static_cast<uint64_t>(BLOCK_SIZE)) * BLOCK_SIZE * rowFactor);
        pPipe->InitBuffer(outQueueXOut, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(xFp32Buf, numColAlign * sizeof(float) * rowFactor);
        // normOut always stored as bf16 (VF functions require 16-bit data via DIST_DINTLV_B16)
        pPipe->InitBuffer(normOutBuf, numColAlign * sizeof(bfloat16_t) * rowFactor);
        pPipe->InitBuffer(maxExpBuf, CeilDiv(scaleNumAlign * sizeof(uint16_t), static_cast<uint64_t>(BLOCK_SIZE)) * BLOCK_SIZE);
        pPipe->InitBuffer(invScaleBuf, CeilDiv(scaleNumAlign * sizeof(uint16_t), static_cast<uint64_t>(BLOCK_SIZE)) * BLOCK_SIZE);
        pPipe->InitBuffer(rstdBuf, rstdUbSize);
        pPipe->InitBuffer(binAddBufObj, binAddBufLen);
    }

    __aicore__ inline void Process()
    {
        CopyInGamma();
        LocalTensor<T> gammaLocal = inQueueGamma.DeQue<T>();
        LocalTensor<T> betaLocal;
        if (hasBeta) {
            CopyInBeta();
            betaLocal = inQueueBeta.DeQue<T>();
        }

        uint32_t repeatTimes = CeilDiv(static_cast<uint32_t>(rowWork), static_cast<uint32_t>(rowFactor));
        for (uint32_t repeat = 0; repeat < repeatTimes; repeat++) {
            uint64_t offset = repeat * rowFactor * numCol;
            uint32_t curRows = Min(static_cast<uint64_t>(rowWork - repeat * rowFactor), rowFactor);
            ProcessOneRow(repeat, gammaLocal, betaLocal, curRows, offset);
        }
        inQueueGamma.FreeTensor(gammaLocal);
        if (hasBeta) {
            inQueueBeta.FreeTensor(betaLocal);
        }
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T> gammaLocal = inQueueGamma.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(numCol * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(gammaLocal, gammaGm, copyParams, padParams);
        inQueueGamma.EnQue<T>(gammaLocal);
    }

    __aicore__ inline void CopyInBeta()
    {
        LocalTensor<T> betaLocal = inQueueBeta.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(numCol * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(betaLocal, betaGm, copyParams, padParams);
        inQueueBeta.EnQue<T>(betaLocal);
    }

    __aicore__ inline void ProcessOneRow(uint32_t rowRepeat, LocalTensor<T> gammaLocal,
        LocalTensor<T> betaLocal, uint32_t curRows, uint64_t offset)
    {
        // Step 1: CopyIn x1, x2
        CopyInX(offset, curRows);
        LocalTensor<T> xLocal1 = inQueueX1.DeQue<T>();
        LocalTensor<T> xLocal2 = inQueueX2.DeQue<T>();
        LocalTensor<T> xOutLocal = outQueueXOut.AllocTensor<T>();
        LocalTensor<float> xFp32Local = xFp32Buf.Get<float>();

        // Step 2: Add x1 + x2
        CalculateXAdd(xLocal1, xLocal2, xOutLocal, xFp32Local, curRows);
        inQueueX1.FreeTensor(xLocal1);
        inQueueX2.FreeTensor(xLocal2);
        outQueueXOut.EnQue<T>(xOutLocal);

        // Step 3: CopyOut xOut (residual)
        CopyOutXOut(offset, curRows);

        // Step 4: SquareReduceSum
        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        CalculateSquareReduceSum(xFp32Local, rstdLocal, curRows);

        // Step 5: CalculateRstd
        CalculateRstd(rstdLocal, curRows);

        // Step 6: RmsNorm -> normOut (always bf16 for VF compatibility)
        LocalTensor<bfloat16_t> normOutLocal = normOutBuf.Get<bfloat16_t>();
        CalculateNormOut(xFp32Local, gammaLocal, betaLocal, normOutLocal, rstdLocal, curRows);

        // Step 7: MX Quantize normOut -> y + mxscale
        LocalTensor<uint8_t> yLocal = outQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mxscaleLocal = outQueueYScale.AllocTensor<uint8_t>();
        MxQuantize(normOutLocal, yLocal, mxscaleLocal, curRows);
        outQueueY.EnQue<uint8_t>(yLocal);
        outQueueYScale.EnQue<uint8_t>(mxscaleLocal);

        // Step 8: CopyOut y and mxscale
        CopyOutY(offset, curRows);
        CopyOutYScale(rowRepeat, curRows);
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol * sizeof(T)),
            0, static_cast<uint32_t>((numColAlign - numCol) * sizeof(T)), 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(x1Local, xGm1[offset], copyParams, padParams);
        DataCopyPad(x2Local, xGm2[offset], copyParams, padParams);
        inQueueX1.EnQue<T>(x1Local);
        inQueueX2.EnQue<T>(x2Local);
    }

    __aicore__ inline void CalculateXAdd(
        LocalTensor<T>& xLocal1, LocalTensor<T>& xLocal2, LocalTensor<T>& xOutLocal,
        LocalTensor<float>& xFp32Local, uint32_t curRows)
    {
        __local_mem__ T* x1InUb = (__local_mem__ T*)xLocal1.GetPhyAddr();
        __local_mem__ T* x2InUb = (__local_mem__ T*)xLocal2.GetPhyAddr();
        __local_mem__ T* xOutInUb = (__local_mem__ T*)xOutLocal.GetPhyAddr();
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();

        uint32_t totalElems = curRows * numColAlign;
        uint16_t loopCount = (totalElems + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, xSumReg;
            MaskReg pregLoop;
            uint32_t sreg = totalElems;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t off = i * VL_FP32;
                pregLoop = UpdateMask<float>(sreg);
                LoadTensorForDtypeTIn<T>(x1InUb, x1Reg, pregLoop, off);
                LoadTensorForDtypeTIn<T>(x2InUb, x2Reg, pregLoop, off);
                Add(xSumReg, x1Reg, x2Reg, pregLoop);
                DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + off, xSumReg, pregLoop);
                StoreTensorForDtypeTOut<T>(xOutInUb, xSumReg, pregLoop, off);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<float>& xFp32Local, LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        __local_mem__ float* fp32Addr = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();

        uint16_t loopCols = static_cast<uint16_t>((numCol + VL_FP32 - 1) / VL_FP32);

        for (uint32_t row = 0; row < curRows; row++) {
            __local_mem__ float* rowAddr = fp32Addr + row * numColAlign;

            __VEC_SCOPE__
            {
                RegTensor<float> xReg, partialReg, accumReg;
                MaskReg pregLoop;
                MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
                Duplicate(accumReg, 0.0f, pregMerge);

                uint32_t sreg = static_cast<uint32_t>(numCol);
                for (uint16_t i = 0; i < loopCols; i++) {
                    pregLoop = UpdateMask<float>(sreg);
                    DataCopy(xReg, rowAddr + i * VL_FP32);
                    Mul(xReg, xReg, xReg, pregLoop);
                    ReduceSum(partialReg, xReg, pregLoop);
                    Add(accumReg, accumReg, partialReg, pregMerge);
                }
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + row, accumReg, pregMerge);
            }
        }
    }

    __aicore__ inline void CalculateRstd(LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        static constexpr float POS_INF = 3.40282366920938E+38;
        static constexpr float SCALAR1 = -0.5f;
        static constexpr float SCALAR2 = 1.5f;
        static constexpr float SCALAR3 = 0.5f;
        static constexpr float SCALAR0 = -99.99f;

        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        uint16_t loopRows = static_cast<uint16_t>((curRows + VL_FP32 - 1) / VL_FP32);

        __VEC_SCOPE__
        {
            RegTensor<float> var, r, y, s, t, one, scalar1, t1, t3, t4, scalarInf, scalarZero, rstd;
            MaskReg cmpRegZero, cmpRegInf;
            MaskReg pregLoop;

            uint32_t sreg = static_cast<uint32_t>(curRows);
            for (uint16_t i = 0; i < loopRows; ++i) {
                pregLoop = UpdateMask<float>(sreg);
                Duplicate(scalarInf, POS_INF, pregLoop);
                Duplicate(scalarZero, 0.0f, pregLoop);
                Duplicate(one, 1.0f, pregLoop);
                Duplicate(scalar1, SCALAR3, pregLoop);
                Duplicate(t1, SCALAR2, pregLoop);
                Duplicate(s, 1.0f, pregLoop);

                DataCopy(var, rstdAddr + i * VL_FP32);
                Muls(var, var, avgFactor, pregLoop);
                Adds(var, var, epsilon, pregLoop);
                Maxs(var, var, SCALAR0, pregLoop);

                Div(r, one, var, pregLoop);
                Sqrt(y, r, pregLoop);

                Muls(t, var, SCALAR1, pregLoop);
                Mul(t, t, y, pregLoop);
                Mula(t1, t, y, pregLoop);
                Mul(rstd, y, t1, pregLoop);

                Muls(t3, var, -1.0f, pregLoop);
                Mula(s, t3, r, pregLoop);
                Muls(t4, rstd, -1.0f, pregLoop);
                Mula(r, t4, rstd, pregLoop);
                Mula(s, var, r, pregLoop);
                Mul(s, s, rstd, pregLoop);
                Mula(rstd, s, scalar1, pregLoop);

                CompareScalar(cmpRegZero, var, POS_INF, pregLoop);
                Select(rstd, scalarZero, rstd, cmpRegZero);
                CompareScalar(cmpRegInf, var, 0.0f, pregLoop);
                Select(rstd, scalarInf, rstd, cmpRegInf);

                DataCopy(rstdAddr + i * VL_FP32, rstd, pregLoop);
            }
        }
    }

    __aicore__ inline void CalculateNormOut(
        LocalTensor<float>& xFp32Local, LocalTensor<T>& gammaLocal,
        LocalTensor<T>& betaLocal, LocalTensor<bfloat16_t>& normOutLocal,
        LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ T* gammaAddr = (__local_mem__ T*)gammaLocal.GetPhyAddr();
        __local_mem__ T* betaAddr = hasBeta ? (__local_mem__ T*)betaLocal.GetPhyAddr() : nullptr;
        __local_mem__ bfloat16_t* normOutAddr = (__local_mem__ bfloat16_t*)normOutLocal.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();

        uint32_t colCount = numCol;
        uint16_t loopCols = (colCount + VL_FP32 - 1) / VL_FP32;

        for (uint32_t row = 0; row < curRows; row++) {
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, gammaReg, rstdReg, normReg;
                MaskReg pregLoop;
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + row);

                uint32_t sreg = colCount;
                for (uint16_t i = 0; i < loopCols; i++) {
                    uint32_t off = i * VL_FP32;
                    pregLoop = UpdateMask<float>(sreg);
                    DataCopy(xReg, xFp32Addr + row * numColAlign + off);
                    LoadTensorForDtypeTIn<T>(gammaAddr, gammaReg, pregLoop, off);
                    Mul(normReg, xReg, rstdReg, pregLoop);
                    Mul(normReg, normReg, gammaReg, pregLoop);
                    if (hasBeta) {
                        RegTensor<float> betaReg;
                        LoadTensorForDtypeTIn<T>(betaAddr, betaReg, pregLoop, off);
                        Add(normReg, normReg, betaReg, pregLoop);
                    }
                    StoreTensorForDtypeTOut<bfloat16_t>(normOutAddr + row * numColAlign, normReg, pregLoop, off);
                }
            }
        }
    }

    __aicore__ inline void MxQuantize(
        LocalTensor<bfloat16_t>& normOutLocal, LocalTensor<uint8_t>& yLocal,
        LocalTensor<uint8_t>& mxscaleLocal, uint32_t curRows)
    {
        __local_mem__ bfloat16_t* normOutAddr = (__local_mem__ bfloat16_t*)normOutLocal.GetPhyAddr();
        __local_mem__ uint8_t* mxscaleAddr = (__local_mem__ uint8_t*)mxscaleLocal.GetPhyAddr();
        __local_mem__ uint16_t* maxExpAddr = (__local_mem__ uint16_t*)maxExpBuf.Get<uint16_t>().GetPhyAddr();
        __local_mem__ uint16_t* invScaleAddr = (__local_mem__ uint16_t*)invScaleBuf.Get<uint16_t>().GetPhyAddr();

        uint32_t vlForT = VL_SIZE / sizeof(bfloat16_t);
        uint32_t numVRegBlocks = VL_SIZE / BLOCK_SIZE;

        uint16_t expLowerBound = GetExpLowerBound<U>();

        uint64_t scaleUbStride = CeilDiv(scaleNumAlign, static_cast<uint64_t>(BLOCK_SIZE)) * BLOCK_SIZE;

        for (uint32_t row = 0; row < curRows; row++) {
            uint32_t xElemNum = numCol;
            uint32_t scaleElemNum = scaleNumAlign;
            uint32_t validScaleElemNum = scaleNum;

            uint16_t maxExpLoopNum = static_cast<uint16_t>((xElemNum + vlForT * 2 - 1) / (vlForT * 2));
            uint16_t scaleLoopNum = static_cast<uint16_t>((scaleElemNum + vlForT - 1) / vlForT);
            uint16_t dataLoopNum = maxExpLoopNum;

            __local_mem__ bfloat16_t* curNormOut = normOutAddr + row * numColAlign;
            __local_mem__ uint8_t* curYScale = mxscaleAddr + row * scaleUbStride;

            if constexpr (CeilExp) {
                // quant_alg=1: ceil exponent (FP8 only)
                float invMax;
                if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                    invMax = FP8_E4M3_INV_MAX;
                } else {
                    invMax = FP8_E5M2_INV_MAX;
                }
                vfComputeMaxExpCeilAlg<bfloat16_t, U>(curNormOut, maxExpAddr, xElemNum, maxExpLoopNum, vlForT, numVRegBlocks);
                vfComputeScaleCeilAlg<bfloat16_t, U>(maxExpAddr, (__ubuf__ uint16_t*)curYScale, invScaleAddr,
                    scaleElemNum, validScaleElemNum, scaleLoopNum, vlForT, invMax);
            } else {
                // quant_alg=0: standard floor-log2
                vfComputeMaxExp<bfloat16_t, U>(curNormOut, maxExpAddr, xElemNum, maxExpLoopNum, vlForT, numVRegBlocks);
                vfComputeScale<bfloat16_t, U>(maxExpAddr, (__ubuf__ uint16_t*)curYScale, invScaleAddr,
                    scaleElemNum, validScaleElemNum, scaleLoopNum, vlForT, expLowerBound);
            }

            // Quantize data
            // For FP4: use yUbStride (not numColAlign/2) as the per-row UB offset.
            // vfComputeDataFP4 writes 2*OUT_ELE_NUM_ONE_BLK*dataLoopNum bytes via DIST_PACK4_B32;
            // using numColAlign/2 would cause rows to overlap when numColAlign/2 < 128.
            if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
                __local_mem__ uint8_t* curY = (__local_mem__ uint8_t*)yLocal.GetPhyAddr() + row * yUbStride;
                vfComputeDataFP4<bfloat16_t, U>(curNormOut, invScaleAddr, curY, xElemNum, dataLoopNum, vlForT, numVRegBlocks, roundMode);
            } else {
                __local_mem__ int8_t* curY = (__local_mem__ int8_t*)yLocal.GetPhyAddr() + row * numColAlign;
                vfComputeDataFP8<bfloat16_t, U>(curNormOut, invScaleAddr, curY, xElemNum, dataLoopNum, vlForT, numVRegBlocks);
            }
        }
    }

    __aicore__ inline void CopyOutXOut(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<T> xOutLocal = outQueueXOut.DeQue<T>();
        uint32_t colBytes = static_cast<uint32_t>(numCol * sizeof(T));
        uint32_t colAlignBytes = static_cast<uint32_t>(numColAlign * sizeof(T));
        if (colBytes % BLOCK_SIZE == 0) {
            // len is block-aligned: use multi-row DataCopyPad directly (fast path).
            DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
                colBytes,
                colAlignBytes - colBytes,
                0, 0};
            DataCopyPad(xOutGm[offset], xOutLocal, copyParams);
        } else {
            // len is NOT block-aligned: multi-row DataCopyPad with unaligned blockLen
            // silently corrupts rows beyond the first on Ascend950.
            // Fall back to one-row-at-a-time copies which are always safe.
            for (uint32_t r = 0; r < curRows; r++) {
                uint64_t gmRowOffset = offset + r * numCol;
                uint64_t ubRowOffset = r * numColAlign;
                DataCopyExtParams copyParams{1, colBytes, 0, 0, 0};
                DataCopyPad(xOutGm[gmRowOffset], xOutLocal[ubRowOffset], copyParams);
            }
        }
        outQueueXOut.FreeTensor(xOutLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<uint8_t> yLocal = outQueueY.DeQue<uint8_t>();
        if (isFp4) {
            uint64_t yGmOffset = offset / 2; // FP4 pack: 2 elems per byte
            uint32_t validBytes = static_cast<uint32_t>(numCol / 2);
            uint32_t nominalStride = static_cast<uint32_t>(numColAlign / 2);
            if (yUbStride == static_cast<uint64_t>(nominalStride)) {
                // UB stride equals nominal: safe to use multi-row DataCopyPad.
                DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
                    validBytes,
                    nominalStride - validBytes,
                    0, 0};
                DataCopyPad(yGm[yGmOffset], yLocal, copyParams);
            } else {
                // UB stride > nominal: vfComputeDataFP4 wrote rows at yUbStride spacing.
                // Multi-row DataCopyPad would read wrong UB positions for rows > 0.
                // Fall back to per-row copies using the actual UB stride.
                for (uint32_t r = 0; r < curRows; r++) {
                    uint64_t gmOffset = yGmOffset + r * validBytes;
                    uint64_t ubOffset = r * yUbStride;
                    DataCopyExtParams copyParams{1, validBytes, 0, 0, 0};
                    DataCopyPad(yGm[gmOffset], yLocal[ubOffset], copyParams);
                }
            }
        } else {
            DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
                static_cast<uint32_t>(numCol * sizeof(uint8_t)),
                static_cast<uint32_t>((numColAlign - numCol) * sizeof(uint8_t)),
                0, 0};
            DataCopyPad(yGm[offset], yLocal, copyParams);
        }
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutYScale(uint32_t rowRepeat, uint32_t curRows)
    {
        LocalTensor<uint8_t> mxscaleLocal = outQueueYScale.DeQue<uint8_t>();
        uint64_t scaleUbStride = CeilDiv(scaleNumAlign, static_cast<uint64_t>(BLOCK_SIZE)) * BLOCK_SIZE;
        uint64_t gmBaseOffset = rowRepeat * rowFactor * scaleNumAlign;
        // Use single-row DMA to avoid potential MTE alignment issues with
        // small len (scaleNumAlign < BLOCK_SIZE) in multi-repeat mode.
        for (uint32_t r = 0; r < curRows; r++) {
            uint64_t gmOffset = gmBaseOffset + r * scaleNumAlign;
            uint64_t ubOffset = r * scaleUbStride;
            DataCopyExtParams copyParams{1,
                static_cast<uint32_t>(scaleNumAlign * sizeof(uint8_t)),
                0, 0, 0};
            DataCopyPad(mxscaleGm[gmOffset], mxscaleLocal[ubOffset], copyParams);
        }
        outQueueYScale.FreeTensor(mxscaleLocal);
    }

    TPipe* pPipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX1;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX2;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGamma;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueBeta;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueY;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueYScale;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueXOut;
    TBuf<QuePosition::VECCALC> xFp32Buf;
    TBuf<QuePosition::VECCALC> normOutBuf;
    TBuf<QuePosition::VECCALC> maxExpBuf;
    TBuf<QuePosition::VECCALC> invScaleBuf;
    TBuf<QuePosition::VECCALC> rstdBuf;
    TBuf<QuePosition::VECCALC> binAddBufObj;

    GlobalTensor<T> xGm1;
    GlobalTensor<T> xGm2;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> betaGm;
    GlobalTensor<uint8_t> yGm;
    GlobalTensor<uint8_t> mxscaleGm;
    GlobalTensor<T> xOutGm;

    uint64_t numRow;
    uint64_t numCol;
    uint64_t numColAlign;
    uint64_t blockFactor;
    uint64_t rowFactor;
    uint64_t rowWork;
    uint64_t binAddQuotient;
    uint64_t scaleNum;
    uint64_t scaleNumAlign;
    float epsilon;
    float avgFactor;
    uint64_t isFp4;
    int64_t roundMode;
    uint64_t hasBeta;
    // yUbStride: actual UB bytes per row for the FP4 y output buffer.
    // = max(numColAlign/2, dataLoopNum*2*OUT_ELE_NUM_ONE_BLK) to accommodate the minimum
    // write granularity of DIST_PACK4_B32 (64 bytes per DataCopy call; 2 calls per loop).
    uint64_t yUbStride;
};

} // namespace AddRmsNormDynamicMxQuant

#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_FULL_LOAD_H
