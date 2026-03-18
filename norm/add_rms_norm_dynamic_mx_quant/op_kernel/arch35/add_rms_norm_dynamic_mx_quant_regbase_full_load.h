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
 *        Template: T=input dtype, U=output quant type (fp8 or fp4x2), CeilExp=scale_alg==1
 */
#ifndef ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_FULL_LOAD_H
#define ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_FULL_LOAD_H

#include "add_rms_norm_dynamic_mx_quant_regbase_common.h"

namespace AddRmsNormDynamicMxQuant {
using namespace AscendC;

template <typename T, typename U, bool CeilExp>
class KernelFullLoad {
public:
    using NormT = typename NormOutTypeMap<T>::type;

    __aicore__ inline KernelFullLoad(TPipe* pipe) : pPipe(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
        GM_ADDR y, GM_ADDR mxscale, GM_ADDR xOut, GM_ADDR rstdOut,
        const AddRmsNormDynamicMxQuantFullLoadTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        numColAlign = tiling->numColAlign;
        blockFactor = tiling->blockFactor;
        rowFactor = tiling->rowFactor;
        scaleNum = tiling->scaleNum;
        scaleNumAlign = tiling->scaleNumAlign;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avgFactor;
        isFp4 = tiling->isFp4;
        roundMode = tiling->roundMode;
        hasBeta = tiling->hasBeta;
        hasRstd = tiling->hasRstd;

        rowWork = (GetBlockIdx() < GetBlockNum() - 1) ? blockFactor : numRow - (GetBlockNum() - 1) * blockFactor;

        // Compute yUbStride and scaleUbStride before GM bindings so aligned strides can be used.
        // FP4: vfComputeDataFP4 writes 2 DIST_PACK4_B32 DataCopy calls × 64B per loop = 128B/loop.
        // FP8: vfComputeDataFP8 writes 4 DIST_PACK4_B32 DataCopy calls × 64B per loop = 256B/loop.
        // All strides are multiples of BLOCK_SIZE (32B), satisfying DataCopyPad GM alignment req.
        {
            uint32_t vlForBF16 = VL_SIZE / sizeof(bfloat16_t);  // = 128
            uint16_t dataLoopNumLocal = static_cast<uint16_t>(
                (numCol + vlForBF16 * 2 - 1) / (vlForBF16 * 2));  // ceil(numCol/256)
            uint64_t yBufPerRow;
            if (isFp4) {
                uint64_t fp4WriteStride = static_cast<uint64_t>(dataLoopNumLocal) * 2 * OUT_ELE_NUM_ONE_BLK;
                uint64_t fp4NominalStride = numColAlign / 2;
                yBufPerRow = (fp4WriteStride > fp4NominalStride) ? fp4WriteStride : fp4NominalStride;
            } else {
                // FP8: 4 calls × OUT_ELE_NUM_ONE_BLK bytes/loop; result is 256-byte multiple >= numColAlign
                yBufPerRow = static_cast<uint64_t>(dataLoopNumLocal) * 4 * OUT_ELE_NUM_ONE_BLK;
            }
            yUbStride = yBufPerRow;
        }
        scaleUbStride = CeilDiv(scaleNumAlign, static_cast<uint64_t>(BLOCK_SIZE)) * BLOCK_SIZE;

        // Logical GM bytes per row — must match InferShape output layout (tight-packed).
        // UB uses padded strides (yUbStride, scaleUbStride, numColAlign) for VF alignment,
        // but GM must use logical sizes to avoid overflowing framework-allocated buffers.
        yGmBytesPerRow = isFp4 ? (numCol / 2) : numCol;
        scaleGmBytesPerRow = scaleNumAlign;

        xGm1.SetGlobalBuffer((__gm__ T*)x1 + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma, numCol);
        if (hasBeta) {
            betaGm.SetGlobalBuffer((__gm__ T*)beta, numCol);
        }

        // Output GM tensors use logical (tight-packed) strides matching InferShape.
        // CopyOut functions handle UB-to-GM stride conversion per row.
        yGm.SetGlobalBuffer((__gm__ uint8_t*)y + GetBlockIdx() * blockFactor * yGmBytesPerRow,
            rowWork * yGmBytesPerRow);
        mxscaleGm.SetGlobalBuffer((__gm__ uint8_t*)mxscale + GetBlockIdx() * blockFactor * scaleGmBytesPerRow,
            rowWork * scaleGmBytesPerRow);
        xOutGm.SetGlobalBuffer((__gm__ T*)xOut + GetBlockIdx() * blockFactor * numCol,
            rowWork * numCol);
        if (hasRstd) {
            rstdGm.SetGlobalBuffer((__gm__ float*)rstdOut + GetBlockIdx() * blockFactor, rowWork);
        }

        uint64_t rstdUbSize = CeilDiv(rowFactor, static_cast<uint64_t>(VL_FP32)) * VL_FP32 * sizeof(float);

        pPipe->InitBuffer(inQueueX1, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(inQueueX2, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(inQueueGamma, BUFFER_NUM, numColAlign * sizeof(T));
        if (hasBeta) {
            pPipe->InitBuffer(inQueueBeta, BUFFER_NUM, numColAlign * sizeof(T));
        }
        pPipe->InitBuffer(outQueueY, DOUBLE_BUFFER_NUM, yUbStride * rowFactor);
        pPipe->InitBuffer(outQueueYScale, DOUBLE_BUFFER_NUM, scaleUbStride * rowFactor);
        pPipe->InitBuffer(outQueueXOut, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(xFp32Buf, numColAlign * sizeof(float) * rowFactor);
        // normOut stored as NormT: half when T=half (enables fp32 VF path), bf16 otherwise
        // VF functions (DIST_DINTLV_B16) read vlForT*2 elements per loop from normOut.
        // Buffer must be large enough to avoid read overflow into adjacent buffers.
        {
            uint64_t vlForNormT2 = static_cast<uint64_t>(VL_SIZE) / sizeof(NormT) * 2;
            uint64_t normOutPerRow = (numColAlign < vlForNormT2) ? vlForNormT2 : numColAlign;
            pPipe->InitBuffer(normOutBuf, normOutPerRow * sizeof(NormT) * rowFactor);
        }
        // Allocate rstdBuf BEFORE maxExpBuf/invScaleBuf to isolate it from potential
        // VF function writes that may exceed their nominal buffer boundaries.
        pPipe->InitBuffer(rstdBuf, rstdUbSize);
        // VF quantization functions use POST_MODE_UPDATE DataCopy that writes vlForT elements
        // (= VL_SIZE bytes) per loop iteration. With scaleLoopNum iterations, total write is
        // scaleLoopNum * VL_SIZE bytes. Size both buffers accordingly to prevent overflow
        // when scaleNumAlign > vlForT (i.e., numCol > 4096).
        {
            uint64_t vlForNormT = static_cast<uint64_t>(VL_SIZE) / sizeof(NormT);
            uint64_t scaleLoopNum = CeilDiv(static_cast<uint64_t>(scaleNumAlign), vlForNormT);
            uint64_t vfBufSize = scaleLoopNum * static_cast<uint64_t>(VL_SIZE);
            pPipe->InitBuffer(maxExpBuf, vfBufSize);
            pPipe->InitBuffer(invScaleBuf, vfBufSize);
        }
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
            uint64_t offset = static_cast<uint64_t>(repeat) * rowFactor * numCol; // tight-packed input offset
            uint64_t rowStart = static_cast<uint64_t>(repeat) * rowFactor;        // row index for aligned output
            uint32_t curRows = Min(static_cast<uint64_t>(rowWork - repeat * rowFactor), rowFactor);
            ProcessOneRow(repeat, gammaLocal, betaLocal, curRows, offset, rowStart);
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
        LocalTensor<T> betaLocal, uint32_t curRows, uint64_t offset, uint64_t rowStart)
    {
        // Step 1: CopyIn x1, x2 (input uses tight-packed stride)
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

        // Step 3: CopyOut xOut (residual) using aligned rowStart
        CopyOutXOut(rowStart, curRows);

        // Step 4: SquareReduceSum
        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        CalculateSquareReduceSum(xFp32Local, rstdLocal, curRows);

        // Step 5: CalculateRstd
        CalculateRstd(rstdLocal, curRows);

        // Step 6: RmsNorm -> normOut (NormT: half for fp16 input, bf16 otherwise)
        LocalTensor<NormT> normOutLocal = normOutBuf.Get<NormT>();
        CalculateNormOut(xFp32Local, gammaLocal, betaLocal, normOutLocal, rstdLocal, curRows);

        // Step 7: MX Quantize normOut -> y + mxscale
        LocalTensor<uint8_t> yLocal = outQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mxscaleLocal = outQueueYScale.AllocTensor<uint8_t>();
        MxQuantize(normOutLocal, yLocal, mxscaleLocal, curRows);
        outQueueY.EnQue<uint8_t>(yLocal);
        outQueueYScale.EnQue<uint8_t>(mxscaleLocal);

        // Step 8: CopyOut y and mxscale using aligned rowStart
        CopyOutY(rowStart, curRows);
        CopyOutYScale(rowRepeat, curRows);

        // Step 9: CopyOut rstd (placed at end to ensure VEC stores to rstdBuf are committed;
        // rstdBuf is allocated before maxExpBuf/invScaleBuf to prevent VF overflow corruption)
        if (hasRstd) {
            CopyOutRstd(rstdLocal, rowStart, curRows);
        }
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint32_t curRows)
    {
        // DataCopyExtParams.dstStride is in 32-byte block units (NOT bytes).
        // dstStride=(numColAlign-numCol)*sizeof(T)=16 would be interpreted as 512 bytes of UB gap,
        // causing UB start addresses for odd rows to be non-32B-aligned (912%32=16),
        // which makes cannsim load zeros for those rows.
        //
        // Fix: load per-row with blockLen=numColAlign*sizeof(T) (32B-aligned), dstStride=0.
        // UB destination row r is at x1Local[r*numColAlign] = r*416 bytes (always 32B-aligned).
        // GM source row r is at offset+r*numCol (tight-packed). GM alignment is irrelevant.
        // Each row reads numColAlign elements (208 fp16); the last (numColAlign-numCol)=8 elements
        // are "garbage" (first 8 of the next row in GM, or beyond-end for the last row).
        // These padding elements do not affect computation (sreg=numCol bounds all vector ops).
        LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();
        DataCopyExtParams oneRowParams{1,
            static_cast<uint32_t>(numColAlign * sizeof(T)),  // 416 bytes, 32B-aligned
            0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        for (uint32_t r = 0; r < curRows; r++) {
            uint64_t srcOff = offset + static_cast<uint64_t>(r) * numCol;
            DataCopyPad(x1Local[r * numColAlign], xGm1[srcOff], oneRowParams, padParams);
            DataCopyPad(x2Local[r * numColAlign], xGm2[srcOff], oneRowParams, padParams);
        }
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
        LocalTensor<T>& betaLocal, LocalTensor<NormT>& normOutLocal,
        LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ T* gammaAddr = (__local_mem__ T*)gammaLocal.GetPhyAddr();
        __local_mem__ T* betaAddr = hasBeta ? (__local_mem__ T*)betaLocal.GetPhyAddr() : nullptr;
        __local_mem__ NormT* normOutAddr = (__local_mem__ NormT*)normOutLocal.GetPhyAddr();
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
                    // Cast gamma*x/rms to NormT first (matching torino reference)
                    StoreTensorForDtypeTOut<NormT>(normOutAddr + row * numColAlign, normReg, pregLoop, off);
                    if (hasBeta) {
                        // Reload as NormT, cast back to fp32, add beta, cast to NormT again
                        RegTensor<float> normReloaded;
                        LoadTensorForDtypeTIn<NormT>(normOutAddr + row * numColAlign, normReloaded, pregLoop, off);
                        RegTensor<float> betaReg;
                        LoadTensorForDtypeTIn<T>(betaAddr, betaReg, pregLoop, off);
                        Add(normReloaded, normReloaded, betaReg, pregLoop);
                        StoreTensorForDtypeTOut<NormT>(normOutAddr + row * numColAlign, normReloaded, pregLoop, off);
                    }
                }
                // Zero-fill padding region [numCol, numColAlign) to prevent stale data
                // from affecting FP4 quantization via DIST_PACK4_B32 writes
                if (numCol < numColAlign) {
                    uint32_t padElems = numColAlign - numCol;
                    uint32_t padLoops = (padElems + VL_FP32 - 1) / VL_FP32;
                    RegTensor<float> zeroFp32;
                    Duplicate(zeroFp32, 0.0f);
                    __local_mem__ float* padAddr = (__local_mem__ float*)(normOutAddr + row * numColAlign + numCol);
                    uint32_t padSreg = padElems * sizeof(NormT) / sizeof(float);
                    for (uint16_t pi = 0; pi < padLoops; pi++) {
                        MaskReg padMask = UpdateMask<float>(padSreg);
                        DataCopy(padAddr + pi * VL_FP32, zeroFp32, padMask);
                    }
                }
            }
        }
    }

    __aicore__ inline void MxQuantize(
        LocalTensor<NormT>& normOutLocal, LocalTensor<uint8_t>& yLocal,
        LocalTensor<uint8_t>& mxscaleLocal, uint32_t curRows)
    {
        __local_mem__ NormT* normOutAddr = (__local_mem__ NormT*)normOutLocal.GetPhyAddr();
        __local_mem__ uint8_t* mxscaleAddr = (__local_mem__ uint8_t*)mxscaleLocal.GetPhyAddr();
        __local_mem__ uint16_t* maxExpAddr = (__local_mem__ uint16_t*)maxExpBuf.Get<uint16_t>().GetPhyAddr();
        __local_mem__ uint16_t* invScaleAddr = (__local_mem__ uint16_t*)invScaleBuf.Get<uint16_t>().GetPhyAddr();

        uint32_t vlForT = VL_SIZE / sizeof(NormT);
        uint32_t numVRegBlocks = VL_SIZE / BLOCK_SIZE;

        uint16_t expLowerBound = GetExpLowerBound<U>();

        for (uint32_t row = 0; row < curRows; row++) {
            uint32_t xElemNum = numCol;
            uint32_t scaleElemNum = scaleNumAlign;
            uint32_t validScaleElemNum = scaleNum;

            uint16_t maxExpLoopNum = static_cast<uint16_t>((xElemNum + vlForT * 2 - 1) / (vlForT * 2));
            uint16_t scaleLoopNum = static_cast<uint16_t>((scaleElemNum + vlForT - 1) / vlForT);
            uint16_t dataLoopNum = maxExpLoopNum;

            __local_mem__ NormT* curNormOut = normOutAddr + row * numColAlign;
            __local_mem__ uint8_t* curYScale = mxscaleAddr + row * scaleUbStride;

            if constexpr (CeilExp) {
                // scale_alg=1: ceil exponent (FP8 only)
                float invMax;
                if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                    invMax = FP8_E4M3_INV_MAX;
                } else {
                    invMax = FP8_E5M2_INV_MAX;
                }
                vfComputeMaxExpCeilAlg<NormT, U>(curNormOut, maxExpAddr, xElemNum, maxExpLoopNum, vlForT, numVRegBlocks);
                vfComputeScaleCeilAlg<NormT, U>(maxExpAddr, (__ubuf__ uint16_t*)curYScale, invScaleAddr,
                    scaleElemNum, validScaleElemNum, scaleLoopNum, vlForT, invMax);
            } else {
                // scale_alg=0: standard floor-log2
                vfComputeMaxExp<NormT, U>(curNormOut, maxExpAddr, xElemNum, maxExpLoopNum, vlForT, numVRegBlocks);
                vfComputeScale<NormT, U>(maxExpAddr, (__ubuf__ uint16_t*)curYScale, invScaleAddr,
                    scaleElemNum, validScaleElemNum, scaleLoopNum, vlForT, expLowerBound);
            }

            // Quantize data
            // For FP4: use yUbStride (not numColAlign/2) as the per-row UB offset.
            // vfComputeDataFP4 writes 2*OUT_ELE_NUM_ONE_BLK*dataLoopNum bytes via DIST_PACK4_B32;
            // using numColAlign/2 would cause rows to overlap when numColAlign/2 < 128.
            if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
                __local_mem__ uint8_t* curY = (__local_mem__ uint8_t*)yLocal.GetPhyAddr() + row * yUbStride;
                vfComputeDataFP4<NormT, U>(curNormOut, invScaleAddr, curY, xElemNum, dataLoopNum, vlForT, numVRegBlocks, roundMode);
            } else {
                // Use yUbStride (fp8WriteStride) not numColAlign: vfComputeDataFP8 writes
                // 4*OUT_ELE_NUM_ONE_BLK*dataLoopNum bytes, which may exceed numColAlign.
                __local_mem__ int8_t* curY = (__local_mem__ int8_t*)yLocal.GetPhyAddr() + row * yUbStride;
                vfComputeDataFP8<NormT, U>(curNormOut, invScaleAddr, curY, xElemNum, dataLoopNum, vlForT, numVRegBlocks);
            }
        }
    }

    __aicore__ inline void CopyOutRstd(LocalTensor<float>& rstdLocal, uint64_t rowStart, uint32_t curRows)
    {
        // rstd: one float per row, tightly packed. curRows * sizeof(float) bytes.
        uint32_t rstdBytes = curRows * sizeof(float);
        uint32_t rstdBytesAlign = CeilDiv(rstdBytes, static_cast<uint32_t>(BLOCK_SIZE)) * BLOCK_SIZE;
        DataCopyExtParams copyParams{1, rstdBytesAlign, 0, 0, 0};
        DataCopyPad(rstdGm[rowStart], rstdLocal, copyParams);
    }

    __aicore__ inline void CopyOutXOut(uint64_t rowStart, uint32_t curRows)
    {
        LocalTensor<T> xOutLocal = outQueueXOut.DeQue<T>();
        // Per-row copy: UB uses numColAlign stride, GM uses numCol (logical) stride.
        uint32_t blockLen = static_cast<uint32_t>(numCol * sizeof(T));
        for (uint32_t r = 0; r < curRows; r++) {
            DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
            DataCopyPad(xOutGm[(rowStart + r) * numCol], xOutLocal[r * numColAlign], copyParams);
        }
        outQueueXOut.FreeTensor(xOutLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t rowStart, uint32_t curRows)
    {
        LocalTensor<uint8_t> yLocal = outQueueY.DeQue<uint8_t>();
        // Per-row copy: UB uses yUbStride (padded for VF), GM uses yGmBytesPerRow (logical).
        uint32_t blockLen = static_cast<uint32_t>(yGmBytesPerRow);
        for (uint32_t r = 0; r < curRows; r++) {
            DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
            DataCopyPad(yGm[(rowStart + r) * yGmBytesPerRow], yLocal[r * yUbStride], copyParams);
        }
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutYScale(uint32_t rowRepeat, uint32_t curRows)
    {
        LocalTensor<uint8_t> mxscaleLocal = outQueueYScale.DeQue<uint8_t>();
        // Per-row copy: UB uses scaleUbStride (padded), GM uses scaleGmBytesPerRow (logical).
        uint32_t blockLen = static_cast<uint32_t>(scaleGmBytesPerRow);
        uint64_t gmRowBase = static_cast<uint64_t>(rowRepeat) * rowFactor;
        for (uint32_t r = 0; r < curRows; r++) {
            DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
            DataCopyPad(mxscaleGm[(gmRowBase + r) * scaleGmBytesPerRow],
                mxscaleLocal[r * scaleUbStride], copyParams);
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

    GlobalTensor<T> xGm1;
    GlobalTensor<T> xGm2;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> betaGm;
    GlobalTensor<uint8_t> yGm;
    GlobalTensor<uint8_t> mxscaleGm;
    GlobalTensor<T> xOutGm;
    GlobalTensor<float> rstdGm;

    uint64_t numRow;
    uint64_t numCol;
    uint64_t numColAlign;
    uint64_t blockFactor;
    uint64_t rowFactor;
    uint64_t rowWork;
    uint64_t scaleNum;
    uint64_t scaleNumAlign;
    float epsilon;
    float avgFactor;
    uint64_t isFp4;
    int64_t roundMode;
    uint64_t hasBeta;
    uint64_t hasRstd;
    // yUbStride: actual UB/GM bytes per row for the y output buffer.
    // FP4: max(numColAlign/2, dataLoopNum*2*OUT_ELE_NUM_ONE_BLK) = fp4WriteStride (128B multiple)
    // FP8: dataLoopNum*4*OUT_ELE_NUM_ONE_BLK = fp8WriteStride (256B multiple, >= numColAlign)
    // Both are multiples of BLOCK_SIZE (32B), satisfying DataCopyPad GM alignment requirement.
    uint64_t yUbStride;
    // scaleUbStride: UB bytes per row for the mxscale output buffer (padded for 32B alignment).
    uint64_t scaleUbStride;
    // Logical GM bytes per row (tight-packed, matching InferShape output layout).
    // yGmBytesPerRow: FP4 = numCol/2, FP8 = numCol.
    // scaleGmBytesPerRow: = scaleNumAlign (InferShape pads scale count to even).
    uint64_t yGmBytesPerRow;
    uint64_t scaleGmBytesPerRow;
};

} // namespace AddRmsNormDynamicMxQuant

#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_FULL_LOAD_H
