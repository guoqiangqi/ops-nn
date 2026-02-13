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
 * \file add_rms_norm_mxfp8_quant_regbase_full_load.h
 * \brief Full-load kernel: entire hidden_size fits in UB
 */
#ifndef ADD_RMS_NORM_MXFP8_QUANT_REGBASE_FULL_LOAD_H
#define ADD_RMS_NORM_MXFP8_QUANT_REGBASE_FULL_LOAD_H

#include "add_rms_norm_mxfp8_quant_regbase_common.h"

namespace AddRmsNormMxfp8Quant {
using namespace AscendC;

template <typename T, typename U>
class KernelFullLoad {
public:
    __aicore__ inline KernelFullLoad(TPipe* pipe) : pPipe(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma,
        GM_ADDR y, GM_ADDR yScale, GM_ADDR xOut,
        const AddRmsNormMxfp8QuantFullLoadTilingData* tiling)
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

        rowWork = (GetBlockIdx() < GetBlockNum() - 1) ? blockFactor : numRow - (GetBlockNum() - 1) * blockFactor;

        xGm1.SetGlobalBuffer((__gm__ T*)x1 + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma, numCol);
        yGm.SetGlobalBuffer((__gm__ uint8_t*)y + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);
        yScaleGm.SetGlobalBuffer((__gm__ uint8_t*)yScale + GetBlockIdx() * blockFactor * scaleNumAlign, rowWork * scaleNumAlign);
        xOutGm.SetGlobalBuffer((__gm__ T*)xOut + GetBlockIdx() * blockFactor * numCol, rowWork * numCol);

        uint64_t rstdUbSize = CeilAlign(rowFactor, static_cast<uint64_t>(VL_FP32)) * sizeof(float);
        uint16_t binAddQuotientLoop = (binAddQuotient + VL_FP32 - 1) / VL_FP32;
        uint32_t binAddBufLen = (binAddQuotientLoop + BLK_B32 - 1) / BLK_B32 * BLK_B32 * sizeof(float);

        pPipe->InitBuffer(inQueueX1, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(inQueueX2, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(inQueueGamma, BUFFER_NUM, numColAlign * sizeof(T));
        pPipe->InitBuffer(outQueueY, DOUBLE_BUFFER_NUM, numColAlign * sizeof(uint8_t) * rowFactor);
        pPipe->InitBuffer(outQueueYScale, DOUBLE_BUFFER_NUM,
            CeilAlign(scaleNumAlign * sizeof(uint8_t), static_cast<uint64_t>(BLOCK_SIZE)) * rowFactor);
        pPipe->InitBuffer(outQueueXOut, DOUBLE_BUFFER_NUM, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(xFp32Buf, numColAlign * sizeof(float) * rowFactor);
        pPipe->InitBuffer(normOutBuf, numColAlign * sizeof(T) * rowFactor);
        pPipe->InitBuffer(maxExpBuf, CeilAlign(scaleNumAlign * sizeof(uint16_t), static_cast<uint64_t>(BLOCK_SIZE)));
        pPipe->InitBuffer(invScaleBuf, CeilAlign(scaleNumAlign * sizeof(uint16_t), static_cast<uint64_t>(BLOCK_SIZE)));
        pPipe->InitBuffer(rstdBuf, rstdUbSize);
        pPipe->InitBuffer(binAddBufObj, binAddBufLen);
    }

    __aicore__ inline void Process()
    {
        // Load gamma once
        CopyInGamma();
        LocalTensor<T> gammaLocal = inQueueGamma.DeQue<T>();

        uint32_t repeatTimes = CeilDiv(static_cast<uint32_t>(rowWork), static_cast<uint32_t>(rowFactor));
        for (uint32_t repeat = 0; repeat < repeatTimes; repeat++) {
            uint64_t offset = repeat * rowFactor * numCol;
            uint32_t curRows = Min(static_cast<uint64_t>(rowWork - repeat * rowFactor), rowFactor);
            ProcessOneRow(repeat, gammaLocal, curRows, offset);
        }
        inQueueGamma.FreeTensor(gammaLocal);
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T> gammaLocal = inQueueGamma.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(numCol * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(gammaLocal, gammaGm, copyParams, padParams);
        inQueueGamma.EnQue<T>(gammaLocal);
    }

    __aicore__ inline void ProcessOneRow(uint32_t rowRepeat, LocalTensor<T> gammaLocal, uint32_t curRows, uint64_t offset)
    {
        // Step 1: CopyIn x1, x2
        CopyInX(offset, curRows);

        LocalTensor<T> xLocal1 = inQueueX1.DeQue<T>();
        LocalTensor<T> xLocal2 = inQueueX2.DeQue<T>();
        LocalTensor<T> xOutLocal = outQueueXOut.AllocTensor<T>();
        LocalTensor<float> xFp32Local = xFp32Buf.Get<float>();

        // Step 2: Add x1 + x2, store fp32 intermediate, store T for xOut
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

        // Step 6: RmsNorm -> normOut (T type)
        LocalTensor<T> normOutLocal = normOutBuf.Get<T>();
        CalculateNormOut(xFp32Local, gammaLocal, normOutLocal, rstdLocal, curRows);

        // Step 7: MXFP8 Quantize normOut -> y(fp8) + yScale(e8m0)
        LocalTensor<uint8_t> yLocal = outQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> yScaleLocal = outQueueYScale.AllocTensor<uint8_t>();
        Mxfp8Quantize(normOutLocal, yLocal, yScaleLocal, curRows);
        outQueueY.EnQue<uint8_t>(yLocal);
        outQueueYScale.EnQue<uint8_t>(yScaleLocal);

        // Step 8: CopyOut y and yScale
        CopyOutY(offset, curRows);
        CopyOutYScale(rowRepeat, curRows);
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol * sizeof(T)),
            0,
            static_cast<uint32_t>((numColAlign - numCol) * sizeof(T)),
            0};
        DataCopyPadExtParams<T> padParams;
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
                // Store fp32 intermediate for ReduceSum and RmsNorm
                DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + off, xSumReg, pregLoop);
                // Store T for xOut CopyOut
                StoreTensorForDtypeTOut<T>(xOutInUb, xSumReg, pregLoop, off);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<float>& xFp32Local, LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        __local_mem__ float* fp32Addr = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();

        // Simple path for small column counts where binary-add reduction fails
        // (when numColAlign < 4 * V_LENGTH, all binary-add loop counts become 0)
        if (numColAlign < static_cast<uint64_t>(4 * V_LENGTH)) {
            uint32_t colCount = static_cast<uint32_t>(numCol);
            uint16_t loopCols = static_cast<uint16_t>((colCount + VL_FP32 - 1) / VL_FP32);

            for (uint32_t row = 0; row < curRows; row++) {
                __local_mem__ float* rowAddr = fp32Addr + row * numColAlign;
                __VEC_SCOPE__
                {
                    RegTensor<float> dataReg, vPartial, vAccum;
                    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
                    uint32_t sreg = colCount;
                    MaskReg pregLoop;

                    // First VReg
                    pregLoop = UpdateMask<float>(sreg);
                    DataCopy(dataReg, rowAddr);
                    Mul(dataReg, dataReg, dataReg, pregLoop);
                    ReduceSum(vAccum, dataReg, pregLoop);

                    // Remaining VRegs (if numCol > VL_FP32)
                    for (uint16_t i = 1; i < loopCols; i++) {
                        pregLoop = UpdateMask<float>(sreg);
                        DataCopy(dataReg, rowAddr + i * VL_FP32);
                        Mul(dataReg, dataReg, dataReg, pregLoop);
                        ReduceSum(vPartial, dataReg, pregLoop);
                        Add(vAccum, vAccum, vPartial, pregMerge);
                    }

                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + row, vAccum, pregMerge);
                }
            }
            return;
        }

        // Binary-add reduction for large column counts (numColAlign >= 4 * V_LENGTH)
        __local_mem__ float* binAddAddr = (__local_mem__ float*)binAddBufObj.Get<float>().GetPhyAddr();

        uint32_t count = numColAlign;
        uint32_t remainTile = count - binAddQuotient;
        uint16_t remainRepeats = remainTile / (2 * V_LENGTH);
        uint32_t masterTile = binAddQuotient - remainTile;
        uint16_t masterRepeats = masterTile / (2 * V_LENGTH);
        uint32_t mergeTile = binAddQuotient / (2 * V_LENGTH);
        uint16_t mergeRepeats = mergeTile / (2 * V_LENGTH);
        uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;

        for (uint32_t row = 0; row < curRows; row++) {
            __local_mem__ float* mainAddr = fp32Addr + row * numColAlign;
            __local_mem__ float* tailAddr = mainAddr + binAddQuotient;
            __local_mem__ float* masterAddr2 = mainAddr + remainTile;

            __VEC_SCOPE__
            {
                RegTensor<float> mainA, mainB, tailA, tailB, vMean;
                MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
                MaskReg pregLoop;

                uint32_t remainSreg = remainTile;
                uint32_t masterSreg = masterTile;
                uint32_t mergeSreg = mergeTile;
                uint32_t meanSreg = meanTile;

                // Phase 1: fold tail into main, square, reduce
                for (uint16_t i = 0; i < remainRepeats; ++i) {
                    pregLoop = UpdateMask<float>(remainSreg);
                    uint16_t off1 = (i * 2 + 0) * V_LENGTH;
                    uint16_t off2 = (i * 2 + 1) * V_LENGTH;
                    DataCopy(mainA, mainAddr + off1);
                    DataCopy(mainB, mainAddr + off2);
                    DataCopy(tailA, tailAddr + off1);
                    DataCopy(tailB, tailAddr + off2);
                    Mul(mainA, mainA, mainA, pregLoop);
                    Mul(mainB, mainB, mainB, pregLoop);
                    Mul(tailA, tailA, tailA, pregLoop);
                    Mul(tailB, tailB, tailB, pregLoop);
                    Add(mainA, mainA, tailA, pregLoop);
                    Add(mainB, mainB, tailB, pregLoop);
                    Add(mainA, mainA, mainB, pregLoop);
                    ReduceSum(vMean, mainA, pregLoop);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(binAddAddr + i, vMean, pregMerge);
                }
                for (uint16_t i = 0; i < masterRepeats; ++i) {
                    pregLoop = UpdateMask<float>(masterSreg);
                    uint16_t off1 = (i * 2 + 0) * V_LENGTH;
                    uint16_t off2 = (i * 2 + 1) * V_LENGTH;
                    DataCopy(mainA, masterAddr2 + off1);
                    DataCopy(mainB, masterAddr2 + off2);
                    Mul(mainA, mainA, mainA, pregLoop);
                    Mul(mainB, mainB, mainB, pregLoop);
                    Add(mainA, mainA, mainB, pregLoop);
                    ReduceSum(vMean, mainA, pregLoop);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(binAddAddr + remainRepeats + i, vMean, pregMerge);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                for (uint16_t i = 0; i < mergeRepeats; ++i) {
                    pregLoop = UpdateMask<float>(mergeSreg);
                    DataCopy(mainA, binAddAddr + (i * 2 + 0) * V_LENGTH);
                    DataCopy(mainB, binAddAddr + (i * 2 + 1) * V_LENGTH);
                    Add(mainA, mainA, mainB, pregLoop);
                    ReduceSum(vMean, mainA, pregLoop);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(binAddAddr + i, vMean, pregMerge);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                {
                    pregLoop = UpdateMask<float>(meanSreg);
                    DataCopy(mainA, binAddAddr + 0);
                    ReduceSum(vMean, mainA, pregLoop);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + row, vMean, pregMerge);
                }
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

                // var = sum_sq * avgFactor + epsilon
                DataCopy(var, rstdAddr + i * VL_FP32);
                Muls(var, var, avgFactor, pregLoop);
                Adds(var, var, epsilon, pregLoop);
                Maxs(var, var, SCALAR0, pregLoop);

                // Initial approximation: r = 1/var, y = sqrt(r)
                Div(r, one, var, pregLoop);
                Sqrt(y, r, pregLoop);

                // Newton refinement step 1: y = y * (1.5 - 0.5 * var * y * y)
                Muls(t, var, SCALAR1, pregLoop);
                Mul(t, t, y, pregLoop);
                Mula(t1, t, y, pregLoop);
                Mul(rstd, y, t1, pregLoop);

                // Newton refinement step 2 (Kahan's correction)
                Muls(t3, var, -1.0f, pregLoop);
                Mula(s, t3, r, pregLoop);
                Muls(t4, rstd, -1.0f, pregLoop);
                Mula(r, t4, rstd, pregLoop);
                Mula(s, var, r, pregLoop);
                Mul(s, s, rstd, pregLoop);
                Mula(rstd, s, scalar1, pregLoop);

                // Handle special cases: var == inf -> rstd = 0, var == 0 -> rstd = inf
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
        LocalTensor<T>& normOutLocal, LocalTensor<float>& rstdLocal, uint32_t curRows)
    {
        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ T* gammaAddr = (__local_mem__ T*)gammaLocal.GetPhyAddr();
        __local_mem__ T* normOutAddr = (__local_mem__ T*)normOutLocal.GetPhyAddr();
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
                    StoreTensorForDtypeTOut<T>(normOutAddr + row * numColAlign, normReg, pregLoop, off);
                }
            }
        }
    }

    __aicore__ inline void Mxfp8Quantize(
        LocalTensor<T>& normOutLocal, LocalTensor<uint8_t>& yLocal,
        LocalTensor<uint8_t>& yScaleLocal, uint32_t curRows)
    {
        __local_mem__ T* normOutAddr = (__local_mem__ T*)normOutLocal.GetPhyAddr();
        __local_mem__ int8_t* yAddr = (__local_mem__ int8_t*)yLocal.GetPhyAddr();
        __local_mem__ uint8_t* yScaleAddr = (__local_mem__ uint8_t*)yScaleLocal.GetPhyAddr();
        __local_mem__ uint16_t* maxExpAddr = (__local_mem__ uint16_t*)maxExpBuf.Get<uint16_t>().GetPhyAddr();
        __local_mem__ uint16_t* invScaleAddr = (__local_mem__ uint16_t*)invScaleBuf.Get<uint16_t>().GetPhyAddr();

        uint32_t vlForT = VL_SIZE / sizeof(T);
        uint32_t numVRegBlocks = VL_SIZE / BLOCK_SIZE;

        // Determine expLowerBound based on target FP8 type U
        uint16_t expLowerBound;
        if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
            expLowerBound = LOWER_BOUND_OF_MAX_EXP_FOR_E4M3;
        } else {
            expLowerBound = LOWER_BOUND_OF_MAX_EXP_FOR_E5M2;
        }

        for (uint32_t row = 0; row < curRows; row++) {
            uint32_t xElemNum = numCol;
            uint32_t scaleElemNum = scaleNumAlign;
            uint32_t validScaleElemNum = scaleNum;

            // VF loop counts
            uint16_t maxExpLoopNum = static_cast<uint16_t>((xElemNum + vlForT * 2 - 1) / (vlForT * 2));
            uint16_t scaleLoopNum = static_cast<uint16_t>((scaleElemNum + vlForT - 1) / vlForT);
            uint16_t dataLoopNum = maxExpLoopNum;

            __local_mem__ T* curNormOut = normOutAddr + row * numColAlign;
            __local_mem__ int8_t* curY = yAddr + row * numColAlign;
            __local_mem__ uint8_t* curYScale = yScaleAddr + row * scaleNumAlign;

            // Step 1: compute maxExp
            vfComputeMaxExp<T, U>(curNormOut, maxExpAddr, xElemNum, maxExpLoopNum, vlForT, numVRegBlocks);

            // Step 2: compute scale and invScale
            vfComputeScale<T, U>(maxExpAddr, (__ubuf__ uint16_t*)curYScale, invScaleAddr,
                scaleElemNum, validScaleElemNum, scaleLoopNum, vlForT, expLowerBound);

            // Step 3: quantize data
            vfComputeData<T, U>(curNormOut, invScaleAddr, curY, xElemNum, dataLoopNum, vlForT, numVRegBlocks);
        }
    }

    __aicore__ inline void CopyOutXOut(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<T> xOutLocal = outQueueXOut.DeQue<T>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol * sizeof(T)),
            static_cast<uint32_t>((numColAlign - numCol) * sizeof(T)),
            0, 0};
        DataCopyPad(xOutGm[offset], xOutLocal, copyParams);
        outQueueXOut.FreeTensor(xOutLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t offset, uint32_t curRows)
    {
        LocalTensor<uint8_t> yLocal = outQueueY.DeQue<uint8_t>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol * sizeof(uint8_t)),
            static_cast<uint32_t>((numColAlign - numCol) * sizeof(uint8_t)),
            0, 0};
        DataCopyPad(yGm[offset], yLocal, copyParams);
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutYScale(uint32_t rowRepeat, uint32_t curRows)
    {
        LocalTensor<uint8_t> yScaleLocal = outQueueYScale.DeQue<uint8_t>();
        uint64_t gmOffset = rowRepeat * rowFactor * scaleNumAlign;
        DataCopyExtParams copyParams{static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(scaleNumAlign * sizeof(uint8_t)),
            0, 0, 0};
        DataCopyPad(yScaleGm[gmOffset], yScaleLocal, copyParams);
        outQueueYScale.FreeTensor(yScaleLocal);
    }

    TPipe* pPipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX1;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX2;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGamma;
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
    GlobalTensor<uint8_t> yGm;
    GlobalTensor<uint8_t> yScaleGm;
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
};

} // namespace AddRmsNormMxfp8Quant

#endif // ADD_RMS_NORM_MXFP8_QUANT_REGBASE_FULL_LOAD_H
