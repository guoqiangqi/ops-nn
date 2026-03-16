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
 * \file add_rms_norm_dynamic_mx_quant_regbase_recompute.h
 * \brief Recompute kernel: hidden_size exceeds UB, two-pass approach
 *        Template: T=input dtype, U=output quant type (fp8/fp4x2), CeilExp=quant_alg==1
 *
 * Pass 1: For each row, iterate across column tiles, compute x1+x2, square-reduce to get sum(sq).
 *         Accumulate tile sums via inter-tile binary-add cache. Store final sum into rstdBuf.
 * CalculateRstd: Convert sum(sq) to rstd for all rows via Newton-Raphson in VEC_SCOPE.
 * Pass 2: For each row, reload x1+x2 tiles, write xOut, apply RmsNorm * gamma, MX quantize, copy out.
 */
#ifndef ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_RECOMPUTE_H
#define ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_RECOMPUTE_H

#include "add_rms_norm_dynamic_mx_quant_regbase_common.h"

namespace AddRmsNormDynamicMxQuant {
using namespace AscendC;

// Number of float elements stored per inter-tile cache entry (aligned to block size)
constexpr static uint32_t AR_RECOMPUTE_SUM_LEN = BLOCK_SIZE / sizeof(float);

template <typename T, typename U, bool CeilExp>
class KernelRecompute {
public:
    using NormT = typename NormOutTypeMap<T>::type;

    __aicore__ inline KernelRecompute(TPipe* pipe) : pPipe(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
        GM_ADDR y, GM_ADDR mxscale, GM_ADDR xOut, GM_ADDR rstdOut,
        const AddRmsNormDynamicMxQuantRecomputeTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numM = tiling->numM;
        numN = tiling->numN;
        baseM = tiling->baseM;
        baseN = tiling->baseN;
        mPerCore = tiling->mPerCore;
        mLastCore = tiling->mLastCore;
        nUbLoops = tiling->nUbLoops;
        binAddQuotient = tiling->binAddQuotient;
        powerSplit = tiling->powerSplit;
        mainFoldCount = tiling->mainFoldCount;
        foldTail = tiling->foldTail;
        scaleNum = tiling->scaleNum;
        scaleNumAlign = tiling->scaleNumAlign;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avgFactor;
        isFp4 = tiling->isFp4;
        roundMode = tiling->roundMode;
        hasBeta = tiling->hasBeta;
        hasRstd = tiling->hasRstd;

        uint64_t coreRows = (GetBlockIdx() < GetBlockNum() - 1) ? mPerCore : mLastCore;
        coreRowCount = coreRows;

        // resultCacheID for inter-tile binary-add accumulation (pre-computed on host)
        resultCacheID = static_cast<uint32_t>(tiling->powerSplitLog2);

        uint64_t baseNBytes = baseN * sizeof(T);
        uint64_t baseNAlignBytes = CeilAlign(baseNBytes, static_cast<uint64_t>(BLOCK_SIZE));
        baseNAlign = baseNAlignBytes / sizeof(T);

        uint64_t baseScaleNum = CeilDiv(baseN, static_cast<uint64_t>(MX_BLOCK_SIZE));
        baseScaleAlign = CeilAlign(baseScaleNum, static_cast<uint64_t>(2));

        xGm1.SetGlobalBuffer((__gm__ T*)x1 + GetBlockIdx() * mPerCore * numN, coreRows * numN);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + GetBlockIdx() * mPerCore * numN, coreRows * numN);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma, numN);
        if (hasBeta) {
            betaGm.SetGlobalBuffer((__gm__ T*)beta, numN);
        }

        if (isFp4) {
            // FP4: y stores numN/2 bytes per row
            yGm.SetGlobalBuffer((__gm__ uint8_t*)y + GetBlockIdx() * mPerCore * (numN / 2),
                coreRows * (numN / 2));
        } else {
            yGm.SetGlobalBuffer((__gm__ uint8_t*)y + GetBlockIdx() * mPerCore * numN,
                coreRows * numN);
        }
        mxscaleGm.SetGlobalBuffer((__gm__ uint8_t*)mxscale + GetBlockIdx() * mPerCore * scaleNumAlign,
            coreRows * scaleNumAlign);
        xOutGm.SetGlobalBuffer((__gm__ T*)xOut + GetBlockIdx() * mPerCore * numN, coreRows * numN);
        if (hasRstd) {
            rstdGm.SetGlobalBuffer((__gm__ float*)rstdOut + GetBlockIdx() * mPerCore, coreRows);
        }

        // Init buffers for tile processing.
        // For FP4: vfComputeDataFP4 writes dataLoopNum*2*OUT_ELE_NUM_ONE_BLK bytes per call via DIST_PACK4_B32
        // (minimum 2*64=128 bytes when dataLoopNum=1). When baseNAlign/2 < 128 (e.g., baseN=64 -> 32 bytes),
        // the actual write exceeds the nominal buffer size, causing UB overflow.
        // normOut stored as NormT: half when T=half (enables fp32 VF path), bf16 otherwise
        uint64_t yBufPerTile;
        if (isFp4) {
            uint32_t vlForBF16_r = VL_SIZE / sizeof(bfloat16_t);
            uint16_t dataLoopNum_r = static_cast<uint16_t>((baseN + vlForBF16_r * 2 - 1) / (vlForBF16_r * 2));
            uint64_t fp4WriteStride_r = static_cast<uint64_t>(dataLoopNum_r) * 2 * OUT_ELE_NUM_ONE_BLK;
            uint64_t fp4NominalStride_r = baseNAlign / 2;
            yBufPerTile = (fp4WriteStride_r > fp4NominalStride_r) ? fp4WriteStride_r : fp4NominalStride_r;
        } else {
            yBufPerTile = baseNAlign;
        }
        pPipe->InitBuffer(inQueueX1, DOUBLE_BUFFER_NUM, baseNAlign * sizeof(T));
        pPipe->InitBuffer(inQueueX2, DOUBLE_BUFFER_NUM, baseNAlign * sizeof(T));
        pPipe->InitBuffer(inQueueGamma, DOUBLE_BUFFER_NUM, baseNAlign * sizeof(T));
        if (hasBeta) {
            pPipe->InitBuffer(inQueueBeta, DOUBLE_BUFFER_NUM, baseNAlign * sizeof(T));
        }
        pPipe->InitBuffer(outQueueY, DOUBLE_BUFFER_NUM, yBufPerTile);
        pPipe->InitBuffer(outQueueYScale, DOUBLE_BUFFER_NUM,
            CeilAlign(baseScaleAlign * sizeof(uint8_t), static_cast<uint64_t>(BLOCK_SIZE)));
        pPipe->InitBuffer(outQueueXOut, DOUBLE_BUFFER_NUM, baseNAlign * sizeof(T));
        pPipe->InitBuffer(xFp32Buf, baseNAlign * sizeof(float));
        // normOut stored as NormT: half when T=half (enables fp32 VF path), bf16 otherwise
        // VF functions (DIST_DINTLV_B16) read vlForT*2 elements per loop from normOut.
        // Buffer must be large enough to avoid read overflow into adjacent buffers.
        {
            uint64_t vlForNormT2 = static_cast<uint64_t>(VL_SIZE) / sizeof(NormT) * 2;
            uint64_t normOutSize = (baseNAlign < vlForNormT2) ? vlForNormT2 : baseNAlign;
            pPipe->InitBuffer(normOutBuf, normOutSize * sizeof(NormT));
        }
        // Allocate rstdBuf BEFORE maxExpBuf/invScaleBuf to isolate it from potential
        // VF function writes that may exceed their nominal buffer boundaries.
        pPipe->InitBuffer(rstdBuf,
            CeilAlign(static_cast<uint64_t>(baseM * sizeof(float)), static_cast<uint64_t>(BLOCK_SIZE)));
        // VF quantization functions use POST_MODE_UPDATE DataCopy that writes vlForT elements
        // (= VL_SIZE bytes) per loop iteration. With scaleLoopNum iterations, total write is
        // scaleLoopNum * VL_SIZE bytes. Size both buffers accordingly to prevent overflow
        // when baseScaleAlign > vlForT (i.e., baseN > 4096).
        {
            uint64_t vlForNormT = static_cast<uint64_t>(VL_SIZE) / sizeof(NormT);
            uint64_t scaleLoopNum = CeilDiv(static_cast<uint64_t>(baseScaleAlign), vlForNormT);
            uint64_t vfBufSize = scaleLoopNum * static_cast<uint64_t>(VL_SIZE);
            pPipe->InitBuffer(maxExpBuf, vfBufSize);
            pPipe->InitBuffer(invScaleBuf, vfBufSize);
        }

        // Inter-tile binary-add cache buffer: (resultCacheID + 1) entries * AR_RECOMPUTE_SUM_LEN floats
        pPipe->InitBuffer(cacheBuf,
            CeilAlign(static_cast<uint64_t>((resultCacheID + 1) * sizeof(float)) * AR_RECOMPUTE_SUM_LEN,
                static_cast<uint64_t>(BLOCK_SIZE)));

        // binAdd work buffer for intra-tile binary-add reduction
        uint16_t binAddLoop = (binAddQuotient + VL_FP32 - 1) / VL_FP32;
        uint32_t binAddBufLen = CeilAlign(static_cast<uint64_t>((binAddLoop + BLK_B32 - 1) / BLK_B32 * BLK_B32 * sizeof(float)),
            static_cast<uint64_t>(BLOCK_SIZE));
        // Ensure minimum size for two VL_FP32 vectors
        uint32_t minBinAddLen = CeilAlign(static_cast<uint64_t>(VL_FP32 * 2 * sizeof(float)), static_cast<uint64_t>(BLOCK_SIZE));
        if (binAddBufLen < minBinAddLen) {
            binAddBufLen = minBinAddLen;
        }
        pPipe->InitBuffer(binAddBufObj, binAddBufLen);

        // Fold buffer for inter-tile folding (x1_fold, x2_fold loading)
        pPipe->InitBuffer(inQueueX1Fold, DOUBLE_BUFFER_NUM, baseNAlign * sizeof(T));
        pPipe->InitBuffer(inQueueX2Fold, DOUBLE_BUFFER_NUM, baseNAlign * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        uint32_t mBatchCount = CeilDiv(static_cast<uint32_t>(coreRowCount), static_cast<uint32_t>(baseM));

        for (uint32_t batch = 0; batch < mBatchCount; batch++) {
            uint32_t curM = (batch == mBatchCount - 1) ?
                static_cast<uint32_t>(coreRowCount - (mBatchCount - 1) * baseM) :
                static_cast<uint32_t>(baseM);

            LocalTensor<float> rstdLocal = rstdBuf.Get<float>();

            // Pass 1: Compute sum(add_out^2) for each row
            for (uint32_t row = 0; row < curM; row++) {
                uint64_t gmRowOffset = (batch * baseM + row) * numN;
                ComputeOneLineSquareSum(rstdLocal, gmRowOffset, row);
            }

            // CalculateRstd: Convert sum_sq to rstd for all rows in this batch
            CalculateRstd(rstdLocal, curM);

            // CopyOut rstd (optional)
            if (hasRstd) {
                uint64_t rstdGmOffset = static_cast<uint64_t>(batch) * baseM;
                CopyOutRstd(rstdLocal, rstdGmOffset, curM);
            }

            // Pass 2: Recompute add, apply RmsNorm + MX quant, copy out
            for (uint32_t row = 0; row < curM; row++) {
                uint64_t gmRowOffset = (batch * baseM + row) * numN;
                uint64_t scaleGmOffset = (batch * baseM + row) * scaleNumAlign;
                ComputeNormAndQuantRow(rstdLocal, gmRowOffset, scaleGmOffset, row);
            }
        }
    }

private:
    __aicore__ inline void CopyOutRstd(LocalTensor<float>& rstdLocal, uint64_t gmOffset, uint32_t curRows)
    {
        uint32_t rstdBytes = curRows * sizeof(float);
        uint32_t rstdBytesAlign = CeilDiv(rstdBytes, static_cast<uint32_t>(BLOCK_SIZE)) * BLOCK_SIZE;
        DataCopyExtParams copyParams{1, rstdBytesAlign, 0, 0, 0};
        DataCopyPad(rstdGm[gmOffset], rstdLocal, copyParams);
    }

    // ===================== Pass 1: Square-sum accumulation =====================

    __aicore__ inline void ComputeOneLineSquareSum(
        LocalTensor<float>& rstdLocal, uint64_t gmRowOffset, uint32_t rowIndex)
    {
        LocalTensor<float> cacheLocal = cacheBuf.Get<float>();
        LocalTensor<float> xFp32Local = xFp32Buf.Get<float>();

        // Inter-tile binary-add: process powerSplit tiles with folding
        for (uint64_t r = 0; r < static_cast<uint64_t>(powerSplit); ++r) {
            uint64_t colOffset1 = r * baseN;
            uint64_t colOffset2 = (r + powerSplit) * baseN;

            // Load x1, x2 for tile r
            CopyInXTile(gmRowOffset + colOffset1, baseN);

            LocalTensor<T> x1Local = inQueueX1.DeQue<T>();
            LocalTensor<T> x2Local = inQueueX2.DeQue<T>();

            if (r < static_cast<uint64_t>(mainFoldCount)) {
                // Load fold tile (tile r + powerSplit)
                CopyInXFoldTile(gmRowOffset + colOffset2, baseN);
                LocalTensor<T> x1FoldLocal = inQueueX1Fold.DeQue<T>();
                LocalTensor<T> x2FoldLocal = inQueueX2Fold.DeQue<T>();

                // Compute (x1+x2)^2 + (x1_fold+x2_fold)^2 -> xFp32Local
                FoldAddAndSquare(x1Local, x2Local, x1FoldLocal, x2FoldLocal, xFp32Local, baseN, baseN);

                inQueueX1Fold.FreeTensor(x1FoldLocal);
                inQueueX2Fold.FreeTensor(x2FoldLocal);
            } else if (r == static_cast<uint64_t>(mainFoldCount) && foldTail > 0) {
                // Load partial fold tile
                CopyInXFoldTile(gmRowOffset + colOffset2, static_cast<uint64_t>(foldTail));
                LocalTensor<T> x1FoldLocal = inQueueX1Fold.DeQue<T>();
                LocalTensor<T> x2FoldLocal = inQueueX2Fold.DeQue<T>();

                FoldAddAndSquare(x1Local, x2Local, x1FoldLocal, x2FoldLocal, xFp32Local,
                    static_cast<uint64_t>(foldTail), baseN);

                inQueueX1Fold.FreeTensor(x1FoldLocal);
                inQueueX2Fold.FreeTensor(x2FoldLocal);
            } else {
                // No fold partner, just compute (x1+x2)^2
                AddAndSquare(x1Local, x2Local, xFp32Local, baseN);
            }

            inQueueX1.FreeTensor(x1Local);
            inQueueX2.FreeTensor(x2Local);

            // Intra-tile binary-add reduction: reduce xFp32Local to a single scalar
            CalculateSquareReduceSum(xFp32Local, xFp32Local, static_cast<uint32_t>(baseN));

            // Update inter-tile cache with accumulated result
            uint32_t cacheId = GetCacheId(static_cast<uint32_t>(r));
            UpdateCache(cacheLocal, xFp32Local, cacheId, AR_RECOMPUTE_SUM_LEN);
        }

        // Copy final accumulated result from cache to rstdLocal[rowIndex]
        __local_mem__ float* dstPtr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* cachePtr =
            (__local_mem__ float*)cacheLocal.GetPhyAddr() + resultCacheID * AR_RECOMPUTE_SUM_LEN;
        __VEC_SCOPE__
        {
            RegTensor<float> a;
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            DataCopy<float, LoadDist::DIST_NORM>(a, cachePtr);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + rowIndex, a, pregOne);
        }
    }

    __aicore__ inline uint32_t GetCacheId(uint32_t r)
    {
        // Binary-tree cache ID: count trailing zeros in (r+1)
        uint32_t id = 0;
        uint32_t val = r + 1;
        while ((val & 1) == 0) {
            id++;
            val >>= 1;
        }
        return id;
    }

    __aicore__ inline void UpdateCache(
        LocalTensor<float>& cacheLocal, LocalTensor<float>& srcLocal,
        uint32_t cacheId, uint32_t stride)
    {
        __local_mem__ float* dst = (__local_mem__ float*)cacheLocal.GetPhyAddr();
        __local_mem__ float* cache = (__local_mem__ float*)cacheLocal.GetPhyAddr() + cacheId * stride;
        __local_mem__ float* src = (__local_mem__ float*)srcLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> aReg, bReg;
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            DataCopy(aReg, src);
            uint16_t cacheIdU16 = static_cast<uint16_t>(cacheId);
            for (uint16_t j = 0; j < cacheIdU16; ++j) {
                DataCopy(bReg, dst + j * stride);
                Add(aReg, aReg, bReg, pregOne);
            }
            DataCopy(cache, aReg, pregOne);
        }
    }

    // Compute (x1+x2)^2 and store fp32 result. No fold partner.
    __aicore__ inline void AddAndSquare(
        LocalTensor<T>& x1Local, LocalTensor<T>& x2Local,
        LocalTensor<float>& fp32Local, uint64_t tileCols)
    {
        __local_mem__ T* x1Addr = (__local_mem__ T*)x1Local.GetPhyAddr();
        __local_mem__ T* x2Addr = (__local_mem__ T*)x2Local.GetPhyAddr();
        __local_mem__ float* fp32Addr = (__local_mem__ float*)fp32Local.GetPhyAddr();

        uint32_t elemCount = static_cast<uint32_t>(tileCols);
        uint16_t loopCount = (elemCount + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, addReg;
            MaskReg pregLoop;
            uint32_t sreg = elemCount;

            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t off = i * VL_FP32;
                pregLoop = UpdateMask<float>(sreg);
                LoadTensorForDtypeTIn<T>(x1Addr, x1Reg, pregLoop, off);
                LoadTensorForDtypeTIn<T>(x2Addr, x2Reg, pregLoop, off);
                Add(addReg, x1Reg, x2Reg, pregLoop);
                Mul(addReg, addReg, addReg, pregLoop);
                DataCopy<float, StoreDist::DIST_NORM_B32>(fp32Addr + off, addReg, pregLoop);
            }
        }
    }

    // Compute (x1+x2)^2 + (x1_fold+x2_fold)^2 and store fp32 result.
    __aicore__ inline void FoldAddAndSquare(
        LocalTensor<T>& x1Local, LocalTensor<T>& x2Local,
        LocalTensor<T>& x1FoldLocal, LocalTensor<T>& x2FoldLocal,
        LocalTensor<float>& fp32Local, uint64_t tailCols, uint64_t mainCols)
    {
        __local_mem__ T* x1Addr = (__local_mem__ T*)x1Local.GetPhyAddr();
        __local_mem__ T* x2Addr = (__local_mem__ T*)x2Local.GetPhyAddr();
        __local_mem__ T* x1FoldAddr = (__local_mem__ T*)x1FoldLocal.GetPhyAddr();
        __local_mem__ T* x2FoldAddr = (__local_mem__ T*)x2FoldLocal.GetPhyAddr();
        __local_mem__ float* fp32Addr = (__local_mem__ float*)fp32Local.GetPhyAddr();

        uint32_t mainCount = static_cast<uint32_t>(mainCols);
        uint32_t tailCount = static_cast<uint32_t>(tailCols);
        uint16_t tailLoops = (tailCount + VL_FP32 - 1) / VL_FP32;
        uint16_t mainLoops = (mainCount + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, addReg, sqReg;
            RegTensor<float> x1FoldReg, x2FoldReg, addFoldReg, sqFoldReg, sumReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;
            uint32_t sregTail = tailCount;

            // Fold region: both main and fold contribute
            for (uint16_t i = 0; i < tailLoops; ++i) {
                pregLoop = UpdateMask<float>(sregTail);
                uint32_t off = i * VL_FP32;
                LoadTensorForDtypeTIn<T>(x1Addr, x1Reg, pregFull, off);
                LoadTensorForDtypeTIn<T>(x2Addr, x2Reg, pregFull, off);
                Add(addReg, x1Reg, x2Reg, pregFull);
                Mul(sqReg, addReg, addReg, pregFull);

                LoadTensorForDtypeTIn<T>(x1FoldAddr, x1FoldReg, pregLoop, off);
                LoadTensorForDtypeTIn<T>(x2FoldAddr, x2FoldReg, pregLoop, off);
                Add(addFoldReg, x1FoldReg, x2FoldReg, pregLoop);
                Mul(sqFoldReg, addFoldReg, addFoldReg, pregLoop);
                Add(sumReg, sqReg, sqFoldReg, pregLoop);
                Select(sumReg, sumReg, sqReg, pregLoop);
                DataCopy<float, StoreDist::DIST_NORM_B32>(fp32Addr + off, sumReg, pregFull);
            }

            // Remaining main-only region (no fold partner)
            for (uint16_t i = tailLoops; i < mainLoops; ++i) {
                uint32_t off = i * VL_FP32;
                LoadTensorForDtypeTIn<T>(x1Addr, x1Reg, pregFull, off);
                LoadTensorForDtypeTIn<T>(x2Addr, x2Reg, pregFull, off);
                Add(addReg, x1Reg, x2Reg, pregFull);
                Mul(sqReg, addReg, addReg, pregFull);
                DataCopy<float, StoreDist::DIST_NORM_B32>(fp32Addr + off, sqReg, pregFull);
            }
        }
    }

    // Intra-tile binary-add reduction
    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<float>& xFp32Local, LocalTensor<float>& xReduceLocal, uint32_t reduceNum)
    {
        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ float* xReduceAddr = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        __local_mem__ float* tmpUb = (__local_mem__ float*)binAddBufObj.Get<float>().GetPhyAddr();

        if (reduceNum <= VL_FP32) {
            // Simple single-VL reduction
            __VEC_SCOPE__
            {
                RegTensor<float> x, vMean;
                MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
                uint32_t sreg = reduceNum;
                MaskReg pregLoop = UpdateMask<float>(sreg);
                DataCopy(x, xFp32Addr);
                ReduceSum(vMean, x, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceAddr, vMean, pregOne);
            }
        } else if (reduceNum <= VL_FP32 * 2) {
            // Two-VL reduction
            uint32_t tailLen = reduceNum - VL_FP32;
            __VEC_SCOPE__
            {
                RegTensor<float> x, xFold, sumReg, vMean;
                MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
                MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
                MaskReg pregTail = UpdateMask<float>(tailLen);

                DataCopy(x, xFp32Addr);
                DataCopy(xFold, xFp32Addr + VL_FP32);
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold,
                    static_cast<int16_t>(0), pregTail);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceAddr, vMean, pregOne);
            }
        } else {
            // General binary-add reduction
            uint32_t binaryAddRemainder = reduceNum - binAddQuotient;
            uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_FP32;
            uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_FP32 - 1) / VL_FP32;
            uint16_t binaryAddQuotientLoop = (binAddQuotient + VL_FP32 - 1) / VL_FP32;
            uint32_t lastBinaryAddNum = binAddQuotient / VL_FP32;

            __VEC_SCOPE__
            {
                RegTensor<float> x, xFold, sumReg, vMean;
                MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
                MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
                MaskReg pregLoop;

                // Phase 1: fold remainder into quotient region
                for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                    uint32_t offset = r * VL_FP32;
                    DataCopy(x, xFp32Addr + offset);
                    DataCopy(xFold, xFp32Addr + binAddQuotient + offset);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpUb + r, vMean, pregOne);
                }

                // Handle partial tail of remainder
                uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * VL_FP32;
                if (binaryAddRemainderCeilLoop > binaryAddRemainderFloorLoop) {
                    pregLoop = UpdateMask<float>(sregRemainder);
                    DataCopy(x, xFp32Addr + binaryAddRemainderFloorLoop * VL_FP32);
                    DataCopy(xFold, xFp32Addr + binaryAddRemainderFloorLoop * VL_FP32 + binAddQuotient);
                    ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold,
                        static_cast<int16_t>(0), pregLoop);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + binaryAddRemainderFloorLoop, vMean, pregOne);
                }

                // Remaining quotient-only region
                for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                    DataCopy(x, xFp32Addr + (binaryAddRemainderCeilLoop + r) * VL_FP32);
                    ReduceSum(vMean, x, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + binaryAddRemainderCeilLoop + r, vMean, pregOne);
                }

                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

                // Final reduction of per-VL sums
                if (lastBinaryAddNum <= VL_FP32) {
                    uint32_t sregLast = lastBinaryAddNum;
                    MaskReg pregLast = UpdateMask<float>(sregLast);
                    DataCopy(x, tmpUb);
                    ReduceSum(vMean, x, pregLast);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceAddr, vMean, pregOne);
                } else {
                    uint32_t sregLast = lastBinaryAddNum - VL_FP32;
                    MaskReg pregLast = UpdateMask<float>(sregLast);
                    DataCopy(x, tmpUb);
                    DataCopy(xFold, tmpUb + VL_FP32);
                    ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold,
                        static_cast<int16_t>(0), pregLast);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceAddr, vMean, pregOne);
                }
            }
        }
    }

    // ===================== CalculateRstd =====================
    // Newton-Raphson: rstd = 1/sqrt(var) where var = sum_sq * avgFactor + epsilon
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

                // Newton refinement step 1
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

    // ===================== Pass 2: Norm + MX Quant =====================

    __aicore__ inline void ComputeNormAndQuantRow(
        LocalTensor<float>& rstdLocal, uint64_t gmRowOffset,
        uint64_t scaleGmOffset, uint32_t rowIndex)
    {
        for (uint64_t tileIdx = 0; tileIdx < nUbLoops; tileIdx++) {
            uint64_t colOffset = tileIdx * baseN;
            uint64_t curTileCols = Min(baseN, numN - colOffset);
            uint64_t curTileScaleNum = CeilDiv(curTileCols, static_cast<uint64_t>(MX_BLOCK_SIZE));
            uint64_t curTileScaleAlign = CeilAlign(curTileScaleNum, static_cast<uint64_t>(2));

            // CopyIn x1, x2, gamma (and optionally beta) tile
            CopyInXTile(gmRowOffset + colOffset, curTileCols);
            CopyInGammaTile(colOffset, curTileCols);
            if (hasBeta) {
                CopyInBetaTile(colOffset, curTileCols);
            }

            LocalTensor<T> x1Local = inQueueX1.DeQue<T>();
            LocalTensor<T> x2Local = inQueueX2.DeQue<T>();
            LocalTensor<T> gammaLocal = inQueueGamma.DeQue<T>();
            LocalTensor<T> betaLocal;
            if (hasBeta) {
                betaLocal = inQueueBeta.DeQue<T>();
            }
            LocalTensor<T> xOutLocal = outQueueXOut.AllocTensor<T>();
            LocalTensor<float> fp32Local = xFp32Buf.Get<float>();

            // Recompute add_out: x1 + x2 -> fp32Local (for norm) and xOutLocal (for output)
            ComputeAdd(x1Local, x2Local, xOutLocal, fp32Local, curTileCols);

            inQueueX1.FreeTensor(x1Local);
            inQueueX2.FreeTensor(x2Local);
            outQueueXOut.EnQue<T>(xOutLocal);

            // CopyOut xOut tile (residual)
            {
                LocalTensor<T> xOutDeque = outQueueXOut.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileCols * sizeof(T)), 0, 0, 0};
                DataCopyPad(xOutGm[gmRowOffset + colOffset], xOutDeque, copyParams);
                outQueueXOut.FreeTensor(xOutDeque);
            }

            // RmsNorm: normOut = gamma * add_out * rstd (+ beta if present), stored as NormT
            LocalTensor<NormT> normOutLocal = normOutBuf.Get<NormT>();
            ComputeNormTile(fp32Local, gammaLocal, betaLocal, normOutLocal, rstdLocal, rowIndex, curTileCols);

            inQueueGamma.FreeTensor(gammaLocal);
            if (hasBeta) {
                inQueueBeta.FreeTensor(betaLocal);
            }

            // MX Quantize this tile
            LocalTensor<uint8_t> yLocal = outQueueY.AllocTensor<uint8_t>();
            LocalTensor<uint8_t> mxscaleLocal = outQueueYScale.AllocTensor<uint8_t>();
            MxQuantizeTile(normOutLocal, yLocal, mxscaleLocal, curTileCols, curTileScaleNum, curTileScaleAlign);
            outQueueY.EnQue<uint8_t>(yLocal);
            outQueueYScale.EnQue<uint8_t>(mxscaleLocal);

            // CopyOut y tile
            {
                LocalTensor<uint8_t> yDeque = outQueueY.DeQue<uint8_t>();
                if (isFp4) {
                    uint64_t yGmOffset = (gmRowOffset + colOffset) / 2;
                    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileCols / 2), 0, 0, 0};
                    DataCopyPad(yGm[yGmOffset], yDeque, copyParams);
                } else {
                    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileCols * sizeof(uint8_t)), 0, 0, 0};
                    DataCopyPad(yGm[gmRowOffset + colOffset], yDeque, copyParams);
                }
                outQueueY.FreeTensor(yDeque);
            }

            // CopyOut mxscale tile
            {
                LocalTensor<uint8_t> mxscaleDeque = outQueueYScale.DeQue<uint8_t>();
                uint64_t tileScaleGmOffset = scaleGmOffset + tileIdx * baseN / MX_BLOCK_SIZE;
                uint32_t scaleBytes = static_cast<uint32_t>(curTileScaleAlign * sizeof(uint8_t));
                if (scaleBytes > 0) {
                    DataCopyExtParams copyParams{1, scaleBytes, 0, 0, 0};
                    DataCopyPad(mxscaleGm[tileScaleGmOffset], mxscaleDeque, copyParams);
                }
                outQueueYScale.FreeTensor(mxscaleDeque);
            }
        }
    }

    // ===================== Utility functions =====================

    __aicore__ inline void CopyInXTile(uint64_t gmOffset, uint64_t tileCols)
    {
        LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tileCols * sizeof(T)),
            0, static_cast<uint32_t>((baseNAlign - tileCols) * sizeof(T)), 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(x1Local, xGm1[gmOffset], copyParams, padParams);
        DataCopyPad(x2Local, xGm2[gmOffset], copyParams, padParams);
        inQueueX1.EnQue<T>(x1Local);
        inQueueX2.EnQue<T>(x2Local);
    }

    __aicore__ inline void CopyInXFoldTile(uint64_t gmOffset, uint64_t tileCols)
    {
        LocalTensor<T> x1FoldLocal = inQueueX1Fold.AllocTensor<T>();
        LocalTensor<T> x2FoldLocal = inQueueX2Fold.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tileCols * sizeof(T)),
            0, static_cast<uint32_t>((baseNAlign - tileCols) * sizeof(T)), 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(x1FoldLocal, xGm1[gmOffset], copyParams, padParams);
        DataCopyPad(x2FoldLocal, xGm2[gmOffset], copyParams, padParams);
        inQueueX1Fold.EnQue<T>(x1FoldLocal);
        inQueueX2Fold.EnQue<T>(x2FoldLocal);
    }

    __aicore__ inline void CopyInGammaTile(uint64_t colOffset, uint64_t tileCols)
    {
        LocalTensor<T> gammaLocal = inQueueGamma.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tileCols * sizeof(T)),
            0, static_cast<uint32_t>((baseNAlign - tileCols) * sizeof(T)), 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(gammaLocal, gammaGm[colOffset], copyParams, padParams);
        inQueueGamma.EnQue<T>(gammaLocal);
    }

    __aicore__ inline void CopyInBetaTile(uint64_t colOffset, uint64_t tileCols)
    {
        LocalTensor<T> betaLocal = inQueueBeta.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tileCols * sizeof(T)),
            0, static_cast<uint32_t>((baseNAlign - tileCols) * sizeof(T)), 0};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(betaLocal, betaGm[colOffset], copyParams, padParams);
        inQueueBeta.EnQue<T>(betaLocal);
    }

    __aicore__ inline void ComputeAdd(
        LocalTensor<T>& x1Local, LocalTensor<T>& x2Local,
        LocalTensor<T>& xOutLocal, LocalTensor<float>& fp32Local, uint64_t tileCols)
    {
        __local_mem__ T* x1Addr = (__local_mem__ T*)x1Local.GetPhyAddr();
        __local_mem__ T* x2Addr = (__local_mem__ T*)x2Local.GetPhyAddr();
        __local_mem__ T* xOutAddr = (__local_mem__ T*)xOutLocal.GetPhyAddr();
        __local_mem__ float* fp32Addr = (__local_mem__ float*)fp32Local.GetPhyAddr();

        uint32_t elemCount = static_cast<uint32_t>(tileCols);
        uint16_t loopCount = (elemCount + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, addReg;
            MaskReg pregLoop;
            uint32_t sreg = elemCount;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t off = i * VL_FP32;
                pregLoop = UpdateMask<float>(sreg);
                LoadTensorForDtypeTIn<T>(x1Addr, x1Reg, pregLoop, off);
                LoadTensorForDtypeTIn<T>(x2Addr, x2Reg, pregLoop, off);
                Add(addReg, x1Reg, x2Reg, pregLoop);
                DataCopy<float, StoreDist::DIST_NORM_B32>(fp32Addr + off, addReg, pregLoop);
                StoreTensorForDtypeTOut<T>(xOutAddr, addReg, pregLoop, off);
            }
        }
    }

    __aicore__ inline void ComputeNormTile(
        LocalTensor<float>& fp32Local, LocalTensor<T>& gammaLocal,
        LocalTensor<T>& betaLocal, LocalTensor<NormT>& normOutLocal,
        LocalTensor<float>& rstdLocal, uint32_t rowIndex, uint64_t tileCols)
    {
        __local_mem__ float* fp32Addr = (__local_mem__ float*)fp32Local.GetPhyAddr();
        __local_mem__ T* gammaAddr = (__local_mem__ T*)gammaLocal.GetPhyAddr();
        __local_mem__ T* betaAddr = hasBeta ? (__local_mem__ T*)betaLocal.GetPhyAddr() : nullptr;
        __local_mem__ NormT* normOutAddr = (__local_mem__ NormT*)normOutLocal.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();

        uint32_t elemCount = static_cast<uint32_t>(tileCols);
        uint16_t loopCount = (elemCount + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, gammaReg, rstdReg, normReg;
            MaskReg pregLoop;
            uint32_t sreg = elemCount;

            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rowIndex);

            for (uint16_t i = 0; i < loopCount; i++) {
                uint32_t off = i * VL_FP32;
                pregLoop = UpdateMask<float>(sreg);
                DataCopy(xReg, fp32Addr + off);
                LoadTensorForDtypeTIn<T>(gammaAddr, gammaReg, pregLoop, off);
                Mul(normReg, xReg, rstdReg, pregLoop);
                Mul(normReg, normReg, gammaReg, pregLoop);
                // Cast gamma*x/rms to NormT first (matching torino reference)
                StoreTensorForDtypeTOut<NormT>(normOutAddr, normReg, pregLoop, off);
                if (hasBeta) {
                    // Reload as NormT, cast back to fp32, add beta, cast to NormT again
                    RegTensor<float> normReloaded;
                    LoadTensorForDtypeTIn<NormT>(normOutAddr, normReloaded, pregLoop, off);
                    RegTensor<float> betaReg;
                    LoadTensorForDtypeTIn<T>(betaAddr, betaReg, pregLoop, off);
                    Add(normReloaded, normReloaded, betaReg, pregLoop);
                    StoreTensorForDtypeTOut<NormT>(normOutAddr, normReloaded, pregLoop, off);
                }
            }
        }
    }

    __aicore__ inline void MxQuantizeTile(
        LocalTensor<NormT>& normOutLocal, LocalTensor<uint8_t>& yLocal,
        LocalTensor<uint8_t>& mxscaleLocal, uint64_t tileCols,
        uint64_t tileScaleNum, uint64_t tileScaleAlign)
    {
        __local_mem__ NormT* normOutAddr = (__local_mem__ NormT*)normOutLocal.GetPhyAddr();
        __local_mem__ uint8_t* mxscaleAddr = (__local_mem__ uint8_t*)mxscaleLocal.GetPhyAddr();
        __local_mem__ uint16_t* maxExpAddr = (__local_mem__ uint16_t*)maxExpBuf.Get<uint16_t>().GetPhyAddr();
        __local_mem__ uint16_t* invScaleAddr = (__local_mem__ uint16_t*)invScaleBuf.Get<uint16_t>().GetPhyAddr();

        uint32_t vlForT = VL_SIZE / sizeof(NormT);
        uint32_t numVRegBlocks = VL_SIZE / BLOCK_SIZE;

        uint16_t expLowerBound = GetExpLowerBound<U>();

        uint32_t xElemNum = static_cast<uint32_t>(tileCols);
        uint32_t scaleElemNum = static_cast<uint32_t>(tileScaleAlign);
        uint32_t validScaleElemNum = static_cast<uint32_t>(tileScaleNum);

        uint16_t maxExpLoopNum = static_cast<uint16_t>((xElemNum + vlForT * 2 - 1) / (vlForT * 2));
        uint16_t scaleLoopNum = static_cast<uint16_t>((scaleElemNum + vlForT - 1) / vlForT);
        uint16_t dataLoopNum = maxExpLoopNum;

        if constexpr (CeilExp) {
            // quant_alg=1: ceil exponent (FP8 only)
            float invMax;
            if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                invMax = FP8_E4M3_INV_MAX;
            } else {
                invMax = FP8_E5M2_INV_MAX;
            }
            vfComputeMaxExpCeilAlg<NormT, U>(normOutAddr, maxExpAddr, xElemNum, maxExpLoopNum, vlForT, numVRegBlocks);
            vfComputeScaleCeilAlg<NormT, U>(maxExpAddr, (__ubuf__ uint16_t*)mxscaleAddr, invScaleAddr,
                scaleElemNum, validScaleElemNum, scaleLoopNum, vlForT, invMax);
        } else {
            // quant_alg=0: standard floor-log2
            vfComputeMaxExp<NormT, U>(normOutAddr, maxExpAddr, xElemNum, maxExpLoopNum, vlForT, numVRegBlocks);
            vfComputeScale<NormT, U>(maxExpAddr, (__ubuf__ uint16_t*)mxscaleAddr, invScaleAddr,
                scaleElemNum, validScaleElemNum, scaleLoopNum, vlForT, expLowerBound);
        }

        // Quantize data
        if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
            __local_mem__ uint8_t* yAddr = (__local_mem__ uint8_t*)yLocal.GetPhyAddr();
            vfComputeDataFP4<NormT, U>(normOutAddr, invScaleAddr, yAddr, xElemNum, dataLoopNum, vlForT, numVRegBlocks, roundMode);
        } else {
            __local_mem__ int8_t* yAddr = (__local_mem__ int8_t*)yLocal.GetPhyAddr();
            vfComputeDataFP8<NormT, U>(normOutAddr, invScaleAddr, yAddr, xElemNum, dataLoopNum, vlForT, numVRegBlocks);
        }
    }

    TPipe* pPipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX1;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX2;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX1Fold;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX2Fold;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueGamma;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueBeta;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueY;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueYScale;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueXOut;
    TBuf<QuePosition::VECCALC> xFp32Buf;
    TBuf<QuePosition::VECCALC> normOutBuf;
    TBuf<QuePosition::VECCALC> maxExpBuf;
    TBuf<QuePosition::VECCALC> invScaleBuf;
    TBuf<QuePosition::VECCALC> rstdBuf;
    TBuf<QuePosition::VECCALC> cacheBuf;
    TBuf<QuePosition::VECCALC> binAddBufObj;

    GlobalTensor<T> xGm1;
    GlobalTensor<T> xGm2;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> betaGm;
    GlobalTensor<uint8_t> yGm;
    GlobalTensor<uint8_t> mxscaleGm;
    GlobalTensor<T> xOutGm;
    GlobalTensor<float> rstdGm;

    uint64_t numM;
    uint64_t numN;
    uint64_t baseM;
    uint64_t baseN;
    uint64_t baseNAlign;
    uint64_t baseScaleAlign;
    uint64_t mPerCore;
    uint64_t mLastCore;
    uint64_t nUbLoops;
    uint64_t binAddQuotient;
    uint64_t powerSplit;
    uint64_t powerSplitLog2;
    uint64_t mainFoldCount;
    uint64_t foldTail;
    uint64_t scaleNum;
    uint64_t scaleNumAlign;
    uint64_t coreRowCount;
    uint32_t resultCacheID;
    float epsilon;
    float avgFactor;
    uint64_t isFp4;
    int64_t roundMode;
    uint64_t hasBeta;
    uint64_t hasRstd;
};

} // namespace AddRmsNormDynamicMxQuant

#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_RECOMPUTE_H
