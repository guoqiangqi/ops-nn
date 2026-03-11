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
 * \file add_rms_norm_dynamic_mx_quant_full_load_general.h
 * \brief Fused AddRmsNorm (Full-Load) + DynamicMxQuant (FP8 Tail-Axis) kernel.
 *
 * Front half: AddRmsNorm regbase full-load mode (add_rms_norm_regbase.h)
 *   x1,x2 -> Add -> x (write GM) -> SquareReduceSum -> Rstd (write GM) -> Y = x*rstd*gamma (keep in UB)
 * Back half: DynamicMxQuant FP8 tail-axis mode (dynamic_mx_quant_tail_axis_fp8.h)
 *   Y (from UB) -> ComputeMaxExp -> ComputeScale -> ComputeData -> FP8 y (write GM) + mxScale (write GM)
 *
 * Fusion benefit: avoids writing Y to GM then reading it back for quantization.
 */

#ifndef ADD_RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H
#define ADD_RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

// AddRmsNorm dependencies
#include "../../../add_rms_norm/op_kernel/arch35/add_rms_norm_regbase_common.h"
#include "../../../rms_norm/op_kernel/rms_norm_base.h"

namespace AddRmsNormDynamicMxQuant {
using namespace AscendC;

// ============================================================================
// Constants from AddRmsNorm regbase
// ============================================================================
using AddRmsNorm::LoadTensorForDtypeTIn;
using AddRmsNorm::StoreTensorForDtypeTOut;

template <typename T_X>
__aicore__ inline T_X CeilDiv(T_X x, T_X y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

template <typename T_X>
__aicore__ inline T_X CeilAlign(T_X x, T_X y)
{
    return y == 0 ? x : (x + y - 1) / y * y;
}

using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MemType;

constexpr uint64_t ALIGN_32_FACTOR = 32;

// Platform constants
constexpr static uint32_t FUSED_VL_FP32 = platform::GetVRegSize() / sizeof(float); // 64
constexpr static uint32_t FUSED_BLK_B32 = Ops::Base::GetUbBlockSize() / sizeof(float);  // 8
constexpr static uint32_t UB_BLOCK_SIZE = Ops::Base::GetUbBlockSize();

// ============================================================================
// Constants from DynamicMxQuant common (inlined to avoid cross-directory include)
// ============================================================================
constexpr int64_t DOUBLE_BUFFER_NUM = 2;
constexpr int64_t MX_DIGIT_TWO = 2;
constexpr int64_t NUM_TWO = 2;
constexpr int64_t MX_DIGIT_FOUR = 4;
constexpr int64_t MX_OUT_ELE_NUM_ONE_BLK = 64;
constexpr int64_t MX_OUT_ELE_NUM_ONE_BLK_FP8 = 32;
constexpr uint16_t MX_NAN_CUSTOMIZATION = 0x7f81;
constexpr uint32_t MX_NAN_CUSTOMIZATION_FP32 = 0x7f810000;
constexpr uint16_t MX_MAX_EXP_FOR_BF16 = 0x7f80;
constexpr uint32_t MX_MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint16_t MX_MAX_EXP_FOR_FP8 = 0x00ff;
constexpr uint32_t MX_MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr uint16_t MX_SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr int16_t MX_SHR_NUM_FOR_BF16 = 7;
constexpr int16_t MX_SHR_NUM_FOR_FP32 = 23;
constexpr uint16_t MX_BF16_EXP_BIAS = 0x7f00;
constexpr uint32_t MX_FP32_EXP_BIAS = 0x7f000000;
constexpr uint16_t MX_FP8_E4M3_MAX_EXP = 0x0400;
constexpr uint16_t MX_FP8_E5M2_MAX_EXP = 0x0780;
constexpr uint16_t MX_INVALID_FLOAT16 = 0x7c00;
constexpr uint16_t MX_ABS_MASK_FOR_16BIT = 0x7fff;
constexpr uint32_t MX_MAN_MASK_FLOAT = 0x007fffff;
constexpr uint32_t MX_FP32_EXP_BIAS_CUBLAS = 0x00007f00;
constexpr uint32_t MX_FP8_E5M2_MAX = 0x37924925;
constexpr uint32_t MX_FP8_E4M3_MAX = 0x3b124925;
constexpr uint32_t MX_NAN_CUSTOMIZATION_PACK = 0x00007f81;
constexpr int32_t MX_NEG_ZERO = 0x80000000;
constexpr float MX_FOUR = 4.0;
constexpr float MX_ONE_FOURTH = 0.25;
constexpr int32_t MX_FP32_BIAS = 127;
constexpr int32_t MX_FP32_BIAS_NEG = -127;
constexpr int32_t MX_NEG_ONE = -1;

template <typename T_X>
__aicore__ inline T_X FusedMin(T_X a, T_X b)
{
    return a > b ? b : a;
}

// ============================================================================
// Fused Kernel Class
// ============================================================================
template <typename T_X, typename T_GAMMA, typename T_Y>
class KernelAddRmsNormDynamicMxQuantFullLoadGeneral {
public:
    __aicore__ inline KernelAddRmsNormDynamicMxQuantFullLoadGeneral(TPipe* pipe)
    {
        pPipe = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, 
        GM_ADDR x, GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR rstd,
        const AddRmsNormDynamicMxQuantTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");

        // === Parse AddRmsNorm tiling fields ===
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        blockFactor = tiling->blockFactor;
        binAddQuotient = tiling->binAddQuotient;
        rowFactor = tiling->rowFactor;
        epsilon = tiling->epsilon;
        numColAlign = tiling->numColAlign;
        avgFactor = tiling->avgFactor;
        rowWork = (GetBlockIdx() < GetBlockNum() - 1) ? blockFactor
                                                       : numRow - (GetBlockNum() - 1) * blockFactor;

        // === Parse DynamicMxQuant tiling fields ===
        roundMode = tiling->roundMode;
        dstType = tiling->dstType;
        blockSize = tiling->blockSize;
        scaleAlg = tiling->scaleAlg;
        blockSizeNumInAxis = tiling->blockSizeNumInAxis;
        isPad = tiling->isPad;
        tailBlockSize = tiling->tailBlockSize;
        mxScaleSize = tiling->mxScaleSize;

        bettaFlag = tiling->bettaFlag;
        rstdFlag = tiling->rstdFlag;

        // === Derived constants ===
        vlForHalfNumber = platform::GetVRegSize() / sizeof(T_X);      // VL in T_X elements
        vlForFloat32Number = platform::GetVRegSize() / sizeof(float); // VL in float elements = 64
        elementAfterReduce = platform::GetVRegSize() / UB_BLOCK_SIZE; // 8

        if constexpr (DynamicMxQuant::IsSame<T_Y, fp8_e4m3fn_t>::value) {
            f8Emax = MX_FP8_E4M3_MAX_EXP;
            dtypeMax = MX_FP8_E4M3_MAX;
        } else {
            f8Emax = MX_FP8_E5M2_MAX_EXP;
            dtypeMax = MX_FP8_E5M2_MAX;
        }

        // === Setup GM tensors ===
        uint64_t blockOffset = GetBlockIdx() * blockFactor * numCol;
        x1Gm.SetGlobalBuffer((__gm__ T_X*)x1 + blockOffset, rowWork * numCol);
        x2Gm.SetGlobalBuffer((__gm__ T_X*)x2 + blockOffset, rowWork * numCol);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, numCol);
        if (bettaFlag != 0) {
            bettaGm.SetGlobalBuffer((__gm__ T_GAMMA*)beta, numCol);
        }

        xOutGm.SetGlobalBuffer((__gm__ T_X*)x + blockOffset, rowWork * numCol);
        if (rstdFlag != 0) {
            rstdGm.SetGlobalBuffer((__gm__ float*)rstd + GetBlockIdx() * blockFactor, blockFactor);
        }

        // FP8 quantized output: y is uint8_t (FP8), mxScale is uint8_t
        yFp8Gm.SetGlobalBuffer((__gm__ uint8_t*)y + blockOffset, rowWork * numCol);
        mxScaleGm.SetGlobalBuffer(
            (__gm__ uint8_t*)mxScale + GetBlockIdx() * blockFactor * mxScaleSize, rowWork * mxScaleSize);

        // === Compute buffer sizes ===
        uint64_t rstdUbSizeAlignSize = CeilAlign(rowFactor, static_cast<uint64_t>(FUSED_VL_FP32)) * 
                                       CeilAlign(sizeof(float), UB_BLOCK_SIZE);
        uint16_t binaryAddQuotientLoop = CeilDiv(binAddQuotient, FUSED_VL_FP32);
        uint32_t binaryAddBufLen = CeilAlign(CeilAlign(CeilDiv(binaryAddQuotientLoop, FUSED_VL_FP32), FUSED_BLK_B32) * sizeof(float), UB_BLOCK_SIZE) * rowFactor;

        // MxQuant buffer sizes
        //存疑，似乎不应该这么算（tiling和kernel）
        uint64_t maxExpBufSize = CeilAlign(blockSizeNumInAxis * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor;
        uint64_t halfScaleBufSize = maxExpBufSize;

        // outQueueQuantY: FP8 output = numCol bytes per row (uint8_t)
        uint64_t quantYBufSize = CeilAlign(numColAlign, UB_BLOCK_SIZE) * rowFactor;

        // MxScale output: blockSizeNumInAxis bytes per row
        uint64_t scaleBufPerIter = CeilAlign(mxScaleSize * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor;

        // outBuff for pad handling
        uint64_t outBuffSize = CeilAlign(numColAlign, UB_BLOCK_SIZE) * rowFactor;

        // === Init buffers ===
        // AddRmsNorm buffers
        pPipe->InitBuffer(inQueueX1, DOUBLE_BUFFER_NUM, CeilAlign(numColAlign * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor);
        pPipe->InitBuffer(inQueueX2, DOUBLE_BUFFER_NUM, CeilAlign(numColAlign * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor);
        if (bettaFlag != 0) {
            pPipe->InitBuffer(inQueueGammaBetta, 1, CeilAlign(numCol, UB_BLOCK_SIZE / sizeof(T_GAMMA)) * sizeof(T_GAMMA));
        } else {
            pPipe->InitBuffer(inQueueGammaBetta, 1, NUM_TWO * CeilAlign(numCol, UB_BLOCK_SIZE / sizeof(T_GAMMA)) * sizeof(T_GAMMA));
        }

        pPipe->InitBuffer(outQueueX, DOUBLE_BUFFER_NUM, CeilAlign(numColAlign * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor);
        pPipe->InitBuffer(outQueueRstd, DOUBLE_BUFFER_NUM, rstdUbSizeAlignSize);
        pPipe->InitBuffer(xReduceBuff, rstdUbSizeAlignSize);
        pPipe->InitBuffer(xFp32Buff, CeilAlign(numColAlign * sizeof(float), UB_BLOCK_SIZE) * rowFactor);
        pPipe->InitBuffer(binaryAddBuf, binaryAddBufLen);

        // Y buffer in VECCALC (not a queue - stays in UB for fusion)
        pPipe->InitBuffer(yBuff, CeilAlign(numColAlign * sizeof(T_X), UB_BLOCK_SIZE) * rowFactor);  // 重点 感觉可以没有（ai生成的）

        // MxQuant buffers
        pPipe->InitBuffer(maxExpBuff, maxExpBufSize);
        pPipe->InitBuffer(halfScaleBuff, halfScaleBufSize);
        pPipe->InitBuffer(outQueueQuantY, DOUBLE_BUFFER_NUM, quantYBufSize);
        pPipe->InitBuffer(mxScaleQueue, DOUBLE_BUFFER_NUM, scaleBufPerIter);
        pPipe->InitBuffer(outBuff, outBuffSize);
    }

    __aicore__ inline void Process()
    {
        CopyInGammaBetta();
        uint32_t repeatTimes = CeilDiv(rowWork, rowFactor);
        for (uint32_t repeat = 0; repeat < repeatTimes; repeat++) {
            uint64_t offset = repeat * rowFactor * numCol;
            uint32_t curRows = FusedMin(rowWork - repeat * rowFactor, rowFactor);
            Compute(repeat, gammaLocal, curRows, offset);
        }
        inQueueGammaBetta.FreeTensor(gammaLocal);
    }

private:
    // ========================================================================
    // Phase 1: AddRmsNorm (front half) - produces Y in UB
    // ========================================================================
    __aicore__ inline void Compute(
        uint32_t rowRepeat, LocalTensor<T_X> gammaLocal, uint32_t curRows, uint64_t offset)
    {
        // --- CopyIn x1, x2 ---
        CopyInXMultiMoveAlign(offset, numColAlign, curRows);
        LocalTensor<T_X> xLocal1 = inQueueX1.DeQue<T_X>();
        LocalTensor<T_X> xLocal2 = inQueueX2.DeQue<T_X>();
        LocalTensor<T_X> xOutLocal = outQueueX.AllocTensor<T_X>();
        LocalTensor<float> xFp32Local = xFp32Buff.Get<float>();

        // --- x = x1 + x2 ---
        CalculateXAdd(xLocal1, xLocal2, xOutLocal, xFp32Local, curRows, numColAlign);
        inQueueX1.FreeTensor(xLocal1);
        inQueueX2.FreeTensor(xLocal2);
        outQueueX.EnQue<T_X>(xOutLocal);

        // --- CopyOut x ---
        CopyOutX(offset, curRows, numColAlign);

        // --- ReduceSum(x^2) ---
        LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
        LocalTensor<float> xReduceLocal = xReduceBuff.Get<float>();
        CalculateSquareReduceSum(xFp32Local, xReduceLocal, curRows, numColAlign, numCol);

        // --- Rstd = 1/sqrt(mean + eps) ---
        CalculateRstd(xReduceLocal, rstdLocal, curRows, avgFactor, epsilon);
        outQueueRstd.EnQue<float>(rstdLocal);

        // --- CopyOut rstd ---
        rstdLocal = outQueueRstd.DeQue<float>();
        DataCopyExtParams rstdCopyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(curRows * sizeof(float)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0),
            0
        };
        DataCopyPad(rstdGm[rowRepeat * rowFactor], rstdLocal, rstdCopyParams);

        // --- Y = x * rstd * gamma (KEEP IN UB - this is the fusion point!) ---
        LocalTensor<T_X> yLocal = yBuff.Get<T_X>();
        CalculateY(xFp32Local, gammaLocal, yLocal, rstdLocal, curRows, numColAlign, numCol);
        outQueueRstd.FreeTensor(rstdLocal);

        // ================================================================
        // Phase 2: MxQuant FP8 (back half) - quantize Y from UB directly
        // ================================================================
        MxQuantPhase(yLocal, curRows, offset, rowRepeat);
    }

    // ========================================================================
    // Phase 2: MxQuant FP8 - operates on yLocal already in UB
    // ========================================================================
    __aicore__ inline void MxQuantPhase(
        LocalTensor<T_X>& yLocal, uint32_t curRows, uint64_t gmOffset, uint32_t rowRepeat)
    {
        LocalTensor<uint16_t> maxExpLocal = maxExpBuff.Get<uint16_t>();
        LocalTensor<uint16_t> halfScaleLocal = halfScaleBuff.Get<uint16_t>();
        LocalTensor<uint16_t> mxScaleLocal = mxScaleQueue.AllocTensor<uint16_t>();
        LocalTensor<int8_t> quantYLocal = outQueueQuantY.AllocTensor<int8_t>();
        LocalTensor<int8_t> outBuffLocal = outBuff.Get<int8_t>();

        auto yAddr = reinterpret_cast<__ubuf__ T_X*>(yLocal.GetPhyAddr());
        auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
        auto halfScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());
        auto mxScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(mxScaleLocal.GetPhyAddr());
        auto quantYAddr = reinterpret_cast<__ubuf__ int8_t*>(quantYLocal.GetPhyAddr());
        auto outBuffAddr = reinterpret_cast<__ubuf__ int8_t*>(outBuffLocal.GetPhyAddr());

        // Process each row: yLocal layout is [curRows, numColAlign] in type T_X
        // MxQuant processes blockSizeNumInAxis blocks of blockSize(32) elements per row
        for (uint32_t row = 0; row < curRows; row++) {
            __ubuf__ T_X* rowYAddr = yAddr + row * numColAlign;
            __ubuf__ uint16_t* rowMaxExpAddr = maxExpAddr + row * blockSizeNumInAxis;
            __ubuf__ uint16_t* rowHalfScaleAddr = halfScaleAddr + row * blockSizeNumInAxis;
            __ubuf__ uint16_t* rowMxScaleAddr = mxScaleAddr + row * blockSizeNumInAxis;

            uint32_t totalCountInRow = blockSizeNumInAxis * blockSize;
            uint16_t loopNum = (totalCountInRow + vlForHalfNumber * MX_DIGIT_TWO - 1) /
                               (vlForHalfNumber * MX_DIGIT_TWO);

            uint32_t totalScaleInRow = blockSizeNumInAxis;
            uint16_t loopNumScale = (totalScaleInRow + vlForHalfNumber - 1) / vlForHalfNumber;
            uint16_t loopNumScale4NV = (totalScaleInRow + vlForFloat32Number - 1) / vlForFloat32Number;

            // Step 1: Compute max exponent per block
            __ubuf__ uint16_t* tmpMaxExpAddr = rowMaxExpAddr;
            if (scaleAlg == 0) {
                MxQuantComputeMaxExpOCP(rowYAddr, tmpMaxExpAddr, totalCountInRow, loopNum);
            } else {
                MxQuantComputeMaxExpcuBLAS(rowYAddr, tmpMaxExpAddr, totalCountInRow, loopNum);
            }

            // Step 2: Compute scale from max exponent
            tmpMaxExpAddr = rowMaxExpAddr; // reset after POST_MODE_UPDATE
            __ubuf__ uint16_t* tmpHalfScaleAddr = rowHalfScaleAddr;
            __ubuf__ uint16_t* tmpMxScaleAddr = rowMxScaleAddr;
            if (scaleAlg == 0) {
                MxQuantComputeScaleOCP(tmpMaxExpAddr, tmpMxScaleAddr, tmpHalfScaleAddr, totalScaleInRow, loopNumScale);
            } else {
                MxQuantComputeScalecuBLAS(tmpMaxExpAddr, tmpMxScaleAddr, tmpHalfScaleAddr, totalScaleInRow, loopNumScale4NV);
            }

            // Step 3: Quantize data to FP8
            __ubuf__ T_X* tmpYAddr = rowYAddr;
            tmpHalfScaleAddr = rowHalfScaleAddr;
            if (isPad == 1) {
                // Write to outBuff first, then delete pad
                __ubuf__ int8_t* rowOutBuffAddr = outBuffAddr + row * blockSizeNumInAxis * blockSize;
                MxQuantComputeData(tmpYAddr, tmpHalfScaleAddr, rowOutBuffAddr, totalCountInRow, loopNum);
                // Delete pad: copy only valid data
                uint32_t inputUpdateStride = blockSizeNumInAxis * blockSize;
                uint32_t outputUpdateStride = (blockSizeNumInAxis - 1) * blockSize + tailBlockSize;
                __ubuf__ int8_t* rowQuantYAddr = quantYAddr + row * outputUpdateStride;
                __ubuf__ int8_t* tmpOutBufAddr = outBuffAddr + row * blockSizeNumInAxis * blockSize;
                MxQuantDeletePadData(rowQuantYAddr, tmpOutBufAddr, 1, inputUpdateStride, outputUpdateStride);
            } else {
                __ubuf__ int8_t* rowQuantYAddr = quantYAddr + row * numCol;
                MxQuantComputeData(tmpYAddr, tmpHalfScaleAddr, rowQuantYAddr, totalCountInRow, loopNum);
            }
        }

        // CopyOut FP8 quantized Y
        CopyOutQuantY(quantYLocal, gmOffset, curRows);
        outQueueQuantY.FreeTensor(quantYLocal);

        // CopyOut MxScale
        CopyOutMxScale(mxScaleLocal, rowRepeat, curRows);
        mxScaleQueue.FreeTensor(mxScaleLocal);
    }

    // ========================================================================
    // AddRmsNorm computation functions (from add_rms_norm_regbase.h)
    // ========================================================================
    __aicore__ inline void CalculateXAdd(
        LocalTensor<T_X>& xLocal1, LocalTensor<T_X>& xLocal2, LocalTensor<T_X>& xOutLocal, LocalTensor<float>& xFp32Local,
        uint32_t curRows, uint32_t colAlign)
    {
        __local_mem__ T_X* x1InUb = (__local_mem__ T_X*)xLocal1.GetPhyAddr();
        __local_mem__ T_X* x2InUb = (__local_mem__ T_X*)xLocal2.GetPhyAddr();
        __local_mem__ T_X* xOutInUb = (__local_mem__ T_X*)xOutLocal.GetPhyAddr();
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();

        uint32_t sreg = curRows * colAlign;
        uint16_t loopCount = (sreg + FUSED_VL_FP32 - 1) / FUSED_VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1;
            RegTensor<float> x2;
            RegTensor<float> xSum;
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * FUSED_VL_FP32;
                pregLoop = UpdateMask<float>(sreg);
                LoadTensorForDtypeTIn<T_X>(x1InUb, x1, pregLoop, offset);
                LoadTensorForDtypeTIn<T_X>(x2InUb, x2, pregLoop, offset);
                AscendC::MicroAPI::Add(xSum, x1, x2, pregLoop);
                StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
                AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSum, pregLoop);
            }
        }
    }

    __aicore__ inline void CalculateY(
        LocalTensor<float>& xFp32Local, LocalTensor<T_X>& gammaLocal, LocalTensor<T_X>& yLocal,
        LocalTensor<float>& rstdLocal, uint32_t curRows, uint32_t colAlign, uint32_t reduceNum)
    {
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ T_X* gammaInUb = (__local_mem__ T_X*)gammaLocal.GetPhyAddr();
        __local_mem__ T_X* yInUb = (__local_mem__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();

        uint16_t loopRows = static_cast<uint16_t>(curRows);
        uint16_t loopCols = static_cast<uint16_t>((reduceNum + FUSED_VL_FP32 - 1) / FUSED_VL_FP32);
        uint16_t loopRowsFold = loopRows / 2;
        uint16_t loopRowsHasLast = loopRows % 2;

        __VEC_SCOPE__ {
            RegTensor<float> x1Reg;
            RegTensor<float> x2Reg;
            RegTensor<float> gammaReg;
            RegTensor<float> rstd1Reg;
            RegTensor<float> rstd2Reg;
            RegTensor<float> mul1Reg;
            RegTensor<float> mul1UnrollReg;
            RegTensor<float> mul2Reg;
            RegTensor<float> mul2UnrollReg;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            for (uint16_t i = 0; i < loopRowsFold; ++i) {
                uint32_t sregCount = reduceNum;
                AscendC::MicroAPI::DataCopy<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + 2 * i);
                AscendC::MicroAPI::DataCopy<float, LoadDist::DIST_BRC_B32>(rstd2Reg, rstdInUb + (2 * i + 1));
                for (uint16_t r = 0; r < loopCols; ++r) {
                    uint32_t offset1 = (2 * i) * colAlign + r * FUSED_VL_FP32;
                    uint32_t offset2 = (2 * i + 1) * colAlign + r * FUSED_VL_FP32;
                    MaskReg regCurLoop = UpdateMask<float>(sregCount);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp, x1Reg, regCurLoop, offset1);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp, x2Reg, regCurLoop, offset2);
                    AscendC::MicroAPI::Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
                    AscendC::MicroAPI::Mul(mul1UnrollReg, x2Reg, rstd2Reg, regCurLoop);
                    LoadTensorForDtypeTIn<T_X>(gammaInUb, gammaReg, regCurLoop, r * FUSED_VL_FP32);
                    AscendC::MicroAPI::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
                    AscendC::MicroAPI::Mul(mul2UnrollReg, mul1UnrollReg, gammaReg, regCurLoop);
                    StoreTensorForDtypeTOut<T_X>(yInUb, mul2Reg, regCurLoop, offset1);
                    StoreTensorForDtypeTOut<T_X>(yInUb, mul2UnrollReg, regCurLoop, offset2);
                }
            }
            for (uint16_t i = 0; i < loopRowsHasLast; ++i) {
                uint32_t sregCount = reduceNum;
                AscendC::MicroAPI::DataCopy<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + 2 * loopRowsFold);
                for (uint16_t r = 0; r < loopCols; ++r) {
                    uint32_t offset = (2 * loopRowsFold) * colAlign + r * FUSED_VL_FP32;
                    MaskReg regCurLoop = UpdateMask<float>(sregCount);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp, x1Reg, regCurLoop, offset);
                    AscendC::MicroAPI::Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
                    LoadTensorForDtypeTIn<T_X>(gammaInUb, gammaReg, regCurLoop, r * FUSED_VL_FP32);
                    AscendC::MicroAPI::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
                    StoreTensorForDtypeTOut<T_X>(yInUb, mul2Reg, regCurLoop, offset);
                }
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<float>& xFp32Local, LocalTensor<float>& xReduceLocal, uint32_t curRows, uint32_t colAlign,
        uint32_t reduceNum)
    {
        LocalTensor<float> binaryAddBuffTmp = binaryAddBuf.Get<float>();
        __local_mem__ float* xReduceUb = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        __local_mem__ float* tmpUb = (__local_mem__ float*)binaryAddBuffTmp.GetPhyAddr();
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();

        constexpr int32_t NUM_ONE = 1;
        constexpr int32_t NUM_TWO = 2;

        if (reduceNum <= FUSED_VL_FP32) {
            CalculateSquareReduceSumLessThanVL(xFp32Tmp, xReduceUb, curRows, colAlign, reduceNum);
        } else if (reduceNum <= FUSED_VL_FP32 + FUSED_VL_FP32) {
            CalculateSquareReduceSumLessThanTwoVL(xFp32Tmp, xReduceUb, curRows, colAlign, reduceNum);
        } else if (reduceNum <= FUSED_VL_FP32 * FUSED_VL_FP32 * NUM_TWO) {
            CalculateSquareReduceSumCommon<NUM_ONE>(xFp32Tmp, xReduceUb, tmpUb, curRows, colAlign, reduceNum);
        } else {
            CalculateSquareReduceSumCommon<NUM_TWO>(xFp32Tmp, xReduceUb, tmpUb, curRows, colAlign, reduceNum);
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanVL(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* xReduceUb, uint16_t curRows, uint32_t colAlign,
        uint32_t reduceNum)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> vMean;
            RegTensor<float> onesReg;

            uint32_t sreg0 = reduceNum;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::MicroAPI::Duplicate(onesReg, float(1.0), pregOne);

            for (uint16_t i = 0; i < curRows; i++) {
                LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregLoop, i * colAlign);
                AscendC::MicroAPI::Mul(x, x, x, pregLoop);
                AscendC::MicroAPI::ReduceSum(vMean, x, pregLoop);
                AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanTwoVL(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* xReduceUb, uint16_t curRows, uint32_t colAlign,
        uint32_t reduceNum)
    {
        uint32_t tailLen = reduceNum - FUSED_VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> xFold;
            RegTensor<float> sumReg;
            RegTensor<float> vMean;
            RegTensor<float> onesReg;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregTail = UpdateMask<float>(tailLen);
            AscendC::MicroAPI::Duplicate(onesReg, float(1.0), pregOne);

            for (uint16_t i = 0; i < curRows; ++i) {
                LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregFull, i * colAlign);
                LoadTensorForDtypeTIn<float>(xFp32Tmp + FUSED_VL_FP32, xFold, pregTail, i * colAlign);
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
        __local_mem__ float* xFp32Tmp, __local_mem__ float* xReduceUb, __local_mem__ float* tmpUb, uint16_t curRows,
        uint32_t colAlign, uint32_t reduceNum)
    {
        uint32_t binaryAddQuotient = binAddQuotient;
        uint16_t binaryAddQuotientLoop = (binaryAddQuotient + FUSED_VL_FP32 - 1) / FUSED_VL_FP32;

        uint32_t lastBinaryAddNum = binaryAddQuotient / FUSED_VL_FP32;
        uint32_t lastBinaryAddNumAlign = (binaryAddQuotientLoop + FUSED_BLK_B32 - 1) / FUSED_BLK_B32 * FUSED_BLK_B32;

        uint32_t binaryAddRemainder = reduceNum - binaryAddQuotient;
        uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + FUSED_VL_FP32 - 1) / FUSED_VL_FP32;
        uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / FUSED_VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> xFold;
            RegTensor<float> sumReg;
            RegTensor<float> vMean;
            RegTensor<float> onesReg;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;
            AscendC::MicroAPI::Duplicate(onesReg, float(1.0), pregOne);

            for (uint16_t i = 0; i < curRows; ++i) {
                uint32_t baseOffset = i * colAlign;
                for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                    uint32_t off = r * FUSED_VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregFull, off);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddQuotient, xFold, pregFull, off);
                    AscendC::MicroAPI::Mul(x, x, x, pregFull);
                    AscendC::MicroAPI::Mul(xFold, xFold, xFold, pregFull);
                    AscendC::MicroAPI::Add(sumReg, x, xFold, pregFull);
                    AscendC::MicroAPI::ReduceSum(vMean, sumReg, pregFull);
                    AscendC::MicroAPI::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + r), vMean, pregOne);
                }
                uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * FUSED_VL_FP32;
                for (uint16_t r = 0;
                     r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
                    uint16_t off = baseOffset;
                    pregLoop = UpdateMask<float>(sregRemainder);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddRemainderFloorLoop * FUSED_VL_FP32, x, pregFull, off);
                    LoadTensorForDtypeTIn<float>(
                        xFp32Tmp + binaryAddRemainderFloorLoop * FUSED_VL_FP32 + binaryAddQuotient, xFold, pregLoop, off);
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
                    uint32_t off = r * FUSED_VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddRemainderCeilLoop * FUSED_VL_FP32, x, pregFull, off);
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
                lastBinaryAddNum -= FUSED_VL_FP32;
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    AscendC::MicroAPI::DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    AscendC::MicroAPI::DataCopy(
                        xFold, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + FUSED_VL_FP32));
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
        LocalTensor<float>& xReduceLocal, LocalTensor<float>& rstdLocal, uint32_t curRows, float avgFac,
        float eps)
    {
        static constexpr float POS_INF = 3.40282366920938E+38;
        static constexpr float SCALAR1 = -0.5;
        static constexpr float SCALAR2 = 1.5;
        static constexpr float SCALAR3 = 0.5;
        static constexpr float SCALAR0 = -99.99;

        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* xReduceUb = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        uint16_t loopRows = static_cast<uint16_t>((curRows + FUSED_VL_FP32 - 1) / FUSED_VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> var;
            RegTensor<float> rstd;
            RegTensor<float> r;
            RegTensor<float> y;
            RegTensor<float> s;
            RegTensor<float> t;
            RegTensor<float> one;
            RegTensor<float> scalar1;
            RegTensor<float> t1;
            RegTensor<float> t2;
            RegTensor<float> t3;
            RegTensor<float> t4;
            RegTensor<float> scalarInf;
            RegTensor<float> scalarZero;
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
                AscendC::MicroAPI::DataCopy(var, xReduceUb + i * FUSED_VL_FP32);
                AscendC::MicroAPI::Muls(var, var, avgFac, pregLoop);
                AscendC::MicroAPI::Adds(var, var, eps, pregLoop);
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
                AscendC::MicroAPI::DataCopy(rstdInUb + i * FUSED_VL_FP32, rstd, pregLoop);
            }
        }
    }

    // ========================================================================
    // MxQuant computation functions (from dynamic_mx_quant_tail_axis_fp8.h)
    // ========================================================================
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
            AscendC::MicroAPI::Duplicate(expMaskBF16, MX_MAX_EXP_FOR_BF16);

            AscendC::MicroAPI::RegTensor<uint16_t> invalidMaskFP16;
            AscendC::MicroAPI::Duplicate(invalidMaskFP16, MX_INVALID_FLOAT16);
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
                    vdExp0, vdExp1, srcAddr, vlForHalfNumber * MX_DIGIT_TWO);
                if constexpr (DynamicMxQuant::IsSame<T_X, half>::value) {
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
    }

    __aicore__ inline void MxQuantComputeMaxExpcuBLAS(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<uint16_t> absMask16Bit;
            AscendC::MicroAPI::Duplicate(absMask16Bit, MX_ABS_MASK_FOR_16BIT);
            AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
            AscendC::MicroAPI::MaskReg scaleMask1;
            AscendC::MicroAPI::UnalignReg u1;
            for (uint16_t i = 0; i < loopNum; i++) {
                scaleMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    vdExp0, vdExp1, srcAddr, vlForHalfNumber * MX_DIGIT_TWO);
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
    }

    __aicore__ inline void MxQuantComputeScaleOCP(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint16_t> expMask;
            AscendC::MicroAPI::Duplicate(expMask, MX_MAX_EXP_FOR_BF16);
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
            AscendC::MicroAPI::Duplicate(scaleBias, MX_BF16_EXP_BIAS);
            AscendC::MicroAPI::RegTensor<uint16_t> halfScale;
            AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
            AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MX_MAX_EXP_FOR_FP8);
            AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
            AscendC::MicroAPI::Duplicate(zeroRegTensor, static_cast<uint16_t>(0));
            AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
            AscendC::MicroAPI::Duplicate(nanRegTensor, MX_NAN_CUSTOMIZATION);
            AscendC::MicroAPI::MaskReg invalidDataMask;
            AscendC::MicroAPI::MaskReg specialDataMask;
            AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;
            AscendC::MicroAPI::Duplicate(specialExpRegTensor, MX_SPECIAL_EXP_THRESHOLD);
            for (uint16_t i = 0; i < loopNumScale; i++) {
                preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);
                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    vdMaxExp, maxExpAddr, vlForHalfNumber);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);
                AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

                AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
                AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, MX_SHR_NUM_FOR_BF16, preMaskScale);

                AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                    mxScaleLocalAddr, scaleValue, vlForHalfNumber / MX_DIGIT_TWO, preMaskScale);

                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
                AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    halfScaleLocalAddr, halfScale, vlForHalfNumber, preMaskScale);
            }
        }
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
            AscendC::MicroAPI::Duplicate(manMaskFP32, MX_MAN_MASK_FLOAT);
            AscendC::MicroAPI::RegTensor<uint32_t> expMask;
            AscendC::MicroAPI::Duplicate(expMask, MX_MAX_EXP_FOR_FP32);
            AscendC::MicroAPI::RegTensor<uint32_t> zeroRegTensor32;
            AscendC::MicroAPI::Duplicate(zeroRegTensor32, static_cast<uint32_t>(0));
            AscendC::MicroAPI::RegTensor<uint32_t> scaleBias;
            AscendC::MicroAPI::Duplicate(scaleBias, MX_FP32_EXP_BIAS_CUBLAS);
            AscendC::MicroAPI::RegTensor<uint32_t> nanRegTensor;
            AscendC::MicroAPI::Duplicate(nanRegTensor, MX_NAN_CUSTOMIZATION_PACK);
            AscendC::MicroAPI::RegTensor<uint32_t> fp8NanRegTensor;
            AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MX_MAX_EXP_FOR_FP8_IN_FP32);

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

            uint32_t zeroForAll = 0x00000000;
            uint32_t Exp254 = 0x000000fe;
            uint32_t halfForMan = 0x00400000;

            for (uint16_t i = 0; i < loopNumScale4NV; i++) {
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
                AscendC::MicroAPI::ShiftRights(exp32, max32, MX_SHR_NUM_FOR_FP32, preMaskScale);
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
                    mxScaleLocalAddr, expOut, vlForFloat32Number / MX_DIGIT_TWO, maskHalf);

                AscendC::MicroAPI::ShiftLefts(extractExp, extractExp, MX_SHR_NUM_FOR_BF16, preMaskScale);
                AscendC::MicroAPI::Sub(halfScale, scaleBias, extractExp, preMaskScale);
                AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(recExpOut, halfScale);

                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    halfScaleLocalAddr, recExpOut, vlForFloat32Number, maskHalf);
            }
        }
    }

    template <AscendC::RoundMode toBf16RoundMode = RoundMode::CAST_TRUNC,
              AscendC::RoundMode roundMode = RoundMode::CAST_RINT>
    __aicore__ inline void MxQuantComputeData(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        uint32_t totalCountInUB2 = totalCountInUB * MX_DIGIT_TWO;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::MaskReg dataMask2;
            AscendC::MicroAPI::MaskReg dataMask3;
            AscendC::MicroAPI::MaskReg dataMask4;
            AscendC::MicroAPI::MaskReg maskAll =
                AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<float> floatScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
            AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
            AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
            AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP8Zero;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP8One;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP8Zero;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP8One;
            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
                AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            dataMask1 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask2 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask3 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask4 = AscendC::MicroAPI::CreateMask<T_X>();
            for (uint16_t i = 0; i < loopNum; i++) {
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    vdExp0, vdExp1, srcAddr, vlForHalfNumber * MX_DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce);
                if constexpr (DynamicMxQuant::IsSame<T_X, half>::value) {
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(
                        floatScaleForMul, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
                    AscendC::MicroAPI::Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, dataMask3);
                    AscendC::MicroAPI::Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, dataMask4);
                    AscendC::MicroAPI::Interleave(vdExp0FP32Zero, vdExp0FP32One, vdExp0FP32Zero, vdExp0FP32One);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask1);
                    AscendC::MicroAPI::Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatScaleForMul, dataMask3);
                    AscendC::MicroAPI::Mul(vdExp1FP32One, vdExp1FP32One, floatScaleForMul, dataMask4);
                    AscendC::MicroAPI::Interleave(vdExp1FP32Zero, vdExp1FP32One, vdExp1FP32Zero, vdExp1FP32One);
                    AscendC::MicroAPI::Interleave(vdExp0FP32Zero, vdExp1FP32Zero, vdExp0FP32Zero, vdExp1FP32Zero);
                    AscendC::MicroAPI::Interleave(vdExp0FP32One, vdExp1FP32One, vdExp0FP32One, vdExp1FP32One);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp0FP8One, vdExp1FP32Zero, dataMask3);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp1FP8Zero, vdExp0FP32One, dataMask4);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp1FP8One, vdExp1FP32One, dataMask4);
                } else {
                    AscendC::MicroAPI::Mul(vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0FP32Zero, vdExp0FP32One, vdExp0FP32Zero, vdExp0FP32One);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp0FP8One, vdExp0FP32One, dataMask3);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
                    AscendC::MicroAPI::Interleave(vdExp1FP32Zero, vdExp1FP32One, vdExp1FP32Zero, vdExp1FP32One);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
                    AscendC::MicroAPI::Cast<T_Y, float, castTrait32to8>(vdExp1FP8One, vdExp1FP32One, dataMask4);
                }
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8Zero, MX_OUT_ELE_NUM_ONE_BLK, dataMask3);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8One, MX_OUT_ELE_NUM_ONE_BLK, dataMask3);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP8Zero, MX_OUT_ELE_NUM_ONE_BLK, dataMask4);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP8One, MX_OUT_ELE_NUM_ONE_BLK, dataMask4);
            }
        }
    }

    __aicore__ inline void MxQuantDeletePadData(
        __ubuf__ int8_t* outLocalAddr, __ubuf__ int8_t* outBufferLocalAddr, uint16_t loopNum,
        uint32_t inputUpdateStride, uint32_t outputUpdateStride)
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
    }

    // ========================================================================
    // DMA functions
    // ========================================================================
    __aicore__ inline void CopyInXMultiMoveAlign(uint64_t offset, uint32_t curCols, uint32_t curRows)
    {
        LocalTensor<T_X> xLocal1 = inQueueX1.AllocTensor<T_X>();
        LocalTensor<T_X> xLocal2 = inQueueX2.AllocTensor<T_X>();
        DataCopyExtParams extParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol * sizeof(T_X)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>((numColAlign - curCols) * sizeof(T_X) / ALIGN_32_FACTOR),
            0
        };
        DataCopyPadExtParams<T_X> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T_X>(0.0)};
        DataCopyPad(xLocal1, x1Gm[offset], extParams, padParams);
        DataCopyPad(xLocal2, x2Gm[offset], extParams, padParams);
        inQueueX1.EnQue(xLocal1);
        inQueueX2.EnQue(xLocal2);
    }

    __aicore__ inline void CopyInGammaBetta()
    {
        LocalTensor<T_GAMMA> gammaBettaLocal = inQueueGammaBetta.AllocTensor<T_GAMMA>();

        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(numCol * sizeof(T_GAMMA)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0),
            0
        };
        DataCopyPadExtParams<T_GAMMA> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T_GAMMA>(0.0)};
        gammaLocal = gammaBettaLocal;
        DataCopyPad(gammaLocal, gammaGm, copyParams, padParams);
         if (bettaFlag != 0) {
            bettaLocal = gammaBettaLocal[CeilAlign(numCol, UB_BLOCK_SIZE / sizeof(T_GAMMA))];
            DataCopyPad(bettaLocal, bettaGm, copyParams, padParams);
        }
        inQueueGammaBetta.EnQue(gammaBettaLocal);
        inQueueGammaBetta.DeQue<T_GAMMA>();
    }

    __aicore__ inline void CopyOutX(uint64_t offset, uint32_t curRows, uint32_t colAlign)
    {
        LocalTensor<T_X> xLocal = outQueueX.DeQue<T_X>();
        uint32_t srcStride = (numColAlign - colAlign) * sizeof(T_X) / ALIGN_32_FACTOR;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(numCol * sizeof(T_X)),
            static_cast<uint32_t>(srcStride),
            static_cast<uint32_t>(0),
            0
        };
        DataCopyPad(xOutGm[offset], xLocal, copyParams);
        outQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOutQuantY(LocalTensor<int8_t>& quantYLocal, uint64_t gmOffset, uint32_t curRows)
    {
        // FP8 output: numCol bytes per row (1 byte per element)
        uint64_t validBytesPerRow = numCol;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(validBytesPerRow),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0),
            0
        };
        DataCopyPad<uint8_t, PaddingMode::Compact>(
            yFp8Gm[gmOffset], quantYLocal.template ReinterpretCast<uint8_t>(), copyParams);
        outQueueQuantY.EnQue(quantYLocal);
        quantYLocal = outQueueQuantY.DeQue<int8_t>();
    }

    __aicore__ inline void CopyOutMxScale(LocalTensor<uint16_t>& mxScaleLocal, uint32_t rowRepeat, uint32_t curRows)
    {
        // MxScale: mxScaleSize bytes per row (1 byte per scale element)
        // mxScaleLocal contains uint8_t packed scale values (DIST_PACK_B16 produces packed uint8)
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(mxScaleSize),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0),
            0
        };
        DataCopyPad<uint8_t, PaddingMode::Compact>(
            mxScaleGm[rowRepeat * rowFactor * mxScaleSize],
            mxScaleLocal.template ReinterpretCast<uint8_t>(), copyParams);
        mxScaleQueue.EnQue(mxScaleLocal);
        mxScaleLocal = mxScaleQueue.DeQue<uint16_t>();
    }

    // ========================================================================
    // Member variables
    // ========================================================================
private:
    TPipe* pPipe = nullptr;

    // AddRmsNorm queues and buffers
    TQue<QuePosition::VECIN, 1> inQueueX1;
    TQue<QuePosition::VECIN, 1> inQueueX2;
    TQue<QuePosition::VECIN, 1> inQueueGammaBetta;
    TQue<QuePosition::VECOUT, 1> outQueueX;
    TQue<QuePosition::VECOUT, 1> outQueueRstd;
    TBuf<TPosition::VECCALC> xReduceBuff;
    TBuf<TPosition::VECCALC> xFp32Buff;
    TBuf<TPosition::VECCALC> binaryAddBuf;

    // Fusion buffer: Y stays in UB (not a queue)
    TBuf<TPosition::VECCALC> yBuff;

    // MxQuant buffers
    TBuf<TPosition::VECCALC> maxExpBuff;
    TBuf<TPosition::VECCALC> halfScaleBuff;
    TQue<QuePosition::VECOUT, 1> outQueueQuantY;
    TQue<QuePosition::VECOUT, 1> mxScaleQueue;
    TBuf<TPosition::VECCALC> outBuff;

    LocalTensor<T_GAMMA> gammaLocal;
    LocalTensor<T_GAMMA> bettaLocal

    // GM tensors
    GlobalTensor<T_X> x1Gm;
    GlobalTensor<T_X> x2Gm;
    GlobalTensor<T_X> gammaGm;
    GlobalTensor<T_X> bettaGm;
    GlobalTensor<T_X> xOutGm;
    GlobalTensor<float> rstdGm;
    GlobalTensor<uint8_t> yFp8Gm;     // FP8 quantized output
    GlobalTensor<uint8_t> mxScaleGm;   // MX scale output

    // AddRmsNorm tiling parameters
    uint64_t numRow;
    uint64_t numCol;
    uint64_t numColAlign;
    uint64_t blockFactor;
    uint64_t rowFactor;
    uint64_t binAddQuotient;
    float epsilon;
    float avgFactor;
    uint64_t rowWork{1};

    // MxQuant tiling parameters
    int64_t roundMode;
    int64_t dstType;
    int64_t blockSize;
    int64_t scaleAlg;
    int64_t blockSizeNumInAxis;
    int64_t isPad;
    int64_t tailBlockSize;
    int64_t mxScaleSize;

    uint32_t bettaFlag;
    uint32_t rstdFlag;

    // MxQuant derived constants
    uint16_t f8Emax;
    uint32_t vlForHalfNumber;
    uint32_t vlForFloat32Number;
    uint32_t dtypeMax;
    uint16_t elementAfterReduce;
};

} // namespace AddRmsNormDynamicMxQuant
#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H
