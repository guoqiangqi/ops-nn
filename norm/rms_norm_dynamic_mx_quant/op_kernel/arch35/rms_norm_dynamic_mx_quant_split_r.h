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
 * \file rms_norm_dynamic_mx_quant_split_r.h
 * \brief RmsNorm dynamic mx quant split r template
 */
#ifndef RMS_NORM_DYNAMIC_MX_QUANT_SPLIT_R_H
#define RMS_NORM_DYNAMIC_MX_QUANT_SPLIT_R_H
#include "rms_norm_dynamic_mx_quant_common.h"

namespace RmsNormDynamicMxQuantNs {
using namespace AscendC;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;

template <typename T_X, typename T_GAMMA, typename T_Y, bool isOptimizeMode>
class RmsNormDynamicMxQuantSplitR {
public:
    __aicore__ inline RmsNormDynamicMxQuantSplitR(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mxScale, GM_ADDR rstd,
        const RmsNormDynamicMxQuantSplitRTilingData* tilingData)
    {
        tilingData_ = tilingData;
        blockIdx_ = GetBlockIdx();

        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

#if (__NPU_ARCH__ == 3510)
        oriOverflowMode_ = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)beta);
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y);
        mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale);
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd);

        pipe_->InitBuffer(inQueueX_, DOUBLE_BUFFER, tilingData_->nFactor * sizeof(T_X));
        pipe_->InitBuffer(inQueueGamma_, DOUBLE_BUFFER, tilingData_->nFactor * sizeof(T_GAMMA));
        pipe_->InitBuffer(inQueueBeta_, DOUBLE_BUFFER, tilingData_->nFactor * sizeof(T_GAMMA));
        pipe_->InitBuffer(outQueueRstd_, DOUBLE_BUFFER, tilingData_->mFactor * sizeof(float));

        pipe_->InitBuffer(xFp32Buf_, tilingData_->nFactor * sizeof(float));
        pipe_->InitBuffer(workLocalBuf_, ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level1Buf_, ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level2Buf_, ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level3Buf_, ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(tempBuf_, VL_FP32 * sizeof(float));

        // quant
        pipe_->InitBuffer(normOutBuf_, tilingData_->nFactor * sizeof(T_X)); // tilingData_->nFactor 32 block对齐

        int64_t yOutBufSize = ops::CeilAlign(tilingData_->mFactor, DIGIT_FOUR) * tilingData_->nFactor * sizeof(uint8_t);
        pipe_->InitBuffer(yOutQueue_, DOUBLE_BUFFER, yOutBufSize);

        int64_t scaleBufSize = ops::CeilAlign(
            static_cast<int64_t>(tilingData_->mFactor * tilingData_->nFactor / 32 * sizeof(T_X)),
            static_cast<int64_t>(UB_BLOCK_SIZE));

        if (tilingData_->needPadScale) {
            pipe_->InitBuffer(mxScaleOutTmpBuffer_, scaleBufSize);
        }
        pipe_->InitBuffer(mxScaleOutQueue_, DOUBLE_BUFFER, scaleBufSize);
        pipe_->InitBuffer(maxExpBuffer_, scaleBufSize);
        pipe_->InitBuffer(maxhalfScaleBuffer_, scaleBufSize);

        if (tilingData_->needPadN) {
            int64_t yOutTmpBufSize = tilingData_->mFactor * tilingData_->nFactor * sizeof(uint8_t);
            pipe_->InitBuffer(yOutTmpBuffer_, yOutTmpBufSize);
        }

        elementAfterReduce_ = Ops::Base::GetVRegSize() / UB_BLOCK_SIZE;
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tilingData_->usedCoreNum) {
            return;
        }

        int64_t usedTailCores = blockIdx_ < tilingData_->mTailCores ? blockIdx_ : tilingData_->mTailCores;

        int64_t xGmOffset = (blockIdx_ * tilingData_->mPerCore + usedTailCores) * tilingData_->numN;
        int64_t rstdGmOffset = blockIdx_ * tilingData_->mPerCore + usedTailCores;
        int64_t mxScaleGmOffset =
            (blockIdx_ * tilingData_->mPerCore + usedTailCores) * tilingData_->nMxblockNumAlignedTwo;

        int64_t curM = tilingData_->mPerCore;
        curM = blockIdx_ < tilingData_->mTailCores ? (curM + 1) : curM;

        int64_t curMLoop = ops::CeilDiv(curM, tilingData_->mFactor);
        int64_t mUbTail = curM - (curMLoop - 1) * tilingData_->mFactor;

        for (int64_t i = 0; i < curMLoop; i++) {
            int64_t curM = (i == (curMLoop - 1)) ? mUbTail : tilingData_->mFactor;
            int64_t xOffset = xGmOffset + i * tilingData_->mFactor * tilingData_->numN;
            int64_t rstdOffset = rstdGmOffset + i * tilingData_->mFactor;
            int64_t mxScaleOffset = mxScaleGmOffset + i * tilingData_->mFactor * tilingData_->nMxblockNumAlignedTwo;

            ComputeRmsNormAndQuant(curM, rstdOffset, xOffset, mxScaleOffset);
        }
    }

    __aicore__ inline void ComputeRmsNormAndQuant(
        int64_t curM, int64_t rstdOffset, int64_t xOffset, int64_t scaleOffset)
    {
        uint32_t colRepeats = ops::CeilDiv(tilingData_->numN, (int64_t)tilingData_->nFactor);

        LocalTensor<float> rstdLocal = outQueueRstd_.AllocTensor<float>();
        Duplicate(rstdLocal, (float)0.0, tilingData_->mFactor);

        for (uint32_t row = 0; row < curM; row++) {
            uint32_t split = tilingData_->nLoop * tilingData_->nFactor;
            uint32_t colTail = tilingData_->numN - split;
            uint32_t tail = colTail % tilingData_->nFactor;
            uint32_t tailLoop = colTail / tilingData_->nFactor;
            uint32_t masterLoop = tail != 0 ? 1 : 0;
            masterLoop = tilingData_->nLoop - tailLoop - masterLoop;
            uint64_t offsets = xOffset + row * tilingData_->numN;
            ComputeFormer(offsets, rstdLocal, row, masterLoop, tailLoop, tail);
        }

        ComputeRstd(rstdLocal, tilingData_->epsilon, tilingData_->avgFactor, curM);

        for (uint32_t repeat = 0; repeat < colRepeats; repeat++) {
            uint32_t remain = tilingData_->numN - repeat * tilingData_->nFactor;
            uint32_t calColNum = remain < tilingData_->nFactor ? remain : tilingData_->nFactor;

            int64_t offsetX = xOffset + repeat * tilingData_->nFactor;
            int64_t offsetScale = scaleOffset + repeat * tilingData_->nFactor / 32;

            ComputeLatter(offsetX, offsetScale, curM, repeat, rstdLocal, calColNum);
        }

        outQueueRstd_.EnQue<float>(rstdLocal);
        CopyOutRstd(rstdOffset, curM);
    }

    /*!
     * rstd = 1 / sqrt(mean / n + epsilon)
     * @param rstdLocal store mean value Tensor
     * @param epsilon RmsNorm's attr
     * @param count The num of mean
     * @return void
     */
    __aicore__ inline void ComputeRstd(LocalTensor<float>& rstdLocal, float epsilon, float avgFactor, uint32_t count)
    {
        __local_mem__ float* rstdLocalAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();

        uint32_t calCount = count;
        uint32_t sreg = (uint32_t)calCount;
        uint16_t repeatTimes = CeilDivision(calCount, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> vReg, srcReg, dstReg;
            MaskReg maskReg;
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                DataCopy(srcReg, rstdLocalAddr + i * VL_FP32);
                Muls(srcReg, srcReg, avgFactor, maskReg);
                Adds(dstReg, srcReg, epsilon, maskReg);
                Sqrt(vReg, dstReg, maskReg);
                Duplicate(srcReg, float(1.0), maskReg);
                Div(dstReg, srcReg, vReg, maskReg);
                DataCopy(rstdLocalAddr + i * VL_FP32, dstReg, maskReg);
            }
        }
    }

private:
    __aicore__ inline void CopyInX(uint64_t offset, uint32_t count, uint32_t left = 0, uint32_t right = 0)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyPadExtParams<T_X> padParams{
            true,                        // isPad
            static_cast<uint8_t>(left),  // leftPadding
            static_cast<uint8_t>(right), // rightPadding
            static_cast<T_X>(0.0)        // paddingValue
        };
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = count * sizeof(T_X);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeFormerHandle(
        LocalTensor<float>& dstLocal, uint64_t srcOffset, uint64_t dstOffset, uint32_t count, uint32_t power)
    {
        uint32_t calCount = ops::CeilAlign((uint64_t)(count * sizeof(T_X)), ALIGN_32_FACTOR) / sizeof(T_X);
        CopyInX(srcOffset, count, 0, calCount - count);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
        LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        uint32_t calNum = ops::CeilAlign((uint64_t)(count * sizeof(T_X)), ALIGN_512_FACTOR) / sizeof(T_X);
        if (calNum - calCount > 0) {
            Duplicate(xLocal[calCount], (T_X)0.0, calNum - calCount);
        }
        ComputeFormerImplV2(dstLocal, xLocal, workLocal, dstOffset, calNum, power);
        inQueueX_.FreeTensor(xLocal);
    }

    template <typename T>
    __aicore__ inline void ComputeFormerImplV2(
        LocalTensor<float>& dstLocal, LocalTensor<T>& xLocal, LocalTensor<float>& workLocal, uint32_t offset,
        uint32_t count, uint32_t powerSplit)
    {
        uint32_t remainTile = count - powerSplit;
        uint32_t remainSreg = remainTile;
        uint16_t remainRepeats = remainTile / (2 * V_LENGTH);

        uint32_t masterTile = powerSplit - remainTile;
        uint32_t masterSreg = masterTile;
        uint16_t masterRepeats = masterTile / (2 * V_LENGTH);

        uint32_t mergeTile = powerSplit / (2 * V_LENGTH);
        uint32_t mergeSreg = mergeTile;
        uint16_t mergeRepeats = mergeTile / (2 * V_LENGTH);

        uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;
        uint32_t meanSreg = meanTile;

        __local_mem__ T* mainAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
        __local_mem__ T* tailAddr = (__ubuf__ T*)xLocal.GetPhyAddr() + int64_t(powerSplit);
        __local_mem__ T* masterAddr = (__ubuf__ T*)xLocal.GetPhyAddr() + int64_t(remainTile);

        __local_mem__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
        __local_mem__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> mainA, mainB, tailA, tailB, vMean, vDupReg, rstdReg;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;

            for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
                pregLoop = UpdateMask<float>(remainSreg);
                LoadForHandleRemainV2(
                    mainAddr, tailAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, tailA, tailB,
                    pregLoop);
                Add(mainA, mainA, tailA, pregLoop);
                Add(mainB, mainB, tailB, pregLoop);
                Add(mainA, mainA, mainB, pregLoop);
                ReduceSum(vMean, mainA, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
            }
            for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
                pregLoop = UpdateMask<float>(masterSreg);
                LoadForHandleMasterV2(
                    masterAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, pregLoop);
                Add(mainA, mainA, mainB, pregLoop);
                ReduceSum(vMean, mainA, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vMean, pregMerge);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
                pregLoop = UpdateMask<float>(mergeSreg);
                DataCopy(mainA, workAddr + (i * 2 + 0) * V_LENGTH);
                DataCopy(mainB, workAddr + (i * 2 + 1) * V_LENGTH);
                Add(mainA, mainA, mainB, pregLoop);
                ReduceSum(vMean, mainA, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            {
                pregLoop = UpdateMask<float>(meanSreg);
                DataCopy(mainA, workAddr + 0);
                ReduceSum(vMean, mainA, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
            }
        }
    }

    template <typename T>
    __aicore__ inline void LoadForHandleMasterV2(
        __local_mem__ T* masterAddr, uint16_t offset1, uint16_t offset2, RegTensor<float>& mainA,
        RegTensor<float>& mainB, MaskReg& pregLoop)
    {
        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> xFp16MainA, xFp16MainB;
            DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16MainA, masterAddr + offset1);
            DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16MainB, masterAddr + offset2);
            Cast<float, half, castTraitB162B32>(mainA, xFp16MainA, pregLoop);
            Cast<float, half, castTraitB162B32>(mainB, xFp16MainB, pregLoop);
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> xBFp16MainA, xBFp16MainB;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainA, masterAddr + offset1);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainB, masterAddr + offset2);
            Cast<float, bfloat16_t, castTraitB162B32>(mainA, xBFp16MainA, pregLoop);
            Cast<float, bfloat16_t, castTraitB162B32>(mainB, xBFp16MainB, pregLoop);
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
        } else {
            DataCopy(mainA, masterAddr + offset1);
            DataCopy(mainB, masterAddr + offset2);
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
        }
    }

    template <typename T>
    __aicore__ inline void LoadForHandleRemainV2(
        __local_mem__ T* mainAddr, __local_mem__ T* tailAddr, uint16_t offset1, uint16_t offset2,
        RegTensor<float>& mainA, RegTensor<float>& mainB, RegTensor<float>& tailA, RegTensor<float>& tailB,
        MaskReg& pregLoop)
    {
        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> xFp16MainA, xFp16MainB, xFp16TailA, xFp16TailB;
            DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16MainA, mainAddr + offset1);
            DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16MainB, mainAddr + offset2);
            DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16TailA, tailAddr + offset1);
            DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16TailB, tailAddr + offset2);
            Cast<float, half, castTraitB162B32>(mainA, xFp16MainA, pregLoop);
            Cast<float, half, castTraitB162B32>(mainB, xFp16MainB, pregLoop);
            Cast<float, half, castTraitB162B32>(tailA, xFp16TailA, pregLoop);
            Cast<float, half, castTraitB162B32>(tailB, xFp16TailB, pregLoop);
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
            Mul(tailA, tailA, tailA, pregLoop);
            Mul(tailB, tailB, tailB, pregLoop);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> xBFp16MainA, xBFp16MainB, xBFp16TailA, xBFp16TailB;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainA, mainAddr + offset1);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainB, mainAddr + offset2);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16TailA, tailAddr + offset1);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16TailB, tailAddr + offset2);
            Cast<float, bfloat16_t, castTraitB162B32>(mainA, xBFp16MainA, pregLoop);
            Cast<float, bfloat16_t, castTraitB162B32>(mainB, xBFp16MainB, pregLoop);
            Cast<float, bfloat16_t, castTraitB162B32>(tailA, xBFp16TailA, pregLoop);
            Cast<float, bfloat16_t, castTraitB162B32>(tailB, xBFp16TailB, pregLoop);
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
            Mul(tailA, tailA, tailA, pregLoop);
            Mul(tailB, tailB, tailB, pregLoop);
        } else {
            DataCopy(mainA, mainAddr + offset1);
            DataCopy(mainB, mainAddr + offset2);
            DataCopy(tailA, tailAddr + offset1);
            DataCopy(tailB, tailAddr + offset2);
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
            Mul(tailA, tailA, tailA, pregLoop);
            Mul(tailB, tailB, tailB, pregLoop);
        }
    }

    __aicore__ inline void ComputeFormer(
        uint64_t xOffset, LocalTensor<float> dstLocal, uint32_t position, uint32_t masterLoop, uint32_t tailLoop,
        uint32_t tail)
    {
        uint64_t offset{xOffset};
        uint32_t loop = 0;
        uint32_t level1{0};
        uint32_t level2{0};
        uint32_t level3{0};
        LocalTensor<float> level1Local = level1Buf_.Get<float>();
        LocalTensor<float> level2Local = level2Buf_.Get<float>();
        LocalTensor<float> level3Local = level3Buf_.Get<float>();
        LocalTensor<float> tempLocal = tempBuf_.Get<float>();
        Duplicate(level1Local, (float)0.0, NormCommon::ONCE_VECTOR_SIZE);
        Duplicate(level2Local, (float)0.0, NormCommon::ONCE_VECTOR_SIZE);
        Duplicate(level3Local, (float)0.0, NormCommon::ONCE_VECTOR_SIZE);
        // stage1: 处理整尾块逻辑
        for (uint32_t repeat = 0; repeat < tailLoop; repeat++) {
            ComputeFormerHandle(tempLocal, offset, 0, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;

            ComputeFormerHandle(tempLocal, offset, 1, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;

            ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
            level1 += 1;
            ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
            loop += 1;
        }
        // stage2: 处理非整尾块逻辑
        if (tail > 0 && tail <= tilingData_->nFactor / CONST_FACTOR_2) {
            ComputeFormerHandle(
                tempLocal, offset, 0, tilingData_->nFactor / CONST_FACTOR_2 + tail,
                tilingData_->nFactor / CONST_FACTOR_2);
            offset += tilingData_->nFactor / CONST_FACTOR_2 + tail;

            ComputeFormerHandle(
                tempLocal, offset, 1, tilingData_->nFactor / CONST_FACTOR_2, tilingData_->nFactor / CONST_FACTOR_2);
            offset += tilingData_->nFactor / CONST_FACTOR_2;

            ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
        } else if (tail > tilingData_->nFactor / CONST_FACTOR_2) {
            ComputeFormerHandle(tempLocal, offset, 0, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;

            ComputeFormerHandle(tempLocal, offset, 1, tail, tilingData_->nFactor / CONST_FACTOR_2);
            offset += tail;

            ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
        }
        level1 += 1;
        ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
        loop += 1;
        // stage3: 处理主块逻辑
        for (uint32_t repeat = 0; repeat < masterLoop; repeat++) {
            ComputeFormerHandle(level1Local, offset, level1, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;
            level1 += 1;
            ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
            loop += 1;
        }
        ComputeMultiLevelRstd<false>(dstLocal, position, level1Local, level2Local, level3Local, level1, level2, level3);
    }

    /*!
     * The num of each level elements is 256, ReduceSum these elements and store to the next level.
     * @param level1Local level1Tensor
     * @param level2Local level2Tensor
     * @param level3Local level3Tensor
     * @param level1 level1 elements
     * @param level2 level2 elements
     * @param level3 level3 elements
     * @return void
     */
    __aicore__ inline void ComputeMultiLevelReduce(
        LocalTensor<float>& level1Local, LocalTensor<float>& level2Local, LocalTensor<float>& level3Local,
        uint32_t& level1, uint32_t& level2, uint32_t& level3)
    {
        if (level1 == NormCommon::ONCE_VECTOR_SIZE) {
            LevelMergeRstd<false>(level2Local, level1Local, level2, NormCommon::ONCE_VECTOR_SIZE);
            level1 = 0;
            level2 += 1;
        }
        if (level2 == NormCommon::ONCE_VECTOR_SIZE) {
            LevelMergeRstd<false>(level3Local, level2Local, level3, NormCommon::ONCE_VECTOR_SIZE);
            level2 = 0;
            level3 += 1;
        }
    }

    __aicore__ inline void ComputeSum(
        LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal, uint32_t offset, uint32_t count)
    {
        uint32_t meanTile = count;
        uint32_t meanSreg = meanTile;

        __local_mem__ float* srcAddr = (__ubuf__ float*)srcLocal.GetPhyAddr();
        __local_mem__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> vReg, vMean;
            MaskReg pregLoop;
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            {
                pregLoop = UpdateMask<float>(meanSreg);
                DataCopy(vReg, srcAddr + 0);
                ReduceSum(vMean, vReg, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
            }
        }
    }

    __aicore__ inline void CopyInGammaBeta(uint32_t colRepeat, uint32_t calColNum)
    {
        DataCopyPadExtParams<T_GAMMA> padParams;
        padParams.isPad = false;
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = calColNum * sizeof(T_GAMMA);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        int64_t gammaOffset = colRepeat * tilingData_->nFactor;

        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.AllocTensor<T_GAMMA>();
        DataCopyPad(gammaLocal, gammaGm_[gammaOffset], copyParams, padParams);
        inQueueGamma_.EnQue(gammaLocal);

        if (tilingData_->hasInputBeta) {
            LocalTensor<T_GAMMA> betaLocal = inQueueBeta_.AllocTensor<T_GAMMA>();
            DataCopyPad(betaLocal, betaGm_[gammaOffset], copyParams, padParams);
            inQueueBeta_.EnQue(betaLocal);
        }
    }

    __aicore__ inline void ComputeLatter(
        int64_t offsetX, int64_t offsetScale, uint32_t calRowNum, uint32_t colRepeat, LocalTensor<float>& rstdLocal,
        uint32_t calColNum)
    {
        CopyInGammaBeta(colRepeat, calColNum);
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.DeQue<T_GAMMA>();
        LocalTensor<T_GAMMA> betaLocal;
        if (tilingData_->hasInputBeta) {
            betaLocal = inQueueBeta_.DeQue<T_GAMMA>();
        }

        bool isColTail = calColNum != tilingData_->nFactor;
        bool needPadScale = isColTail && tilingData_->needPadScale;
        bool needPadN = isColTail && tilingData_->needPadN;

        int64_t curNMxblockNum = (calColNum + tilingData_->mxBlockSize) / tilingData_->mxBlockSize;

        for (uint32_t row = 0; row < calRowNum; row++) {
            int64_t xOffset = offsetX + row * tilingData_->numN + colRepeat * tilingData_->nFactor;
            int64_t scaleOffset =
                offsetScale + row * tilingData_->nMxblockNumAlignedTwo + colRepeat * tilingData_->nFactor / 32;
            CopyInX(xOffset, calColNum);
            LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
            // LocalTensor<T_X> yLocal = yOutQueue_.AllocTensor<T_X>();
            LocalTensor<T_X> normOutLocal = normOutBuf_.Get<T_X>();

            uint32_t calCount = ops::CeilAlign((uint64_t)(calColNum * sizeof(T_X)), ALIGN_512_FACTOR) / sizeof(T_X);
            // ComputeLatterY<T_X, T_GAMMA>(xLocal, gammaLocal, normOutLocal, rstdLocal, row, calCount);

            if (tilingData_->needPadN && isColTail) {
                if (tilingData_->hasInputBeta) {
                    ComputeYWithPad<true>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1, calColNum);
                } else {
                    ComputeYWithPad<false>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1, calColNum);
                }
            } else {
                if (tilingData_->hasInputBeta) {
                    ComputeY<true>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1);
                } else {
                    ComputeY<false>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1);
                }
            }

            inQueueX_.FreeTensor(xLocal);
            // yOutQueue_.EnQue<T_X>(normOutLocal);
            // CopyOutY(rowRepeat * tilingData_->mFactor + row, colRepeat, calColNum);

            // quant
#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif

            if (tilingData_->roundMode == MODE_RINT) {
                ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    normOutLocal, 1, calColNum, curNMxblockNum, xOffset, scaleOffset, needPadScale, needPadN);
            } else if (tilingData_->roundMode == MODE_ROUND) {
                ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(
                    normOutLocal, 1, calColNum, curNMxblockNum, xOffset, scaleOffset, needPadScale, needPadN);
            } else if (tilingData_->roundMode == MODE_FLOOR) {
                ComputeMxQuantAndOutput<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(
                    normOutLocal, 1, calColNum, curNMxblockNum, xOffset, scaleOffset, needPadScale, needPadN);
            }

#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode_);
#endif
        }

        inQueueGamma_.FreeTensor(gammaLocal);
        if (tilingData_->hasInputBeta) {
            inQueueBeta_.FreeTensor(betaLocal);
        }
    }

    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeY(
        LocalTensor<T_X> xLocal, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal,
        LocalTensor<float> rstdLocal, LocalTensor<T_X> yLocal, int64_t curM)
    {
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaLocalUbAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaLocalUbAddr;
        if constexpr (hasInputBeta) {
            betaLocalUbAddr = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }

        __local_mem__ float* rstdLocalUbAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yLocalUbAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();
        uint32_t vl_fp32 = static_cast<uint16_t>(VL_FP32);
        uint32_t nNum = static_cast<uint32_t>(tilingData_->nFactor);
        uint16_t mloops = static_cast<uint16_t>(curM);
        uint16_t nloops = static_cast<uint16_t>(ops::CeilDiv(nNum, VL_FP32));
        uint32_t xInputStride = static_cast<uint32_t>(tilingData_->nFactor);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> RstdReg;
            RegTensor<float> gammaReg;
            RegTensor<float> betaReg;
            RegTensor<float> yReg;
            MaskReg pregMask;
            for (uint16_t i = 0; i < mloops; i++) {
                uint32_t sreg = nNum;
                DataCopy<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdLocalUbAddr + i);
                for (uint16_t j = 0; j < nloops; j++) {
                    pregMask = UpdateMask<float>(sreg);
                    uint32_t gammaElemOffset = j * vl_fp32;
                    uint32_t xElemOffset = i * xInputStride + gammaElemOffset;
                    LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, xElemOffset);

                    Mul(yReg, xReg, RstdReg, pregMask);
                    LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaReg, pregMask, gammaElemOffset);
                    Mul(yReg, yReg, gammaReg, pregMask);
                    if constexpr (hasInputBeta) {
                        LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaReg, pregMask, gammaElemOffset);
                        Add(yReg, yReg, betaReg, pregMask);
                    }

                    StoreTensorForDtypeT(yLocalUbAddr, yReg, pregMask, xElemOffset);
                }
            }
        }
    }

    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeYWithPad(
        LocalTensor<T_X> xLocal, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal,
        LocalTensor<float> rstdLocal, LocalTensor<T_X> yLocal, int64_t curM, int64_t curN)
    {
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaLocalUbAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaLocalUbAddr;
        if constexpr (hasInputBeta) {
            betaLocalUbAddr = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }

        __local_mem__ float* rstdLocalUbAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yLocalUbAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();
        uint32_t vl_fp32 = static_cast<uint16_t>(VL_FP32);
        uint32_t nNum = static_cast<uint32_t>(curN);
        uint16_t mloops = static_cast<uint16_t>(curM);
        uint16_t nloops = static_cast<uint16_t>(nNum / VL_FP32);
        uint32_t nTail = nNum - nloops * VL_FP32;
        uint32_t padNum = tilingData_->nMxblockAligned - tilingData_->numN;
        uint32_t lastLoopN = nTail + padNum; // <= 32
        uint32_t xInputStride = static_cast<uint32_t>(tilingData_->nFactor);
        uint32_t yOutputStride = static_cast<uint32_t>(tilingData_->nTailMxblockAligned);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> RstdReg;
            RegTensor<float> gammaReg;
            RegTensor<float> betaReg;
            RegTensor<float> yReg;

            MaskReg pregMask;

            RegTensor<float> xRegLast;
            RegTensor<float> gammaRegLast;
            RegTensor<float> betaRegLast;
            RegTensor<float> yRegLast;
            RegTensor<float> zeroReg;
            MaskReg pregLastLoopMask;
            MaskReg pregTailMask;
            for (uint16_t i = 0; i < mloops; i++) {
                uint32_t sreg = nNum;
                uint32_t sregTail = nTail;
                uint32_t sregLastLoop = lastLoopN;
                DataCopy<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdLocalUbAddr + i);
                for (uint16_t j = 0; j < nloops; j++) {
                    pregMask = UpdateMask<float>(sreg);
                    uint32_t gammaElemOffset = j * vl_fp32;
                    uint32_t xElemOffset = i * xInputStride + gammaElemOffset;
                    uint32_t yElemOffset = i * yOutputStride + gammaElemOffset;
                    LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, xElemOffset);

                    Mul(yReg, xReg, RstdReg, pregMask);
                    LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaReg, pregMask, gammaElemOffset);
                    Mul(yReg, yReg, gammaReg, pregMask);
                    if constexpr (hasInputBeta) {
                        LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaReg, pregMask, gammaElemOffset);
                        Add(yReg, yReg, betaReg, pregMask);
                    }

                    StoreTensorForDtypeT(yLocalUbAddr, yReg, pregMask, yElemOffset);
                }

                // last loop
                pregLastLoopMask = UpdateMask<float>(sregLastLoop);
                pregTailMask = UpdateMask<float>(sregTail);

                uint32_t gammaLastOffset = nloops * vl_fp32;
                uint32_t xLastOffset = i * xInputStride + gammaLastOffset;
                uint32_t yLastOffset = i * yOutputStride + gammaLastOffset;
                LoadTensorForDtypeT<T_X>(xLocalAddr, xRegLast, pregTailMask, xLastOffset);
                Mul(yRegLast, xRegLast, RstdReg, pregTailMask);
                LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaRegLast, pregTailMask, gammaLastOffset);
                Mul<float, MaskMergeMode::ZEROING>(yRegLast, yRegLast, gammaRegLast, pregTailMask);
                if constexpr (hasInputBeta) {
                    LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaRegLast, pregTailMask, gammaLastOffset);
                    Add<float, MaskMergeMode::ZEROING>(yRegLast, yRegLast, betaRegLast, pregTailMask);
                }

                StoreTensorForDtypeT(yLocalUbAddr, yRegLast, pregLastLoopMask, yLastOffset);
            }
        }
    }

    __aicore__ inline void CopyOutRstd(uint32_t rstdOffset, uint32_t calRowNum)
    {
        LocalTensor<float> rstdLocal = outQueueRstd_.DeQue<float>();
        if (tilingData_->hasOutputRstd) {
            DataCopyExtParams copyOutParamsRstd;
            copyOutParamsRstd.blockCount = 1;
            copyOutParamsRstd.blockLen = calRowNum * sizeof(float);
            copyOutParamsRstd.srcStride = 0;
            copyOutParamsRstd.dstStride = 0;
            DataCopyPad(rstdGm_[rstdOffset], rstdLocal, copyOutParamsRstd);
        }
        outQueueRstd_.FreeTensor(rstdLocal);
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeMxQuantAndOutput(
        LocalTensor<T_X> yLocal, int64_t curM, int64_t curN, int64_t curNMxblockNum, int64_t xOffset,
        int64_t scaleOutOffset, bool needPadScale, bool needPadN)
    {
        LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
        uint32_t totalScaleInUB = curM * curNMxblockNum;
        uint32_t totalCountInUB = curM * curNMxblockNum * tilingData_->mxBlockSize;
        uint16_t loopNum = (totalCountInUB + VL_B16 * DIGIT_TWO - 1) / (VL_B16 * DIGIT_TWO);
        uint16_t loopNumScale = (totalScaleInUB + VL_B16 - 1) / VL_B16;
        uint16_t loopNumScale4NV = (totalScaleInUB + VL_FP32 - 1) / VL_FP32;

        auto srcAddr = reinterpret_cast<__ubuf__ T_X*>(yLocal.GetPhyAddr());
        auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());

        LocalTensor<uint16_t> mxScaleLocal = mxScaleOutQueue_.AllocTensor<uint16_t>();
        auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(mxScaleLocal.GetPhyAddr());

        LocalTensor<uint16_t> padMxScaleLocal = mxScaleLocal;
        if (needPadScale) {
            padMxScaleLocal = mxScaleOutTmpBuffer_.Get<uint16_t>();
        }
        auto padMxScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(padMxScaleLocal.GetPhyAddr());

        LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();
        auto halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());

        LocalTensor<int8_t> outLocal = yOutQueue_.AllocTensor<int8_t>();
        auto outLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outLocal.GetPhyAddr());

        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            ComputeMaxExpOCP<T_X>(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScaleOCP<T_X, T_Y>(
                maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
        } else {
            if (tilingData_->scaleAlg == 0) {
                ComputeMaxExpOCP<T_X>(srcAddr, maxExpAddr, totalCountInUB, loopNum);
                ComputeScaleOCP<T_X, T_Y>(
                    maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
            } else {
                ComputeMaxExpcuBLAS<T_X>(srcAddr, maxExpAddr, totalCountInUB, loopNum);
                ComputeScalecuBLAS<T_X, T_Y>(
                    maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale4NV);
            }
        }

        if (needPadScale) {
            auto tmpLocal = reinterpret_cast<__ubuf__ int8_t*>(padMxScaleLocal.GetPhyAddr());
            auto dstLocal = reinterpret_cast<__ubuf__ int8_t*>(mxScaleLocal.GetPhyAddr());
            PadScaleData(dstLocal, tmpLocal, curM, tilingData_->nMxblockNum);
            PipeBarrier<PIPE_V>();
        }

        srcAddr = reinterpret_cast<__ubuf__ T_X*>(yLocal.GetPhyAddr());
        halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());

        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            if (needPadN) {
                LocalTensor<int8_t> outBufferLocal = yOutTmpBuffer_.Get<int8_t>();
                auto outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                if constexpr (isOptimizeMode) {
                    ComputeDataMxfp4Optimize<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);
                } else {
                    ComputeDataMxfp4General<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);
                }

                outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                uint32_t inputStride = tilingData_->nMxblockNum * tilingData_->mxBlockSize;
                DeletePadData<T_Y>(outLocalAddr, outBufferLocalAddr, curM, tilingData_->numN, inputStride);
            } else {
                if constexpr (isOptimizeMode) {
                    ComputeDataMxfp4Optimize<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
                } else {
                    ComputeDataMxfp4General<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
                }
            }
        } else {
            if (needPadN) {
                LocalTensor<int8_t> outBufferLocal = yOutTmpBuffer_.Get<int8_t>();
                auto outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                ComputeData<toBf16RoundMode, roundMode, T_X, T_Y>(
                    srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);
                outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                uint32_t inputStride = tilingData_->nMxblockNum * tilingData_->mxBlockSize;
                DeletePadData<T_Y>(outLocalAddr, outBufferLocalAddr, curM, tilingData_->numN, inputStride);
            } else {
                ComputeData<toBf16RoundMode, roundMode, T_X, T_Y>(
                    srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
            }
        }

        yOutQueue_.EnQue(outLocal);
        mxScaleOutQueue_.EnQue(mxScaleLocal);

        int64_t nMxblockNum = curNMxblockNum;
        if (needPadScale) {
            nMxblockNum = nMxblockNum + 1;
        }
        CopyOutScaleAndY(xOffset, scaleOutOffset, curM, curN, nMxblockNum);
    }

    __aicore__ inline void CopyOutScaleAndY(
        int64_t xOffset, int64_t scaleOutOffset, int64_t curM, int64_t curN, int64_t curNMxblockNum)
    {
        LocalTensor<uint8_t> outLocal = yOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamData = {0, 0, 0, 0, 0};
        copyOutParamData.blockCount = curM;
        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            copyOutParamData.blockLen = curN / 2;
        } else {
            copyOutParamData.blockLen = curN;
        }

        copyOutParamData.srcStride = 0;
        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            copyOutParamData.dstStride = tilingData_->numN / 2 - copyOutParamData.blockLen;
        } else {
            copyOutParamData.dstStride = tilingData_->numN - copyOutParamData.blockLen;
        }

        if constexpr (IsSameType<T_Y, fp4x2_e2m1_t>::value || IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[xOffset / 2], outLocal, copyOutParamData);
        } else {
            DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[xOffset], outLocal, copyOutParamData);
        }
        yOutQueue_.FreeTensor(outLocal);

        LocalTensor<uint8_t> mxScaleLocal = mxScaleOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
        copyOutParamScale.blockCount = curM;
        copyOutParamScale.blockLen = curNMxblockNum;
        copyOutParamScale.srcStride = 0;
        copyOutParamScale.dstStride = tilingData_->nMxblockNumAlignedTwo - copyOutParamScale.blockLen;

        DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm_[scaleOutOffset], mxScaleLocal, copyOutParamScale);
        mxScaleOutQueue_.FreeTensor(mxScaleLocal);
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDataMxfp4Optimize(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;
            MicroAPI::RegTensor<float> halfScaleForMulFP32;
            MicroAPI::RegTensor<float> vdExp0ZeroFP32;
            MicroAPI::RegTensor<float> vdExp0OneFP32;
            MicroAPI::RegTensor<float> vdExp1ZeroFP32;
            MicroAPI::RegTensor<float> vdExp1OneFP32;
            MicroAPI::RegTensor<bfloat16_t> vdExp0ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp0OneBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp1ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp1OneBF16;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;

            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP4;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP4;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;

            MicroAPI::MaskReg dataMaskB16 = MicroAPI::CreateMask<half>();
            MicroAPI::MaskReg dataMaskB32 = MicroAPI::CreateMask<float>();

            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            static constexpr MicroAPI::CastTrait castTraitF16toFp32Zero = {
                MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
                RoundMode::UNKNOWN};
            static constexpr MicroAPI::CastTrait castTraitF16toFp32One = {
                MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
                RoundMode::UNKNOWN};
            static constexpr MicroAPI::CastTrait castTraitFp32toBF16 = {
                MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, roundMode};
            for (uint16_t i = 0; i < loopNum; i++) {
                dataMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce_);

                if constexpr (IsSameType<T_X, half>::value) {
                    MicroAPI::Cast<float, bfloat16_t, castTraitF16toFp32Zero>(
                        halfScaleForMulFP32, (MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);

                    // vdExp0
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp0ZeroFP32, vdExp0, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32One>(vdExp0OneFP32, vdExp0, dataMaskB16);

                    MicroAPI::Mul(vdExp0ZeroFP32, vdExp0ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                    MicroAPI::Mul(vdExp0OneFP32, vdExp0OneFP32, halfScaleForMulFP32, dataMaskB32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0ZeroFP32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0OneFP32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp0ZeroBF16, vdExp0ZeroFP32, dataMaskB32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp0OneBF16, vdExp0OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp0ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp0ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp0OneBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp0OneBF16);
                    MicroAPI::Interleave(vdExp0ZeroBF16, vdExp0OneBF16, vdExp0ZeroBF16, vdExp0OneBF16);

                    // vdExp1
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp1ZeroFP32, vdExp1, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32One>(vdExp1OneFP32, vdExp1, dataMaskB16);

                    MicroAPI::Mul(vdExp1ZeroFP32, vdExp1ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                    MicroAPI::Mul(vdExp1OneFP32, vdExp1OneFP32, halfScaleForMulFP32, dataMaskB32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1ZeroFP32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1OneFP32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp1ZeroBF16, vdExp1ZeroFP32, dataMaskB32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp1OneBF16, vdExp1OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp1ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp1ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp1OneBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp1OneBF16);
                    MicroAPI::Interleave(vdExp1ZeroBF16, vdExp1OneBF16, vdExp1ZeroBF16, vdExp1OneBF16);

                    AscendC::MicroAPI::Interleave(vdExp0ZeroBF16, vdExp1ZeroBF16, vdExp0ZeroBF16, vdExp1ZeroBF16);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp0FP4, vdExp0ZeroBF16, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp1FP4, vdExp1ZeroBF16, dataMask1);
                } else {
                    AscendC::MicroAPI::Mul(
                        vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp0FP4, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp1FP4, vdExp1, dataMask1);
                }

                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
            }
        }
        return;
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDataMxfp4General(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;

            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP4;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP4;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;
            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            for (uint16_t i = 0; i < loopNum; i++) {
                dataMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce_);

                if constexpr (IsSameType<T_X, half>::value) {
                    if constexpr (roundMode == RoundMode::CAST_RINT) {
                        FP16Convert<T_Y>(vdExp0, vdExp0, dataMask1);
                        FP16Convert<T_Y>(vdExp1, vdExp1, dataMask1);
                    }
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp0BF16, vdExp0BF16, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1BF16, vdExp1BF16, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp0FP4, vdExp0BF16, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp1FP4, vdExp1BF16, dataMask1);

                } else {
                    AscendC::MicroAPI::Mul(
                        vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp0FP4, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp1FP4, vdExp1, dataMask1);
                }

                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
            }
        }
        return;
    }

private:
    TPipe* pipe_;
    const RmsNormDynamicMxQuantSplitRTilingData* tilingData_;

    // norm
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueX_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueGamma_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueBeta_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueRstd_;
    TBuf<TPosition::VECCALC> xFp32Buf_;
    TBuf<TPosition::VECCALC> workLocalBuf_;
    TBuf<TPosition::VECCALC> level1Buf_;
    TBuf<TPosition::VECCALC> level2Buf_;
    TBuf<TPosition::VECCALC> level3Buf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    TBuf<TPosition::VECCALC> normOutBuf_;

    // quant
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> yOutQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> mxScaleOutQueue_;
    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> maxhalfScaleBuffer_;
    TBuf<QuePosition::VECCALC> yOutTmpBuffer_;
    TBuf<QuePosition::VECCALC> mxScaleOutTmpBuffer_;

    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<T_GAMMA> betaGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;

    int64_t blockIdx_ = 0;
    uint16_t elementAfterReduce_ = 0;

#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode_ = 0; // 存储原始SPR配置
#endif
};
} // namespace RmsNormDynamicMxQuantNs
#endif // OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_REGBASE_SPLIT_D_H