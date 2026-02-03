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
 * \file instance_norm_ar_full_reduce.h
 * \brief
 */
#ifndef INSTANCE_NORM_AR_FULL_REDUCE_H_
#define INSTANCE_NORM_AR_FULL_REDUCE_H_

#include "instance_norm_common.h"

namespace InstanceNormOps {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;

constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t NUM_ONE = 1;
constexpr uint32_t NUM_TWO = 2;


template <typename T, typename T_BETA, typename T_MEAN>
class InstanceNormARFullReduce {
public:

    __aicore__ inline uint32_t CEIL_DIV(uint32_t x, uint32_t y)
    {
        if (y > 0) {
            return (x + y - 1) / y;
        }
        return 0;
    }

    __aicore__ inline InstanceNormARFullReduce(const InstanceNormARFullReduceTilingData* tilingData)
    {
        this->blockNum_ = tilingData->blockNum;   // 用tiling传进来的blockNum值，可以兼容a较小的情况
        this->r_ = tilingData->r;
        this->a1_ = tilingData->a1;
        this->aFactor_ = tilingData->aFactor;
        this->aBlockFactor_ = tilingData->aBlockFactor;    
        this->binaryAddQuotient_ = tilingData->binaryAddQuotient;
        this->binaryAddK_ = tilingData->binaryAddK;
        this->binaryAddLast_ = tilingData->binaryAddLast;
        this->powerOfTwoForR_ = tilingData->powerOfTwoForR;
        this->epsilon_ = tilingData->epsilon;
        this->avgFactor_ = (this->r_ == 0U) ? 0.0f : 1.0f / static_cast<float>(this->r_);

        // 修正尾核要处理的A数据行数
        this->aBlockFactor_ = (blockIdx_ < blockNum_ - 1) ? aBlockFactor_ : a1_ - (blockNum_ - 1) * aBlockFactor_;
        this->rAlign_ = tilingData->rAlign;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR variance)
    {
        this->blockIdx_ = GetBlockIdx();
        if (this->blockIdx_ >= this->blockNum_) {   // 核编号大于实际需要的核数时，问：其他算子是怎么判断的？
            return;
        }

        uint64_t gmOffset = this->blockIdx_ * this->aBlockFactor_ * this->r_;
        uint64_t gmLen = this->aBlockFactor_ * this->r_;

        xGm_.SetGlobalBuffer((__gm__ T*)x + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_BETA*)gamma, this->r_);
        betaGm_.SetGlobalBuffer((__gm__ T_BETA*)beta, this->r_);
        yGm_.SetGlobalBuffer((__gm__ T*)y + gmOffset, gmLen);
        meanGm_.SetGlobalBuffer((__gm__ T_MEAN*)mean + gmOffset, gmLen);
        varianceGm_.SetGlobalBuffer((__gm__ T_MEAN*)variance + gmOffset, gmLen);

        // uint64_t ubFactorRstd = CeilAlign(aBlockFactor_, B32_BLOCK_NUM);
        pipe_->InitBuffer(inQueueX_, DOUBLE_BUFFER_NUM, this->rAlign_ * sizeof(T) * this->aFactor_);
        pipe_->InitBuffer(inQueueGamma_, DOUBLE_BUFFER_NUM, this->rAlign_ * sizeof(T_BETA));
        pipe_->InitBuffer(inQueueBeta_, DOUBLE_BUFFER_NUM, this->rAlign_ * sizeof(T_BETA));
        pipe_->InitBuffer(outQueueY_, DOUBLE_BUFFER_NUM, this->rAlign_ * sizeof(T) * this->aFactor_);
        pipe_->InitBuffer(outQueueMean_, DOUBLE_BUFFER_NUM, this->aBlockFactor_ * sizeof(T_MEAN));
        pipe_->InitBuffer(outQueueVariance_, DOUBLE_BUFFER_NUM, this->aBlockFactor_ * sizeof(T_MEAN));
        pipe_->InitBuffer(rstdBuf_, this->aBlockFactor_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        CopyInGammaBeta(); // 拷贝输入gamma、beta到UB
        LocalTensor<T> gammaLocal = inQueueGamma_.DeQue<T>();
        LocalTensor<T> betaLocal = inQueueBeta_.DeQue<T>();
        uint32_t repeatTimes = CEIL_DIV(aBlockFactor_, aFactor_);
        for (uint32_t repeat = 0; repeat < repeatTimes; repeat++) {
            uint64_t offset = repeat * aFactor_ * r_;
            // uint32_t curRows = Min(aBlockFactor_ - repeat * aFactor_, aFactor_);
            uint32_t curRows = (aBlockFactor_ - repeat * aFactor_) > aFactor_ ? aFactor_ : (aBlockFactor_ - repeat * aFactor_);
            Compute(repeat, gammaLocal, betaLocal, curRows, offset);
        }
        inQueueGamma_.FreeTensor(gammaLocal);
        inQueueBeta_.FreeTensor(betaLocal);
    }

private:

    __aicore__ inline void CopyInX(uint64_t offset, uint32_t curCols, uint32_t curRows = 0)
    {
        LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
        DataCopyExtParams extParams{
            static_cast<uint16_t>(curRows),                                               // blockCount
            static_cast<uint32_t>(r_ * sizeof(T)),                                    // blockLen
            static_cast<uint32_t>(0),                                                     // srcStride
            static_cast<uint32_t>((r_ - curCols) * sizeof(T) / 32), // dstStride
            0                                                                             // rsv
        };
        DataCopyPadExtParams<T> padParams{
            false,                   // isPad
            static_cast<uint8_t>(0), // leftPadding
            static_cast<uint8_t>(0), // rightPadding
            static_cast<T>(0.0)      // paddingValue
        };
        DataCopyPad(xLocal, xGm_[offset], extParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t offset, uint32_t curRows, uint32_t colAlign)
    {
        LocalTensor<T> yLocal = outQueueY_.DeQue<T>();
        uint32_t srcStride = (rAlign_ - colAlign) * sizeof(T) / 32;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows),            // blockCount
            static_cast<uint32_t>(r_ * sizeof(T)), // blockLen
            static_cast<uint32_t>(srcStride),          // srcStride
            static_cast<uint32_t>(0),                  // dstStride
            0                                          // rsv
        };
        DataCopyPad(yGm_[offset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutMeanVar(int64_t offset, int64_t eleNum)
    {
        LocalTensor<T> meanLocal = outQueueMean_.DeQue<T>();
        LocalTensor<T> varianceLocal = outQueueVariance_.DeQue<T>();
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = static_cast<uint16_t>(eleNum * sizeof(float));
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        DataCopyPad(meanGm_[offset], meanLocal, intriParams);
        DataCopyPad(varianceGm_[offset], varianceLocal, intriParams);
    }

    __aicore__ inline void CopyInGammaBeta()
    {
        LocalTensor<T> gammaLocal = inQueueGamma_.AllocTensor<T>();
        LocalTensor<T> betaLocal = inQueueBeta_.AllocTensor<T>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1),                  // blockCount
            static_cast<uint32_t>(r_ * sizeof(T_BETA)), // blockLen
            static_cast<uint32_t>(0),                  // srcStride
            static_cast<uint32_t>(0),                  // dstStride
            0                                          // rsv
        };
        DataCopyPadExtParams<T> padParams{
            false,                   // isPad
            static_cast<uint8_t>(0), // leftPadding
            static_cast<uint8_t>(0), // rightPadding
            static_cast<T>(0.0)      // paddingValue
        };
        DataCopyPad(gammaLocal, gammaGm_, copyParams, padParams);
        DataCopyPad(betaLocal, betaGm_, copyParams, padParams);
        inQueueGamma_.EnQue(gammaLocal);
        inQueueBeta_.EnQue(betaLocal);
    }

    template <typename T_OUT>
    __aicore__ inline void StoreTensorForDtypeTOut(
        __local_mem__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
    {
        if constexpr (IsSameType<T_OUT, float>::value) {
            DataCopy<T_OUT, StoreDist::DIST_NORM>(dst + offset, src, preg);
        } else {
            RegTensor<T_OUT> xOut;
            Cast<T_OUT, float, castTraitB322B16>(xOut, src, preg);
            DataCopy<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
        }
    }

    __aicore__ inline void Compute(uint32_t rowRepeat, LocalTensor<T> gammaLocal, LocalTensor<T> betaLocal, uint32_t curRows, uint64_t offset)
    {
        CopyInX(offset, this->rAlign_, curRows); // 拷贝输入x到UB
        LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
        LocalTensor<float> meanLocal = outQueueMean_.AllocTensor<float>();
        LocalTensor<float> varLocal = outQueueVariance_.AllocTensor<float>();
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        CalculateSquareReduceSum(xLocal, meanLocal, varLocal, curRows, rAlign_, 0, avgFactor_);
        CalculateRstd(varLocal, curRows, epsilon_, rstdLocal);

        outQueueMean_.EnQue<float>(meanLocal);
        outQueueVariance_.EnQue<float>(varLocal);

        LocalTensor<T> yLocal = outQueueY_.AllocTensor<T>();
        // 计算输出Y的结果，并拷贝到yGm_
        CalculateY(xLocal, gammaLocal, betaLocal, yLocal, rstdLocal, curRows, rAlign_, r_);
        outQueueY_.EnQue<T>(yLocal);
        CopyOutY(offset, curRows, rAlign_);
        CopyOutMeanVar(offset, curRows);

        outQueueMean_.FreeTensor(meanLocal);
        outQueueVariance_.FreeTensor(varLocal);
        outQueueY_.FreeTensor(varLocal);
    }

    __aicore__ inline void CalculateY(
        LocalTensor<float>& xFp32Local, LocalTensor<T>& gammaLocal, LocalTensor<T>& betaLocal, LocalTensor<T>& yLocal,
        LocalTensor<float>& rstdLocal, uint32_t curRows, uint32_t numColAlign, uint32_t reduceNum)
    {
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();
        __local_mem__ T* gammaInUb = (__local_mem__ T*)gammaLocal.GetPhyAddr();
        __local_mem__ T* betaInUb = (__local_mem__ T*)betaLocal.GetPhyAddr();
        __local_mem__ T* yInUb = (__local_mem__ T*)yLocal.GetPhyAddr();
        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();

        uint16_t loopRows = static_cast<uint16_t>(curRows);
        uint16_t loopCols = static_cast<uint16_t>((reduceNum + VL_FP32 - 1) / VL_FP32);

        uint16_t loopColsFold = loopCols / NUM_TWO;
        uint16_t loopColsLast = (loopCols + NUM_ONE) / NUM_TWO;

        uint32_t reduceNumFold = loopColsFold * VL_FP32;
        uint32_t reduceNumFoldLast = loopColsFold * VL_FP32 * NUM_TWO;
        uint32_t lastCount = reduceNum - reduceNumFoldLast;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> xFoldReg;
            RegTensor<float> gammaReg;
            RegTensor<float> gammaFoldReg;
            RegTensor<float> betaReg;
            RegTensor<float> betaFoldReg;
            RegTensor<float> rstdReg;
            RegTensor<float> mul1Reg;
            RegTensor<float> mul2Reg;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg regTail;
            for (uint16_t i = 0; i < loopRows; ++i) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdInUb + i);
                uint32_t loopCount = reduceNum - reduceNumFold;
                for (uint16_t r = 0; r < loopColsFold; ++r) {
                    uint32_t offset = r * VL_FP32 + i * numColAlign;
                    regTail = UpdateMask<float>(loopCount);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp, xReg, pregFull, offset);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + reduceNumFold, xFoldReg, regTail, offset);
                    LoadTensorForDtypeTIn<T>(gammaInUb, gammaReg, pregFull, r * VL_FP32);
                    LoadTensorForDtypeTIn<T>(gammaInUb + reduceNumFold, gammaFoldReg, regTail, r * VL_FP32);
                    LoadTensorForDtypeTIn<T>(betaInUb, betaReg, pregFull, r * VL_FP32);
                    LoadTensorForDtypeTIn<T>(betaInUb + reduceNumFold, betaFoldReg, regTail, r * VL_FP32);
                    Mul(mul1Reg, xReg, rstdReg, pregFull);
                    Mul(mul2Reg, xFoldReg, rstdReg, regTail);
                    Mul(mul1Reg, mul1Reg, gammaReg, pregFull);
                    Mul(mul2Reg, mul2Reg, gammaFoldReg, regTail);
                    Add(mul1Reg, mul1Reg, betaReg, pregFull);
                    Add(mul2Reg, mul2Reg, betaFoldReg, regTail);
                    StoreTensorForDtypeTOut<T>(yInUb, mul1Reg, pregFull, offset);
                    StoreTensorForDtypeTOut<T>(yInUb + reduceNumFold, mul2Reg, regTail, offset);
                }
                uint32_t tail_count = lastCount;
                for (uint16_t r = 0; r < static_cast<uint16_t>(loopColsLast - loopColsFold); ++r) {
                    uint32_t offset = r * VL_FP32 + i * numColAlign;
                    regTail = UpdateMask<float>(tail_count);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + reduceNumFoldLast, xReg, regTail, offset);
                    LoadTensorForDtypeTIn<T>(gammaInUb + reduceNumFoldLast, gammaReg, regTail, r * VL_FP32);
                    LoadTensorForDtypeTIn<T>(betaInUb + reduceNumFoldLast, betaReg, regTail, r * VL_FP32);
                    Mul(mul1Reg, xReg, rstdReg, regTail);
                    Mul(mul2Reg, mul1Reg, gammaReg, regTail);
                    Add(mul2Reg, mul2Reg, betaReg, regTail);    // 这里不确定寄存器用得对不对
                    StoreTensorForDtypeTOut<T>(yInUb + reduceNumFoldLast, mul2Reg, regTail, offset);
                }
            }
        }
    }


    __aicore__ inline void CalculateMeanVarVF(
        __local_mem__ T* xInUb, __local_mem__ float* batchMeanInUb, __local_mem__ float* batchRstdInUb,
        uint16_t currentANum)
    {
        int64_t reduceNum = this->r;
        float n = static_cast<float>(1) / static_cast<float>(this->powerOfTwoForR);
        float nCorrectionFactor = static_cast<float>(this->powerOfTwoForR) / static_cast<float>(reduceNum);
        uint32_t xyUbOffset = this->rAlign;

        uint32_t binaryAddQuotientOffset = this->binaryAddQuotient;
        int64_t binaryAddRemainder = reduceNum - this->binaryAddQuotient;
        uint16_t binaryAddRemainderLoop = CEIL_DIV(binaryAddRemainder, VL_F32);
        uint16_t binaryAddQuotientLoop = CEIL_DIV(this->binaryAddQuotient, VL_F32);

        uint16_t binaryAddKLoop = this->binaryAddK;
        uint16_t binaryAddLoopMean = ((this->binaryAddQuotient / VL_F32) / VL_F32);
        uint16_t binaryAddLoopVar = binaryAddLoopMean;
        // LocalTensor<float> binaryAddTensor = tmpBuf.Get<float>();
        LocalTensor<float> binaryAddTensor = inQueueX_.DeQue<float>();
        __local_mem__ float* binaryAddTensorAddr = (__local_mem__ float*)binaryAddTensor.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> mean_sum;
            RegTensor<float> mean;

            RegTensor<float> x1;
            RegTensor<float> y1;
            RegTensor<float> y1Pow;
            RegTensor<float> var_sum;
            RegTensor<float> var;

            RegTensor<float> binaryAddQ;
            RegTensor<float> binaryAddR;
            RegTensor<float> vlMean;

            RegTensor<float> binaryAddQPow;
            RegTensor<float> binaryAddRPow;
            RegTensor<float> vlVar;

            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;

            for (uint16_t k = 0; k < currentANum; k++) {
                uint32_t sreg0 = binaryAddRemainder;
                for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddRemainderLoop - 1); i++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadTwoTensorForDtypeT(
                        xInUb, xInUb, binaryAddQ, binaryAddR, pregLoop, pregLoop, (i * VL_F32 + k * xyUbOffset),
                        (i * VL_F32 + k * xyUbOffset + binaryAddQuotientOffset));
                    Muls(binaryAddQ, binaryAddQ, n, pregLoop);
                    Muls(binaryAddR, binaryAddR, n, pregLoop);
                    Add(binaryAddQ, binaryAddQ, binaryAddR, pregLoop);
                    ReduceSum(vlMean, binaryAddQ, pregLoop);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ((__local_mem__ float*)binaryAddTensorAddr + i), vlMean, pregMerge);
                }
                {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadTwoTensorForDtypeT(
                        xInUb, xInUb, binaryAddQ, binaryAddR, pregMain, pregLoop,
                        ((binaryAddRemainderLoop - 1) * VL_F32 + k * xyUbOffset),
                        ((binaryAddRemainderLoop - 1) * VL_F32 + k * xyUbOffset + binaryAddQuotientOffset));
                    Muls(binaryAddQ, binaryAddQ, n, pregMain);
                    Muls(binaryAddR, binaryAddR, n, pregLoop);
                    Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
                    ReduceSum(vlMean, binaryAddQ, pregMain);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ((__local_mem__ float*)binaryAddTensorAddr + binaryAddRemainderLoop - 1), vlMean, pregMerge);
                }
                for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderLoop); i++) {
                    LoadOneTensorForDtypeT(
                        xInUb, x, pregMain, ((i + binaryAddRemainderLoop) * VL_F32 + k * xyUbOffset));
                    Muls(x, x, n, pregMain);
                    ReduceSum(vlMean, x, pregMain);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ((__local_mem__ float*)binaryAddTensorAddr + binaryAddRemainderLoop + i), vlMean, pregMerge);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                uint16_t curBinaryAddLoopMean = binaryAddLoopMean;
                for (uint16_t i = 0; i < binaryAddKLoop; i++) {
                    curBinaryAddLoopMean = curBinaryAddLoopMean / 2;
                    for (uint16_t j = 0; j < curBinaryAddLoopMean; j++) {
                        DataCopy(binaryAddQ, ((__local_mem__ float*)binaryAddTensorAddr + j * VL_F32));
                        DataCopy(
                            binaryAddR,
                            ((__local_mem__ float*)binaryAddTensorAddr + (j + curBinaryAddLoopMean) * VL_F32));
                        Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
                        DataCopy(((__local_mem__ float*)binaryAddTensorAddr + j * VL_F32), binaryAddQ, pregMain);
                    }
                    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                }
                {
                    uint32_t sreg2 = this->binaryAddLastNum;
                    pregLoop = UpdateMask<float>(sreg2);
                    DataCopy(mean_sum, ((__local_mem__ float*)binaryAddTensorAddr));
                    ReduceSum(mean, mean_sum, pregLoop);
                    Muls(mean, mean, nCorrectionFactor, pregMerge);
                }

                // batch mean
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    ((__local_mem__ float*)batchMeanInUb + k), mean, pregMerge);
                Duplicate(mean, mean, pregMain);
                LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();

                uint32_t sreg1 = binaryAddRemainder;
                for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddRemainderLoop - 1); i++) {
                    pregLoop = UpdateMask<float>(sreg1);
                    LoadTwoTensorForDtypeT(
                        xInUb, xInUb, binaryAddQ, binaryAddR, pregLoop, pregLoop, (i * VL_F32 + k * xyUbOffset),
                        (i * VL_F32 + k * xyUbOffset + binaryAddQuotientOffset));
                    Sub(binaryAddQ, binaryAddQ, mean, pregLoop);
                    Sub(binaryAddR, binaryAddR, mean, pregLoop);
                    Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregLoop);
                    Mul(binaryAddRPow, binaryAddR, binaryAddR, pregLoop);
                    Muls(binaryAddQPow, binaryAddQPow, n, pregLoop);
                    Muls(binaryAddRPow, binaryAddRPow, n, pregLoop);
                    Add(binaryAddQPow, binaryAddQPow, binaryAddRPow, pregLoop);
                    ReduceSum(vlVar, binaryAddQPow, pregLoop);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ((__local_mem__ float*)binaryAddTensorAddr + i), vlVar, pregMerge);
                }
                {
                    pregLoop = UpdateMask<float>(sreg1);
                    LoadTwoTensorForDtypeT(
                        xInUb, xInUb, binaryAddQ, binaryAddR, pregMain, pregLoop,
                        ((binaryAddRemainderLoop - 1) * VL_F32 + k * xyUbOffset),
                        ((binaryAddRemainderLoop - 1) * VL_F32 + k * xyUbOffset + binaryAddQuotientOffset));
                    Sub(binaryAddQ, binaryAddQ, mean, pregMain);
                    Sub(binaryAddR, binaryAddR, mean, pregLoop);
                    Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregMain);
                    Mul(binaryAddRPow, binaryAddR, binaryAddR, pregLoop);
                    Muls(binaryAddQPow, binaryAddQPow, n, pregMain);
                    Muls(binaryAddRPow, binaryAddRPow, n, pregLoop);
                    Add(binaryAddQPow, binaryAddQPow, binaryAddRPow, pregMain);
                    ReduceSum(vlVar, binaryAddQPow, pregMain);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ((__local_mem__ float*)binaryAddTensorAddr + binaryAddRemainderLoop - 1), vlVar, pregMerge);
                }
                for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderLoop); i++) {
                    LoadOneTensorForDtypeT(
                        xInUb, x1, pregMain, ((i + binaryAddRemainderLoop) * VL_F32 + k * xyUbOffset));
                    Sub(y1, x1, mean, pregMain);
                    Mul(y1Pow, y1, y1, pregMain);
                    Muls(y1Pow, y1Pow, n, pregMain);
                    ReduceSum(vlVar, y1Pow, pregMain);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ((__local_mem__ float*)binaryAddTensorAddr + binaryAddRemainderLoop + i), vlVar, pregMerge);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                uint16_t curBinaryAddLoopVar = binaryAddLoopVar;
                for (uint16_t i = 0; i < binaryAddKLoop; i++) {
                    curBinaryAddLoopVar = curBinaryAddLoopVar / 2;
                    for (uint16_t j = 0; j < curBinaryAddLoopVar; j++) {
                        DataCopy(binaryAddQ, ((__local_mem__ float*)binaryAddTensorAddr + j * VL_F32));
                        DataCopy(
                            binaryAddR,
                            ((__local_mem__ float*)binaryAddTensorAddr + (j + curBinaryAddLoopVar) * VL_F32));
                        Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
                        DataCopy(((__local_mem__ float*)binaryAddTensorAddr + j * VL_F32), binaryAddQ, pregMain);
                    }
                    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                }
                {
                    uint32_t sreg2 = this->binaryAddLastNum;
                    pregLoop = UpdateMask<float>(sreg2);
                    DataCopy(var_sum, ((__local_mem__ float*)binaryAddTensorAddr));
                    ReduceSum(var, var_sum, pregLoop);
                    Muls(var, var, nCorrectionFactor, pregMerge);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ((__local_mem__ float*)batchRstdInUb + k), var, pregMerge);
                }
                LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
            }
        }
    }

    // xFp32Local：过程中的Float32的x
    // xReduceLocal：variance
    // curRows：当前UB一次处理多少行
    // numColAlign：r_，要不要对齐？和什么对齐？
    __aicore__ inline void CalculateSquareReduceSum(
    LocalTensor<float>& xFp32Local, LocalTensor<float>& meanLocal, LocalTensor<float>& varLocal, uint32_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        // LocalTensor<float> binaryAddBuffTmp = binaryAddBuf.Get<float>();
        LocalTensor<float> binaryAddBuffTmp = xFp32Local;
        __local_mem__ float* meanUb = (__local_mem__ float*)meanLocal.GetPhyAddr();
        __local_mem__ float* varUb = (__local_mem__ float*)varLocal.GetPhyAddr();
        __local_mem__ float* tmpUb = (__local_mem__ float*)binaryAddBuffTmp.GetPhyAddr();
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32Local.GetPhyAddr();

        if (reduceNum <= VL_FP32) {
            CalculateMeanLessThanVL(xFp32Tmp, meanUb, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumLessThanVL(xFp32Tmp, varUb, curRows, numColAlign, reduceNum, avgFactor);
        } else if (reduceNum <= VL_FP32 + VL_FP32) {
            CalculateMeanLessThanTwoVL(xFp32Tmp, meanUb, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumLessThanTwoVL(xFp32Tmp, varUb, curRows, numColAlign, reduceNum, avgFactor);
        } else if (reduceNum <= VL_FP32 * VL_FP32 * NUM_TWO) {
            CalculateMeanCommonn<NUM_ONE>(xFp32Tmp, varUb, tmpUb, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumCommon<NUM_ONE>(xFp32Tmp, varUb, tmpUb, curRows, numColAlign, reduceNum, avgFactor);
        } else {
            CalculateMeanCommonn<NUM_TWO>(xFp32Tmp, varUb, tmpUb, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumCommon<NUM_TWO>(xFp32Tmp, varUb, tmpUb, curRows, numColAlign, reduceNum, avgFactor);
        }
    }

    __aicore__ inline void CalculateMeanLessThanVL(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* meanUb, uint16_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> mean;

            uint32_t sreg0 = reduceNum;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            for (uint16_t i = 0; i < curRows; i++) {
                LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregLoop, i * numColAlign);
                ReduceSum(mean, x, pregLoop);
                Muls(mean, mean, avgFactor, pregLoop);
                Sub(x, x, mean, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanUb + i, mean, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xFp32Tmp + i, x, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateMeanReduceSumLessThanVL(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* meanUb, uint16_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> mean;

            uint32_t sreg0 = reduceNum;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            for (uint16_t i = 0; i < curRows; i++) {
                LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregLoop, i * numColAlign);
                
                ReduceSum(mean, x, pregLoop);
                Muls(mean, mean, avgFactor, pregLoop);
                Sub(x, x, mean, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanUb + i, mean, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xFp32Tmp + i, x, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanVL(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* varUb, uint16_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> vMean;

            uint32_t sreg0 = reduceNum;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            for (uint16_t i = 0; i < curRows; i++) {
                LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregLoop, i * numColAlign);
                Mul(x, x, x, pregLoop);
                ReduceSum(vMean, x, pregLoop);
                Muls(vMean, vMean, avgFactor, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varUb + i, vMean, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateMeanLessThanTwoVL(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* meanUb, uint16_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        uint32_t tailLen = reduceNum - VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> xFold;
            RegTensor<float> sumReg;
            RegTensor<float> mean;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregTail = UpdateMask<float>(tailLen);

            for (uint16_t i = 0; i < curRows; ++i) {
                LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregFull, i * numColAlign);
                LoadTensorForDtypeTIn<float>(xFp32Tmp + VL_FP32, xFold, pregTail, i * numColAlign);
                ShiftLefts((RegTensor<uint32_t> &)xFold, (RegTensor<uint32_t> &)xFold, static_cast<int16_t>(0), pregTail);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(mean, sumReg, pregFull);
                Muls(mean, mean, avgFactor, pregFull);
                Sub(x, sumReg, mean, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanUb + i, mean, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanTwoVL(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* varUb, uint16_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        uint32_t tailLen = reduceNum - VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> xFold;
            RegTensor<float> sumReg;
            RegTensor<float> vMean;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregTail = UpdateMask<float>(tailLen);

            for (uint16_t i = 0; i < curRows; ++i) {
                LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregFull, i * numColAlign);
                LoadTensorForDtypeTIn<float>(xFp32Tmp + VL_FP32, xFold, pregTail, i * numColAlign);
                Mul(x, x, x, pregFull);
                Mul(xFold, xFold, xFold, pregTail);
                ShiftLefts((RegTensor<uint32_t> &)xFold, (RegTensor<uint32_t> &)xFold, static_cast<int16_t>(0), pregTail);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                Muls(vMean, vMean, avgFactor, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varUb + i, vMean, pregOne);
            }
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateMeanCommon(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* varUb, __local_mem__ float* tmpUb, uint16_t curRows,
        uint32_t numColAlign, uint32_t reduceNum, float avgFactor)
    {
        uint32_t binaryAddQuotient = binaryAddQuotient_;
        uint16_t binaryAddQuotientLoop = (binaryAddQuotient + VL_FP32 - 1) / VL_FP32;

        uint32_t lastBinaryAddNum = binaryAddQuotient / VL_FP32;
        uint32_t lastBinaryAddNumAlign = (binaryAddQuotientLoop + BLK_B32 - 1) / BLK_B32 * BLK_B32;

        uint32_t binaryAddRemainder = reduceNum - binaryAddQuotient;
        uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_FP32 - 1) / VL_FP32;
        uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> xFold;
            RegTensor<float> sumReg;
            RegTensor<float> vMean;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;

            for (uint16_t i = 0; i < curRows; ++i) {
                uint32_t baseOffset = i * numColAlign;
                for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregFull, offset);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddQuotient, xFold, pregFull, offset);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    Muls(vMean, vMean, avgFactor, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + r), vMean, pregOne);
                }
                uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * VL_FP32;
                for (uint16_t r = 0;
                     r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
                    uint16_t offset = baseOffset;
                    pregLoop = UpdateMask<float>(sregRemainder);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddRemainderFloorLoop * VL_FP32, x, pregFull, offset);
                    LoadTensorForDtypeTIn<float>(
                        xFp32Tmp + binaryAddRemainderFloorLoop * VL_FP32 + binaryAddQuotient, xFold, pregLoop, offset);
                    ShiftLefts((RegTensor<uint32_t> &)xFold, (RegTensor<uint32_t> &)xFold, static_cast<int16_t>(0), pregLoop);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    Muls(vMean, vMean, avgFactor, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), vMean,
                        pregOne);
                }
                for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop);
                     r++) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddRemainderCeilLoop * VL_FP32, x, pregFull, offset);
                    ReduceSum(vMean, x, pregFull);
                    Muls(vMean, vMean, avgFactor, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r),
                        vMean, pregOne);
                }
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            if constexpr (LAST_LOOP_NUMS == 1) {
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    ReduceSum(vMean, x, pregLast);
                    Muls(vMean, vMean, avgFactor, pregLast);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varUb + i, vMean, pregOne);
                }
            } else if constexpr (LAST_LOOP_NUMS == 2) {
                lastBinaryAddNum -= VL_FP32;
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    DataCopy(xFold, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + VL_FP32));
                    ShiftLefts((RegTensor<uint32_t> &)xFold, (RegTensor<uint32_t> &)xFold, static_cast<int16_t>(0), pregLast);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    Muls(vMean, vMean, avgFactor, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varUb + i, vMean, pregOne);
                }
            }
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateSquareReduceSumCommon(
        __local_mem__ float* xFp32Tmp, __local_mem__ float* varUb, __local_mem__ float* tmpUb, uint16_t curRows,
        uint32_t numColAlign, uint32_t reduceNum, float avgFactor)
    {
        uint32_t binaryAddQuotient = binaryAddQuotient_;
        uint16_t binaryAddQuotientLoop = (binaryAddQuotient + VL_FP32 - 1) / VL_FP32;

        uint32_t lastBinaryAddNum = binaryAddQuotient / VL_FP32;
        uint32_t lastBinaryAddNumAlign = (binaryAddQuotientLoop + BLK_B32 - 1) / BLK_B32 * BLK_B32;

        uint32_t binaryAddRemainder = reduceNum - binaryAddQuotient;
        uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_FP32 - 1) / VL_FP32;
        uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> xFold;
            RegTensor<float> sumReg;
            RegTensor<float> vMean;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;

            for (uint16_t i = 0; i < curRows; ++i) {
                uint32_t baseOffset = i * numColAlign;
                for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<float>(xFp32Tmp, x, pregFull, offset);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddQuotient, xFold, pregFull, offset);
                    Mul(x, x, x, pregFull);
                    Mul(xFold, xFold, xFold, pregFull);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + r), vMean, pregOne);
                }
                uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * VL_FP32;
                for (uint16_t r = 0;
                     r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
                    uint16_t offset = baseOffset;
                    pregLoop = UpdateMask<float>(sregRemainder);
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddRemainderFloorLoop * VL_FP32, x, pregFull, offset);
                    LoadTensorForDtypeTIn<float>(
                        xFp32Tmp + binaryAddRemainderFloorLoop * VL_FP32 + binaryAddQuotient, xFold, pregLoop, offset);
                    Mul(x, x, x, pregFull);
                    Mul(xFold, xFold, xFold, pregLoop);
                    ShiftLefts((RegTensor<uint32_t> &)xFold, (RegTensor<uint32_t> &)xFold, static_cast<int16_t>(0), pregLoop);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), vMean,
                        pregOne);
                }
                for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop);
                     r++) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<float>(xFp32Tmp + binaryAddRemainderCeilLoop * VL_FP32, x, pregFull, offset);
                    Mul(x, x, x, pregFull);
                    ReduceSum(vMean, x, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r),
                        vMean, pregOne);
                }
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            if constexpr (LAST_LOOP_NUMS == 1) {
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    ReduceSum(vMean, x, pregLast);
                    Muls(vMean, vMean, avgFactor, pregLast);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varUb + i, vMean, pregOne);
                }
            } else if constexpr (LAST_LOOP_NUMS == 2) {
                lastBinaryAddNum -= VL_FP32;
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    DataCopy(xFold, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + VL_FP32));
                    ShiftLefts((RegTensor<uint32_t> &)xFold, (RegTensor<uint32_t> &)xFold, static_cast<int16_t>(0), pregLast);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    Muls(vMean, vMean, avgFactor, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varUb + i, vMean, pregOne);
                }
            }
        }
    }

    // xReduceLocal：输入的当次UB上要处理的var值
    // curRows：当前UB一次处理多少行
    // epsilon：计算rstd时用的分母极小值
    // rstdLocal：输出的当次UB处理完的rstd值
    __aicore__ inline void CalculateRstd(
    LocalTensor<float>& varLocal, uint32_t curRows, float epsilon, LocalTensor<float>& rstdLocal)
    {
        static constexpr float POS_INF = 3.40282366920938E+38;
        static constexpr float SCALAR1 = -0.5;
        static constexpr float SCALAR2 = 1.5;
        static constexpr float SCALAR3 = 0.5;
        static constexpr float SCALAR0 = -99.99;

        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* varUb = (__local_mem__ float*)varLocal.GetPhyAddr();
        uint16_t loopRows = static_cast<uint16_t>((curRows + VL_FP32 - 1) / VL_FP32);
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
                Duplicate(scalarInf, POS_INF, pregLoop);
                Duplicate(scalarZero, float(0.0), pregLoop);
                Duplicate(one, float(1.0), pregLoop);
                Duplicate(scalar1, SCALAR3, pregLoop);
                Duplicate(t1, SCALAR2, pregLoop);
                Duplicate(s, float(1.0), pregLoop);
                // rstd
                DataCopy(var, varUb + i * VL_FP32);
                Adds(var, var, epsilon, pregLoop);
                Maxs(var, var, SCALAR0, pregLoop);
                Div(r, one, var, pregLoop);
                Sqrt(y, r, pregLoop);
                Muls(t, var, SCALAR1, pregLoop);
                Mul(t, t, y, pregLoop);                // -0.5 * x * y
                Mula(t1, t, y, pregLoop);              // 1.5 + (-0.5 * x * y) * y
                Mul(rstd, y, t1, pregLoop);            // y = y * (1.5 - 0.5 * x * y)
                Muls(t3, var, float(-1.0), pregLoop);  // -1 * x
                Mula(s, t3, r, pregLoop);              // 1 + (-1) * x * r
                Muls(t4, rstd, float(-1.0), pregLoop); // (-1) * y
                Mula(r, t4, rstd, pregLoop);           // r + (-1) * y * y
                Mula(s, var, r, pregLoop);             // s + x * t
                Mul(s, s, rstd, pregLoop);             // e * y
                Mula(rstd, s, scalar1, pregLoop);      // y + y * e * 0.5
                CompareScalar(cmpRegZero, var, POS_INF, pregLoop);
                Select(rstd, scalarZero, rstd, cmpRegZero);
                CompareScalar(cmpRegInf, var, float(0.0), pregLoop);
                Select(rstd, scalarInf, rstd, cmpRegInf);
                DataCopy(rstdInUb + i * VL_FP32, rstd, pregLoop);
            }
        }
    }

private:
    TPipe* pipe_ = nullptr;
    // GM Buffer
    /* global memory address */
    GlobalTensor<T> xGm_;
    GlobalTensor<T_BETA> gammaGm_;
    GlobalTensor<T_BETA> betaGm_;

    GlobalTensor<T> yGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varianceGm_;

    // UB Buffer
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;
    TQue<QuePosition::VECOUT, 1> outQueueY_;
    TQue<QuePosition::VECOUT, 1> outQueueMean_;
    TQue<QuePosition::VECOUT, 1> outQueueVariance_;
    TBuf<TPosition::VECCALC> rstdBuf_;

    // Tiling data
    uint64_t r_{0};
    uint64_t a1_{0};
    uint64_t aFactor_{0};
    uint64_t aBlockFactor_{0};
    uint64_t blockNum_{0};
    uint64_t binaryAddQuotient_{0};
    uint64_t binaryAddK_{0};
    uint64_t binaryAddLast_{0};
    uint64_t powerOfTwoForR_{0};
    float epsilon_{0};
    float avgFactor_{0};
    // Platform
    int64_t blockIdx_{0};
    // Cal params
    uint32_t rAlign_{0};
};
} // namespace InstanceNorm
#endif // INSTANCE_NORM_AR_FULL_REDUCE_H_
