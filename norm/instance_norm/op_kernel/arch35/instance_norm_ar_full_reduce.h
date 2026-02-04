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
#include "../../norm_common/reduce_common_regbase.h"

namespace InstanceNormOps {
using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;

constexpr uint32_t NUM_ONE = 1;
constexpr uint32_t NUM_TWO = 2;

template <typename T_X, typename T_BETA, typename T_MEAN>
class InstanceNormARFullReduce {
public:
    __aicore__ inline InstanceNormARFullReduce(const InstanceNormARFullReduceTilingData* tilingData)
    {
        // blockNum_ = tilingData->blockNum;   // 用tiling传进来的blockNum值，可以兼容a较小的情况
        // r_ = tilingData->r;
        // a1_ = tilingData->a1;
        // aFactor_ = tilingData->aFactor;
        // aBlockFactor_ = tilingData->aBlockFactor;
        // binaryAddQuotient_ = tilingData->binaryAddQuotient;
        // binaryAddK_ = tilingData->binaryAddK;
        // binaryAddLast_ = tilingData->binaryAddLast;
        // powerOfTwoForR_ = tilingData->powerOfTwoForR;
        // epsilon_ = tilingData->epsilon;
        // avgFactor_ = (r_ == 0U) ? 0.0f : 1.0f / static_cast<float>(r_);

        // // 修正尾核要处理的A数据行数
        // aBlockFactor_ = (blockIdx_ < blockNum_ - 1) ? aBlockFactor_ : a1_ - (blockNum_ - 1) * aBlockFactor_;
        // rAlign_ = tilingData->rAlign;

        numN_ = 1;
        numC_ = 512;
        aBlockFactor_ = 512;
        aFactor_ = 512;
        blockIdx_ = GetBlockIdx();
        blockNum_ = GetBlockNum();
        a1_ = numN_ * numC_;
        r_ = 512 * 4;

        rAlign_ = r_; // 32B 对齐
        avgFactor_ = (r_ == 0U) ? 1.0f : 1.0f / static_cast<float>(r_);

        curAFactor_ = (blockIdx_ < blockNum_ - 1) ? aBlockFactor_ : a1_ - (blockNum_ - 1) * aBlockFactor_;
        binAddQuotient_ = 512;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR variance)
    {
        if (blockIdx_ >= blockNum_) { // 核编号大于实际需要的核数时，问：其他算子是怎么判断的？
            return;
        }

        uint64_t gmOffset = blockIdx_ * aBlockFactor_ * r_;
        uint64_t gmLen = curAFactor_ * r_;

        xGm_.SetGlobalBuffer((__gm__ T_X*)x + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_BETA*)gamma, r_);
        betaGm_.SetGlobalBuffer((__gm__ T_BETA*)beta, r_);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + gmOffset, gmLen);
        meanGm_.SetGlobalBuffer((__gm__ T_MEAN*)mean + gmOffset, gmLen);
        varianceGm_.SetGlobalBuffer((__gm__ T_MEAN*)variance + gmOffset, gmLen);

        // uint64_t ubFactorRstd = CeilAlign(aBlockFactor_, B32_BLOCK_NUM);
        pipe_.InitBuffer(inQueueX_, DOUBLE_BUFFER_NUM, rAlign_ * sizeof(T_X) * aFactor_);
        pipe_.InitBuffer(inQueueGamma_, 1, rAlign_ * sizeof(T_BETA));
        pipe_.InitBuffer(inQueueBeta_, 1, rAlign_ * sizeof(T_BETA));
        pipe_.InitBuffer(outQueueY_, DOUBLE_BUFFER_NUM, rAlign_ * sizeof(T_X) * aFactor_);
        pipe_.InitBuffer(outQueueMean_, DOUBLE_BUFFER_NUM, aBlockFactor_ * sizeof(T_MEAN));
        pipe_.InitBuffer(outQueueVariance_, DOUBLE_BUFFER_NUM, aBlockFactor_ * sizeof(T_MEAN));
        pipe_.InitBuffer(rstdBuf_, aBlockFactor_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t cInner;
        int64_t cOuter;
        int64_t cTail;
        int64_t numN;
        uint32_t perCoreCnt;
        uint32_t lastCoreCnt;
        int64_t totalCnt = cOuter * numN;
        
        int64_t startIndex = blockIdx_ * perCoreCnt;
        int64_t endIndex = ((blockIdx_ + 1) * perCoreCnt > totalCnt) ? totalCnt : (blockIdx_ + 1) * perCoreCnt;
        for (uint64_t i = startIndex; i < endIndex; ++i) {
            uint32_t n = i / cOuter;
            uint32_t cIdx = i % cOuter;
            int64_t cOffset = cIdx * perCoreCnt;
            uint32_t tileLen = (cIdx == cOuter -1) ? perCoreCnt : lastCoreCnt;
            CopyInGammaBeta(); // 拷贝输入gamma、beta到UB
            LocalTensor<T_BETA> gammaLocal = inQueueGamma_.DeQue<T_BETA>();
            LocalTensor<T_BETA> betaLocal = inQueueBeta_.DeQue<T_BETA>();
            uint32_t repeatTimes = ops::CeilDiv(aBlockFactor_, aFactor_);
            for (uint32_t repeat = 0; repeat < repeatTimes; repeat++) {
                uint64_t offset = repeat * aFactor_ * r_;
                uint32_t curRows =
                    (aBlockFactor_ - repeat * aFactor_) > aFactor_ ? aFactor_ : (aBlockFactor_ - repeat * aFactor_);
                Compute(repeat, gammaLocal, betaLocal, curRows, offset);
            }
            inQueueGamma_.FreeTensor(gammaLocal);
            inQueueBeta_.FreeTensor(betaLocal);
        }
    }
private:
    __aicore__ inline void CopyInX(uint64_t offset, uint32_t curCols, uint32_t curRows = 0)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams extParams{
            static_cast<uint16_t>(curRows),                           // blockCount
            static_cast<uint32_t>(r_ * sizeof(T_X)),                  // blockLen
            static_cast<uint32_t>(0),                                 // srcStride
            static_cast<uint32_t>((r_ - curCols) * sizeof(T_X) / 32), // dstStride
            0                                                         // rsv
        };
        DataCopyPadExtParams<T_X> padParams{
            false,                   // isPad
            static_cast<uint8_t>(0), // leftPadding
            static_cast<uint8_t>(0), // rightPadding
            static_cast<T_X>(0.0)    // paddingValue
        };
        DataCopyPad(xLocal, xGm_[offset], extParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInGammaBeta()
    {
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.AllocTensor<T_GAMMA>();
        LocalTensor<T_GAMMA> betaLocal = inQueueBeta_.AllocTensor<T_GAMMA>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1),                    // blockCount
            static_cast<uint32_t>(r_ * sizeof(T_GAMMA)), // blockLen
            static_cast<uint32_t>(0),                    // srcStride
            static_cast<uint32_t>(0),                    // dstStride
            0                                            // rsv
        };
        DataCopyPadExtParams<T_GAMMA> padParams{
            false,                    // isPad
            static_cast<uint8_t>(0),  // leftPadding
            static_cast<uint8_t>(0),  // rightPadding
            static_cast<T_GAMMA>(0.0) // paddingValue
        };
        DataCopyPad(gammaLocal, gammaGm_, copyParams, padParams);
        DataCopyPad(betaLocal, betaGm_, copyParams, padParams);
        inQueueGamma_.EnQue(gammaLocal);
        inQueueBeta_.EnQue(betaLocal);
    }

    __aicore__ inline void Compute(
        uint32_t rowRepeat, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal, uint32_t curRows,
        uint64_t offset)
    {
        CopyInX(offset, rAlign_, curRows); // 拷贝输入x到UB
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        LocalTensor<T_MEAN> meanLocal = outQueueMean_.AllocTensor<T_MEAN>();
        LocalTensor<T_MEAN> varLocal = outQueueVariance_.AllocTensor<T_MEAN>();
        // 存储 fp32 版本的 meanLocal 和 varLocal
        LocalTensor<float> meanFp32Local = meanFp32Buff_.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>(); // 存储 fp32 版本的var 和 varu 算出来的 rstd
        CalculateSquareReduceSum(
            xLocal, meanLocal, varLocal, meanFp32Local, rstdLocal, curRows, rAlign_, 0, avgFactor_);
        CalculateRstd(rstdLocal, curRows, epsilon_, rstdLocal);

        outQueueMean_.EnQue<T_MEAN>(meanLocal);
        outQueueVariance_.EnQue<T_MEAN>(varLocal); 
        
        // 搬出 mean var
        outQueueMean_.FreeTensor(meanLocal);
        outQueueVariance_.FreeTensor(varLocal);

        LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();
        // 计算输出Y的结果，并拷贝到yGm_
        CalculateY(xLocal, gammaLocal, betaLocal, yLocal, meanFp32Local, rstdLocal, curRows, rAlign_, r_);
        // outQueueY_.EnQue<T_X>(yLocal);
        // CopyOutY(offset, curRows, rAlign_);
        // CopyOutMeanVar(offset, curRows, rAlign_);

        outQueueY_.FreeTensor(varLocal);
    }



    __aicore__ inline void CalculateY(
        LocalTensor<T_X>& xLocal, LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal,
        LocalTensor<T_X>& yLocal, LocalTensor<float>& meanFp32Local, LocalTensor<float>& rstdLocal, uint32_t curRows,
        uint32_t numColAlign, uint32_t reduceNum)
    {
        __local_mem__ T_X* xInUb = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T* yInUb = (__local_mem__ T*)yLocal.GetPhyAddr();
        __local_mem__ float* meanFp32Ub = (__local_mem__ float*)meanFp32Local.GetPhyAddr();
        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaInUb = (__local_mem__ T*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaInUb = (__local_mem__ T*)betaLocal.GetPhyAddr();

        uint16_t loopRows = static_cast<uint16_t>(curRows);
        uint16_t loopCols = static_cast<uint16_t>((reduceNum + VL_FP32 - 1) / VL_FP32);
        __VEC_SCOPE__ {
            RegTensor<float> xReg;
            RegTensor<float> rstdReg;
            RegTensor<float> meanReg;
            RegTensor<float> gammaReg;
            RegTensor<float> betaReg;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            for (uint16_t i = 0; i < loopRows; ++i) {
                uint32_t sregCount = reduceNum;
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdInUb + i);
                DataCopy<float, LoadDist::DIST_BRC_B32>(meanReg, meanFp32Ub + i);
                DataCopy<float, LoadDist::DIST_BRC_B32>(gammaReg, gammaInUb + i);
                DataCopy<float, LoadDist::DIST_BRC_B32>(betaReg, betaInUb + i);
                for (uint16_t r = 0; r < loopCols; ++r) {
                    MaskReg regCurLoop = UpdateMask<float>(sregCount);
                    uint32_t offset = i * numColAlign + r * VL_FP32;
                    LoadTensorForDtypeTIn<T_X>(xInUb, xReg, regCurLoop, offset);
                    Sub(xReg, xReg, mean, regCurLoop);
                    Mul(xReg, xReg, rstdReg, regCurLoop);
                    Mul(xReg, xReg, gammaReg, regCurLoop);
                    Add(xReg, xReg, betaReg, regCurLoop);
                    StoreTensorForDtypeTOut<T_X>(yInUb, xReg, regCurLoop, offset);
                }
            }
        }
    }

    // xFp32Local：过程中的Float32的x
    // xReduceLocal：variance
    // curRows：当前UB一次处理多少行
    // numColAlign：r_，要不要对齐？和什么对齐？
    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<T_X>& xLocal, LocalTensor<T_MEAN>& meanLocal, LocalTensor<T_MEAN>& varLocal,
        LocalTensor<float>& meanFp32Local, LocalTensor<float>& varFp32Local, uint32_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        LocalTensor<float> binaryAddBuffTmp = binaryAddBuf.Get<float>();
        LocalTensor<float> xFp32Local = xFp32Tmp.Get<float>();
        __local_mem__ T_X* xInUb = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_MEAN* meanUb = (__local_mem__ T_MEAN*)meanLocal.GetPhyAddr();
        __local_mem__ T_MEAN* varUb = (__local_mem__ T_MEAN*)varLocal.GetPhyAddr();

        __local_mem__ float* meanFp32Ub = (__local_mem__ float*)meanFp32Local.GetPhyAddr();
        __local_mem__ float* varFp32Ub = (__local_mem__ float*)varFp32Local.GetPhyAddr();
        __local_mem__ float* tmpUb = (__local_mem__ float*)binaryAddBuffTmp.GetPhyAddr(); // 二分累加 tmp buffer

        if (reduceNum <= VL_FP32) {
            CalculateMeanLessThanVL(xInUb, meanUb, meanFp32Ub, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumLessThanVL(
                xInUb, meanFp32Ub, varUb, varFp32Ub, curRows, numColAlign, reduceNum, avgFactor);
        } else if (reduceNum <= VL_FP32 + VL_FP32) {
            CalculateMeanLessThanTwoVL(xInUb, meanUb, meanFp32Ub, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumLessThanTwoVL(
                xInUb, meanFp32Ub, varUb, varFp32Ub, curRows, numColAlign, reduceNum, avgFactor);
        } else if (reduceNum <= VL_FP32 * VL_FP32 * NUM_TWO) {
            CalculateMeanSumCommon<NUM_ONE>(xInUb, meanUb, meanFp32Ub, tmpUb, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumCommon<NUM_ONE>(xInUb, meanFp32Ub, varUb, tmpUb, varFp32Ub, curRows, numColAlign, reduceNum, avgFactor);
        } else {
            CalculateMeanSumCommon<NUM_TWO>(xInUb, meanUb, meanFp32Ub, tmpUb, curRows, numColAlign, reduceNum, avgFactor);
            CalculateSquareReduceSumCommon<NUM_TWO>(xInUb, meanFp32Ub, varUb, tmpUb, varFp32Ub, curRows, numColAlign, reduceNum, avgFactor);
        }
    }

    // LessThanVL
    __aicore__ inline void CalculateMeanLessThanVL(
        __local_mem__ T_X* xInUb, __local_mem__ T_MEAN* meanUb, __local_mem__ float* meanFp32Ub, uint16_t curRows,
        uint32_t numColAlign, uint32_t reduceNum, float avgFactor)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> mean;

            uint32_t sreg0 = reduceNum;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            for (uint16_t i = 0; i < curRows; i++) {
                LoadTensorForDtypeTIn<T_X>(xInUb, x, pregLoop, i * numColAlign);
                ReduceSum(mean, x, pregLoop);
                Mul(mean, mean, avgFactor, pregOne);
                StoreTensorForDtypeTOut<T_MEAN>(meanUb, mean, pregOne, i);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanFp32Ub + i, mean, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanVL(
        __local_mem__ T_X* xInUb, __local_mem__ float* meanFp32Ub, __local_mem__ T_MEAN* varUb,
        __local_mem__ float* varFp32Ub, uint16_t curRows, uint32_t numColAlign, uint32_t reduceNum, float avgFactor)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> mean;
            RegTensor<float> vMean;

            uint32_t sreg0 = reduceNum;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            for (uint16_t i = 0; i < curRows; i++) {
                LoadTensorForDtypeTIn<T_X>(xInUb, x, pregLoop, i * numColAlign);
                LoadScalarForDtypeTIn<float>(meanFp32Ub, mean, pregLoop, i);
                Sub(x, x, mean, pregLoop);
                Mul(x, x, x, pregLoop);
                ReduceSum(vMean, x, pregLoop);
                Mul(vMean, vMean, avgFactor, pregOne);
                StoreTensorForDtypeTOut<T_MEAN>(varUb, vMean, pregOne, i);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varFp32Ub + i, vMean, pregOne);
            }
        }
    }

    // LessThanTwoVL
    __aicore__ inline void CalculateMeanLessThanTwoVL(
        __local_mem__ T_X* xInUb, __local_mem__ T_MEAN* meanUb, __local_mem__ float* meanFp32Ub, uint16_t curRows,
        uint32_t numColAlign, uint32_t reduceNum, float avgFactor)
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
                LoadTensorForDtypeTIn<T_X>(xInUb, x, pregFull, i * numColAlign);
                LoadTensorForDtypeTIn<T_X>(xInUb + VL_FP32, xFold, pregTail, i * numColAlign);
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregTail);
                Add(x, x, xFold, pregFull);
                ReduceSum(mean, x, pregFull);
                Mul(mean, mean, avgFactor, pregOne);
                StoreTensorForDtypeTOut<T_MEAN>(meanUb, mean, pregOne, i);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanFp32Ub + i, mean, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLessThanTwoVL(
        __local_mem__ T_X* xInUb, __local_mem__ float* meanFp32Ub, __local_mem__ T_MEAN* varUb,
        __local_mem__ float* varFp32Ub, uint16_t curRows, uint32_t numColAlign, uint32_t reduceNum, float avgFactor)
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
                LoadTensorForDtypeTIn<T_X>(xInUb, x, pregFull, i * numColAlign);
                LoadTensorForDtypeTIn<T_X>(xInUb + VL_FP32, xFold, pregTail, i * numColAlign);
                LoadScalarForDtypeTIn<float>(meanFp32Ub, mean, pregLoop, i);
                Sub(x, x, mean, pregFull);
                Sub(xFold, xFold, mean, pregTail);
                Mul(x, x, x, pregFull);
                Mul(xFold, xFold, xFold, pregTail);
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregTail);
                Add(x, x, xFold, pregFull);
                ReduceSum(vMean, x, pregFull);
                StoreTensorForDtypeTOut<T_MEAN>(varUb, vMean, pregOne, i);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varFp32Ub + i, vMean, pregOne);
            }
        }
    }

    //
    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateMeanSumCommon(
        __local_mem__ T_X* xInUb, __local_mem__ T_MEAN* meanUb, __local_mem__ float* meanFp32Ub,
        __local_mem__ float* tmpUb, uint16_t curRows, uint32_t numColAlign, uint32_t reduceNum, float avgFactor)
    {
        uint32_t binaryAddQuotient = binAddQuotient_;     // TODO:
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
            RegTensor<float> mean;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;
            for (uint16_t i = 0; i < curRows; ++i) {
                uint32_t baseOffset = i * numColAlign;
                for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<T_X>(xInUb, x, pregFull, offset);
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddQuotient, xFold, pregFull, offset);
                    Add(x, x, xFold, pregFull);
                    ReduceSum(mean, x, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + r), mean, pregOne);
                }
                uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * VL_FP32;
                for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
                    uint16_t offset = baseOffset;
                    pregLoop = UpdateMask<float>(sregRemainder);
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddRemainderFloorLoop, x, pregFull, offset);
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddRemainderFloorLoop * VL_FP32 + binaryAddQuotient, xFold, pregLoop, offset);
                    ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLoop);
                    Add(x, x, xFold, pregFull)
                    ReduceSum(mean, x, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), mean,
                        pregOne);
                }
                for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddRemainderCeilLoop * VL_FP32, x, pregFull, offset);
                    ReduceSum(mean, x, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r),
                        mean, pregOne);
                }
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            if constexpr (LAST_LOOP_NUMS == 1) {
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    ReduceSum(vMean, x, pregLast);
                    Mul(vMean, vMean, avgFactor, pregLast);
                    StoreTensorForDtypeTOut<T_MEAN>(meanUb, vMean, pregOne, i);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanFp32Ub + i, vMean, pregOne);
                }
            } else if constexpr (LAST_LOOP_NUMS == 2) {
                lastBinaryAddNum -= VL_FP32;
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    DataCopy(xFold, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + VL_FP32));
                    ShiftLefts(
                        (RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLast);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    Mul(vMean, vMean, avgFactor, pregLast);
                    StoreTensorForDtypeTOut<T_MEAN>(meanUb, vMean, pregOne, i);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanFp32Ub + i, vMean, pregOne);
                }
            }
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateSquareReduceSumCommon(
        __local_mem__ T_X* xInUb, __local_mem__ float* meanFp32Ub, __local_mem__ T_MEAN* varUb,
        __local_mem__ float* tmpUb, __local_mem__ float* varFp32Ub, uint16_t curRows, uint32_t numColAlign,
        uint32_t reduceNum, float avgFactor)
    {
        uint32_t binaryAddQuotient = binAddQuotient_;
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
            RegTensor<float> mean;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;

            for (uint16_t i = 0; i < curRows; ++i) {
                uint32_t baseOffset = i * numColAlign;
                LoadScalarForDtypeTIn<float>(meanFp32Ub, mean, pregFull, i);
                for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<T_X>(xInUb, x, pregFull, offset);
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddQuotient, xFold, pregFull, offset);
                    Sub(x, x, mean, pregFull);
                    Sub(xFold, xFold, mean, pregFull);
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
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddRemainderFloorLoop * VL_FP32, x, pregFull, offset);
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddRemainderFloorLoop * VL_FP32 + binaryAddQuotient, xFold, pregLoop, offset);
                    Sub(x, x, mean, pregFull);
                    Sub(xFold, xFold, mean, pregLoop);
                    Mul(x, x, x, pregFull);
                    Mul(xFold, xFold, xFold, pregLoop);
                    ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLoop);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), vMean, pregOne);
                }
                for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop);
                     r++) {
                    uint32_t offset = r * VL_FP32 + baseOffset;
                    LoadTensorForDtypeTIn<T_X>(xInUb + binaryAddRemainderCeilLoop * VL_FP32, x, pregFull, offset);
                    Sub(x, x, mean, pregFull);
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
                    StoreTensorForDtypeTOut<T_MEAN>(varUb, vMean, pregOne, i);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varFp32Ub + i, vMean, pregOne);
                }
            } else if constexpr (LAST_LOOP_NUMS == 2) {
                lastBinaryAddNum -= VL_FP32;
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < curRows; ++i) {
                    DataCopy(x, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                    DataCopy(xFold, tmpUb + static_cast<uint32_t>(i * lastBinaryAddNumAlign + VL_FP32));
                    ShiftLefts(
                        (RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLast);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    StoreTensorForDtypeTOut<T_MEAN>(varUb, vMean, pregOne, i);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varFp32Ub + i, vMean, pregOne);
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
    TPipe pipe_;
    GlobalTensor<T_X> xGm_, yGm_;
    GlobalTensor<T_BETA> gammaGm_, betaGm_;
    GlobalTensor<T_MEAN> meanGm_, varianceGm_;
    // UB Buffer
    TQue<QuePosition::VECIN, 1> inQueueX_, inQueueGamma_, inQueueBeta_;
    TQue<QuePosition::VECOUT, 1> outQueueY_, outQueueMean_, outQueueVariance_;
    // Buffer
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> meanFp32Buff_;

    // Tiling data
    int64_t numN_;
    int64_t numC_;
    int64_t curAFactor_; // 当前核处理
    uint32_t binAddQuotient_; // 二分累加折叠点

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
    uint64_t rAlign_{0};
};
} // namespace InstanceNormOps
#endif // INSTANCE_NORM_AR_FULL_REDUCE_H_
