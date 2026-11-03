/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef LAYER_NORM_V3_REGBASE_TRANSPOSE_H
#define LAYER_NORM_V3_REGBASE_TRANSPOSE_H

#include "layer_norm_v3_common.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace LayerNormV3 {
using AscendC::Reg::Div;
using AscendC::Reg::Duplicate;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Mul;
using AscendC::Reg::MulDstAdd;
using AscendC::Reg::Muls;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::Sub;
using AscendC::Reg::UpdateMask;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

template <typename T, typename U, typename M, bool IsOutRstd>
class LayerNormV3RegbaseTranspose {
    static constexpr uint32_t TRANSPOSE_SIZE = NCHW_CONV_ADDR_LIST_SIZE;
    static constexpr uint32_t B16_PER_B32 = sizeof(float) / sizeof(uint16_t);
    static constexpr uint32_t B32_TRANSPOSE_COLS = TRANSPOSE_SIZE / B16_PER_B32;

public:
    __aicore__ inline LayerNormV3RegbaseTranspose(const LayerNormV3TilingDataRegBaseTranspose* tiling, TPipe* pipe)
    {
        td_ = tiling;
        pipe_ = pipe;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR lastout)
    {
        xGm_.SetGlobalBuffer((__gm__ T*)x);
        yGm_.SetGlobalBuffer((__gm__ T*)y);
        gammaGm_.SetGlobalBuffer((__gm__ U*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ U*)beta);
        meanGm_.SetGlobalBuffer((__gm__ M*)mean);
        lastoutGm_.SetGlobalBuffer((__gm__ M*)lastout);
        tileA_ = td_->tileA;
        r_ = td_->r;
        rAlign_ = td_->rAlign;
        paramAlign_ = td_->paramAlign;

        const uint32_t matrixBytes = tileA_ * rAlign_ * sizeof(T);
        pipe_->InitBuffer(xQueue_, DOUBLE_BUFFER, matrixBytes);
        pipe_->InitBuffer(yQueue_, DOUBLE_BUFFER, matrixBytes);
        pipe_->InitBuffer(tempBuf_, tileA_ * r_ * sizeof(float));
        pipe_->InitBuffer(meanQueue_, DOUBLE_BUFFER, tileA_ * sizeof(float));
        pipe_->InitBuffer(lastoutQueue_, DOUBLE_BUFFER, tileA_ * sizeof(float));
        pipe_->InitBuffer(paramsQueue_, 1, NUM_TWO * paramAlign_ * sizeof(U));
        uint32_t powerOfTwo = 1;
        while (powerOfTwo < r_) {
            powerOfTwo *= NUM_TWO;
        }
        scale_ = 1.0f / static_cast<float>(powerOfTwo);
        powerOfTwo_ = static_cast<float>(powerOfTwo);
    }

    __aicore__ inline void Process()
    {
        const uint64_t begin = GetBlockIdx() * td_->aBlockFactor;
        if (begin >= td_->a) {
            return;
        }
        const uint64_t rows = td_->a - begin < td_->aBlockFactor ? td_->a - begin : td_->aBlockFactor;
        const uint64_t tileCount = (rows + tileA_ - 1) / tileA_;
        const uint32_t tailA = rows - (tileCount - 1) * tileA_;
        CopyInParams();
        paramsLocal_ = paramsQueue_.template DeQue<U>();
        NdDmaDci();
        CopyInX(begin, tileCount == 1 ? tailA : tileA_);
        for (uint64_t idx = 0; idx + 1 < tileCount; ++idx) {
            const uint64_t row = begin + idx * tileA_;
            const uint32_t nextA = idx + NUM_TWO == tileCount ? tailA : tileA_;
            ComputeMeanRstd(tileA_);
            CopyInX(row + tileA_, nextA);
            ComputeOutput(tileA_);
            CopyOutY(row, tileA_);
            CopyOutMeanLastout(row, tileA_);
        }

        const uint64_t lastRow = begin + (tileCount - 1) * tileA_;
        ComputeMeanRstd(tailA);
        ComputeOutput(tailA);
        CopyOutY(lastRow, tailA);
        CopyOutMeanLastout(lastRow, tailA);
        paramsQueue_.FreeTensor(paramsLocal_);
    }

private:
    __aicore__ inline void CopyInParams()
    {
        LocalTensor<U> params = paramsQueue_.template AllocTensor<U>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(r_ * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        DataCopyPad(params, gammaGm_, copy, pad);
        DataCopyPad(params[paramAlign_], betaGm_, copy, pad);
        paramsQueue_.EnQue(params);
    }

    __aicore__ inline void CopyInX(uint64_t row, uint32_t curA)
    {
        static constexpr NdDmaConfig config = {false};
        NdDmaLoopInfo<NUM_TWO> loop;
        loop.loopSrcStride[0] = 1;
        loop.loopSrcStride[1] = r_;
        loop.loopDstStride[0] = tileA_;
        loop.loopDstStride[1] = 1;
        loop.loopSize[0] = r_;
        loop.loopSize[1] = curA;
        NdDmaParams<T, NUM_TWO> params = {loop, 0};
        LocalTensor<T> x = xQueue_.template AllocTensor<T>();
        DataCopy<T, NUM_TWO, config>(x, xGm_[row * r_], params);
        xQueue_.EnQue(x);
    }

    __aicore__ inline void ComputeMeanRstd(uint32_t curA)
    {
        xLocal_ = xQueue_.template DeQue<T>();
        meanLocal_ = meanQueue_.template AllocTensor<float>();
        lastoutLocal_ = lastoutQueue_.template AllocTensor<float>();
        CalculateMeanRstd(xLocal_, meanLocal_, lastoutLocal_, curA);
    }

    __aicore__ inline void ComputeOutput(uint32_t curA)
    {
        LocalTensor<T> y = yQueue_.template AllocTensor<T>();
        // TransDataTo5HD reads complete tiles, including the A/R padding.
        Duplicate(y.template ReinterpretCast<uint32_t>(), uint32_t(0), tileA_ * rAlign_ * sizeof(T) / sizeof(uint32_t));
        LocalTensor<float> rstd = IsOutRstd ? lastoutLocal_ : tempBuf_.Get<float>();
        Normalize(y, rstd, curA);
        xQueue_.FreeTensor(xLocal_);
        yQueue_.EnQue(y);
        CastOutput(meanLocal_, curA);
        CastOutput(lastoutLocal_, curA);
        meanQueue_.EnQue(meanLocal_);
        lastoutQueue_.EnQue(lastoutLocal_);
    }

    __aicore__ inline void CalculateMeanRstd(const LocalTensor<T>& x, const LocalTensor<float>& mean,
                                             const LocalTensor<float>& rstd, uint32_t curA)
    {
        LocalTensor<float> temp = tempBuf_.Get<float>();
        // RA source reuse needs no scratch; borrow y for the buffer argument.
        LocalTensor<T> y = yQueue_.template AllocTensor<T>();
        LocalTensor<uint8_t> reduceTmp = y.template ReinterpretCast<uint8_t>();
        uint32_t srcShape[NUM_TWO] = {r_, tileA_};
        CalcReduceInput<false>(x, temp, mean, curA);
        AscendC::ReduceSum<float, Pattern::Reduce::RA, true>(mean, temp, reduceTmp, srcShape, false);
        CalcMeanOrRstd<false>(mean, curA);
        CalcReduceInput<true>(x, temp, mean, curA);
        AscendC::ReduceSum<float, Pattern::Reduce::RA, true>(rstd, temp, reduceTmp, srcShape, false);
        CalcMeanOrRstd<true>(rstd, curA);
        yQueue_.FreeTensor(y);
    }

    template <bool CALC_VARIANCE>
    __aicore__ inline void CalcReduceInput(const LocalTensor<T>& x, const LocalTensor<float>& temp,
                                           const LocalTensor<float>& mean, uint32_t curA)
    {
        __ubuf__ T* xAddr = (__ubuf__ T*)x.GetPhyAddr();
        __ubuf__ float* tempAddr = (__ubuf__ float*)temp.GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)mean.GetPhyAddr();
        const uint32_t stride = tileA_;
        const uint16_t rLoops = r_;
        const uint16_t aLoops = (curA + VL_B32 - 1) / VL_B32;
        const float scale = scale_;
        uint32_t maskCount = curA;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, meanReg, xSubMeanReg, reduceReg;
            for (uint16_t a = 0; a < aLoops; ++a) {
                MaskReg mask = UpdateMask<float>(maskCount);
                const uint32_t aOffset = a * VL_B32;
                if constexpr (CALC_VARIANCE) {
                    LoadAlign(meanReg, meanAddr + aOffset);
                }
                for (uint16_t r = 0; r < rLoops; ++r) {
                    const uint32_t index = r * stride + aOffset;
                    LoadRegForDtype<T>(xAddr, xReg, mask, index);
                    if constexpr (CALC_VARIANCE) {
                        Sub(xSubMeanReg, xReg, meanReg, mask);
                        Mul(reduceReg, xSubMeanReg, xSubMeanReg, mask);
                        Muls(reduceReg, reduceReg, scale, mask);
                    } else {
                        Muls(reduceReg, xReg, scale, mask);
                    }
                    StoreAlign(tempAddr + index, reduceReg, mask);
                }
            }
        }
    }

    template <bool CALC_RSTD>
    __aicore__ inline void CalcMeanOrRstd(const LocalTensor<float>& result, uint32_t curA)
    {
        __ubuf__ float* resultAddr = (__ubuf__ float*)result.GetPhyAddr();
        // Variance is kept in the output queue; its internal rstd reuses the completed reduce input.
        __ubuf__ float* rstdAddr = IsOutRstd ? resultAddr : (__ubuf__ float*)tempBuf_.Get<float>().GetPhyAddr();
        const uint16_t aLoops = (curA + VL_B32 - 1) / VL_B32;
        const float powerOfTwo = powerOfTwo_;
        const float reduceNum = static_cast<float>(r_);
        const float epsilon = td_->epsilon;
        uint32_t maskCount = curA;
        __VEC_SCOPE__
        {
            RegTensor<float> resultReg, rReg, rstdReg;
            for (uint16_t a = 0; a < aLoops; ++a) {
                MaskReg mask = UpdateMask<float>(maskCount);
                const uint32_t aOffset = a * VL_B32;
                LoadAlign(resultReg, resultAddr + aOffset);
                Duplicate(rReg, reduceNum, mask);
                Muls(resultReg, resultReg, powerOfTwo, mask);
                Div(resultReg, resultReg, rReg, mask);
                if constexpr (CALC_RSTD) {
                    if constexpr (!IsOutRstd) {
                        StoreAlign(resultAddr + aOffset, resultReg, mask);
                    }
                    NormCommon::ComputeRstdNewtonRaphsonReg<false>(resultReg, rstdReg, mask, epsilon);
                    StoreAlign(rstdAddr + aOffset, rstdReg, mask);
                } else {
                    StoreAlign(resultAddr + aOffset, resultReg, mask);
                }
            }
        }
    }

    __aicore__ inline void Normalize(const LocalTensor<T>& y, const LocalTensor<float>& rstd, uint32_t curA)
    {
        __ubuf__ T* xAddr = (__ubuf__ T*)xLocal_.GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)meanLocal_.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstd.GetPhyAddr();
        __ubuf__ U* gamma = (__ubuf__ U*)paramsLocal_.GetPhyAddr();
        __ubuf__ U* beta = gamma + paramAlign_;
        __ubuf__ T* yAddr = (__ubuf__ T*)y.GetPhyAddr();
        const uint32_t stride = tileA_;
        const uint16_t rLoops = r_;
        const uint16_t aLoops = (curA + VL_B32 - 1) / VL_B32;
        uint32_t maskCount = curA;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, meanReg, xSubMeanReg, value, rstdReg, gammaReg, betaReg;
            for (uint16_t a = 0; a < aLoops; ++a) {
                MaskReg mask = UpdateMask<float>(maskCount);
                const uint32_t aOffset = a * VL_B32;
                LoadAlign(meanReg, meanAddr + aOffset);
                LoadAlign(rstdReg, rstdAddr + aOffset);
                for (uint16_t r = 0; r < rLoops; ++r) {
                    const uint32_t index = r * stride + aOffset;
                    LoadRegForDtype<T>(xAddr, xReg, mask, index);
                    Sub(xSubMeanReg, xReg, meanReg, mask);
                    Mul(value, xSubMeanReg, rstdReg, mask);
                    LoadRegForDtype<U, LoadDist::DIST_BRC_B32, LoadDist::DIST_BRC_B16>(gamma, gammaReg, mask, r);
                    LoadRegForDtype<U, LoadDist::DIST_BRC_B32, LoadDist::DIST_BRC_B16>(beta, betaReg, mask, r);
                    MulDstAdd(value, gammaReg, betaReg, mask);
                    StoreRegForDtype<T>(yAddr, value, mask, index);
                }
            }
        }
    }

    __aicore__ inline void TransposeOutput(const LocalTensor<T>& src, const LocalTensor<T>& dst, uint32_t curA)
    {
        const uint32_t aRepeats = (curA + TRANSPOSE_SIZE - 1) / TRANSPOSE_SIZE;
        constexpr uint32_t cols = IsSameType<T, float>::value ? B32_TRANSPOSE_COLS : TRANSPOSE_SIZE;
        const uint32_t rRepeats = rAlign_ / cols;
        for (uint32_t r = 0; r < rRepeats; ++r) {
            TransDataTo5HDParams params;
            params.repeatTimes = aRepeats;
            params.srcRepStride = aRepeats == 1 ? 0 : sizeof(T) / sizeof(uint16_t);
            params.dstRepStride = aRepeats == 1 ? 0 : TRANSPOSE_SIZE * rRepeats;
            LocalTensor<T> srcList[TRANSPOSE_SIZE];
            LocalTensor<T> dstList[TRANSPOSE_SIZE];
            if constexpr (IsSameType<T, float>::value) {
                for (uint32_t j = 0; j < B32_TRANSPOSE_COLS; ++j) {
                    const uint32_t srcOffset = (r * B32_TRANSPOSE_COLS + j) * tileA_;
                    srcList[j] = src[srcOffset];
                    srcList[j + B32_TRANSPOSE_COLS] = src[srcOffset + B32_TRANSPOSE_COLS];
                    const uint32_t dstOffset = r * B32_TRANSPOSE_COLS + rAlign_ * j;
                    dstList[j * B16_PER_B32] = dst[dstOffset];
                    dstList[j * B16_PER_B32 + 1] = dst[dstOffset + rAlign_ * B32_TRANSPOSE_COLS];
                }
            } else {
                for (uint32_t j = 0; j < TRANSPOSE_SIZE; ++j) {
                    srcList[j] = src[(r * TRANSPOSE_SIZE + j) * tileA_];
                    dstList[j] = dst[r * TRANSPOSE_SIZE + rAlign_ * j];
                }
            }
            TransDataTo5HD<T>(dstList, srcList, params);
        }
    }

    __aicore__ inline void CopyOutY(uint64_t row, uint32_t curA)
    {
        LocalTensor<T> src = yQueue_.template DeQue<T>();
        LocalTensor<T> dst = yQueue_.template AllocTensor<T>();
        TransposeOutput(src, dst, curA);
        yQueue_.FreeTensor(src);
        yQueue_.EnQue(dst);
        dst = yQueue_.template DeQue<T>();
        DataCopyExtParams copy;
        copy.blockCount = curA;
        copy.blockLen = r_ * sizeof(T);
        const uint32_t alignedBytes = (copy.blockLen + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        copy.srcStride = (rAlign_ * sizeof(T) - alignedBytes) / BLOCK_SIZE;
        copy.dstStride = 0;
        DataCopyPad(yGm_[row * r_], dst, copy);
        yQueue_.FreeTensor(dst);
    }

    __aicore__ inline void CastOutput(const LocalTensor<float>& output, uint32_t count)
    {
        if constexpr (!IsSameType<M, float>::value) {
            __ubuf__ float* source = (__ubuf__ float*)output.GetPhyAddr();
            __ubuf__ M* destination = (__ubuf__ M*)output.GetPhyAddr();
            const uint16_t loops = (count + VL_B32 - 1) / VL_B32;
            __VEC_SCOPE__
            {
                RegTensor<float> outputReg;
                for (uint16_t idx = 0; idx < loops; ++idx) {
                    MaskReg mask = UpdateMask<float>(count);
                    LoadAlign(outputReg, source + idx * VL_B32);
                    StoreRegForDtype<M>(destination, outputReg, mask, idx * VL_B32);
                }
            }
        }
    }

    __aicore__ inline void CopyOutMeanLastout(uint64_t row, uint32_t curA)
    {
        LocalTensor<float> mean = meanQueue_.template DeQue<float>();
        LocalTensor<float> lastout = lastoutQueue_.template DeQue<float>();
        DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(curA * sizeof(M)), 0, 0, 0};
        DataCopyPad(meanGm_[row], mean.template ReinterpretCast<M>(), dataCopyParams);
        DataCopyPad(lastoutGm_[row], lastout.template ReinterpretCast<M>(), dataCopyParams);
        meanQueue_.FreeTensor(mean);
        lastoutQueue_.FreeTensor(lastout);
    }

    const LayerNormV3TilingDataRegBaseTranspose* td_;
    TPipe* pipe_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xQueue_;
    TQue<QuePosition::VECIN, 1> paramsQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> yQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> meanQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> lastoutQueue_;
    TBuf<TPosition::VECCALC> tempBuf_;
    GlobalTensor<T> xGm_, yGm_;
    GlobalTensor<U> gammaGm_, betaGm_;
    GlobalTensor<M> meanGm_, lastoutGm_;
    LocalTensor<U> paramsLocal_;
    LocalTensor<T> xLocal_;
    LocalTensor<float> meanLocal_, lastoutLocal_;
    uint32_t tileA_, r_, rAlign_, paramAlign_;
    float scale_, powerOfTwo_;
};
} // namespace LayerNormV3
#endif // LAYER_NORM_V3_REGBASE_TRANSPOSE_H
