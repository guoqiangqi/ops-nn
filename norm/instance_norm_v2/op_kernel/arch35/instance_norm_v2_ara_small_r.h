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
 * \file instance_norm_v2_ara_small_r.h
 * \brief InstanceNorm V2 ARA Small R kernel for NHWC format (non-full-load pattern)
 */

#ifndef INSTANCE_NORM_V2_ARA_SMALL_R_H
#define INSTANCE_NORM_V2_ARA_SMALL_R_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "instance_norm_v2_base.h"

namespace InstanceNormV2Ops
{
using namespace AscendC;
using namespace AscendC::MicroAPI;

template <typename T, typename T_B>
class InstanceNormV2ARASmallR
{
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;
    static constexpr uint16_t VECTOR_LENGTH = GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = 32;

public:
    __aicore__ inline InstanceNormV2ARASmallR() : pipe_(nullptr), tilingData_(nullptr) {}

    __aicore__ inline InstanceNormV2ARASmallR(const InstanceNormV2ARASmallRTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;
        nFactor_ = tilingData_->powerOfTwoForR > 0 ?
                     static_cast<float>(1) / static_cast<float>(tilingData_->powerOfTwoForR) : 1.0f;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean_out,
                                  GM_ADDR var_out, TPipe* pipeIn)
    {
        pipe_ = pipeIn;

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        gammaGm_.SetGlobalBuffer((__gm__ T_B*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ T_B*)beta);
        yGm_.SetGlobalBuffer((__gm__ T*)y);
        meanGm_.SetGlobalBuffer((__gm__ float*)mean_out);
        varianceGm_.SetGlobalBuffer((__gm__ float*)var_out);

        int64_t xShapeLen = tilingData_->tileA0Len * tilingData_->smallRFactor;
        pipe_->InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(float));

        pipe_->InitBuffer(xMaxBuf_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(xSumBuf_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(xSumSqBuf_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(gammaBuf_, tilingData_->tileA0Len * sizeof(T_B));
        pipe_->InitBuffer(betaBuf_, tilingData_->tileA0Len * sizeof(T_B));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t beginIdx = blockIdx * tilingData_->tilesPerCore;
        int64_t endIdx = beginIdx + tilingData_->tilesPerCore;
        endIdx = endIdx > tilingData_->totalTiles ? tilingData_->totalTiles : endIdx;

        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            int64_t curA0Idx = curIdx % tilingData_->a0Outer;
            int64_t curA1Idx = curIdx / tilingData_->a0Outer;

            uint32_t curTileA0Len =
                curA0Idx == (tilingData_->a0Outer - 1) ? tilingData_->tileA0Tail : tilingData_->tileA0Len;

            int64_t xOffset = curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len +
                              curA0Idx * tilingData_->tileA0Len;
            int64_t gammaBetaOffset = curA0Idx * tilingData_->tileA0Len;
            int64_t meanVarOffset = curA1Idx * tilingData_->a0Outer * tilingData_->tileA0Len +
                                  curA0Idx * tilingData_->tileA0Len;

            ProcessTile(curTileA0Len, xOffset, gammaBetaOffset, meanVarOffset);
        }
    }

private:
    __aicore__ inline void ProcessTile(uint32_t curTileA0Len, int64_t xOffset, int64_t gammaBetaOffset,
                                        int64_t meanVarOffset)
    {
        uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);

        CalcReduceMax(curTileA0Len, xOffset, loopA0Num);
        CalcReduceSumAndSumSq(curTileA0Len, xOffset, loopA0Num);

        CopyInGammaBeta(gammaBetaOffset, curTileA0Len);
        LocalTensor<T_B> gammaLocal = gammaBuf_.Get<T_B>();
        LocalTensor<T_B> betaLocal = betaBuf_.Get<T_B>();

        CalculateRstd(curTileA0Len);

        for (int64_t idx = 0; idx < tilingData_->smallRTotalLoop; idx++) {
            int64_t curTileRLen =
                idx == (tilingData_->smallRTotalLoop - 1) ? tilingData_->smallRTail : tilingData_->smallRFactor;
            int64_t offset = xOffset + idx * tilingData_->smallRFactor * tilingData_->totalA0Len;
            CopyInX(offset, curTileRLen, curTileA0Len);
            LocalTensor<float> yFp32Ub = CalculateY(curTileRLen, curTileA0Len, loopA0Num, gammaLocal, betaLocal);
            yQueue_.EnQue(yFp32Ub);
            CopyOutY(offset, curTileRLen, curTileA0Len);
        }

        SaveMeanVar(meanVarOffset, curTileA0Len);
    }

    __aicore__ inline void CalcReduceMax(uint32_t curTileA0Len, int64_t xOffsetStart, uint16_t loopA0Num)
    {
        LocalTensor<float> xMaxTensor = xMaxBuf_.Get<float>();
        __local_mem__ float* xMaxLocal = (__local_mem__ float*)xMaxTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> maxReg;
            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;
            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                Duplicate(maxReg, static_cast<float>(-INFINITY), pregMask);
                DataCopy(xMaxLocal + k * VL_FP32, maxReg, pregMask);
            }
        }

        uint32_t tileA0Len = tilingData_->tileA0Len;

        for (int64_t idx = 0; idx < tilingData_->smallRTotalLoop; idx++) {
            int64_t curTileRLen =
                idx == (tilingData_->smallRTotalLoop - 1) ? tilingData_->smallRTail : tilingData_->smallRFactor;
            uint16_t curTileRLenVl = static_cast<uint16_t>(curTileRLen);
            int64_t xOffset = xOffsetStart + idx * tilingData_->smallRFactor * tilingData_->totalA0Len;

            CopyInX(xOffset, curTileRLen, curTileA0Len);
            LocalTensor<T> x = xQueue_.DeQue<T>();
            __local_mem__ T* xLocal = (__local_mem__ T*)x.GetPhyAddr();

            __VEC_SCOPE__
            {
                RegTensor<float> xReg;
                RegTensor<float> maxReg;
                MaskReg pregMask;
                uint32_t sreg = curTileA0Len;

                for (uint16_t k = 0; k < loopA0Num; k++) {
                    pregMask = UpdateMask<float>(sreg);
                    DataCopy(maxReg, xMaxLocal + k * VL_FP32);
                    for (uint16_t i = 0; i < curTileRLenVl; i++) {
                        uint32_t offset = i * tileA0Len + k * VL_FP32;
                        LoadTensorForDtypeT(xLocal, xReg, pregMask, offset);
                        Max(maxReg, maxReg, xReg, pregMask);
                    }
                    DataCopy(xMaxLocal + k * VL_FP32, maxReg, pregMask);
                }
            }

            xQueue_.FreeTensor(x);
        }
    }

    __aicore__ inline void CalcReduceSumAndSumSq(uint32_t curTileA0Len, int64_t xOffsetStart, uint16_t loopA0Num)
    {
        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        LocalTensor<float> xSumSqTensor = xSumSqBuf_.Get<float>();
        LocalTensor<float> xMaxTensor = xMaxBuf_.Get<float>();

        __local_mem__ float* xSumLocal = (__local_mem__ float*)xSumTensor.GetPhyAddr();
        __local_mem__ float* xSumSqLocal = (__local_mem__ float*)xSumSqTensor.GetPhyAddr();
        __local_mem__ float* xMaxLocal = (__local_mem__ float*)xMaxTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> sumReg;
            RegTensor<float> sumSqReg;
            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;
            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                Duplicate(sumReg, 0.0, pregMask);
                Duplicate(sumSqReg, 0.0, pregMask);
                DataCopy(xSumLocal + k * VL_FP32, sumReg, pregMask);
                DataCopy(xSumSqLocal + k * VL_FP32, sumSqReg, pregMask);
            }
        }

        uint32_t tileA0Len = tilingData_->tileA0Len;

        for (int64_t idx = 0; idx < tilingData_->smallRTotalLoop; idx++) {
            int64_t curTileRLen =
                idx == (tilingData_->smallRTotalLoop - 1) ? tilingData_->smallRTail : tilingData_->smallRFactor;
            uint16_t curTileRLenVl = static_cast<uint16_t>(curTileRLen);
            int64_t xOffset = xOffsetStart + idx * tilingData_->smallRFactor * tilingData_->totalA0Len;

            CopyInX(xOffset, curTileRLen, curTileA0Len);
            LocalTensor<T> x = xQueue_.DeQue<T>();
            __local_mem__ T* xLocal = (__local_mem__ T*)x.GetPhyAddr();

            __VEC_SCOPE__
            {
                RegTensor<float> xReg, shiftedReg, sumReg, sumSqReg, maxReg;
                MaskReg pregMask;
                uint32_t sreg = curTileA0Len;

                for (uint16_t k = 0; k < loopA0Num; k++) {
                    pregMask = UpdateMask<float>(sreg);
                    DataCopy(maxReg, xMaxLocal + k * VL_FP32);
                    DataCopy(sumReg, xSumLocal + k * VL_FP32);
                    DataCopy(sumSqReg, xSumSqLocal + k * VL_FP32);

                    for (uint16_t i = 0; i < curTileRLenVl; i++) {
                        uint32_t offset = i * tileA0Len + k * VL_FP32;
                        LoadTensorForDtypeT(xLocal, xReg, pregMask, offset);
                        Sub(shiftedReg, xReg, maxReg, pregMask);
                        Exp(shiftedReg, shiftedReg, pregMask);

                        Muls(shiftedReg, shiftedReg, nFactor_, pregMask);
                        Add(sumReg, sumReg, shiftedReg, pregMask);
                        Mul(xReg, shiftedReg, shiftedReg, pregMask);
                        Muls(xReg, xReg, nFactor_, pregMask);
                        Add(sumSqReg, sumSqReg, xReg, pregMask);
                    }

                    DataCopy(xSumLocal + k * VL_FP32, sumReg, pregMask);
                    DataCopy(xSumSqLocal + k * VL_FP32, sumSqReg, pregMask);
                }
            }

            xQueue_.FreeTensor(x);
        }
    }

    __aicore__ inline void CalculateRstd(uint32_t curTileA0Len)
    {
        LocalTensor<float> rstdTensor = rstdBuf_.Get<float>();
        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        LocalTensor<float> xSumSqTensor = xSumSqBuf_.Get<float>();

        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdTensor.GetPhyAddr();
        __local_mem__ float* sumAddr = (__local_mem__ float*)xSumTensor.GetPhyAddr();
        __local_mem__ float* sumSqAddr = (__local_mem__ float*)xSumSqTensor.GetPhyAddr();

        uint16_t aLoop = ops::CeilDiv(curTileA0Len, VL_FP32);
        float eps = tilingData_->epsilon;

        __VEC_SCOPE__
        {
            RegTensor<float> sum, sumSq, mean, var, r, y, s, t, t1, rstd, scalarInf, scalarZero, scalarOneHalf, scalarOne, minusOne, scalarThreeHalves;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg cmpRegZero, cmpRegInf;

            Duplicate(scalarInf, RMS_POS_INF, pregMain);
            Duplicate(scalarZero, RMS_ZERO, pregMain);
            Duplicate(scalarOneHalf, 0.5f, pregMain);
            Duplicate(scalarThreeHalves, 1.5f, pregMain);
            Duplicate(scalarOne, 1.0f, pregMain);
            Duplicate(minusOne, -1.0f, pregMain);

            for (uint16_t k = 0; k < aLoop; ++k) {
                uint32_t sreg = curTileA0Len;
                pregMain = UpdateMask<float>(sreg);

                DataCopy(sum, sumAddr + k * VL_FP32);
                DataCopy(sumSq, sumSqAddr + k * VL_FP32);

                Mul(var, sumSq, sumSq, pregMain);
                Muls(mean, sum, -1.0f, pregMain);
                Mula(var, mean, sum, pregMain);

                Adds(var, var, eps, pregMain);
                Div(r, scalarOne, var, pregMain);
                Sqrt(y, r, pregMain);
                Muls(t, var, -0.5f, pregMain);
                Mul(t, t, y, pregMain);
                Mula(t1, t, y, pregMain);
                Mul(rstd, y, t1, pregMain);
                Muls(t, var, -1.0f, pregMain);
                Mula(s, t, r, pregMain);
                Muls(t, rstd, -1.0f, pregMain);
                Mula(r, t, rstd, pregMain);
                Mula(s, var, r, pregMain);
                Mul(s, s, rstd, pregMain);
                Mula(rstd, s, scalarOneHalf, pregMain);
                CompareScalar(cmpRegZero, var, RMS_POS_INF, pregMain);
                Select(rstd, scalarZero, rstd, cmpRegZero);
                CompareScalar(cmpRegInf, var, RMS_ZERO, pregMain);
                Select(rstd, scalarInf, rstd, cmpRegInf);
                DataCopy(rstdAddr + k * VL_FP32, rstd, pregMain);
            }
        }
    }

    __aicore__ inline void SaveMeanVar(int64_t offset, uint32_t curTileA0Len)
    {
        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        LocalTensor<float> xSumSqTensor = xSumSqBuf_.Get<float>();
        LocalTensor<float> rstdTensor = rstdBuf_.Get<float>();

        __local_mem__ float* sumAddr = (__local_mem__ float*)xSumTensor.GetPhyAddr();
        __local_mem__ float* sumSqAddr = (__local_mem__ float*)xSumSqTensor.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdTensor.GetPhyAddr();

        uint16_t aLoop = ops::CeilDiv(curTileA0Len, VL_FP32);

        __VEC_SCOPE__
        {
            RegTensor<float> sum, sumSq, mean, var, r, rstd;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoop; ++k) {
                uint32_t sreg = curTileA0Len;
                pMask = UpdateMask<float>(sreg);

                DataCopy(sum, sumAddr + k * VL_FP32);
                DataCopy(sumSq, sumSqAddr + k * VL_FP32);
                DataCopy(rstd, rstdAddr + k * VL_FP32);

                Mul(var, sumSq, sumSq, pMask);
                Muls(mean, sum, -1.0f, pMask);
                Mula(var, mean, sum, pMask);

                Sqrt(r, var, pMask);
                Div(mean, r, sum, pMask);
                DataCopy(meanGm_[offset + k * VL_FP32], mean, pMask);

                Muls(r, r, rstd, pMask);
                DataCopy(varianceGm_[offset + k * VL_FP32], r, pMask);
            }
        }
    }

    __aicore__ inline LocalTensor<float> CalculateY(int64_t curTileRLen, uint32_t curTileA0Len,
                                                      uint16_t loopA0Num, LocalTensor<T_B>& gammaLocal,
                                                      LocalTensor<T_B>& betaLocal)
    {
        LocalTensor<T> x = xQueue_.DeQue<T>();
        LocalTensor<float> y = yQueue_.AllocTensor<float>();

        __local_mem__ T* xLocal = (__local_mem__ T*)x.GetPhyAddr();
        __local_mem__ float* yLocal = (__local_mem__ float*)y.GetPhyAddr();
        __local_mem__ T_B* gammaAddr = (__local_mem__ T_B*)gammaLocal.GetPhyAddr();
        __local_mem__ T_B* betaAddr = (__local_mem__ T_B*)betaLocal.GetPhyAddr();

        LocalTensor<float> xMaxTensor = xMaxBuf_.Get<float>();
        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        LocalTensor<float> rstdTensor = rstdBuf_.Get<float>();

        __local_mem__ float* xMaxLocal = (__local_mem__ float*)xMaxTensor.GetPhyAddr();
        __local_mem__ float* xSumLocal = (__local_mem__ float*)xSumTensor.GetPhyAddr();
        __local_mem__ float* rstdLocal = (__local_mem__ float*)rstdTensor.GetPhyAddr();

        uint32_t tileA0Len = tilingData_->tileA0Len;
        uint16_t curTileRLenVl = static_cast<uint16_t>(curTileRLen);

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, yReg, sumReg, maxReg, rstdReg, gammaReg, betaReg;
            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);

                DataCopy(sumReg, xSumLocal + k * VL_FP32);
                DataCopy(maxReg, xMaxLocal + k * VL_FP32);
                DataCopy(rstdReg, rstdLocal + k * VL_FP32);
                LoadOneParam(gammaAddr, gammaReg, pregMask, k * VL_FP32);
                LoadOneParam(betaAddr, betaReg, pregMask, k * VL_FP32);

                for (uint16_t i = 0; i < curTileRLenVl; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT(xLocal, xReg, pregMask, xOffset);

                    Sub(xReg, xReg, maxReg, pregMask);
                    Exp(xReg, xReg, pregMask);
                    Div(xReg, xReg, sumReg, pregMask);
                    Mul(yReg, xReg, rstdReg, pregMask);
                    Mul(yReg, yReg, gammaReg, pregMask);
                    Add(yReg, yReg, betaReg, pregMask);

                    DataCopy(yLocal + xOffset, yReg, pregMask);
                }
            }
        }

        xQueue_.FreeTensor(x);
        return y;
    }

    __aicore__ inline void LoadTensorForDtypeT(__local_mem__ T* src, RegTensor<float>& dst,
                                               MaskReg& preg, uint32_t offset)
    {
        if constexpr (IsSameType<T, float>::value) {
            DataCopy<float, LoadDist::DIST_NORM>(dst, (__local_mem__ float*)src + offset);
        } else {
            RegTensor<T> xFp16;
            DataCopy<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__local_mem__ T*)src + offset));
            Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
        }
    }

    __aicore__ inline void LoadOneParam(__local_mem__ T_B* src, RegTensor<T_B>& dst,
                                          MaskReg& preg, uint32_t offset)
    {
        if constexpr (IsSameType<T_B, float>::value) {
            DataCopy(dst, ((__local_mem__ float*)src + offset));
        } else {
            DataCopy<T_B, LoadDist::DIST_UNPACK_B16>(dst, ((__local_mem__ T_B*)src + offset));
        }
    }

    __aicore__ inline void CopyInX(int64_t xGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T);
        copyInParams.srcStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        copyInParams.dstStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T) / BLOCK_SIZE;
        DataCopyPad<T, PaddingMode::Normal>(xLocal, xGm_[xGmOffset], copyInParams, dataCopyPadExtParams);
        xQueue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInGammaBeta(int64_t offset, uint32_t curTileA0Len)
    {
        DataCopyPadExtParams<T_B> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = curTileA0Len * sizeof(T_B);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(gammaBuf_.Get<T_B>(), gammaGm_[offset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(betaBuf_.Get<T_B>(), betaGm_[offset], copyInParams, dataCopyPadExtParams);
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<float> y = yQueue_.DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(float);
        copyInParams.srcStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(float) / BLOCK_SIZE;
        copyInParams.dstStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(float);
        DataCopyPad(yGm_[yGmOffset], y, copyInParams);
        yQueue_.FreeTensor(y);
    }

private:
    const InstanceNormV2ARASmallRTilingData* tilingData_;
    float nFactor_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;
    TBuf<TPosition::VECCALC> xMaxBuf_;
    TBuf<TPosition::VECCALC> xSumBuf_;
    TBuf<TPosition::VECCALC> xSumSqBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> gammaBuf_;
    TBuf<TPosition::VECCALC> betaBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T_B> gammaGm_;
    GlobalTensor<T_B> betaGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varianceGm_;
};

}  // namespace InstanceNormV2Ops
#endif  // INSTANCE_NORM_V2_ARA_SMALL_R_H