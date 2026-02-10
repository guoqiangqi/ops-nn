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
 * \file instance_norm_v2_ar_small_r.h
 * \brief InstanceNorm V2 AR Small R kernel for NCHW format (non-full-load)
 */

#ifndef INSTANCE_NORM_V2_AR_SMALL_R_H
#define INSTANCE_NORM_V2_AR_SMALL_R_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "instance_norm_v2_base.h"

namespace InstanceNormV2Ops
{
using namespace AscendC;
using namespace AscendC::MicroAPI;

template <typename T, typename T_B>
class InstanceNormV2ARSmallR
{
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;
    static constexpr uint32_t VL_FP32 = GetVRegSize() / sizeof(float);

public:
    __aicore__ inline InstanceNormV2ARSmallR() : pipe_(nullptr), tilingData_(nullptr) {}

    __aicore__ inline InstanceNormV2ARSmallR(const InstanceNormV2ARSmallRTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;
        nFactor_ = tilingData_->totalRLen > 0 ?
                     static_cast<float>(1) / static_cast<float>(tilingData_->totalRLen) : 1.0f;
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

        int64_t xShapeLen = tilingData_->tileA0Len * tilingData_->rAligned;
        if constexpr (IsSameType<T, float>::value) {
            pipe_->InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        } else {
            pipe_->InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
            pipe_->InitBuffer(castBuf_, xShapeLen * sizeof(float));
        }
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, tilingData_->tileA0Len * tilingData_->rAligned * sizeof(T));
        pipe_->InitBuffer(gammaQueue_, BUFFER_NUM, tilingData_->tileA0Len * sizeof(T_B));
        pipe_->InitBuffer(betaQueue_, BUFFER_NUM, tilingData_->tileA0Len * sizeof(T_B));
        pipe_->InitBuffer(meanQueue_, BUFFER_NUM, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(varianceQueue_, BUFFER_NUM, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, tilingData_->tileA0Len * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t beginIdx = blockIdx * tilingData_->tilesPerCore;
        int64_t endIdx = beginIdx + tilingData_->tilesPerCore;
        endIdx = endIdx > tilingData_->totalTiles ? tilingData_->totalTiles : endIdx;

        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            int64_t curA0Idx = curIdx % tilingData_->tileA0Outer;
            int64_t curA1Idx = curIdx / tilingData_->tileA0Outer;

            uint32_t curTileA0Len =
                curA0Idx == (tilingData_->tileA0Outer - 1) ? tilingData_->tileA0Tail : tilingData_->tileA0Len;

            int64_t xOffset = curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len +
                              curA0Idx * tilingData_->tileA0Len;
            int64_t gammaBetaOffset = curA0Idx * tilingData_->tileA0Len;
            int64_t meanVarOffset = curA1Idx * tilingData_->totalA0Len + curA0Idx * tilingData_->tileA0Len;

            ProcessTile(curTileA0Len, xOffset, gammaBetaOffset, meanVarOffset);
        }
    }

private:
    __aicore__ inline void ProcessTile(uint32_t curTileA0Len, int64_t xOffset, int64_t gammaBetaOffset,
                                        int64_t meanVarOffset)
    {
        CopyInX(xOffset, tilingData_->totalRLen, curTileA0Len);
        LocalTensor<T> xInUb = xQueue_.DeQue<T>();
        LocalTensor<float> xFp32Ub;

        if constexpr (IsSameType<T, float>::value) {
            xFp32Ub = xInUb.template ReinterpretCast<float>();
        } else {
            LocalTensor<float> castUb = castBuf_.Get<float>();
            CastToFp32Array(xInUb, castUb, curTileA0Len);
            xFp32Ub = castUb;
        }

        LocalTensor<float> yFp32Ub = yQueue_.AllocTensor<float>();
        LocalTensor<float> meanUb = meanQueue_.AllocTensor<float>();
        LocalTensor<float> varUb = varianceQueue_.AllocTensor<float>();

        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xFp32Ub.GetPhyAddr();
        __local_mem__ float* yFp32Addr = (__local_mem__ float*)yFp32Ub.GetPhyAddr();
        __local_mem__ float* meanAddr = (__local_mem__ float*)meanUb.GetPhyAddr();
        __local_mem__ float* varAddr = (__local_mem__ float*)varUb.GetPhyAddr();

        CalculateMean(xFp32Addr, meanAddr, curTileA0Len);
        CalculateVar(xFp32Addr, meanAddr, varAddr, curTileA0Len);
        CalculateRstd(varAddr, curTileA0Len);

        CopyInGammaBeta(gammaBetaOffset, curTileA0Len);
        LocalTensor<T_B> gammaUb = gammaQueue_.DeQue<T_B>();
        LocalTensor<T_B> betaUb = betaQueue_.DeQue<T_B>();
        __local_mem__ T_B* gammaAddr = (__local_mem__ T_B*)gammaUb.GetPhyAddr();
        __local_mem__ T_B* betaAddr = (__local_mem__ T_B*)betaUb.GetPhyAddr();

        Normalize(xFp32Addr, yFp32Addr, gammaAddr, betaAddr, meanAddr, curTileA0Len);

        meanQueue_.EnQue(meanUb);
        varianceQueue_.EnQue(varUb);
        QueueOperateAfterStats(gammaUb, betaUb, meanUb, varUb);
        yQueue_.EnQue(yFp32Ub);

        CopyOutY(xOffset, tilingData_->totalRLen, curTileA0Len);
        CopyOutMeanVar(meanVarOffset, curTileA0Len);

        xQueue_.FreeTensor(xInUb);
    }

    __aicore__ inline void CastToFp32Array(const LocalTensor<T>& src, const LocalTensor<float>& dst,
                                            uint32_t curTileA0Len)
    {
        uint16_t aLoopCount = ops::CeilDiv(curTileA0Len, VL_FP32);
        uint16_t rLoopCount = static_cast<uint16_t>(tilingData_->totalRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> fp32Reg;
            MaskReg pMask;
            __local_mem__ T* srcAddr = (__local_mem__ T*)src.GetPhyAddr();
            __local_mem__ float* dstAddr = (__local_mem__ float*)dst.GetPhyAddr();
            for (uint16_t k = 0; k < aLoopCount; k++) {
                uint32_t sreg = curTileA0Len;
                pMask = UpdateMask<float>(sreg);
                for (uint16_t r = 0; r < rLoopCount; r++) {
                    CastToFp32From(srcAddr, fp32Reg, pMask, r * tilingData_->tileA0Len + k * VL_FP32);
                    DataCopy(dstAddr + r * tilingData_->tileA0Len + k * VL_FP32, fp32Reg, pMask);
                }
            }
        }
    }

    __aicore__ inline void CalculateMean(__local_mem__ float* xAddr, __local_mem__ float* meanAddr,
                                         uint32_t curTileA0Len)
    {
        uint16_t aLoopCount = ops::CeilDiv(curTileA0Len, VL_FP32);
        uint16_t rLoopCount = static_cast<uint16_t>(tilingData_->totalRLen);
        float n = 1.0f / static_cast<float>(tilingData_->totalRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> sum;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoopCount; k++) {
                pMask = UpdateMask<float>(curTileA0Len);
                Duplicate(sum, 0.0, pMask);
                for (uint16_t r = 0; r < rLoopCount; r++) {
                    RegTensor<float> val;
                    DataCopy(val, xAddr + r * tilingData_->tileA0Len + k * VL_FP32);
                    Muls(val, val, n, pMask);
                    Add(sum, sum, val, pMask);
                }
                DataCopy(meanAddr + k * VL_FP32, sum, pMask);
            }
        }
    }

    __aicore__ inline void CalculateVar(__local_mem__ float* xAddr, __local_mem__ float* meanAddr,
                                        __local_mem__ float* varAddr, uint32_t curTileA0Len)
    {
        uint16_t aLoopCount = ops::CeilDiv(curTileA0Len, VL_FP32);
        uint16_t rLoopCount = static_cast<uint16_t>(tilingData_->totalRLen);
        float n = 1.0f / static_cast<float>(tilingData_->totalRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> sum, mean, val, diff;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoopCount; k++) {
                pMask = UpdateMask<float>(curTileA0Len);
                Duplicate(sum, 0.0, pMask);
                DataCopy(mean, meanAddr + k * VL_FP32);
                for (uint16_t r = 0; r < rLoopCount; r++) {
                    RegTensor<float> valReg, diffReg;
                    DataCopy(valReg, xAddr + r * tilingData_->tileA0Len + k * VL_FP32);
                    Sub(diffReg, valReg, mean, pMask);
                    Mul(val, diffReg, diffReg, pMask);
                    Muls(val, val, n, pMask);
                    Add(sum, sum, val, pMask);
                }
                DataCopy(varAddr + k * VL_FP32, sum, pMask);
            }
        }
    }

    __aicore__ inline void CalculateRstd(__local_mem__ float* varAddr, uint32_t curTileA0Len)
    {
        uint16_t aLoop = ops::CeilDiv(curTileA0Len, VL_FP32);
        float eps = tilingData_->epsilon;
        __VEC_SCOPE__
        {
            RegTensor<float> var, r, y, s, t, t1, scalar1, scalarInf, scalarZero, scalarOneHalf, scalarThreeHalves;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> rstd;
            MaskReg cmpRegZero, cmpRegInf;

            Duplicate(scalarOneHalf, 0.5f, pregMain);
            Duplicate(scalarInf, RMS_POS_INF, pregMain);
            Duplicate(scalarZero, RMS_ZERO, pregMain);
            Duplicate(scalarThreeHalves, 1.5f, pregMain);
            Duplicate(scalarOne, 1.0f, pregMain);

            for (uint16_t k = 0; k < aLoop; ++k) {
                uint32_t sreg = curTileA0Len;
                pregMain = UpdateMask<float>(sreg);
                DataCopy(var, varAddr + k * VL_FP32);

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
                Mula(r, t4, rstd, pregMain);
                Mula(s, var, r, pregMain);
                Mul(s, s, rstd, pregMain);
                Mula(rstd, s, scalarOneHalf, pregMain);
                CompareScalar(cmpRegZero, var, RMS_POS_INF, pregMain);
                Select(rstd, scalarZero, rstd, cmpRegZero);
                CompareScalar(cmpRegInf, var, RMS_ZERO, pregMain);
                Select(rstd, scalarInf, rstd, cmpRegInf);
                DataCopy(varAddr + k * VL_FP32, rstd, pregMain);
            }
        }
    }

    __aicore__ inline void Normalize(__local_mem__ float* xAddr, __local_mem__ float* yAddr,
                                      __local_mem__ T_B* gammaAddr, __local_mem__ T_B* betaAddr,
                                      __local_mem__ float* meanAddr, uint32_t curTileA0Len)
    {
        uint16_t aLoopCount = ops::CeilDiv(curTileA0Len, VL_FP32);
        uint16_t rLoopCount = static_cast<uint16_t>(tilingData_->totalRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> mean, rstd, x, y, gamma, beta;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoopCount; k++) {
                pMask = UpdateMask<float>(curTileA0Len);
                DataCopy(mean, meanAddr + k * VL_FP32);
                DataCopy(rstd, varAddr + k * VL_FP32);
                LoadTwoParams(gammaAddr, betaAddr, gamma, beta, pMask, k * VL_FP32);
                for (uint16_t r = 0; r < rLoopCount; r++) {
                    DataCopy(x, xAddr + r * tilingData_->tileA0Len + k * VL_FP32);
                    Sub(y, x, mean, pMask);
                    Mul(y, y, rstd, pMask);
                    Mul(y, y, gamma, pMask);
                    Add(y, y, beta, pMask);
                    DataCopy(yAddr + r * tilingData_->tileA0Len + k * VL_FP32, y, pMask);
                }
            }
        }
    }

    __aicore__ inline void LoadTwoParams(__local_mem__ T_B* gamma, __local_mem__ T_B* beta,
                                         RegTensor<float>& gammaReg, RegTensor<float>& betaReg,
                                         MaskReg& preg, uint32_t offset)
    {
        if constexpr (IsSameType<T_B, float>::value) {
            DataCopy(gammaReg, ((__local_mem__ float*)gamma + offset));
            DataCopy(betaReg, ((__local_mem__ float*)beta + offset));
        } else {
            RegTensor<T_B> gammaFp16, betaFp16;
            DataCopy<T_B, LoadDist::DIST_UNPACK_B16>(gammaFp16, ((__local_mem__ T_B*)gamma + offset));
            DataCopy<T_B, LoadDist::DIST_UNPACK_B16>(betaFp16, ((__local_mem__ T_B*)beta + offset));
            Cast<float, T_B, castTraitFp16ToFp32>(gammaReg, gammaFp16, preg);
            Cast<float, T_B, castTraitFp16ToFp32>(betaReg, betaFp16, preg);
        }
    }

    __aicore__ inline void QueueOperateAfterStats(LocalTensor<T_B>& gammaUb, LocalTensor<T_B>& betaUb,
                                                   LocalTensor<float>& meanInUb, LocalTensor<float>& varInUb)
    {
        LocalTensor<float> meanOutUb = meanQueue_.AllocTensor<float>();
        LocalTensor<float> varOutUb = varianceQueue_.AllocTensor<float>();
        __local_mem__ float* meanIn = (__local_mem__ float*)meanInUb.GetPhyAddr();
        __local_mem__ float* varIn = (__local_mem__ float*)varInUb.GetPhyAddr();
        __local_mem__ float* meanOut = (__local_mem__ float*)meanOutUb.GetPhyAddr();
        __local_mem__ float* varOut = (__local_mem__ float*)varOutUb.GetPhyAddr();
        uint32_t count = static_cast<uint32_t>(tilingData_->tileA0Len);
        uint16_t loopTimes = ops::CeilDiv(count, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> r;
            MaskReg pMask;
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = UpdateMask<float>(count);
                DataCopy(r, varIn + i * VL_FP32);
                Sqrt(r, r, pMask);
                Div(r, r, pMask);
                DataCopy(varOut + i * VL_FP32, r, pMask);
                DataCopy(meanOut + i * VL_FP32, meanIn + i * VL_FP32, pMask);
            }
        }
        varianceQueue_.EnQue(varOutUb);
        varianceQueue_.FreeTensor(varInUb);
        meanQueue_.FreeTensor(meanInUb);
        meanQueue_.EnQue(meanOutUb);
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
        DataCopyPad(xLocal, xGm_[xGmOffset], copyInParams, dataCopyPadExtParams);
        xQueue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInGammaBeta(int64_t offset, uint32_t curTileA0Len)
    {
        LocalTensor<T_B> gammaInUb = gammaQueue_.AllocTensor<T_B>();
        LocalTensor<T_B> betaInUb = betaQueue_.AllocTensor<T_B>();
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
        DataCopyPad(gammaInUb, gammaGm_[offset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(betaInUb, betaGm_[offset], copyInParams, dataCopyPadExtParams);
        gammaQueue_.EnQue(gammaInUb);
        betaQueue_.EnQue(betaInUb);
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<T> yFp32Ub = yQueue_.DeQue<T>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T);
        copyInParams.srcStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T) / BLOCK_SIZE;
        copyInParams.dstStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T);
        DataCopyPad(yGm_[yGmOffset], yFp32Ub, copyInParams);
        yQueue_.FreeTensor(yFp32Ub);
    }

    __aicore__ inline void CopyOutMeanVar(int64_t offset, uint32_t curTileA0Len)
    {
        LocalTensor<float> meanOutUb = meanQueue_.DeQue<float>();
        LocalTensor<float> varOutUb = varianceQueue_.DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = curTileA0Len * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(meanGm_[offset], meanOutUb, copyInParams);
        DataCopyPad(varianceGm_[offset], varOutUb, copyInParams);
        meanQueue_.FreeTensor(meanOutUb);
        varianceQueue_.FreeTensor(varOutUb);
    }

private:
    const InstanceNormV2ARSmallRTilingData* tilingData_;
    float nFactor_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> gammaQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> betaQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> meanQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> varianceQueue_;
    TBuf<TPosition::VECCALC> castBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T_B> gammaGm_;
    GlobalTensor<T_B> betaGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varianceGm_;
};

}  // namespace InstanceNormV2Ops
#endif  // INSTANCE_NORM_V2_AR_SMALL_R_H