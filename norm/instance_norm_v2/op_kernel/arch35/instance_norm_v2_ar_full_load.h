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
 * \file instance_norm_v2_ar_full_load.h
 * \brief InstanceNorm V2 AR Full Load kernel for NCHW format
 */

#ifndef INSTANCE_NORM_V2_AR_FULL_LOAD_H
#define INSTANCE_NORM_V2_AR_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "instance_norm_v2_base.h"

namespace InstanceNormV2Ops
{
using namespace AscendC;
using namespace AscendC::MicroAPI;

template <typename T, typename T_B>
class InstanceNormV2ARFullLoad
{
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;
    static constexpr uint16_t VECTOR_LENGTH = GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = 32;

public:
    __aicore__ inline InstanceNormV2ARFullLoad() : pipe_(nullptr), tilingData_(nullptr) {}

    __aicore__ inline InstanceNormV2ARFullLoad(const InstanceNormV2ARFullLoadTilingData* tilingDataIn)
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

        int64_t xShapeLen = tilingData_->tileA0Len * tilingData_->rAligned;
        if constexpr (IsSameType<T, float>::value) {
            pipe_->InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        } else {
            pipe_->InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
            pipe_->InitBuffer(castBuf_, xShapeLen * sizeof(float));
        }
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, tilingData_->tileA0Len * tilingData_->rAligned * sizeof(T));
        pipe_->InitBuffer(meanQueue_, BUFFER_NUM, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(varianceQueue_, BUFFER_NUM, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, tilingData_->tileA0Len * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t blockA = (blockIdx == tilingData_->blockNum - 1) ?
                           (tilingData_->a - tilingData_->aBlockFactor * blockIdx) :
                           tilingData_->aBlockFactor;
        int64_t aGmOffset = tilingData_->aBlockFactor * blockIdx * tilingData_->totalA0Len * tilingData_->totalRLen;

        int64_t ubLoop = ops::CeilDiv(blockA, tilingData_->ubFactor);
        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoop; ubLoopIdx++) {
            int64_t ubA = (ubLoopIdx == (ubLoop - 1)) ?
                             (blockA - tilingData_->ubFactor * (ubLoop - 1)) : tilingData_->ubFactor;
            int64_t ubGmOffset = ubLoopIdx * tilingData_->ubFactor * tilingData_->totalA0Len * tilingData_->totalRLen;
            ProcessUB(ubA, aGmOffset + ubGmOffset);
        }
    }

private:
    __aicore__ inline void ProcessUB(int64_t ubA, int64_t gmOffset)
    {
        CopyInX(gmOffset);
        LocalTensor<T> xInUb = xQueue_.DeQue<T>();
        LocalTensor<float> xFp32Ub;

        if constexpr (IsSameType<T, float>::value) {
            xFp32Ub = xInUb.template ReinterpretCast<float>();
        } else {
            LocalTensor<float> castUb = castBuf_.Get<float>();
            CastToFp32Array(xInUb, castUb, ubA);
            xFp32Ub = castUb;
        }

        LocalTensor<float> yFp32Ub = yQueue_.AllocTensor<float>();
        LocalTensor<float> meanUb = meanQueue_.AllocTensor<float>();
        LocalTensor<float> varUb = varianceQueue_.AllocTensor<float>();

        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xFp32Ub.GetPhyAddr();
        __local_mem__ float* yFp32Addr = (__local_mem__ float*)yFp32Ub.GetPhyAddr();
        __local_mem__ float* meanAddr = (__local_mem__ float*)meanUb.GetPhyAddr();
        __local_mem__ float* varAddr = (__local_mem__ float*)varUb.GetPhyAddr();
        __local_mem__ T_B* gammaAddr = nullptr;
        __local_mem__ T_B* betaAddr = nullptr;

        CalculateMean(xFp32Addr, meanAddr, ubA);
        CalculateVar(xFp32Addr, meanAddr, varAddr, ubA);
        CalculateRstd(varAddr, ubA);
        Normalize(xFp32Addr, yFp32Addr, gammaAddr, betaAddr, meanAddr, ubA);

        meanQueue_.EnQue(meanUb);
        varianceQueue_.EnQue(varUb);
        QueueOperateAfterStats();
        yQueue_.EnQue(yFp32Ub);

        CastAndCopyOut(ubA, gmOffset);

        xQueue_.FreeTensor(xInUb);
    }

    __aicore__ inline void CopyInX(int64_t gmOffset)
    {
        LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams params;
        params.blockCount = tilingData_->ubFactor;
        params.blockLen = tilingData_->totalRLen * sizeof(T);
        params.dstStride = (tilingData_->rAligned - tilingData_->totalRLen) * sizeof(T) / BLOCK_SIZE;
        params.srcStride = 0;
        DataCopyPad(xLocal, xGm_[gmOffset], params, padParams);
        xQueue_.EnQue(xLocal);
    }

    __aicore__ inline void CastToFp32Array(const LocalTensor<T>& src, const LocalTensor<float>& dst,
                                            int64_t ubA)
    {
        uint32_t count = static_cast<uint32_t>(ubA * tilingData_->totalRLen);
        uint16_t loopTimes = ops::CeilDiv(count * sizeof(float), static_cast<int32_t>(GetVRegSize()));
        __VEC_SCOPE__
        {
            RegTensor<float> fp32Reg;
            MaskReg pMask;
            __local_mem__ T* srcAddr = (__local_mem__ T*)src.GetPhyAddr();
            __local_mem__ float* dstAddr = (__local_mem__ float*)dst.GetPhyAddr();
            for (uint16_t i = 0; i < loopTimes; ++i) {
                uint32_t sreg = count;
                pMask = UpdateMask<float>(sreg);
                CastToFp32From(srcAddr, fp32Reg, pMask, i * VL_FP32);
                DataCopy(dstAddr + i * VL_FP32, fp32Reg, pMask);
            }
        }
    }

    __aicore__ inline void CalculateMean(__local_mem__ float* xAddr, __local_mem__ float* meanAddr,
                                         int64_t ubA)
    {
        uint32_t stride = tilingData_->tileA0Len;
        uint16_t aLoop = ops::CeilDiv(ubA, VL_FP32);
        uint16_t rLoop = static_cast<uint16_t>(tilingData_->totalRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> sum;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoop; ++k) {
                pMask = UpdateMask<float>(ubA);
                Duplicate(sum, 0.0, pMask);
                for (uint16_t r = 0; r < rLoop; ++r) {
                    RegTensor<float> val;
                    DataCopy(val, xAddr + k * stride + r * VL_FP32);
                    Muls(val, val, nFactor_, pMask);
                    Add(sum, sum, val, pMask);
                }
                DataCopy(meanAddr + k * VL_FP32, sum, pMask);
            }
        }
    }

    __aicore__ inline void CalculateVar(__local_mem__ float* xAddr, __local_mem__ float* meanAddr,
                                        __local_mem__ float* varAddr, int64_t ubA)
    {
        uint32_t stride = tilingData_->tileA0Len;
        uint16_t aLoop = ops::CeilDiv(ubA, VL_FP32);
        uint16_t rLoop = static_cast<uint16_t>(tilingData_->totalRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> sum, mean, val, diff;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoop; ++k) {
                pMask = UpdateMask<float>(ubA);
                Duplicate(sum, 0.0, pMask);
                DataCopy(mean, meanAddr + k * VL_FP32);
                for (uint16_t r = 0; r < rLoop; ++r) {
                    DataCopy(val, xAddr + k * stride + r * VL_FP32);
                    Sub(diff, val, mean, pMask);
                    Mul(val, diff, diff, pMask);
                    Muls(val, val, nFactor_, pMask);
                    Add(sum, sum, val, pMask);
                }
                DataCopy(varAddr + k * VL_FP32, sum, pMask);
            }
        }
    }

    __aicore__ inline void CalculateRstd(__local_mem__ float* varAddr, int64_t ubA)
    {
        uint16_t aLoop = ops::CeilDiv(ubA, VL_FP32);
        float eps = tilingData_->epsilon;
        __VEC_SCOPE__
        {
            RegTensor<float> var, r, y, s, t, t1, scalarOne, scalarInf, scalarZero, scalarOneHalf, scalarThreeHalves, t4;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> rstd;
            MaskReg cmpRegZero, cmpRegInf;

            Duplicate(scalarOneHalf, 0.5f, pregMain);
            Duplicate(scalarInf, RMS_POS_INF, pregMain);
            Duplicate(scalarZero, RMS_ZERO, pregMain);
            Duplicate(scalarThreeHalves, 1.5f, pregMain);
            Duplicate(scalarOne, 1.0f, pregMain);
            Duplicate(t4, 1.0f, pregMain);

            for (uint16_t k = 0; k < aLoop; ++k) {
                uint32_t sreg = ubA;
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
                                      __local_mem__ float* meanAddr, int64_t ubA)
    {
        uint32_t stride = tilingData_->tileA0Len;
        uint16_t aLoop = ops::CeilDiv(ubA, VL_FP32);
        uint16_t rLoop = static_cast<uint16_t>(tilingData_->totalRLen);
        __VEC_SCOPE__
        {
            RegTensor<float> mean, rstd, x, y, gamma, beta;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoop; ++k) {
                pMask = UpdateMask<float>(ubA);
                DataCopy(mean, meanAddr + k * VL_FP32);
                DataCopy(rstd, (__local_mem__ float*)meanAddr + tilingData_->tileA0Len + k * VL_FP32);
                LoadTwoParams(gammaAddr, betaAddr, gamma, beta, pMask, k * VL_FP32);
                for (uint16_t r = 0; r < rLoop; ++r) {
                    DataCopy(x, xAddr + k * stride + r * VL_FP32);
                    Sub(y, x, mean, pMask);
                    Mul(y, y, rstd, pMask);
                    Mul(y, y, gamma, pMask);
                    Add(y, y, beta, pMask);
                    DataCopy(yAddr + k * stride + r * VL_FP32, y, pMask);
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

    __aicore__ inline void QueueOperateAfterStats()
    {
        LocalTensor<float> meanUb = meanQueue_.AllocTensor<float>();
        LocalTensor<float> varUb = varianceQueue_.AllocTensor<float>();
        LocalTensor<float> meanInUb = meanQueue_.DeQue<float>();
        LocalTensor<float> varInUb = varianceQueue_.DeQue<float>();
        __local_mem__ float* meanIn = (__local_mem__ float*)meanInUb.GetPhyAddr();
        __local_mem__ float* varIn = (__local_mem__ float*)varInUb.GetPhyAddr();
        __local_mem__ float* meanOut = (__local_mem__ float*)meanUb.GetPhyAddr();
        __local_mem__ float* varOut = (__local_mem__ float*)varUb.GetPhyAddr();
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
        varianceQueue_.EnQue(varUb);
        varianceQueue_.FreeTensor(varUb);
        meanQueue_.FreeTensor(meanInUb);
        meanQueue_.EnQue(meanUb);
    }

    __aicore__ inline void CastAndCopyOut(int64_t ubA, int64_t gmOffset)
    {
        LocalTensor<float> yFp32Ub = yQueue_.DeQue<float>();
        uint32_t aLoop = ops::CeilDiv(ubA, VL_FP32);
        uint32_t tailCount = static_cast<uint32_t>(ubA % VL_FP32);

        if (tailCount > 0 && aLoop > 1) {
            aLoop--;
            ProcessMainBlockTail(yFp32Ub, ubA - tailCount, gmOffset, aLoop);
            ProcessTailBlock(yFp32Ub, tailCount, ubA - tailCount, aLoop);
        } else {
            ProcessMainBlockTail(yFp32Ub, ubA, gmOffset, aLoop);
        }
        yQueue_.FreeTensor(yFp32Ub);
    }

    __aicore__ inline void ProcessMainBlockTail(LocalTensor<T>& yUb, int64_t ubA, int64_t gmOffset,
                                                  uint16_t aLoop)
    {
        DataCopyParams params;
        params.blockCount = aLoop;
        params.blockLen = VL_FP32 * sizeof(T);
        params.srcStride = 0;
        params.dstStride = 0;

        auto yFp32 = yUb.template ReinterpretCast<float>();
        DataCopy(yGm_[gmOffset], yFp32, params);
    }

    __aicore__ inline void ProcessTailBlock(LocalTensor<T>& yUb, int64_t ubA, int64_t gmOffset,
                                                uint16_t aLoop)
    {
        DataCopyParams params;
        params.blockCount = 1;
        params.blockLen = ubA * sizeof(T);
        params.srcStride = 0;
        params.dstStride = 0;

        auto yFp32Tail = yUb[aLoop * tilingData_->rAligned * VL_FP32 / (sizeof(float) / sizeof(T))];
        DataCopy(yGm_[gmOffset + aLoop * VL_FP32 * tilingData_->rAligned / (sizeof(float) / sizeof(T))], yFp32Tail, params);
    }

private:
    const InstanceNormV2ARFullLoadTilingData* tilingData_;
    float nFactor_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> meanQueue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> varianceQueue_;
    TBuf<TPosition::VECCALC> castBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varianceGm_;
    GlobalTensor<T_B> gammaGm_;
    GlobalTensor<T_B> betaGm_;
};

}  // namespace InstanceNormV2Ops
#endif  // INSTANCE_NORM_V2_AR_FULL_LOAD_H