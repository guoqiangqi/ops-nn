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
 * \file instance_norm_v2_ara_full_load.h
 * \brief InstanceNorm V2 ARA Full Load kernel for NHWC format
 */

#ifndef INSTANCE_NORM_V2_ARA_FULL_LOAD_H
#define INSTANCE_NORM_V2_ARA_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "instance_norm_v2_base.h"

namespace InstanceNormV2Ops
{
using namespace AscendC;
using namespace AscendC::MicroAPI;

template <typename T, typename T_B>
class InstanceNormV2ARAFullLoad
{
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;
    static constexpr uint16_t VECTOR_LENGTH = GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = 32;

public:
    __aicore__ inline InstanceNormV2ARAFullLoad() : pipe_(nullptr), tilingData_(nullptr) {}

    __aicore__ inline InstanceNormV2ARAFullLoad(const InstanceNormV2ARAFullLoadTilingData* tilingDataIn)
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

        int64_t xShapeLen = tilingData_->tileA0Len * tilingData_->totalRLen;
        pipe_->InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(float));

        pipe_->InitBuffer(xTmpBuf_, tilingData_->tileA0Len * (tilingData_->totalRLen + 1) * sizeof(float));
        pipe_->InitBuffer(xReduceBuf_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(gammaBuf_, tilingData_->tileA0Len * sizeof(T_B));
        pipe_->InitBuffer(betaBuf_, tilingData_->tileA0Len * sizeof(T_B));
        pipe_->InitBuffer(meanBuf_, tilingData_->a1Outer * tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(varBuf_, tilingData_->a1Outer * tilingData_->tileA0Len * sizeof(float));
        pipe_->InitBuffer(meanRstdBuf_, tilingData_->tileA0Len * sizeof(float));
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
        CopyInX(xOffset, tilingData_->totalRLen, curTileA0Len);
        LocalTensor<T> xInUb = xQueue_.DeQue<T>();

        LocalTensor<float> xTmpTensor = xTmpBuf_.Get<float>();
        LocalTensor<float> xReduceTensor = xReduceBuf_.Get<float>();
        LocalTensor<float> rstdTensor = rstdBuf_.Get<float>();
        LocalTensor<float> meanTensor = meanBuf_.Get<float>();
        LocalTensor<float> varTensor = varBuf_.Get<float>();
        LocalTensor<float> meanRstdTensor = meanRstdBuf_.Get<float>();

        __local_mem__ float* xAddr = (__local_mem__ float*)xTmpTensor.GetPhyAddr();
        __local_mem__ float* reduceAddr = (__local_mem__ float*)xReduceTensor.GetPhyAddr();
        __local_mem__ float* meanAddr = (__local_mem__ float*)meanTensor.GetPhyAddr();
        __local_mem__ float* varAddr = (__local_mem__ float*)varTensor.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdTensor.GetPhyAddr();

        VFShiftAndExp(xAddr, curTileA0Len);
        VFReduceSum(reduceAddr, curTileA0Len);
        CalculateRstd(reduceAddr, rstdAddr, curTileA0Len);
        SaveMeanVar(reduceAddr, meanAddr, varAddr, curTileA0Len);

        CopyInGammaBeta(gammaBetaOffset, curTileA0Len);
        LocalTensor<T_B> gammaLocal = gammaBuf_.Get<T_B>();
        LocalTensor<T_B> betaLocal = betaBuf_.Get<T_B>();

        LocalTensor<float> yFp32Ub = yQueue_.AllocTensor<float>();
        CalculateY(xAddr, yFp32Ub, reduceAddr, rstdAddr, gammaLocal, betaLocal, curTileA0Len);

        yQueue_.EnQue(yFp32Ub);
        LocalTensor<float> yOutUb = yQueue_.DeQue<float>();

        CopyOutY(xOffset, tilingData_->totalRLen, curTileA0Len);
        CopyOutMeanVar(meanVarOffset, curTileA0Len);

        xQueue_.FreeTensor(xInUb);
    }

    __aicore__ inline void VFShiftAndExp(__local_mem__ float* xAddr, uint32_t curTileA0Len)
    {
        uint32_t tileA0Len = tilingData_->tileA0Len;
        uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> x, maxReg;
            MaskReg pMask;
            for (uint16_t k = 0; k < loopA0Num; k++) {
                pMask = UpdateMask<float>(curTileA0Len);
                Duplicate(maxReg, static_cast<float>(-INFINITY), pMask);
                for (uint16_t i = 0; i < tilingData_->totalRLen; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT(xAddr, x, pMask, xOffset);
                    Max(maxReg, maxReg, x, pMask);
                }
                for (uint16_t i = 0; i < tilingData_->totalRLen; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT(xAddr, x, pMask, xOffset);
                    Sub(x, x, maxReg, pMask);
                    Exp(x, x, pMask);
                    DataCopy(xAddr + xOffset, x, pMask);
                }
            }
        }
    }

    __aicore__ inline void VFReduceSum(__local_mem__ float* xReduceAddr, uint32_t curTileA0Len)
    {
        uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);
        uint32_t rStride = tilingData_->tileA0Len;
        __VEC_SCOPE__
        {
            RegTensor<float> sum;
            MaskReg pMask;
            for (uint16_t k = 0; k < loopA0Num; k++) {
                pMask = UpdateMask<float>(curTileA0Len);
                Duplicate(sum, 0.0, pMask);
                for (uint16_t i = 0; i < tilingData_->totalRLen; i++) {
                    RegTensor<float> val;
                    DataCopy(val, xReduceAddr + k * VL_FP32);
                    Add(sum, sum, val, pMask);
                }
                DataCopy(xReduceAddr + k * VL_FP32, sum, pMask);
            }
        }
    }

    __aicore__ inline void CalculateRstd(__local_mem__ float* reduceAddr, __local_mem__ float* rstdAddr,
                                          uint32_t curTileA0Len)
    {
        uint16_t aLoop = ops::CeilDiv(curTileA0Len, VL_FP32);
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
                uint32_t sreg = curTileA0Len;
                pregMain = UpdateMask<float>(sreg);
                DataCopy(var, reduceAddr + k * VL_FP32);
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
                DataCopy(rstdAddr + k * VL_FP32, rstd, pregMain);
            }
        }
    }

    __aicore__ inline void SaveMeanVar(__local_mem__ float* reduceAddr, __local_mem__ float* meanAddr,
                                         __local_mem__ float* varAddr, uint32_t curTileA0Len)
    {
        uint16_t aLoop = ops::CeilDiv(curTileA0Len, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> r;
            MaskReg pMask;
            for (uint16_t k = 0; k < aLoop; ++k) {
                uint32_t sreg = curTileA0Len;
                pMask = UpdateMask<float>(sreg);
                DataCopy(r, reduceAddr + k * VL_FP32);
                Sqrt(r, r, pMask);
                Div(r, r, pMask);
                Muls(r, r, nFactor_, pMask);
                DataCopy(meanAddr + k * VL_FP32, r, pMask);
                Muls(r, r, r, pMask);
                DataCopy(varAddr + k * VL_FP32, r, pMask);
            }
        }
    }

    __aicore__ inline void CalculateY(__local_mem__ float* xAddr, __local_mem__ float* yAddr,
                                      __local_mem__ float* reduceAddr, __local_mem__ float* rstdAddr,
                                      LocalTensor<T_B>& gammaLocal, LocalTensor<T_B>& betaLocal,
                                      uint32_t curTileA0Len)
    {
        uint16_t loopA0Num = ops::CeilDiv(curTileA0Len, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> x, y, rstd, sum;
            RegTensor<T_B> gammaReg, betaReg;
            MaskReg pMask;
            __local_mem__ T_B* gammaAddr = (__local_mem__ T_B*)gammaLocal.GetPhyAddr();
            __local_mem__ T_B* betaAddr = (__local_mem__ T_B*)betaLocal.GetPhyAddr();

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pMask = UpdateMask<float>(curTileA0Len);
                LoadOneParam(gammaAddr, gammaReg, pMask, k * VL_FP32);
                LoadOneParam(betaAddr, betaReg, pMask, k * VL_FP32);
                DataCopy(rstd, rstdAddr + k * VL_FP32);
                DataCopy(sum, reduceAddr + k * VL_FP32);
                for (uint16_t i = 0; i < tilingData_->totalRLen; i++) {
                    uint32_t xOffset = i * tilingData_->tileA0Len + k * VL_FP32;
                    DataCopy(x, xAddr + xOffset);
                    Sub(y, x, sum, pMask);
                    Mul(y, y, rstd, pMask);
                    Mul(y, y, gammaReg, pMask);
                    Add(y, y, betaReg, pMask);
                    DataCopy(yAddr + xOffset, y, pMask);
                }
            }
        }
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

    __aicore__ inline void CopyOutMeanVar(int64_t offset, uint32_t curTileA0Len)
    {
        LocalTensor<float> meanOutUb = meanBuf_.Get<float>();
        LocalTensor<float> varOutUb = varBuf_.Get<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = curTileA0Len * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(meanGm_[offset], meanOutUb, copyInParams);
        DataCopyPad(varianceGm_[offset], varOutUb, copyInParams);
    }

private:
    const InstanceNormV2ARAFullLoadTilingData* tilingData_;
    float nFactor_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;
    TBuf<TPosition::VECCALC> xTmpBuf_;
    TBuf<TPosition::VECCALC> xReduceBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> gammaBuf_;
    TBuf<TPosition::VECCALC> betaBuf_;
    TBuf<TPosition::VECCALC> meanBuf_;
    TBuf<TPosition::VECCALC> varBuf_;
    TBuf<TPosition::VECCALC> meanRstdBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T_B> gammaGm_;
    GlobalTensor<T_B> betaGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varianceGm_;
};

}  // namespace InstanceNormV2Ops
#endif  // INSTANCE_NORM_V2_ARA_FULL_LOAD_H