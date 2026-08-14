/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_RMS_NORM_REGBASE_SPLIT_AR_H
#define ADD_RMS_NORM_REGBASE_SPLIT_AR_H
#include "add_rms_norm_regbase_common.h"
#include "../../rms_norm/rms_norm_base.h"
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace AddRmsNorm {
using namespace AscendC;

template <typename T>
class KernelAddRmsNormRegBaseSplitAR {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    static constexpr AscendC::RoundMode CAST_DOWN = IsSameType<T, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                                       AscendC::RoundMode::CAST_NONE;
    static constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

public:
    __aicore__ inline KernelAddRmsNormRegBaseSplitAR(TPipe* pipe) { pPipe = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x,
                                GM_ADDR workspace, const AddRMSNormRegbaseSplitARTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        rBlockFactor = tiling->rBlockFactor;
        rBlockNum = tiling->rBlockNum;
        tailR = tiling->tailR;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avgFactor;

        int64_t blockIdx = GetBlockIdx();
        rowIdx = blockIdx / rBlockNum;
        rBlockIdx = blockIdx % rBlockNum;
        curRStart = rBlockIdx * rBlockFactor;
        curRLen = (rBlockIdx == static_cast<int64_t>(rBlockNum) - 1) ? tailR : rBlockFactor;

        xGm1.SetGlobalBuffer((__gm__ T*)x1 + rowIdx * numCol + curRStart, curRLen);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + rowIdx * numCol + curRStart, curRLen);
        yGm.SetGlobalBuffer((__gm__ T*)y + rowIdx * numCol + curRStart, curRLen);
        xOutGm.SetGlobalBuffer((__gm__ T*)x + rowIdx * numCol + curRStart, curRLen);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma + curRStart, curRLen);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + rowIdx);
        wsGm.SetGlobalBuffer((__gm__ float*)workspace);

        uint64_t rAlignBytes = ((curRLen * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
        uint64_t rAlign = rAlignBytes / sizeof(T);
        pPipe->InitBuffer(inQueX1, DOUBLE_BUFFER_NUM, rAlign * sizeof(T));
        pPipe->InitBuffer(inQueX2, DOUBLE_BUFFER_NUM, rAlign * sizeof(T));
        pPipe->InitBuffer(outQueY, DOUBLE_BUFFER_NUM, rAlign * sizeof(T));
        pPipe->InitBuffer(outQueX, DOUBLE_BUFFER_NUM, rAlign * sizeof(T));
        pPipe->InitBuffer(inQueGamma, DOUBLE_BUFFER_NUM, rAlign * sizeof(T));
        pPipe->InitBuffer(xFp32Buf, rAlign * sizeof(float));
        pPipe->InitBuffer(sqBuf, rAlign * sizeof(float));
        pPipe->InitBuffer(workBuf, (rAlign > VL_FP32 ? rAlign : VL_FP32) * sizeof(float));
        pPipe->InitBuffer(accBuf, 32 * sizeof(float));
        pPipe->InitBuffer(partBuf, BLOCK_SIZE);
        pPipe->InitBuffer(combBuf, rBlockNum * sizeof(float) + BLOCK_SIZE);
        pPipe->InitBuffer(rstdBuf, VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        event_t evV2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        event_t evS2M3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        event_t evM2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        event_t evS2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));

        DoPass1PartialReduce(evV2S, evS2M3);
        SyncAll();

        float rstdVal = ComputeRstd(evM2S, evV2S);

        SetFlag<HardEvent::S_V>(evS2V);
        WaitFlag<HardEvent::S_V>(evS2V);

        CopyInGamma();
        ComputeYAndOut(rstdVal);
    }

private:
    __aicore__ inline void DoPass1PartialReduce(event_t evV2S, event_t evS2M3)
    {
        LocalTensor<T> x1Local = inQueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inQueX2.AllocTensor<T>();
        DataCopyExtParams cp{1, (uint32_t)(curRLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(x1Local, xGm1, cp, pad);
        DataCopyPad(x2Local, xGm2, cp, pad);
        inQueX1.EnQue(x1Local);
        inQueX2.EnQue(x2Local);
        x1Local = inQueX1.DeQue<T>();
        x2Local = inQueX2.DeQue<T>();

        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> sq = sqBuf.Get<float>();
        LocalTensor<float> workLocal = workBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();

        if constexpr (IsSameType<T, float>::value) {
            Add(xFp32, x1Local, x2Local, curRLen);
            PipeBarrier<PIPE_V>();
        } else {
            Cast(xFp32, x1Local, RoundMode::CAST_NONE, curRLen);
            PipeBarrier<PIPE_V>();
            LocalTensor<float> x2Fp32 = sqBuf.Get<float>();
            Cast(x2Fp32, x2Local, RoundMode::CAST_NONE, curRLen);
            PipeBarrier<PIPE_V>();
            Add(xFp32, xFp32, x2Fp32, curRLen);
            PipeBarrier<PIPE_V>();
        }

        // xOut = x1 + x2
        LocalTensor<T> xOutLocal = outQueX.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            DataCopy(xOutLocal, xFp32, curRLen);
        } else {
            Cast(xOutLocal, xFp32, CAST_DOWN, curRLen);
        }
        PipeBarrier<PIPE_V>();
        outQueX.EnQue<T>(xOutLocal);
        inQueX1.FreeTensor(x1Local);
        inQueX2.FreeTensor(x2Local);

        // sq = xFp32 * xFp32
        Mul(sq, xFp32, xFp32, curRLen);
        PipeBarrier<PIPE_V>();

        // partial sum = ReduceSum(sq)
        ReduceSum(acc, sq, workLocal, curRLen);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_S>(evV2S);
        WaitFlag<HardEvent::V_S>(evV2S);
        float sqSum = acc.GetValue(0);

        // partial -> workspace[blockIdx]
        LocalTensor<float> part = partBuf.Get<float>();
        part.SetValue(0, sqSum);
        SetFlag<HardEvent::S_MTE3>(evS2M3);
        WaitFlag<HardEvent::S_MTE3>(evS2M3);
        DataCopyExtParams cpp{1, (uint32_t)(sizeof(float)), 0, 0, 0};
        DataCopyPad(wsGm[GetBlockIdx()], part, cpp);
        // 确保 MTE3 写完成后再 SyncAll
        event_t evM32S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(evM32S);
        WaitFlag<HardEvent::MTE3_S>(evM32S);
    }

    __aicore__ inline float ComputeRstd(event_t evM2S, event_t evS2V)
    {
        // 读回本组 rBlockNum 个 partial sum
        int64_t groupCoreBase = rowIdx * rBlockNum;
        LocalTensor<float> comb = combBuf.Get<float>();
        DataCopyExtParams cpr{1, (uint32_t)(rBlockNum * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padr{false, 0, 0, 0};
        DataCopyPad(comb, wsGm[groupCoreBase], cpr, padr);
        SetFlag<HardEvent::MTE2_S>(evM2S);
        WaitFlag<HardEvent::MTE2_S>(evM2S);

        float gSum = 0.0f;
        for (int64_t i = 0; i < static_cast<int64_t>(rBlockNum); i++) {
            gSum += comb.GetValue(i);
        }

        float mean = gSum * avgFactor;
        float meanEps = mean + epsilon;

        // rstd = 1 / sqrt(meanEps)
        LocalTensor<float> sbuf = rstdBuf.Get<float>();
        LocalTensor<float> onev = workBuf.Get<float>();
        sbuf.SetValue(0, meanEps);
        event_t evS2V2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evS2V2);
        WaitFlag<HardEvent::S_V>(evS2V2);
        Duplicate(onev, 1.0f, VL_FP32);
        PipeBarrier<PIPE_V>();
        Sqrt(sbuf, sbuf, VL_FP32);
        PipeBarrier<PIPE_V>();
        Div(onev, onev, sbuf, VL_FP32);
        PipeBarrier<PIPE_V>();
        event_t evV2S2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evV2S2);
        WaitFlag<HardEvent::V_S>(evV2S2);
        float rstdVal = onev.GetValue(0);

        // rstd 写 GM（由 rBlockIdx==0 的核写）
        if (rBlockIdx == 0) {
            LocalTensor<float> rstdLocal = partBuf.Get<float>();
            rstdLocal.SetValue(0, rstdVal);
            event_t evS2M3r = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
            SetFlag<HardEvent::S_MTE3>(evS2M3r);
            WaitFlag<HardEvent::S_MTE3>(evS2M3r);
            DataCopyExtParams rpr{1, (uint32_t)(sizeof(float)), 0, 0, 0};
            DataCopyPad(rstdGm, rstdLocal, rpr);
        }

        return rstdVal;
    }

    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T> gammaLocal = inQueGamma.AllocTensor<T>();
        DataCopyExtParams cp{1, (uint32_t)(curRLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(gammaLocal, gammaGm, cp, pad);
        inQueGamma.EnQue(gammaLocal);
    }

    __aicore__ inline void ComputeYAndOut(float rstdVal)
    {
        LocalTensor<T> xOutLocal = outQueX.DeQue<T>();
        LocalTensor<float> xFp32 = xFp32Buf.Get<float>(); // 保留 DoPass1 的 x1+x2 fp32
        LocalTensor<T> gammaLocal = inQueGamma.DeQue<T>();
        LocalTensor<float> gammaFp32 = sqBuf.Get<float>();

        if constexpr (IsSameType<T, float>::value) {
            DataCopy(gammaFp32, gammaLocal, curRLen);
        } else {
            Cast(gammaFp32, gammaLocal, RoundMode::CAST_NONE, curRLen);
        }
        PipeBarrier<PIPE_V>();
        inQueGamma.FreeTensor(gammaLocal);

        // y = xFp32 * rstd * gamma
        LocalTensor<float> yFp32 = workBuf.Get<float>();
        Muls(yFp32, xFp32, rstdVal, curRLen);
        PipeBarrier<PIPE_V>();
        Mul(yFp32, yFp32, gammaFp32, curRLen);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> yLocal = outQueY.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            DataCopy(yLocal, yFp32, curRLen);
        } else {
            Cast(yLocal, yFp32, CAST_DOWN, curRLen);
        }
        PipeBarrier<PIPE_V>();
        outQueY.EnQue<T>(yLocal);

        // 搬出 y 和 xOut
        LocalTensor<T> yOut = outQueY.DeQue<T>();
        DataCopyExtParams cp{1, (uint32_t)(curRLen * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm, yOut, cp);
        outQueY.FreeTensor(yOut);
        DataCopyPad(xOutGm, xOutLocal, cp);
        outQueX.FreeTensor(xOutLocal);
    }

private:
    TPipe* pPipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueX1;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueX2;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueGamma;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueY;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueX;
    TBuf<TPosition::VECCALC> xFp32Buf;
    TBuf<TPosition::VECCALC> sqBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> accBuf;
    TBuf<TPosition::VECCALC> partBuf;
    TBuf<TPosition::VECCALC> combBuf;
    TBuf<TPosition::VECCALC> rstdBuf;

    GlobalTensor<T> xGm1;
    GlobalTensor<T> xGm2;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> xOutGm;
    GlobalTensor<float> rstdGm;
    GlobalTensor<float> wsGm;

    uint64_t numRow;
    uint64_t numCol;
    uint64_t rBlockFactor;
    uint64_t rBlockNum;
    uint64_t tailR;
    float epsilon;
    float avgFactor;

    int64_t rowIdx;
    int64_t rBlockIdx;
    int64_t curRStart;
    int64_t curRLen;
};
} // namespace AddRmsNorm
#endif // ADD_RMS_NORM_REGBASE_SPLIT_AR_H
