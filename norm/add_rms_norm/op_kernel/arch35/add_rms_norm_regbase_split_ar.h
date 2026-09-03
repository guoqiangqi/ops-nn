/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

constexpr int64_t AR_RECOMPUTE_SUM_LEN = 8; // cache 槽位 32B 对齐
constexpr int64_t AR_MAX_BLOCK_DIM = 16;

// 二进制进位层数
__aicore__ inline uint16_t GetCacheId(uint16_t idx)
{
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(static_cast<uint64_t>(idx ^ (idx + 1))) - 1);
}

// 返回严格小于 value 的最大 2 次幂，作为二分归约折叠点。
__aicore__ inline uint64_t FindFoldPoint(uint64_t value)
{
    if (value == 0) {
        return 0;
    }
    if (value <= 2) {
        return 1;
    }
    if (value <= 4) {
        return 2;
    }
    const uint64_t reduced = value - 1;
    const uint64_t power = 63 - AscendC::ScalarCountLeadingZero(reduced);
    return static_cast<uint64_t>(1) << power;
}

// 进位式树形折叠：cache[cacheId] = src + Σ_{j<cacheId} cache[j]
__aicore__ inline void UpdateCache(__ubuf__ float* cachePtr, __ubuf__ float* srcPtr, uint16_t cacheId)
{
    __VEC_SCOPE__
    {
        RegTensor<float> aReg;
        RegTensor<float> bReg;
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        LoadAlign<float, LoadDist::DIST_BRC_B32>(aReg, srcPtr);
        for (uint16_t j = 0; j < cacheId; ++j) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bReg, cachePtr + j * AR_RECOMPUTE_SUM_LEN);
            AscendC::MicroAPI::Add(aReg, aReg, bReg, pregOne);
        }
        StoreAlign(cachePtr + cacheId * AR_RECOMPUTE_SUM_LEN, aReg, pregOne);
    }
}

// 每个 block 处理一行的一个 R 分块：先写局部平方和，再跨核合并并完成归一化。
template <typename T>
class KernelAddRmsNormRegBaseSplitAR {
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    static constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
    static constexpr uint32_t BLK_FP32 = BLOCK_SIZE / sizeof(float);

public:
    __aicore__ inline explicit KernelAddRmsNormRegBaseSplitAR(TPipe* pipe) { pPipe = pipe; }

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
        // blockIdx 映射到二维网格 [rowIdx, rBlockIdx]。
        rowIdx = blockIdx / rBlockNum;
        rBlockIdx = blockIdx - rowIdx * rBlockNum;
        curRStart = rBlockIdx * rBlockFactor;
        curRLen = (rBlockIdx == static_cast<int64_t>(rBlockNum) - 1) ? tailR : rBlockFactor;
        binAddQuotient = tiling->binAddQuotient;
        // 尾分块长度可能不同，需按实际长度重新计算折叠点。
        if (curRLen != static_cast<int64_t>(rBlockFactor)) {
            binAddQuotient = FindFoldPoint(static_cast<uint64_t>(curRLen));
        }

        xGm1.SetGlobalBuffer((__gm__ T*)x1 + rowIdx * numCol + curRStart, curRLen);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + rowIdx * numCol + curRStart, curRLen);
        yGm.SetGlobalBuffer((__gm__ T*)y + rowIdx * numCol + curRStart, curRLen);
        xOutGm.SetGlobalBuffer((__gm__ T*)x + rowIdx * numCol + curRStart, curRLen);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma + curRStart, curRLen);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + rowIdx);
        wsGm.SetGlobalBuffer((__gm__ float*)workspace);

        uint64_t rAlignBytes = ((curRLen * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
        uint64_t rAlign = rAlignBytes / sizeof(T);
        pPipe->InitBuffer(x1Queue, 1, rAlign * sizeof(T));
        pPipe->InitBuffer(x2Queue, 1, rAlign * sizeof(T));
        pPipe->InitBuffer(xOutBuf, rAlign * sizeof(T));
        pPipe->InitBuffer(yBuf, rAlign * sizeof(T));
        pPipe->InitBuffer(gammaQueue, 1, rAlign * sizeof(T));
        pPipe->InitBuffer(xFp32Buf, rAlign * sizeof(float));
        pPipe->InitBuffer(partBuf, BLOCK_SIZE);
        pPipe->InitBuffer(combQueue, 1, rBlockNum * sizeof(float) + BLOCK_SIZE);
        pPipe->InitBuffer(cacheBuf, AR_RECOMPUTE_SUM_LEN * AR_MAX_BLOCK_DIM * sizeof(float));
        pPipe->InitBuffer(workBuf, (rAlign + VL_FP32) * sizeof(float));
        pPipe->InitBuffer(rstdBuf, VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        event_t evV2M3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        event_t evM32S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));

        // 第一阶段：写 xOut，并将每个 R 分块的平方和写入 workspace。
        DoPass1PartialReduce(evV2M3, evM32S);

        // 等待所有分块完成，第二阶段才能读取同一行的全部局部和。
        SyncAll();

        ComputeRstdAndOutput(evV2M3);
    }

private:
    __aicore__ inline void DoPass1PartialReduce(event_t evV2M3, event_t evM32S)
    {
        LocalTensor<T> x1Local = x1Queue.AllocTensor<T>();
        LocalTensor<T> x2Local = x2Queue.AllocTensor<T>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(curRLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(x1Local, xGm1, cp, pad);
        DataCopyPad(x2Local, xGm2, cp, pad);
        x1Queue.EnQue(x1Local);
        x2Queue.EnQue(x2Local);
        x1Local = x1Queue.DeQue<T>();
        x2Local = x2Queue.DeQue<T>();

        LocalTensor<T> xOutLocal = xOutBuf.Get<T>();
        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> part = partBuf.Get<float>();
        LocalTensor<float> workLocal = workBuf.Get<float>();

        __ubuf__ T* x1InUb = (__ubuf__ T*)x1Local.GetPhyAddr();
        __ubuf__ T* x2InUb = (__ubuf__ T*)x2Local.GetPhyAddr();
        __ubuf__ T* xOutInUb = (__ubuf__ T*)xOutLocal.GetPhyAddr();
        __ubuf__ float* xFp32Tmp = (__ubuf__ float*)xFp32.GetPhyAddr();

        uint32_t sreg = static_cast<uint32_t>(curRLen);
        uint16_t loopCount = (sreg + VL_FP32 - 1) / VL_FP32;
        // UpdateMask 会原地扣减剩余元素，计数必须在循环外持久保存。
        uint32_t maskCount = sreg;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg;
            RegTensor<float> x2Reg;
            RegTensor<float> xSumReg;
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                pregLoop = UpdateMask<float>(maskCount);
                LoadRegForDtype<T>(x1InUb, x1Reg, pregLoop, offset);
                LoadRegForDtype<T>(x2InUb, x2Reg, pregLoop, offset);
                Add(xSumReg, x1Reg, x2Reg, pregLoop);
                StoreRegForDtype<T>(xOutInUb, xSumReg, pregLoop, offset);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSumReg, pregLoop);
            }
        }
        x1Queue.FreeTensor(x1Local);
        x2Queue.FreeTensor(x2Local);

        // 核内二叉树归约：对 curRLen 个平方值二分折叠为一个 partial sum
        NormCommon::NormCommonRegbase::CalculateSquareReduceSum<float>(xFp32, part, workLocal, 1,
                                                                       static_cast<uint32_t>(curRLen), sreg,
                                                                       static_cast<uint32_t>(binAddQuotient), BLK_FP32);

        SetFlag<HardEvent::V_MTE3>(evV2M3);
        WaitFlag<HardEvent::V_MTE3>(evV2M3);

        DataCopyExtParams cpp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(wsGm[GetBlockIdx()], part, cpp);
        DataCopyPad(xOutGm, xOutLocal, cp);
        SetFlag<HardEvent::MTE3_S>(evM32S);
        WaitFlag<HardEvent::MTE3_S>(evM32S);
    }

    __aicore__ inline void ComputeRstdAndOutput(event_t evV2M3)
    {
        int64_t groupCoreBase = rowIdx * rBlockNum;
        LocalTensor<float> comb = combQueue.AllocTensor<float>();
        DataCopyExtParams cpr{1, static_cast<uint32_t>(rBlockNum * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padr{false, 0, 0, 0};
        DataCopyPad(comb, wsGm[groupCoreBase], cpr, padr);

        LocalTensor<T> gammaLocal = gammaQueue.AllocTensor<T>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(curRLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(gammaLocal, gammaGm, cp, pad);
        combQueue.EnQue(comb);
        gammaQueue.EnQue(gammaLocal);
        comb = combQueue.DeQue<float>();
        gammaLocal = gammaQueue.DeQue<T>();

        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        LocalTensor<float> cacheT = cacheBuf.Get<float>();
        __ubuf__ float* combTmp = (__ubuf__ float*)comb.GetPhyAddr();
        __ubuf__ float* rstdTmp = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __ubuf__ float* cacheTmp = (__ubuf__ float*)cacheT.GetPhyAddr();

        // 跨核进位树形归约：将 rBlockNum 个 partial 折叠为 gSum
        for (uint16_t i = 0; i < static_cast<uint16_t>(rBlockNum); ++i) {
            UpdateCache(cacheTmp, combTmp + i, GetCacheId(i));
        }
        uint16_t resultCacheId = GetCacheId(static_cast<uint16_t>(rBlockNum) - 1);
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg;
            RegTensor<float> oneReg;
            RegTensor<float> rstdReg;
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            LoadAlign<float, LoadDist::DIST_BRC_B32>(sumReg, cacheTmp + resultCacheId * AR_RECOMPUTE_SUM_LEN);
            Muls(sumReg, sumReg, avgFactor, pregMerge);
            Adds(sumReg, sumReg, epsilon, pregMerge);
            Sqrt(sumReg, sumReg, pregMerge);
            Duplicate(oneReg, float(1.0), pregMerge);
            Div(rstdReg, oneReg, sumReg, pregMerge);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(rstdTmp, rstdReg, pregMerge);
        }

        // 同行各分块得到相同 rstd，仅首分块写 GM，避免重复写入。
        if (rBlockIdx == 0) {
            SetFlag<HardEvent::V_MTE3>(evV2M3);
            WaitFlag<HardEvent::V_MTE3>(evV2M3);
            DataCopyExtParams rpr{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(rstdGm, rstdLocal, rpr);
        }

        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<T> yLocal = yBuf.Get<T>();

        __ubuf__ float* xFp32Tmp = (__ubuf__ float*)xFp32.GetPhyAddr();
        __ubuf__ T* gammaInUb = (__ubuf__ T*)gammaLocal.GetPhyAddr();
        __ubuf__ T* yInUb = (__ubuf__ T*)yLocal.GetPhyAddr();
        __ubuf__ float* rstdInUb = (__ubuf__ float*)rstdLocal.GetPhyAddr();

        uint32_t sreg = static_cast<uint32_t>(curRLen);
        uint16_t loopCount = (sreg + VL_FP32 - 1) / VL_FP32;
        uint32_t maskCount = sreg;

        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> gammaReg;
            RegTensor<float> yReg;
            RegTensor<float> rstdReg;
            MaskReg pregLoop;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdInUb);
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                pregLoop = UpdateMask<float>(maskCount);
                LoadAlign(xReg, xFp32Tmp + offset);
                LoadRegForDtype<T>(gammaInUb, gammaReg, pregLoop, offset);
                Mul(yReg, xReg, rstdReg, pregLoop);
                Mul(yReg, yReg, gammaReg, pregLoop);
                StoreRegForDtype<T>(yInUb, yReg, pregLoop, offset);
            }
        }

        SetFlag<HardEvent::V_MTE3>(evV2M3);
        WaitFlag<HardEvent::V_MTE3>(evV2M3);
        combQueue.FreeTensor(comb);
        gammaQueue.FreeTensor(gammaLocal);
        DataCopyPad(yGm, yLocal, cp);
    }

private:
    TPipe* pPipe;
    TQue<QuePosition::VECIN, 1> x1Queue;
    TQue<QuePosition::VECIN, 1> x2Queue;
    TBuf<TPosition::VECCALC> xOutBuf;
    TBuf<TPosition::VECCALC> yBuf;
    TQue<QuePosition::VECIN, 1> gammaQueue;
    TBuf<TPosition::VECCALC> xFp32Buf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> partBuf;
    TQue<QuePosition::VECIN, 1> combQueue;
    TBuf<TPosition::VECCALC> cacheBuf;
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
    uint64_t binAddQuotient;
    float epsilon;
    float avgFactor;

    int64_t rowIdx;
    int64_t rBlockIdx;
    int64_t curRStart;
    int64_t curRLen;
};
} // namespace AddRmsNorm
#endif // ADD_RMS_NORM_REGBASE_SPLIT_AR_H
