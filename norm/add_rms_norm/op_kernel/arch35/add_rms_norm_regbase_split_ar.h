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
#include <limits>
#include "add_rms_norm_regbase_common.h"
#include "../../rms_norm/rms_norm_base.h"
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace AddRmsNorm {
using namespace AscendC;

// cache 每层占一个 UB block，对齐粒度由平台接口推导。
constexpr int64_t AR_RECOMPUTE_SUM_LEN = platform::GetUbBlockSize() / sizeof(float);
constexpr uint16_t AR_CACHE_LEVEL_COUNT = static_cast<uint16_t>(std::numeric_limits<uint64_t>::digits);
// partial 由 MTE3 写 workspace，屏障返回后由 MTE2 读取同行全部 partial。
constexpr SyncAllConfig SPLIT_AR_SYNC_CONFIG = {PIPE_MTE3, PIPE_MTE2};

// 二进制进位层数
__aicore__ inline uint16_t GetCacheId(uint64_t idx)
{
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1);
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

// 进位 cache 中的有效层与 count 的二进制位一一对应，合并后得到任意循环数的总和。
__aicore__ inline void MergeCache(__ubuf__ float* cachePtr, uint64_t count, __ubuf__ float* dstPtr)
{
    __VEC_SCOPE__
    {
        RegTensor<float> sumReg;
        RegTensor<float> cacheReg;
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        Duplicate(sumReg, float(0.0), pregOne);
        for (uint16_t level = 0; level < AR_CACHE_LEVEL_COUNT; ++level) {
            if (((count >> level) & 1UL) != 0) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(cacheReg, cachePtr + level * AR_RECOMPUTE_SUM_LEN);
                AscendC::MicroAPI::Add(sumReg, sumReg, cacheReg, pregOne);
            }
        }
        StoreAlign(dstPtr, sumReg, pregOne);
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
        ubFactor = tiling->ubFactor;
        binAddQuotient = tiling->binAddQuotient;
        blockTailBinAddQuotient = tiling->blockTailBinAddQuotient;
        tailBinAddQuotient = tiling->tailBinAddQuotient;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avgFactor;
        int64_t blockIdx = GetBlockIdx();
        // blockIdx 映射到二维网格 [rowIdx, rBlockIdx]。
        rowIdx = blockIdx / rBlockNum;
        rBlockIdx = blockIdx - rowIdx * rBlockNum;
        curRStart = rBlockIdx * rBlockFactor;
        curRLen = (rBlockIdx == static_cast<int64_t>(rBlockNum) - 1) ? tailR : rBlockFactor;

        xGm1.SetGlobalBuffer((__gm__ T*)x1 + rowIdx * numCol + curRStart, curRLen);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + rowIdx * numCol + curRStart, curRLen);
        yGm.SetGlobalBuffer((__gm__ T*)y + rowIdx * numCol + curRStart, curRLen);
        xOutGm.SetGlobalBuffer((__gm__ T*)x + rowIdx * numCol + curRStart, curRLen);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma + curRStart, curRLen);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + rowIdx);
        wsGm.SetGlobalBuffer((__gm__ float*)workspace);

        pPipe->InitBuffer(x1Queue, 1, ubFactor * sizeof(T));
        pPipe->InitBuffer(x2Queue, 1, ubFactor * sizeof(T));
        pPipe->InitBuffer(gammaQueue, 1, ubFactor * sizeof(T));
        pPipe->InitBuffer(yQueue, 1, ubFactor * sizeof(T));
        pPipe->InitBuffer(xOutQueue, 1, ubFactor * sizeof(T));
        pPipe->InitBuffer(xFp32Buf, ubFactor * sizeof(float));
        pPipe->InitBuffer(partBuf, BLOCK_SIZE);
        uint64_t combBytes = (rBlockNum * sizeof(float) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        pPipe->InitBuffer(combQueue, 1, combBytes);
        pPipe->InitBuffer(cacheBuf, AR_RECOMPUTE_SUM_LEN * AR_CACHE_LEVEL_COUNT * sizeof(float));
        pPipe->InitBuffer(workBuf, (ubFactor + VL_FP32) * sizeof(float));
        pPipe->InitBuffer(rstdBuf, VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        event_t evV2M3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        // 第一阶段：循环处理 UB tile，将每个 R 分块的平方和写入 workspace。
        DoPass1PartialReduce(evV2M3);

        // 以 MTE3 触发、MTE2 等待的全核屏障直接建立 workspace 写后读依赖，无需经过 Scalar。
        SyncAll<true, SPLIT_AR_SYNC_CONFIG>();

        ComputeRstd(evV2M3);
        DoPass2Output();
    }

private:
    __aicore__ inline void DoPass1PartialReduce(event_t evV2M3)
    {
        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> part = partBuf.Get<float>();
        LocalTensor<float> workLocal = workBuf.Get<float>();
        LocalTensor<float> cache = cacheBuf.Get<float>();
        __ubuf__ float* cachePtr = (__ubuf__ float*)cache.GetPhyAddr();
        __ubuf__ float* partPtr = (__ubuf__ float*)part.GetPhyAddr();
        uint64_t tileCount = (curRLen + ubFactor - 1) / ubFactor;

        for (uint64_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
            uint64_t tileOffset = tileIdx * ubFactor;
            uint32_t curTileLen = static_cast<uint32_t>(curRLen - tileOffset < ubFactor ? curRLen - tileOffset :
                                                                                          ubFactor);
            CopyInX(tileOffset, curTileLen);
            ComputeAdd(xFp32, curTileLen);

            uint64_t foldPoint = binAddQuotient;
            if (curTileLen != ubFactor) {
                foldPoint = (rBlockIdx == static_cast<int64_t>(rBlockNum) - 1) ? tailBinAddQuotient :
                                                                                 blockTailBinAddQuotient;
            }
            NormCommon::NormCommonRegbase::CalculateSquareReduceSum<float>(xFp32, part, workLocal, 1,
                                                                           static_cast<uint32_t>(ubFactor), curTileLen,
                                                                           static_cast<uint32_t>(foldPoint), BLK_FP32);
            UpdateCache(cachePtr, partPtr, GetCacheId(tileIdx));
        }
        MergeCache(cachePtr, tileCount, partPtr);

        // StoreAlign 由 V 写 partBuf，DataCopyPad 由 MTE3 读，先完成 V→MTE3 交接。
        SetFlag<HardEvent::V_MTE3>(evV2M3);
        WaitFlag<HardEvent::V_MTE3>(evV2M3);
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(wsGm[GetBlockIdx()], part, params);
    }

    __aicore__ inline void CopyInX(uint64_t tileOffset, uint32_t curTileLen)
    {
        LocalTensor<T> x1Local = x1Queue.AllocTensor<T>();
        LocalTensor<T> x2Local = x2Queue.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(curTileLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(x1Local, xGm1[tileOffset], params, pad);
        DataCopyPad(x2Local, xGm2[tileOffset], params, pad);
        x1Queue.EnQue(x1Local);
        x2Queue.EnQue(x2Local);
    }

    __aicore__ inline void ComputeAdd(LocalTensor<float>& xFp32, uint32_t curTileLen)
    {
        LocalTensor<T> x1Local = x1Queue.DeQue<T>();
        LocalTensor<T> x2Local = x2Queue.DeQue<T>();
        __ubuf__ T* x1Ptr = (__ubuf__ T*)x1Local.GetPhyAddr();
        __ubuf__ T* x2Ptr = (__ubuf__ T*)x2Local.GetPhyAddr();
        __ubuf__ float* xFp32Ptr = (__ubuf__ float*)xFp32.GetPhyAddr();
        uint16_t loopCount = static_cast<uint16_t>((curTileLen + VL_FP32 - 1) / VL_FP32);
        uint32_t maskCount = curTileLen;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg;
            RegTensor<float> x2Reg;
            RegTensor<float> xSumReg;
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                pregLoop = UpdateMask<float>(maskCount);
                LoadRegForDtype<T>(x1Ptr, x1Reg, pregLoop, offset);
                LoadRegForDtype<T>(x2Ptr, x2Reg, pregLoop, offset);
                Add(xSumReg, x1Reg, x2Reg, pregLoop);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32Ptr + offset, xSumReg, pregLoop);
            }
        }
        x1Queue.FreeTensor(x1Local);
        x2Queue.FreeTensor(x2Local);
    }

    __aicore__ inline void ComputeRstd(event_t evV2M3)
    {
        int64_t groupCoreBase = rowIdx * rBlockNum;
        LocalTensor<float> comb = combQueue.AllocTensor<float>();
        DataCopyExtParams cpr{1, static_cast<uint32_t>(rBlockNum * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padr{false, 0, 0, 0};
        DataCopyPad(comb, wsGm[groupCoreBase], cpr, padr);

        combQueue.EnQue(comb);
        comb = combQueue.DeQue<float>();

        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        LocalTensor<float> cacheT = cacheBuf.Get<float>();
        LocalTensor<float> part = partBuf.Get<float>();
        __ubuf__ float* combTmp = (__ubuf__ float*)comb.GetPhyAddr();
        __ubuf__ float* rstdTmp = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __ubuf__ float* cacheTmp = (__ubuf__ float*)cacheT.GetPhyAddr();
        __ubuf__ float* partTmp = (__ubuf__ float*)part.GetPhyAddr();

        // 跨核仍使用 BigM 同类的进位 cache；MergeCache 同时支持非 2 的幂核数。
        for (uint64_t i = 0; i < rBlockNum; ++i) {
            UpdateCache(cacheTmp, combTmp + i, GetCacheId(i));
        }
        MergeCache(cacheTmp, rBlockNum, partTmp);
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg;
            RegTensor<float> oneReg;
            RegTensor<float> rstdReg;
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            LoadAlign<float, LoadDist::DIST_BRC_B32>(sumReg, partTmp);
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
        combQueue.FreeTensor(comb);
    }

    __aicore__ inline void DoPass2Output()
    {
        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        uint64_t tileCount = (curRLen + ubFactor - 1) / ubFactor;
        for (uint64_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
            uint64_t tileOffset = tileIdx * ubFactor;
            uint32_t curTileLen = static_cast<uint32_t>(curRLen - tileOffset < ubFactor ? curRLen - tileOffset :
                                                                                          ubFactor);
            CopyInOutputData(tileOffset, curTileLen);

            LocalTensor<T> x1Local = x1Queue.DeQue<T>();
            LocalTensor<T> x2Local = x2Queue.DeQue<T>();
            LocalTensor<T> gammaLocal = gammaQueue.DeQue<T>();
            LocalTensor<T> yLocal = yQueue.AllocTensor<T>();
            LocalTensor<T> xOutLocal = xOutQueue.AllocTensor<T>();
            ComputeOutput(x1Local, x2Local, gammaLocal, yLocal, xOutLocal, rstdPtr, curTileLen);
            x1Queue.FreeTensor(x1Local);
            x2Queue.FreeTensor(x2Local);
            gammaQueue.FreeTensor(gammaLocal);
            yQueue.EnQue(yLocal);
            xOutQueue.EnQue(xOutLocal);
            CopyOut(tileOffset, curTileLen);
        }
    }

    __aicore__ inline void CopyInOutputData(uint64_t tileOffset, uint32_t curTileLen)
    {
        CopyInX(tileOffset, curTileLen);
        LocalTensor<T> gammaLocal = gammaQueue.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(curTileLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(gammaLocal, gammaGm[tileOffset], params, pad);
        gammaQueue.EnQue(gammaLocal);
    }

    __aicore__ inline void ComputeOutput(const LocalTensor<T>& x1Local, const LocalTensor<T>& x2Local,
                                         const LocalTensor<T>& gammaLocal, LocalTensor<T>& yLocal,
                                         LocalTensor<T>& xOutLocal, __ubuf__ float* rstdPtr, uint32_t curTileLen)
    {
        __ubuf__ T* x1Ptr = (__ubuf__ T*)x1Local.GetPhyAddr();
        __ubuf__ T* x2Ptr = (__ubuf__ T*)x2Local.GetPhyAddr();
        __ubuf__ T* gammaPtr = (__ubuf__ T*)gammaLocal.GetPhyAddr();
        __ubuf__ T* yPtr = (__ubuf__ T*)yLocal.GetPhyAddr();
        __ubuf__ T* xOutPtr = (__ubuf__ T*)xOutLocal.GetPhyAddr();
        uint16_t loopCount = static_cast<uint16_t>((curTileLen + VL_FP32 - 1) / VL_FP32);
        uint32_t maskCount = curTileLen;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg;
            RegTensor<float> x2Reg;
            RegTensor<float> xSumReg;
            RegTensor<float> gammaReg;
            RegTensor<float> yReg;
            RegTensor<float> rstdReg;
            MaskReg pregLoop;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdPtr);
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                pregLoop = UpdateMask<float>(maskCount);
                LoadRegForDtype<T>(x1Ptr, x1Reg, pregLoop, offset);
                LoadRegForDtype<T>(x2Ptr, x2Reg, pregLoop, offset);
                Add(xSumReg, x1Reg, x2Reg, pregLoop);
                LoadRegForDtype<T>(gammaPtr, gammaReg, pregLoop, offset);
                Mul(yReg, xSumReg, rstdReg, pregLoop);
                Mul(yReg, yReg, gammaReg, pregLoop);
                StoreRegForDtype<T>(yPtr, yReg, pregLoop, offset);
                StoreRegForDtype<T>(xOutPtr, xSumReg, pregLoop, offset);
            }
        }
    }

    __aicore__ inline void CopyOut(uint64_t tileOffset, uint32_t curTileLen)
    {
        LocalTensor<T> yLocal = yQueue.DeQue<T>();
        LocalTensor<T> xOutLocal = xOutQueue.DeQue<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(curTileLen * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm[tileOffset], yLocal, params);
        DataCopyPad(xOutGm[tileOffset], xOutLocal, params);
        yQueue.FreeTensor(yLocal);
        xOutQueue.FreeTensor(xOutLocal);
    }

private:
    TPipe* pPipe;
    TQue<QuePosition::VECIN, 1> x1Queue;
    TQue<QuePosition::VECIN, 1> x2Queue;
    TQue<QuePosition::VECIN, 1> gammaQueue;
    TQue<QuePosition::VECOUT, 1> yQueue;
    TQue<QuePosition::VECOUT, 1> xOutQueue;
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
    uint64_t ubFactor;
    uint64_t binAddQuotient;
    uint64_t blockTailBinAddQuotient;
    uint64_t tailBinAddQuotient;
    float epsilon;
    float avgFactor;

    int64_t rowIdx;
    int64_t rBlockIdx;
    int64_t curRStart;
    int64_t curRLen;
};
} // namespace AddRmsNorm
#endif // ADD_RMS_NORM_REGBASE_SPLIT_AR_H
