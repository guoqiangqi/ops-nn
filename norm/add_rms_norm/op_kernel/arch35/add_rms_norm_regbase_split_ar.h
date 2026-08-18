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

constexpr int64_t AR_RECOMPUTE_SUM_LEN = 8; // 二叉树归约 cache 槽位对齐（8 个 float = 32B）

// GetCacheId: 二进制进位层数（与 add_rms_norm_dynamic_mx_quant SplitR 保持一致）
// r=0→0, r=1→1, r=2→0, r=3→2, r=4→0, r=5→1, r=6→0, r=7→3
__aicore__ inline uint16_t GetCacheId(uint16_t idx)
{
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(static_cast<uint64_t>(idx ^ (idx + 1))) - 1);
}

// UpdateCache: 进位式树形折叠（与 add_rms_norm_dynamic_mx_quant SplitR 保持一致）
// cache[cacheId] = src + Σ_{j<cacheId} cache[j]，先加旧的（低槽位）再存新的
// 槽位 stride=8 floats(32B) 保证 32B 对齐，加载用 DIST_BRC_B32 避免未对齐全向量加载
__aicore__ inline void UpdateCache(__local_mem__ float* cachePtr, __local_mem__ float* srcPtr, uint16_t cacheId)
{
    __VEC_SCOPE__
    {
        RegTensor<float> aReg, bReg;
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        DataCopy<float, LoadDist::DIST_BRC_B32>(aReg, srcPtr);
        for (uint16_t j = 0; j < cacheId; ++j) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(bReg, cachePtr + j * AR_RECOMPUTE_SUM_LEN);
            AscendC::MicroAPI::Add(aReg, aReg, bReg, pregOne);
        }
        DataCopy(cachePtr + cacheId * AR_RECOMPUTE_SUM_LEN, aReg, pregOne);
    }
}

template <typename T>
class KernelAddRmsNormRegBaseSplitAR {
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    static constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
    static constexpr uint32_t BLK_FP32 = BLOCK_SIZE / sizeof(float);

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
        binAddQuotient = tiling->binAddQuotient;

        int64_t blockIdx = GetBlockIdx();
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

        uint64_t rAlignBytes = ((curRLen * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
        uint64_t rAlign = rAlignBytes / sizeof(T);
        pPipe->InitBuffer(x1Buf, rAlign * sizeof(T));
        pPipe->InitBuffer(x2Buf, rAlign * sizeof(T));
        pPipe->InitBuffer(xOutBuf, rAlign * sizeof(T));
        pPipe->InitBuffer(yBuf, rAlign * sizeof(T));
        pPipe->InitBuffer(gammaBuf, rAlign * sizeof(T));
        pPipe->InitBuffer(xFp32Buf, rAlign * sizeof(float));
        pPipe->InitBuffer(partBuf, BLOCK_SIZE);
        pPipe->InitBuffer(combBuf, rBlockNum * sizeof(float) + BLOCK_SIZE);
        pPipe->InitBuffer(cacheBuf, AR_RECOMPUTE_SUM_LEN * 16 * sizeof(float));
        pPipe->InitBuffer(workBuf, (rAlign + VL_FP32) * sizeof(float));
        pPipe->InitBuffer(rstdBuf, VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        event_t evM2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t evV2M3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        event_t evM32S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));

        DoPass1PartialReduce(evM2V, evV2M3, evM32S);

        SyncAll();

        ComputeRstdAndOutput(evM2V, evV2M3);
    }

private:
    __aicore__ inline void DoPass1PartialReduce(event_t evM2V, event_t evV2M3, event_t evM32S)
    {
        LocalTensor<T> x1Local = x1Buf.Get<T>();
        LocalTensor<T> x2Local = x2Buf.Get<T>();
        DataCopyExtParams cp{1, (uint32_t)(curRLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(x1Local, xGm1, cp, pad);
        DataCopyPad(x2Local, xGm2, cp, pad);
        SetFlag<HardEvent::MTE2_V>(evM2V);
        WaitFlag<HardEvent::MTE2_V>(evM2V);

        LocalTensor<T> xOutLocal = xOutBuf.Get<T>();
        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> part = partBuf.Get<float>();
        LocalTensor<float> workLocal = workBuf.Get<float>();

        __local_mem__ T* x1InUb = (__local_mem__ T*)x1Local.GetPhyAddr();
        __local_mem__ T* x2InUb = (__local_mem__ T*)x2Local.GetPhyAddr();
        __local_mem__ T* xOutInUb = (__local_mem__ T*)xOutLocal.GetPhyAddr();
        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32.GetPhyAddr();

        uint32_t sreg = static_cast<uint32_t>(curRLen);
        uint16_t loopCount = (sreg + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, xSumReg;
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                uint32_t remain = sreg - offset;
                remain = remain > VL_FP32 ? VL_FP32 : remain;
                pregLoop = UpdateMask<float>(remain);
                LoadRegForDtype<T>(x1InUb, x1Reg, pregLoop, offset);
                LoadRegForDtype<T>(x2InUb, x2Reg, pregLoop, offset);
                Add(xSumReg, x1Reg, x2Reg, pregLoop);
                StoreRegForDtype<T>(xOutInUb, xSumReg, pregLoop, offset);
                DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSumReg, pregLoop);
            }
        }

        // 核内二叉树归约（与 add_rms_norm_dynamic_mx_quant SplitR 块内 CalculateReduceSum 一致）：
        // 对 curRLen 个平方值按 foldPoint 二分折叠 → 1 个 partial sum
        NormCommon::NormCommonRegbase::CalculateSquareReduceSum<float>(xFp32, part, workLocal, 1,
                                                                       static_cast<uint32_t>(curRLen), sreg,
                                                                       static_cast<uint32_t>(binAddQuotient), BLK_FP32);

        SetFlag<HardEvent::V_MTE3>(evV2M3);
        WaitFlag<HardEvent::V_MTE3>(evV2M3);

        DataCopyExtParams cpp{1, (uint32_t)(sizeof(float)), 0, 0, 0};
        DataCopyPad(wsGm[GetBlockIdx()], part, cpp);
        DataCopyPad(xOutGm, xOutLocal, cp);
        SetFlag<HardEvent::MTE3_S>(evM32S);
        WaitFlag<HardEvent::MTE3_S>(evM32S);
    }

    __aicore__ inline void ComputeRstdAndOutput(event_t evM2V, event_t evV2M3)
    {
        int64_t groupCoreBase = rowIdx * rBlockNum;
        LocalTensor<float> comb = combBuf.Get<float>();
        DataCopyExtParams cpr{1, (uint32_t)(rBlockNum * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padr{false, 0, 0, 0};
        DataCopyPad(comb, wsGm[groupCoreBase], cpr, padr);

        LocalTensor<T> gammaLocal = gammaBuf.Get<T>();
        DataCopyExtParams cp{1, (uint32_t)(curRLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(gammaLocal, gammaGm, cp, pad);

        SetFlag<HardEvent::MTE2_V>(evM2V);
        WaitFlag<HardEvent::MTE2_V>(evM2V);

        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        LocalTensor<float> cacheT = cacheBuf.Get<float>();
        __local_mem__ float* combTmp = (__local_mem__ float*)comb.GetPhyAddr();
        __local_mem__ float* rstdTmp = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* cacheTmp = (__local_mem__ float*)cacheT.GetPhyAddr();

        // 跨核二叉树归约（与 add_rms_norm_dynamic_mx_quant SplitR 块间 UpdateCache 一致）：
        // 对 rBlockNum 个 partial 按二进制进位树形折叠 → gSum
        // 先加旧的 cache 槽（j<cacheId），再存到 cache[cacheId]
        for (uint16_t i = 0; i < static_cast<uint16_t>(rBlockNum); ++i) {
            UpdateCache(cacheTmp, combTmp + i, GetCacheId(i));
        }
        uint16_t resultCacheId = GetCacheId(static_cast<uint16_t>(rBlockNum) - 1);
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg, oneReg, rstdReg;
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            DataCopy<float, LoadDist::DIST_BRC_B32>(sumReg, cacheTmp + resultCacheId * AR_RECOMPUTE_SUM_LEN);
            Muls(sumReg, sumReg, avgFactor, pregMerge);
            Adds(sumReg, sumReg, epsilon, pregMerge);
            Sqrt(sumReg, sumReg, pregMerge);
            Duplicate(oneReg, float(1.0), pregMerge);
            Div(rstdReg, oneReg, sumReg, pregMerge);
            DataCopy<float, StoreDist::DIST_NORM_B32>(rstdTmp, rstdReg, pregMerge);
        }

        if (rBlockIdx == 0) {
            SetFlag<HardEvent::V_MTE3>(evV2M3);
            WaitFlag<HardEvent::V_MTE3>(evV2M3);
            DataCopyExtParams rpr{1, (uint32_t)(sizeof(float)), 0, 0, 0};
            DataCopyPad(rstdGm, rstdLocal, rpr);
        }

        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<T> yLocal = yBuf.Get<T>();

        __local_mem__ float* xFp32Tmp = (__local_mem__ float*)xFp32.GetPhyAddr();
        __local_mem__ T* gammaInUb = (__local_mem__ T*)gammaLocal.GetPhyAddr();
        __local_mem__ T* yInUb = (__local_mem__ T*)yLocal.GetPhyAddr();
        __local_mem__ float* rstdInUb = (__local_mem__ float*)rstdLocal.GetPhyAddr();

        uint32_t sreg = static_cast<uint32_t>(curRLen);
        uint16_t loopCount = (sreg + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, gammaReg, yReg, rstdReg;
            MaskReg pregLoop;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdInUb);
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                uint32_t remain = sreg - offset;
                remain = remain > VL_FP32 ? VL_FP32 : remain;
                pregLoop = UpdateMask<float>(remain);
                DataCopy(xReg, xFp32Tmp + offset);
                LoadRegForDtype<T>(gammaInUb, gammaReg, pregLoop, offset);
                Mul(yReg, xReg, rstdReg, pregLoop);
                Mul(yReg, yReg, gammaReg, pregLoop);
                StoreRegForDtype<T>(yInUb, yReg, pregLoop, offset);
            }
        }

        SetFlag<HardEvent::V_MTE3>(evV2M3);
        WaitFlag<HardEvent::V_MTE3>(evV2M3);
        DataCopyPad(yGm, yLocal, cp);
    }

private:
    TPipe* pPipe;
    TBuf<TPosition::VECCALC> x1Buf;
    TBuf<TPosition::VECCALC> x2Buf;
    TBuf<TPosition::VECCALC> xOutBuf;
    TBuf<TPosition::VECCALC> yBuf;
    TBuf<TPosition::VECCALC> gammaBuf;
    TBuf<TPosition::VECCALC> xFp32Buf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> partBuf;
    TBuf<TPosition::VECCALC> combBuf;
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
