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

// 每层 cache 占一个 UB block，层数覆盖 uint64_t 计数范围。
constexpr int64_t AR_RECOMPUTE_SUM_LEN = platform::GetUbBlockSize() / sizeof(float);
constexpr uint16_t AR_CACHE_LEVEL_COUNT = static_cast<uint16_t>(std::numeric_limits<uint64_t>::digits);
// 保证 workspace 的 MTE3 写在屏障后的 MTE2 读之前完成。
constexpr SyncAllConfig SPLIT_AR_SYNC_CONFIG = {PIPE_MTE3, PIPE_MTE2};

// 商余式向上取整避免 value + divisor - 1 在大 R 下溢出整数范围。
__aicore__ inline uint64_t SplitARCeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

// 返回二进制计数器插入第 idx+1 个 partial 时的进位层。
__aicore__ inline uint16_t GetCacheId(uint64_t idx)
{
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1);
}

// 在线合并被进位覆盖的低层 partial。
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

// 按 count 的有效 bit 合并 cache，支持任意正整数 partial 数。
__aicore__ inline void MergeCache(__ubuf__ float* cachePtr, uint64_t count, __ubuf__ float* dstPtr)
{
    uint16_t validLevelCount = count == 0 ? 0 :
                                            static_cast<uint16_t>(std::numeric_limits<uint64_t>::digits -
                                                                  AscendC::ScalarCountLeadingZero(count));
    __VEC_SCOPE__
    {
        RegTensor<float> sumReg;
        RegTensor<float> cacheReg;
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        Duplicate(sumReg, float(0.0), pregOne);
        for (uint16_t level = 0; level < validLevelCount; ++level) {
            if (((count >> level) & 1UL) != 0) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(cacheReg, cachePtr + level * AR_RECOMPUTE_SUM_LEN);
                AscendC::MicroAPI::Add(sumReg, sumReg, cacheReg, pregOne);
            }
        }
        StoreAlign(dstPtr, sumReg, pregOne);
    }
}

/**
 * SplitAR 将 [A,R] 映射为 [A,rBlockNum]。Pass1 写各核平方和，SyncAll 后每核合并
 * 同行 partial 得到 rstd，Pass2 输出；单 tile 和极短第二 tile 复用 xsum，其余重读输入。
 * ubFactor 循环支持任意大 R。
 */
template <typename T, bool DOUBLE_BUFFER = false>
class KernelAddRmsNormRegBaseSplitAR {
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    static constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
    static constexpr uint32_t BLK_FP32 = BLOCK_SIZE / sizeof(float);
    static constexpr uint32_t DATA_BUFFER_NUM = DOUBLE_BUFFER ? DOUBLE_BUFFER_NUM : BUFFER_NUM;
    static constexpr uint32_t CACHE_ELEMENT_COUNT = AR_RECOMPUTE_SUM_LEN * AR_CACHE_LEVEL_COUNT;
    static constexpr uint32_t TINY_TAIL_HEAD_OFFSET = CACHE_ELEMENT_COUNT - VL_FP32 * 2;
    static constexpr uint32_t TINY_TAIL_XSUM_OFFSET = CACHE_ELEMENT_COUNT - VL_FP32;
    static_assert(CACHE_ELEMENT_COUNT >= VL_FP32 * 2, "SplitAR cache cannot hold tiny-tail xsum.");

public:
    __aicore__ inline explicit KernelAddRmsNormRegBaseSplitAR(TPipe* pipe) { pPipe = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x,
                                GM_ADDR workspace, const AddRMSNormRegbaseSplitARTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        // 三个 quotient 分别用于完整 tile、普通 block 尾和最后 block 尾。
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
        // blockIdx 按行优先映射到 [rowIdx,rBlockIdx]。
        rowIdx = blockIdx / rBlockNum;
        rBlockIdx = blockIdx - rowIdx * rBlockNum;
        curRStart = rBlockIdx * rBlockFactor;
        curRLen = (rBlockIdx == static_cast<int64_t>(rBlockNum) - 1) ? tailR : rBlockFactor;

        // GM 基址定位到当前行的 R 分块。
        xGm1.SetGlobalBuffer((__gm__ T*)x1 + rowIdx * numCol + curRStart, curRLen);
        xGm2.SetGlobalBuffer((__gm__ T*)x2 + rowIdx * numCol + curRStart, curRLen);
        yGm.SetGlobalBuffer((__gm__ T*)y + rowIdx * numCol + curRStart, curRLen);
        xOutGm.SetGlobalBuffer((__gm__ T*)x + rowIdx * numCol + curRStart, curRLen);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma + curRStart, curRLen);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + rowIdx);
        wsGm.SetGlobalBuffer((__gm__ float*)workspace);

        // Host 只在 tile 数足够时启用两个物理槽位。
        pPipe->InitBuffer(x1Queue, DATA_BUFFER_NUM, ubFactor * sizeof(T));
        pPipe->InitBuffer(x2Queue, DATA_BUFFER_NUM, ubFactor * sizeof(T));
        pPipe->InitBuffer(gammaQueue, DATA_BUFFER_NUM, ubFactor * sizeof(T));
        pPipe->InitBuffer(yQueue, DATA_BUFFER_NUM, ubFactor * sizeof(T));
        pPipe->InitBuffer(xOutQueue, DATA_BUFFER_NUM, ubFactor * sizeof(T));
        // combQueue 容纳同一行的所有 workspace partial。
        pPipe->InitBuffer(xFp32Buf, ubFactor * sizeof(float));
        pPipe->InitBuffer(partBuf, BLOCK_SIZE);
        uint64_t combElementCount = rBlockNum > VL_FP32 ? rBlockNum : VL_FP32;
        uint64_t combBytes = (combElementCount * sizeof(float) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        pPipe->InitBuffer(combQueue, 1, combBytes);
        // cacheBuf 在核内、跨核两次归并间复用。
        pPipe->InitBuffer(cacheBuf, AR_RECOMPUTE_SUM_LEN * AR_CACHE_LEVEL_COUNT * sizeof(float));
        pPipe->InitBuffer(workBuf, (ubFactor + VL_FP32) * sizeof(float));
        pPipe->InitBuffer(rstdBuf, VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        event_t evV2M3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        DoPass1PartialReduce();
        if (rBlockNum > 1) {
            WritePartial(evV2M3);
            // 跨核 workspace 写后读同步。
            SyncAll<true, SPLIT_AR_SYNC_CONFIG>();
            ComputeCrossCoreRstd(evV2M3);
        } else {
            // 单 R block 是 SplitAR 的退化形态，直接使用本核 partial，避免 workspace 和 SyncAll。
            ComputeLocalRstd(evV2M3);
        }
        DoPass2Output();
    }

private:
    __aicore__ inline void DoPass1PartialReduce()
    {
        LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
        LocalTensor<float> part = partBuf.Get<float>();
        LocalTensor<float> workLocal = workBuf.Get<float>();
        LocalTensor<float> cache = cacheBuf.Get<float>();
        __ubuf__ float* cachePtr = (__ubuf__ float*)cache.GetPhyAddr();
        __ubuf__ float* partPtr = (__ubuf__ float*)part.GetPhyAddr();
        __ubuf__ float* xFp32Ptr = (__ubuf__ float*)xFp32.GetPhyAddr();
        uint64_t tileCount = SplitARCeilDiv(static_cast<uint64_t>(curRLen), ubFactor);
        bool reuseTinyTailXSum = CanReuseTinyTailXSum(tileCount);
        uint32_t tinyTailLen = reuseTinyTailXSum ? static_cast<uint32_t>(curRLen - ubFactor) : 0;

        for (uint64_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
            uint64_t tileOffset = tileIdx * ubFactor;
            uint32_t curTileLen = static_cast<uint32_t>(curRLen - tileOffset < ubFactor ? curRLen - tileOffset :
                                                                                          ubFactor);
            CopyInX(tileOffset, curTileLen);
            ComputeAdd(xFp32, curTileLen);

            // 普通 block 尾和最后 block 尾使用各自的 foldPoint。
            uint64_t foldPoint = binAddQuotient;
            if (curTileLen != ubFactor) {
                foldPoint = (rBlockIdx == static_cast<int64_t>(rBlockNum) - 1) ? tailBinAddQuotient :
                                                                                 blockTailBinAddQuotient;
            }
            NormCommon::NormCommonRegbase::CalculateSquareReduceSum<float>(xFp32, part, workLocal, 1,
                                                                           static_cast<uint32_t>(ubFactor), curTileLen,
                                                                           static_cast<uint32_t>(foldPoint), BLK_FP32);
            if (tileCount > 1) {
                UpdateCache(cachePtr, partPtr, GetCacheId(tileIdx));
            }
            if (reuseTinyTailXSum && tileIdx == 0) {
                // 第二 tile 只会覆盖首 tile 的前 tinyTailLen 个 xsum，先存入 cache 高位。
                CopyFp32InUb(cachePtr + TINY_TAIL_HEAD_OFFSET, xFp32Ptr, tinyTailLen);
            }
        }
        if (tileCount > 1) {
            MergeCache(cachePtr, tileCount, partPtr);
        }
        if (reuseTinyTailXSum) {
            // 保留尾 tile xsum，再恢复首 tile 被覆盖的头部，Pass2 可直接复用两段。
            CopyFp32InUb(cachePtr + TINY_TAIL_XSUM_OFFSET, xFp32Ptr, tinyTailLen);
            CopyFp32InUb(xFp32Ptr, cachePtr + TINY_TAIL_HEAD_OFFSET, tinyTailLen);
        }
    }

    __aicore__ inline bool CanReuseTinyTailXSum(uint64_t tileCount) const
    {
        // rBlockNum 超过一个 VL 时，跨核归并也会复用 cacheBuf，不能再借其高位保存 xsum。
        return rBlockNum <= VL_FP32 && tileCount == 2 && static_cast<uint64_t>(curRLen) > ubFactor &&
               static_cast<uint64_t>(curRLen) - ubFactor < VL_FP32;
    }

    __aicore__ inline void CopyFp32InUb(__ubuf__ float* dst, __ubuf__ float* src, uint32_t count)
    {
        uint32_t maskCount = count;
        __VEC_SCOPE__
        {
            RegTensor<float> valueReg;
            MaskReg preg = UpdateMask<float>(maskCount);
            LoadAlign<float, LoadDist::DIST_NORM>(valueReg, src);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(dst, valueReg, preg);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
    }

    __aicore__ inline void WritePartial(event_t evV2M3)
    {
        LocalTensor<float> part = partBuf.Get<float>();
        // 建立 partBuf 的 V→MTE3 依赖后写本核 partial。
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
        // UpdateMask 会递减 maskCount，必须在 VL 循环外持久保存。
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

    __aicore__ inline void ComputeRstdFromSum(__ubuf__ float* sumPtr, event_t evV2M3)
    {
        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        __ubuf__ float* rstdTmp = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg;
            RegTensor<float> oneReg;
            RegTensor<float> rstdReg;
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            LoadAlign<float, LoadDist::DIST_BRC_B32>(sumReg, sumPtr);
            Muls(sumReg, sumReg, avgFactor, pregOne);
            Adds(sumReg, sumReg, epsilon, pregOne);
            Sqrt(sumReg, sumReg, pregOne);
            Duplicate(oneReg, float(1.0), pregOne);
            Div(rstdReg, oneReg, sumReg, pregOne);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(rstdTmp, rstdReg, pregOne);
        }

        // 只由同行首核写 rstd，其他核保留本地值供 Pass2 使用。
        if (rBlockIdx == 0) {
            SetFlag<HardEvent::V_MTE3>(evV2M3);
            WaitFlag<HardEvent::V_MTE3>(evV2M3);
            DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(rstdGm, rstdLocal, params);
        }
    }

    __aicore__ inline void ComputeLocalRstd(event_t evV2M3)
    {
        LocalTensor<float> part = partBuf.Get<float>();
        ComputeRstdFromSum((__ubuf__ float*)part.GetPhyAddr(), evV2M3);
    }

    __aicore__ inline void ComputeCrossCoreRstd(event_t evV2M3)
    {
        int64_t groupCoreBase = rowIdx * rBlockNum;
        // 每核读回同行 partial 并本地计算 rstd，避免第二次同步广播。
        LocalTensor<float> comb = combQueue.AllocTensor<float>();
        DataCopyExtParams cpr{1, static_cast<uint32_t>(rBlockNum * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padr{false, 0, 0, 0};
        DataCopyPad(comb, wsGm[groupCoreBase], cpr, padr);

        combQueue.EnQue(comb);
        comb = combQueue.DeQue<float>();

        LocalTensor<float> cacheT = cacheBuf.Get<float>();
        LocalTensor<float> part = partBuf.Get<float>();
        __ubuf__ float* combTmp = (__ubuf__ float*)comb.GetPhyAddr();
        __ubuf__ float* cacheTmp = (__ubuf__ float*)cacheT.GetPhyAddr();
        __ubuf__ float* partTmp = (__ubuf__ float*)part.GetPhyAddr();

        if (rBlockNum <= VL_FP32) {
            // 同行 partial 可由一个 VL 覆盖时，直接走同族 RegBase 小归约。
            NormCommon::NormCommonRegbase::CalculateReduceSumLessThanVL(combTmp, partTmp,
                                                                        static_cast<uint32_t>(rBlockNum));
        } else {
            // 更大核数组合继续使用通用进位 cache。
            for (uint64_t i = 0; i < rBlockNum; ++i) {
                UpdateCache(cacheTmp, combTmp + i, GetCacheId(i));
            }
            MergeCache(cacheTmp, rBlockNum, partTmp);
        }
        combQueue.FreeTensor(comb);
        ComputeRstdFromSum(partTmp, evV2M3);
    }

    __aicore__ inline void DoPass2Output()
    {
        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        uint64_t tileCount = SplitARCeilDiv(static_cast<uint64_t>(curRLen), ubFactor);
        if (tileCount == 1) {
            // Pass1 的 FP32 x1+x2 仍在 UB，直接复用可省掉两路 GM 重读与一次重复 Add。
            LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
            OutputFromCachedXSum(0, static_cast<uint32_t>(curRLen), (__ubuf__ float*)xFp32.GetPhyAddr(), rstdPtr);
            return;
        }
        if (CanReuseTinyTailXSum(tileCount)) {
            LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
            LocalTensor<float> cache = cacheBuf.Get<float>();
            __ubuf__ float* cachePtr = (__ubuf__ float*)cache.GetPhyAddr();
            uint32_t tinyTailLen = static_cast<uint32_t>(curRLen - ubFactor);
            OutputFromCachedXSum(0, static_cast<uint32_t>(ubFactor), (__ubuf__ float*)xFp32.GetPhyAddr(), rstdPtr);
            OutputFromCachedXSum(ubFactor, tinyTailLen, cachePtr + TINY_TAIL_XSUM_OFFSET, rstdPtr);
            return;
        }

        // 多 tile 保持原流水，避免末 tile 特判扩大循环代码并影响超大 R 性能。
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

    __aicore__ inline void OutputFromCachedXSum(uint64_t tileOffset, uint32_t curTileLen, __ubuf__ float* xSumPtr,
                                                __ubuf__ float* rstdPtr)
    {
        CopyInGamma(tileOffset, curTileLen);
        LocalTensor<T> gammaLocal = gammaQueue.DeQue<T>();
        LocalTensor<T> yLocal = yQueue.AllocTensor<T>();
        LocalTensor<T> xOutLocal = xOutQueue.AllocTensor<T>();
        ComputeOutputFromXSum(xSumPtr, gammaLocal, yLocal, xOutLocal, rstdPtr, curTileLen);
        gammaQueue.FreeTensor(gammaLocal);
        yQueue.EnQue(yLocal);
        xOutQueue.EnQue(xOutLocal);
        CopyOut(tileOffset, curTileLen);
    }

    __aicore__ inline void CopyInOutputData(uint64_t tileOffset, uint32_t curTileLen)
    {
        CopyInX(tileOffset, curTileLen);
        CopyInGamma(tileOffset, curTileLen);
    }

    __aicore__ inline void CopyInGamma(uint64_t tileOffset, uint32_t curTileLen)
    {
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
        // 将本核 rstd 广播后，以 FP32 计算并按 T 写回。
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

    __aicore__ inline void ComputeOutputFromXSum(__ubuf__ float* xSumPtr, const LocalTensor<T>& gammaLocal,
                                                 LocalTensor<T>& yLocal, LocalTensor<T>& xOutLocal,
                                                 __ubuf__ float* rstdPtr, uint32_t curTileLen)
    {
        __ubuf__ T* gammaPtr = (__ubuf__ T*)gammaLocal.GetPhyAddr();
        __ubuf__ T* yPtr = (__ubuf__ T*)yLocal.GetPhyAddr();
        __ubuf__ T* xOutPtr = (__ubuf__ T*)xOutLocal.GetPhyAddr();
        uint16_t loopCount = static_cast<uint16_t>((curTileLen + VL_FP32 - 1) / VL_FP32);
        uint32_t maskCount = curTileLen;

        __VEC_SCOPE__
        {
            RegTensor<float> xSumReg;
            RegTensor<float> gammaReg;
            RegTensor<float> yReg;
            RegTensor<float> rstdReg;
            MaskReg pregLoop;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdPtr);
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                pregLoop = UpdateMask<float>(maskCount);
                LoadAlign<float, LoadDist::DIST_NORM>(xSumReg, xSumPtr + offset);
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
        // 仅搬出当前 tile 的真实长度。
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
