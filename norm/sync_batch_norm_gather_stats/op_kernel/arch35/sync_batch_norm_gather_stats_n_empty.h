/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE,
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_batch_norm_gather_stats_n_empty.h
 * \brief 空进(N==0)非空出兜底 kernel：total_sum/total_square_sum/sample_count 为空、
 *        4 个 (C,) 输出非空时，输入无意义，按仓内正向统计族空进约定填值：batch_mean 填 0、
 *        batch_invstd 填 NaN、running_mean/running_var 更新输出透传输入原值（空 batch 不更新
 *        running 统计）。把 4 个输出当一维 C 个 T 处理，host 多核切分+定每循环元素数。
 *        按 regbase 空模板范式实现：TBuf + Mutex 段式同步（同 id 链式串行），固化值经
 *        寄存器 Duplicate + UpdateMask 掩码 StoreAlign 分段落盘（指令形态同本算子
 *        n_full_load 模板）；running 透传走 MTE2 装载、MTE3 搬出的单 buffer 直链。
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
#define SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"

namespace SyncBatchNormGatherStats {
using namespace AscendC;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// 寄存器宽度经 API 运行时获取，禁止写死
constexpr uint32_t VL_BYTES_EMPTY = platform::GetVRegSize();

template <typename T>
class SyncBatchNormGatherStatsNEmpty {
public:
    __aicore__ inline SyncBatchNormGatherStatsNEmpty(const SyncBatchNormGatherStatsNEmptyTilingData* tilingData,
                                                     TPipe* pipeIn)
    {
        this->pipe = pipeIn;
        this->usedCoreNum = tilingData->usedCoreNum;
        this->cPerCore = tilingData->cPerCore;
        this->cPerTailCore = tilingData->cPerTailCore;
        this->tailCoreStartIndex = tilingData->tailCoreStartIndex;
        this->cPerLoop = tilingData->cPerLoop;
    }

    __aicore__ inline void Init(GM_ADDR running_mean, GM_ADDR running_var, GM_ADDR batch_mean, GM_ADDR batch_invstd,
                                GM_ADDR running_mean_update, GM_ADDR running_var_update)
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum) {
            return;
        }
        this->cThisCore = (coreIdx < tailCoreStartIndex) ? cPerCore : cPerTailCore;
        this->cOffset = coreIdx * cPerCore;
        this->loopCount = (cThisCore + cPerLoop - 1) / cPerLoop;
        this->tailLen = cThisCore - (loopCount - 1) * cPerLoop;
        runningMeanInGm.SetGlobalBuffer((__gm__ T*)running_mean + cOffset, cThisCore);
        runningVarInGm.SetGlobalBuffer((__gm__ T*)running_var + cOffset, cThisCore);
        batchMeanGm.SetGlobalBuffer((__gm__ T*)batch_mean + cOffset, cThisCore);
        batchInvstdGm.SetGlobalBuffer((__gm__ T*)batch_invstd + cOffset, cThisCore);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T*)running_mean_update + cOffset, cThisCore);
        runningVarOutGm.SetGlobalBuffer((__gm__ T*)running_var_update + cOffset, cThisCore);
        pipe->InitBuffer(valBuf, cPerLoop * sizeof(T));
        pipe->InitBuffer(passBuf, cPerLoop * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum || cThisCore <= 0) {
            return;
        }

        uint8_t mutexId = AscendC::AllocMutexID();

        // batch_mean 填 0：V 段固化值填充 → MTE3 段循环搬出，同 id 链式串行
        AscendC::Mutex::Lock<PIPE_V>(mutexId);
        FillFixedValue(static_cast<T>(0));
        AscendC::Mutex::Unlock<PIPE_V>(mutexId);
        AscendC::Mutex::Lock<PIPE_MTE3>(mutexId);
        CopyOutFixedValue(batchMeanGm);
        AscendC::Mutex::Unlock<PIPE_MTE3>(mutexId);

        // batch_invstd 填 NaN：V 覆写 valBuf 前一 MTE3 段已搬完（同 id 链式保证 WAR）
        AscendC::Mutex::Lock<PIPE_V>(mutexId);
        FillFixedValue(AscendC::NumericLimits<T>::QuietNaN());
        AscendC::Mutex::Unlock<PIPE_V>(mutexId);
        AscendC::Mutex::Lock<PIPE_MTE3>(mutexId);
        CopyOutFixedValue(batchInvstdGm);
        AscendC::Mutex::Unlock<PIPE_MTE3>(mutexId);

        // running 更新输出透传输入原值：空 batch 不更新 running 统计
        CopyPassThrough(runningMeanInGm, runningMeanOutGm, mutexId);
        CopyPassThrough(runningVarInGm, runningVarOutGm, mutexId);

        AscendC::ReleaseMutexID(mutexId);
    }

private:
    // 固化值填充：T 域寄存器 Duplicate 固化值 + UpdateMask 掩码 StoreAlign 按 VL 分段落盘 valBuf，
    // 指令形态与本算子 n_full_load 模板一致（掩码 Duplicate/StoreAlign）
    __aicore__ inline void FillFixedValue(T val)
    {
        __ubuf__ T* valPtr = reinterpret_cast<__ubuf__ T*>(valBuf.Get<T>().GetPhyAddr());
        const uint32_t repPerVf = VL_BYTES_EMPTY / sizeof(T);
        const uint16_t repeatTime = static_cast<uint16_t>((cPerLoop + repPerVf - 1) / repPerVf);
        uint32_t remaining = static_cast<uint32_t>(cPerLoop);

        __VEC_SCOPE__
        {
            RegTensor<T> vReg;
            MaskReg mask;
            for (uint16_t i = 0; i < repeatTime; ++i) {
                const int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(repPerVf);
                mask = UpdateMask<T>(remaining);
                Duplicate(vReg, val, mask);
                StoreAlign<T, StoreDist::DIST_NORM>(valPtr + off, vReg, mask);
            }
        }
    }

    // 固化值搬出：valBuf 内容循环 DataCopyPad 到目标 GM（末段按 tailLen 截断）
    __aicore__ inline void CopyOutFixedValue(GlobalTensor<T>& dstGm)
    {
        LocalTensor<T> valLocal = valBuf.Get<T>();
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t curLen = (i == loopCount - 1) ? tailLen : cPerLoop;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(dstGm[i * cPerLoop], valLocal, copyParams);
        }
    }

    // 透传：每片段 MTE2 段装载 passBuf → MTE3 段搬出到目标 GM，同 id 链式同时保证
    // 片段内 MTE2→MTE3 的 RAW 与跨片段 MTE3→MTE2 的 WAR
    __aicore__ inline void CopyPassThrough(GlobalTensor<T>& srcGm, GlobalTensor<T>& dstGm, uint8_t mutexId)
    {
        LocalTensor<T> passLocal = passBuf.Get<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t curLen = (i == loopCount - 1) ? tailLen : cPerLoop;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;

            AscendC::Mutex::Lock<PIPE_MTE2>(mutexId);
            DataCopyPad(passLocal, srcGm[i * cPerLoop], copyParams, padParams);
            AscendC::Mutex::Unlock<PIPE_MTE2>(mutexId);

            AscendC::Mutex::Lock<PIPE_MTE3>(mutexId);
            DataCopyPad(dstGm[i * cPerLoop], passLocal, copyParams);
            AscendC::Mutex::Unlock<PIPE_MTE3>(mutexId);
        }
    }

    TPipe* pipe;
    GlobalTensor<T> runningMeanInGm;
    GlobalTensor<T> runningVarInGm;
    GlobalTensor<T> batchMeanGm;
    GlobalTensor<T> batchInvstdGm;
    GlobalTensor<T> runningMeanOutGm;
    GlobalTensor<T> runningVarOutGm;
    TBuf<QuePosition::VECCALC> valBuf;
    TBuf<QuePosition::VECCALC> passBuf;

    int64_t usedCoreNum = 0;
    int64_t cPerCore = 0;
    int64_t cPerTailCore = 0;
    int64_t tailCoreStartIndex = 0;
    int64_t cPerLoop = 0;
    int64_t cThisCore = 0;
    int64_t cOffset = 0;
    int64_t loopCount = 0;
    int64_t tailLen = 0;
};
} // namespace SyncBatchNormGatherStats

#endif // SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
