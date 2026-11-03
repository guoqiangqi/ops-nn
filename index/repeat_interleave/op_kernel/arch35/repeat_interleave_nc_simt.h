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
 * \file repeat_interleave_nc_simt.h
 * \brief RepeatInterleave 非连续输入 kernel: SIMT 直读(碎段视图) + 写回。
 *
 * 适用场景: 视图最内连续段过短(不足以走 NDDMA, 见 tiling_nc 的 NC_SIMT_MAX_RUN_BYTES),
 * 由 SIMT 线程按 stride 寻址直接 gather GM, 规避 NDDMA 逐元素事务开销与物化全量拷贝。
 *
 * 流程(单 kernel 两阶段, 参照 4xxx 路径先例):
 *   core0: repeats -> 标量 exclusive 前缀和 -> 写 GM workspace
 *   SyncAll
 *   各核: SIMT 线程 (row, j) 二维遍历, src = r*rowStride + tail 坐标寻址,
 *         每元素写 repeats[r] 份到 out(prefixSum[r]+t) 行。
 * tiling 复用 RepeatInterleaveTilingKernelDataNc, 前缀和区位于 userWs 起始处。
 */

#ifndef REPEAT_INTERLEAVE_NC_SIMT_H
#define REPEAT_INTERLEAVE_NC_SIMT_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace RepeatInterleave {
using namespace AscendC;

constexpr int64_t NC_SIMT_MAX_TAIL_DIM = 3;

template <typename T, typename U, typename AddrType>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND_REPEAT) inline void SimtRepeatSplitBatchNc(
    AddrType rowStart, AddrType rowEnd, AddrType rowElemCount, AddrType rowStride, AddrType tailDimNum,
    AddrType tailSize0, AddrType tailSize1, AddrType tailSize2, AddrType tailStride0, AddrType tailStride1,
    AddrType tailStride2, __gm__ T* xGm, __gm__ U* repeatsGm, __gm__ volatile T* yGm, __gm__ AddrType* prefixSumGm)
{
    // 尾轴尺寸约定: size0=最外 ... size2=最内(与 tilingData.tailDimSize 外->内一致)
    for (AddrType r = rowStart + threadIdx.y; r < rowEnd; r += blockDim.y) {
        AddrType rep = repeatsGm[r];
        AddrType outBase = prefixSumGm[r] * rowElemCount;
        for (AddrType j = threadIdx.x; j < rowElemCount; j += blockDim.x) {
            AddrType src = r * rowStride;
            AddrType rem = j;
            if (tailDimNum == 3) {
                AddrType a2 = rem % tailSize2;
                rem /= tailSize2;
                AddrType a1 = rem % tailSize1;
                rem /= tailSize1;
                src += rem * tailStride0 + a1 * tailStride1 + a2 * tailStride2;
            } else if (tailDimNum == 2) {
                AddrType a1 = rem % tailSize1;
                rem /= tailSize1;
                src += rem * tailStride0 + a1 * tailStride1;
            } else if (tailDimNum == 1) {
                src += rem * tailStride0;
            }
            T v = xGm[src];
            for (AddrType t = 0; t < rep; ++t) {
                yGm[outBase + t * rowElemCount + j] = v;
            }
        }
    }
}

template <typename T, typename U>
class RepeatInterleaveNcSimtImpl {
public:
    __aicore__ inline RepeatInterleaveNcSimtImpl(const RepeatInterleaveTilingKernelDataNc& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void Process();

private:
    __aicore__ inline void BuildPrefixSum();

    TPipe& pipe_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<int64_t> prefixGm_;
    TQue<QuePosition::VECIN, 1> repeatsQueue_;
    TBuf<QuePosition::VECCALC> scanBuf_;
    __gm__ int64_t* prefixSumGm_{nullptr};
    const RepeatInterleaveTilingKernelDataNc& tilingData_;
};

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcSimtImpl<T, U>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    // 前缀和区位于 userWs 起始(布局与 tiling GetWorkspaceSize 约定一致)
    prefixSumGm_ = (__gm__ int64_t*)GetUserWorkspace(workspace);
    prefixGm_.SetGlobalBuffer(prefixSumGm_);
    pipe_.InitBuffer(repeatsQueue_, 1, tilingData_.ubFactor * sizeof(U));
    pipe_.InitBuffer(scanBuf_, (tilingData_.rowCount + 1) * sizeof(int64_t));
}

// core0 独占: repeats -> exclusive 前缀和 -> GM workspace
// 标量重peats 已搬入 UB: MTE2_S 等待搬入, 标量扫描, S_V 释放给 MTE3 写出
template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcSimtImpl<T, U>::BuildPrefixSum()
{
    LocalTensor<U> repLocal = repeatsQueue_.AllocTensor<U>();
    DataCopyExtParams inParams = {1, static_cast<uint32_t>(tilingData_.rowCount * sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> padParams = {false, 0, 0, 0};
    DataCopyPad(repLocal, repeatsGm_[0], inParams, padParams);
    repeatsQueue_.EnQue(repLocal);
    repLocal = repeatsQueue_.DeQue<U>();

    event_t evtMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(evtMte2S);
    WaitFlag<HardEvent::MTE2_S>(evtMte2S);

    LocalTensor<int64_t> scanLocal = scanBuf_.Get<int64_t>();
    int64_t acc = 0;
    if (tilingData_.repeatScalarValue > -1) {
        for (int64_t i = 0; i < tilingData_.rowCount; ++i) {
            scanLocal.SetValue(i, acc);
            acc += tilingData_.repeatScalarValue;
        }
    } else {
        for (int64_t i = 0; i < tilingData_.rowCount; ++i) {
            scanLocal.SetValue(i, acc);
            acc += static_cast<int64_t>(repLocal.GetValue(i));
        }
    }
    scanLocal.SetValue(tilingData_.rowCount, acc);

    event_t evtSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(evtSV);
    WaitFlag<HardEvent::S_V>(evtSV);

    DataCopyExtParams outParams = {1, static_cast<uint32_t>((tilingData_.rowCount + 1) * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(prefixGm_[0], scanLocal, outParams);

    event_t evtMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(evtMte3);
    WaitFlag<HardEvent::MTE3_S>(evtMte3);

    repeatsQueue_.FreeTensor(repLocal);
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcSimtImpl<T, U>::Process()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= tilingData_.usedCoreNum) {
        return;
    }

    if (GetBlockIdx() == 0) {
        BuildPrefixSum();
    }
    SyncAll();

    // 行分配与 tiling ComputeCoreSplit 一致: 连续 rowsPerCore 行/核
    const int64_t rowStart = blockIdx * tilingData_.rowsPerCore;
    const int64_t rowEnd = min(rowStart + tilingData_.rowsPerCore, tilingData_.rowCount);
    if (rowStart >= rowEnd) {
        return;
    }

    uint32_t threadNumX = static_cast<uint32_t>(
        min(tilingData_.rowElemCount, static_cast<int64_t>(THREAD_NUM_LAUNCH_BOUND_REPEAT)));
    asc_vf_call<SimtRepeatSplitBatchNc<T, U, int64_t>>(
        dim3{threadNumX, 1, 1}, rowStart, rowEnd, tilingData_.rowElemCount, tilingData_.rowStride,
        tilingData_.tailDimNum, tilingData_.tailDimSize[0], tilingData_.tailDimSize[1], tilingData_.tailDimSize[2],
        tilingData_.tailDimStride[0], tilingData_.tailDimStride[1], tilingData_.tailDimStride[2],
        (__gm__ T*)(xGm_.GetPhyAddr()), (__gm__ U*)(repeatsGm_.GetPhyAddr()), (__gm__ volatile T*)(yGm_.GetPhyAddr()),
        prefixSumGm_);
}
} // namespace RepeatInterleave
#endif // REPEAT_INTERLEAVE_NC_SIMT_H
