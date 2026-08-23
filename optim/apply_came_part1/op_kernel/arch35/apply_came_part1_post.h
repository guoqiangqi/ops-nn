/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file apply_came_part1_post.h
 * \brief
 */
#ifndef APPLY_CAME_PART1_POST
#define APPLY_CAME_PART1_POST

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_came_part1_common.h"

namespace ApplyCamePart1 {

using namespace AscendC;

template <typename T>
class ApplyCamePart1Post {
public:
    __aicore__ inline ApplyCamePart1Post(){};
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR eps, GM_ADDR sum_grad_r, GM_ADDR sum_grad_c, GM_ADDR sum_grad_rc,
                                GM_ADDR workspace, const ApplyCamePart1TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const ApplyCamePart1TilingData* tilingData);
    __aicore__ inline void Pre_Core_Compute(uint64_t gmOffsets, uint64_t cal_m, uint64_t base_m);
    __aicore__ inline void ReduceWorkspaceRPartial(LocalTensor<float> inputLocal, int64_t base, int64_t partialRows);
    __aicore__ inline void ReduceWorkspaceR();
    __aicore__ inline void ReduceWorkspaceRCPair(LocalTensor<float> high, LocalTensor<float> highRight,
                                                 LocalTensor<float> low, LocalTensor<float> lowRight,
                                                 LocalTensor<float> sumTmp, LocalTensor<float> recoveredTmp,
                                                 uint64_t leftOffset, uint64_t rightOffset, uint64_t copyCount);
    __aicore__ inline void ReduceWorkspaceRC();
    __aicore__ inline void ReduceAdd(LocalTensor<float> accuUb, int64_t n, int64_t m);

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> inputBuf_;

    GlobalTensor<float> gmGrad_;
    GlobalTensor<float> gmEps_;
    GlobalTensor<float> gmSumGradR_;
    GlobalTensor<float> gmSumGradC_;
    GlobalTensor<float> gmSumGradRC_;

    GlobalTensor<float> workspaceSumGradR_;
    GlobalTensor<float> workspaceSumGradC_;
    GlobalTensor<float> workspaceSumGradRC_;
    GlobalTensor<float> workspaceSumGradRCLow_;

    // multi-core sync
    GlobalTensor<int32_t> syncGlobal_;
    GM_ADDR workspaceAddr_;

    // tiling params
    int64_t N{0};
    int64_t M{0};

    int64_t nLoopNormCore_{0};
    int64_t nLoopTailCore_{0};

    int64_t nNormalCoreNum_{0};
    int64_t nTailCoreNum_{0};

    int64_t mNormalCoreNum_{0};
    int64_t mTailCoreNum_{0};

    int64_t totalCoreNum_{0};
    int64_t usedCoreNum_{0};

    int64_t nCoreNum_{0};
    int64_t mCoreNum_{0};
    int64_t mLoopNumCore_{0};

    int64_t ubInputSize_{0};
    int64_t ubOutputSize_{0};

    int64_t inputIdx_{0};
    int64_t inputNum_{0};

    int64_t workspace_{0};
    bool IsContainsTailN{false};
    bool IsContainsTailM{false};

    const int64_t ONCE_HANDLE_NUM64{64};
    const int64_t ONCE_HANDLE_NUM512{512};
    const int64_t ONCE_ONE_SIZE8{8};
    const int64_t ONCE_ALGN_NUM{32 / sizeof(float)};
    const int64_t MAX_BOUND_VAL{65535};

    constexpr static uint32_t SYNC_GLOBAL_WORKSPACE_SIZE = 16 * 1024;
};

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::ParseTilingData(const ApplyCamePart1TilingData* tilingData)
{
    // 总维度[N, M]
    N = tilingData->N;
    M = tilingData->M;

    // 单核矩阵维度 [nNormalCoreNum_, nTailCoreNum_]
    nNormalCoreNum_ = tilingData->nNormalCoreNum;
    nTailCoreNum_ = tilingData->nTailCoreNum;

    // 单核矩阵维度 [mNormalCoreNum_, mTailCoreNum_]
    mNormalCoreNum_ = tilingData->mNormalCoreNum;
    mTailCoreNum_ = tilingData->mTailCoreNum;

    // 循环次数
    nLoopNormCore_ = tilingData->nLoopNormCore;
    nLoopTailCore_ = tilingData->nLoopTailCore;
    mLoopNumCore_ = tilingData->mLoopNumCore;

    // 使用核数 && 总核数 [totalCoreNum_, usedCoreNum_]
    totalCoreNum_ = tilingData->totalCoreNum;
    usedCoreNum_ = tilingData->usedCoreNum;

    // 行列方向的核 [nCoreNum_, mCoreNum_]
    nCoreNum_ = tilingData->nCoreNum;
    mCoreNum_ = tilingData->mCoreNum;

    // 分配的UB
    ubInputSize_ = tilingData->ubInputSize;
    ubOutputSize_ = tilingData->ubOutputSize;

    inputNum_ = tilingData->inputNum;
    workspace_ = tilingData->userWorkspaceSize;
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::Init(GM_ADDR grad, GM_ADDR eps, GM_ADDR sum_grad_r, GM_ADDR sum_grad_c,
                                                   GM_ADDR sum_grad_rc, GM_ADDR workspace,
                                                   const ApplyCamePart1TilingData* tilingData)
{
    // 初始化tiling
    ParseTilingData(tilingData);

    // gmInput分核 && 输入偏移初始化
    gmSumGradR_.SetGlobalBuffer((__gm__ float*)sum_grad_r);
    gmSumGradC_.SetGlobalBuffer((__gm__ float*)sum_grad_c);
    gmSumGradRC_.SetGlobalBuffer((__gm__ float*)sum_grad_rc);

    // workspace地址
    int64_t syncOffsets = SYNC_GLOBAL_WORKSPACE_SIZE / sizeof(int32_t);
    int64_t workspaceOffsets = 0;
    workspaceSumGradRC_.SetGlobalBuffer((__gm__ float*)workspace + workspaceOffsets);
    int64_t nLoopCount = (usedCoreNum_ / mCoreNum_ - 1) * nLoopNormCore_ + nLoopTailCore_;
    constexpr int64_t kScalarSlotSize = 8;
    int64_t rcPartialCount = nLoopCount * mCoreNum_ * mLoopNumCore_;
    int64_t rPartialCount = nLoopCount * mCoreNum_;
    int64_t rcOffsets = (rcPartialCount * kScalarSlotSize + 128 - 1) / 128 * 128;
    workspaceOffsets = workspaceOffsets + rcOffsets;
    workspaceSumGradRCLow_.SetGlobalBuffer((__gm__ float*)workspace + workspaceOffsets);
    workspaceOffsets = workspaceOffsets + rcOffsets;
    int32_t rOffsets = (rPartialCount * ONCE_HANDLE_NUM64 + 128 - 1) / 128 * 128;
    workspaceSumGradR_.SetGlobalBuffer((__gm__ float*)workspace + workspaceOffsets);
    workspaceOffsets = workspaceOffsets + rOffsets;
    workspaceSumGradC_.SetGlobalBuffer((__gm__ float*)workspace + workspaceOffsets);

    // buffer申请初始化
    pipe.InitBuffer(inputBuf_, ONCE_HANDLE_NUM512 * ONCE_HANDLE_NUM64 * sizeof(float));
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::Process()
{
    SyncAll();
    if (GetBlockIdx() == 0) {
        ReduceWorkspaceR();
        uint64_t core_loop = (mLoopNumCore_ + ONCE_HANDLE_NUM512 - 1) / ONCE_HANDLE_NUM512;
        uint64_t pre_core_m = (mLoopNumCore_ + core_loop - 1) / core_loop * ONCE_HANDLE_NUM64;
        uint64_t last_core_m = (mLoopNumCore_ - pre_core_m * (core_loop - 1) / ONCE_HANDLE_NUM64) * ONCE_HANDLE_NUM64;
        uint64_t gmOffsets = 0;
        uint64_t base_m = 0;

        for (int64_t core_loop_idx = 0; core_loop_idx < core_loop - 1; core_loop_idx++) {
            gmOffsets = core_loop_idx * pre_core_m;
            Pre_Core_Compute(gmOffsets, pre_core_m, pre_core_m);
        }
        gmOffsets = (core_loop - 1) * pre_core_m;
        base_m = M - pre_core_m * (core_loop - 1);
        Pre_Core_Compute(gmOffsets, last_core_m, base_m);
    }
    SyncAll();
    if (GetBlockIdx() == 0) {
        ReduceWorkspaceRC();
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::ReduceWorkspaceRPartial(LocalTensor<float> inputLocal, int64_t base,
                                                                      int64_t partialRows)
{
    constexpr int64_t rowWidth = 64;
    constexpr int64_t maxRowsPerCopy = 256;
    int64_t activeRows = partialRows;
    while (activeRows > 1) {
        const int64_t rightRows = (activeRows + 1) / 2;
        const int64_t pairRows = activeRows - rightRows;
        for (int64_t offset = 0; offset < pairRows; offset += maxRowsPerCopy) {
            const int64_t copyRows = (pairRows - offset < maxRowsPerCopy) ? pairRows - offset : maxRowsPerCopy;
            DataCopy(inputLocal, workspaceSumGradR_[base + offset * rowWidth], copyRows * rowWidth);
            DataCopy(inputLocal[copyRows * rowWidth], workspaceSumGradR_[base + (rightRows + offset) * rowWidth],
                     copyRows * rowWidth);
            PipeBarrier<PIPE_ALL>();
            Add(inputLocal, inputLocal[copyRows * rowWidth], inputLocal, copyRows * rowWidth);
            PipeBarrier<PIPE_ALL>();
            DataCopy(workspaceSumGradR_[base + offset * rowWidth], inputLocal, copyRows * rowWidth);
        }
        if ((activeRows & 1) != 0) {
            const int64_t oddIndex = rightRows - 1;
            DataCopy(inputLocal, workspaceSumGradR_[base + oddIndex * rowWidth], rowWidth);
            PipeBarrier<PIPE_ALL>();
            DataCopy(workspaceSumGradR_[base + pairRows * rowWidth], inputLocal, rowWidth);
        }
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        activeRows = rightRows;
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::ReduceWorkspaceR()
{
    LocalTensor<float> inputLocal = inputBuf_.Get<float>(ONCE_HANDLE_NUM512 * ONCE_HANDLE_NUM64);
    constexpr int64_t rowWidth = 64;
    const int64_t partialRows = mCoreNum_;

    for (int64_t nCoreIdx = 0; nCoreIdx < nCoreNum_; ++nCoreIdx) {
        const int64_t loopCount = (nCoreIdx == nCoreNum_ - 1) ? nLoopTailCore_ : nLoopNormCore_;
        const int64_t rowsInCore = (nCoreIdx == nCoreNum_ - 1) ? nTailCoreNum_ : nNormalCoreNum_;
        for (int64_t nLoopIdx = 0; nLoopIdx < loopCount; ++nLoopIdx) {
            const int64_t base = (nCoreIdx * nLoopNormCore_ + nLoopIdx) * partialRows * rowWidth;
            ReduceWorkspaceRPartial(inputLocal, base, partialRows);
            const int64_t rowOffset = nCoreIdx * nNormalCoreNum_ + nLoopIdx * rowWidth;
            const int64_t rowCount = (rowsInCore - nLoopIdx * rowWidth < rowWidth) ? rowsInCore - nLoopIdx * rowWidth :
                                                                                     rowWidth;
            DataCopy(inputLocal, workspaceSumGradR_[base], rowWidth);
            PipeBarrier<PIPE_ALL>();
            if (rowCount < ONCE_ONE_SIZE8) {
                event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                SetFlag<HardEvent::V_S>(eventIdVToS);
                WaitFlag<HardEvent::V_S>(eventIdVToS);
                for (int64_t i = 0; i < rowCount; ++i) {
                    gmSumGradR_.SetValue(rowOffset + i, inputLocal.GetValue(i));
                }
            } else {
                DataCopyPad(gmSumGradR_[rowOffset], inputLocal,
                            {1, static_cast<uint32_t>(rowCount * sizeof(float)), 0, 0, 0});
            }
        }
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::ReduceWorkspaceRCPair(
    LocalTensor<float> high, LocalTensor<float> highRight, LocalTensor<float> low, LocalTensor<float> lowRight,
    LocalTensor<float> sumTmp, LocalTensor<float> recoveredTmp, uint64_t leftOffset, uint64_t rightOffset,
    uint64_t copyCount)
{
    constexpr uint64_t kScalarSlotSize = 8;
    const uint64_t copyElements = copyCount * kScalarSlotSize;
    DataCopy(high, workspaceSumGradRC_[leftOffset * kScalarSlotSize], copyElements);
    DataCopy(highRight, workspaceSumGradRC_[rightOffset * kScalarSlotSize], copyElements);
    DataCopy(low, workspaceSumGradRCLow_[leftOffset * kScalarSlotSize], copyElements);
    DataCopy(lowRight, workspaceSumGradRCLow_[rightOffset * kScalarSlotSize], copyElements);
    PipeBarrier<PIPE_ALL>();

    Add(sumTmp, high, highRight, copyElements);
    PipeBarrier<PIPE_V>();
    Sub(recoveredTmp, sumTmp, high, copyElements);
    PipeBarrier<PIPE_V>();
    Sub(highRight, highRight, recoveredTmp, copyElements);
    Sub(recoveredTmp, sumTmp, recoveredTmp, copyElements);
    PipeBarrier<PIPE_V>();
    Sub(high, high, recoveredTmp, copyElements);
    PipeBarrier<PIPE_V>();
    Add(high, high, highRight, copyElements);
    Add(low, low, lowRight, copyElements);
    PipeBarrier<PIPE_V>();
    Add(low, low, high, copyElements);
    Adds(high, sumTmp, static_cast<float>(0), copyElements);
    PipeBarrier<PIPE_ALL>();

    DataCopy(workspaceSumGradRC_[leftOffset * kScalarSlotSize], high, copyElements);
    DataCopy(workspaceSumGradRCLow_[leftOffset * kScalarSlotSize], low, copyElements);
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::ReduceWorkspaceRC()
{
    LocalTensor<float> inputLocal = inputBuf_.Get<float>(ONCE_HANDLE_NUM512 * ONCE_HANDLE_NUM64);
    constexpr uint64_t kScalarSlotSize = 8;
    constexpr uint64_t kMaxPairCount = 512;
    constexpr uint64_t kMaxPairElements = kMaxPairCount * kScalarSlotSize;
    LocalTensor<float> high = inputLocal;
    LocalTensor<float> highRight = inputLocal[kMaxPairElements];
    LocalTensor<float> low = inputLocal[2 * kMaxPairElements];
    LocalTensor<float> lowRight = inputLocal[3 * kMaxPairElements];
    LocalTensor<float> sumTmp = inputLocal[4 * kMaxPairElements];
    LocalTensor<float> recoveredTmp = inputLocal[5 * kMaxPairElements];
    const uint64_t nLoopCount = (usedCoreNum_ / mCoreNum_ - 1) * nLoopNormCore_ + nLoopTailCore_;
    uint64_t activeCount = nLoopCount * mCoreNum_ * mLoopNumCore_;

    while (activeCount > 1) {
        const uint64_t rightCount = (activeCount + 1) / 2;
        const uint64_t pairCount = activeCount - rightCount;
        for (uint64_t offset = 0; offset < pairCount; offset += kMaxPairCount) {
            const uint64_t copyCount = (pairCount - offset < kMaxPairCount) ? pairCount - offset : kMaxPairCount;
            ReduceWorkspaceRCPair(high, highRight, low, lowRight, sumTmp, recoveredTmp, offset, rightCount + offset,
                                  copyCount);
        }
        activeCount = rightCount;
    }

    DataCopy(high, workspaceSumGradRC_, kScalarSlotSize);
    DataCopy(low, workspaceSumGradRCLow_, kScalarSlotSize);
    PipeBarrier<PIPE_ALL>();
    Add(high, high, low, kScalarSlotSize);
    PipeBarrier<PIPE_ALL>();
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
    DataCopyPad(gmSumGradRC_, high, {1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
}

__aicore__ inline void CopyOutApplyCamePart1C(GlobalTensor<float>& output, LocalTensor<float> input, uint64_t offset,
                                              uint64_t count)
{
    constexpr uint64_t kVectorWidth = 8;
    const uint64_t vectorCount = count / kVectorWidth * kVectorWidth;
    if (vectorCount > 0) {
        DataCopyPad(output[offset], input, {1, static_cast<uint32_t>(vectorCount * sizeof(float)), 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
    if (vectorCount < count) {
        event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        for (uint64_t i = vectorCount; i < count; ++i) {
            output.SetValue(offset + i, input.GetValue(i));
        }
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::Pre_Core_Compute(uint64_t gmOffsets, uint64_t cal_m, uint64_t base_m)
{
    uint64_t total_n = (nCoreNum_ - 1) * nLoopNormCore_ + nLoopTailCore_;
    uint64_t pre_loop_n = 1;
    while (pre_loop_n < total_n) {
        pre_loop_n = pre_loop_n << 1;
        if (pre_loop_n * cal_m > ONCE_HANDLE_NUM512 * ONCE_HANDLE_NUM64) {
            pre_loop_n = pre_loop_n >> 1;
            break;
        }
        if (pre_loop_n >= total_n) {
            break;
        }
    }
    uint64_t loop_time = (total_n + pre_loop_n - 1) / pre_loop_n;
    uint64_t last_loop_n = total_n - (loop_time - 1) * pre_loop_n;
    LocalTensor<float> inputLocal = inputBuf_.Get<float>(ONCE_HANDLE_NUM512 * ONCE_HANDLE_NUM64);
    PipeBarrier<PIPE_ALL>();

    for (int64_t i = 0; i < loop_time - 1; i++) {
        DataCopy(inputLocal, workspaceSumGradC_[gmOffsets + i * pre_loop_n * mLoopNumCore_ * ONCE_HANDLE_NUM64],
                 pre_loop_n * cal_m);
        PipeBarrier<PIPE_ALL>();
        ReduceAdd(inputLocal, pre_loop_n, cal_m);
        CopyOutApplyCamePart1C(gmSumGradC_, inputLocal, gmOffsets, base_m);
    }

    constexpr float scalarValue = 0;
    Duplicate(inputLocal, scalarValue, pre_loop_n * cal_m);
    PipeBarrier<PIPE_ALL>();
    DataCopy(inputLocal,
             workspaceSumGradC_[gmOffsets + (loop_time - 1) * pre_loop_n * mLoopNumCore_ * ONCE_HANDLE_NUM64],
             last_loop_n * cal_m);
    PipeBarrier<PIPE_ALL>();
    ReduceAdd(inputLocal, pre_loop_n, cal_m);
    CopyOutApplyCamePart1C(gmSumGradC_, inputLocal, gmOffsets, base_m);
}

template <typename T>
__aicore__ inline void ApplyCamePart1Post<T>::ReduceAdd(LocalTensor<float> accuUb, int64_t n, int64_t m)
{
    BinaryReduceRowsApplyCamePart1(accuUb, n, m);
}

} // namespace ApplyCamePart1
#endif // APPLY_CAME_PART1_POST
