/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#ifndef __MULTILABEL_MARGIN_LOSS_H__
#define __MULTILABEL_MARGIN_LOSS_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"
#include <type_traits>

namespace NsMultilabelMarginLoss {
using namespace AscendC;

constexpr int32_t RED_NONE = 0;
constexpr int32_t RED_MEAN = 1;
constexpr int32_t RED_SUM = 2;

template <typename T>
class KernelMultilabelMarginLoss {
private:
    TPipe pipe;

    TQue<TPosition::VECIN, 1> inputQueue;
    TQue<TPosition::VECIN, 1> targetQueue;
    TQue<TPosition::VECIN, 1> partialsInQueue;
    TQue<TPosition::VECOUT, 1> isTargetOutQueue;
    TQue<TPosition::VECOUT, 1> workspaceOutQueue;
    TQue<TPosition::VECOUT, 1> outputQueue;

    TBuf<TPosition::VECCALC> xRowBuf;
    TBuf<TPosition::VECCALC> isPosBuf;
    TBuf<TPosition::VECCALC> negMaskBuf;
    TBuf<TPosition::VECCALC> diffBuf;
    TBuf<TPosition::VECCALC> clippedBuf;
    TBuf<TPosition::VECCALC> maskedBuf;
    TBuf<TPosition::VECCALC> reduceBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> outCastBuf;

    GlobalTensor<T> inputGm;
    GlobalTensor<int32_t> targetGm;
    GlobalTensor<T> outputGm;
    GlobalTensor<int32_t> isTargetGm;
    GlobalTensor<float> workspaceGm;

    uint32_t N;
    uint32_t C;
    uint32_t basePerCore;
    uint32_t pivot;
    uint32_t usedCoreNum;
    int32_t reduction;
    uint32_t myRows;
    uint32_t myStartRow;
    uint32_t programId;

public:
    __aicore__ inline KernelMultilabelMarginLoss() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR y, GM_ADDR isTarget, GM_ADDR workspace,
                                const MultilabelMarginLossTilingData* tilingData)
    {
        this->N = tilingData->N;
        this->C = tilingData->C;
        this->basePerCore = tilingData->basePerCore;
        this->pivot = tilingData->pivot;
        this->usedCoreNum = tilingData->usedCoreNum;
        this->reduction = tilingData->reduction;
        this->programId = static_cast<uint32_t>(GetBlockIdx());

        this->myRows = basePerCore + (this->programId < pivot ? 1u : 0u);
        this->myStartRow = this->programId * basePerCore + (this->programId < pivot ? this->programId : pivot);

        InitGlobalBuffers(input, target, y, isTarget, workspace);
        InitLocalBuffers();
    }

    __aicore__ inline void Process()
    {
        if (this->reduction == RED_NONE) {
            for (uint32_t r = 0; r < this->myRows; r++) {
                uint32_t row = this->myStartRow + r;
                float rowLoss = ProcessRow(row);
                WriteRowLoss(row, rowLoss);
            }
            return;
        }

        float coreSum = 0.0f;
        for (uint32_t r = 0; r < this->myRows; r++) {
            uint32_t row = this->myStartRow + r;
            float rowLoss = ProcessRow(row);
            coreSum += rowLoss;
        }
        WritePartial(coreSum);

        SyncAll();

        if (this->programId == 0) {
            FinalReduce();
        }
    }

private:
    // Per-row byte size: max of 32B-aligned pad length and 16-element-aligned cast length.
    template <typename U>
    __aicore__ inline uint32_t RowBytes()
    {
        uint32_t padBytes = ((C * sizeof(U) + 31u) / 32u) * 32u;
        uint32_t castBytes = ((C + 15u) / 16u) * 16u * sizeof(U);
        return (padBytes > castBytes) ? padBytes : castBytes;
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR input, GM_ADDR target, GM_ADDR y, GM_ADDR isTarget,
                                             GM_ADDR workspace)
    {
        uint64_t outputElems = (reduction == RED_NONE) ? static_cast<uint64_t>(N) : 1ULL;
        uint64_t nc = static_cast<uint64_t>(N) * static_cast<uint64_t>(C);
        inputGm.SetGlobalBuffer((__gm__ T*)input, nc);
        targetGm.SetGlobalBuffer((__gm__ int32_t*)target, nc);
        outputGm.SetGlobalBuffer((__gm__ T*)y, outputElems);
        isTargetGm.SetGlobalBuffer((__gm__ int32_t*)isTarget, nc);
        workspaceGm.SetGlobalBuffer((__gm__ float*)workspace, usedCoreNum);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        uint32_t inputRowBytes = RowBytes<T>();
        uint32_t intRowBytes = RowBytes<int32_t>();
        uint32_t fRowBytes = RowBytes<float>();

        uint32_t partialsBytes = ((usedCoreNum * sizeof(float) + 31u) / 32u) * 32u;
        if (partialsBytes < 32u)
            partialsBytes = 32u;
        uint32_t scalarBytes = 32u;

        pipe.InitBuffer(inputQueue, 1, inputRowBytes);
        pipe.InitBuffer(targetQueue, 1, intRowBytes);
        pipe.InitBuffer(partialsInQueue, 1, partialsBytes);
        pipe.InitBuffer(isTargetOutQueue, 1, intRowBytes);
        pipe.InitBuffer(workspaceOutQueue, 1, scalarBytes);
        pipe.InitBuffer(outputQueue, 1, scalarBytes);

        pipe.InitBuffer(xRowBuf, fRowBytes);
        pipe.InitBuffer(isPosBuf, fRowBytes);
        pipe.InitBuffer(negMaskBuf, fRowBytes);
        pipe.InitBuffer(diffBuf, fRowBytes);
        pipe.InitBuffer(clippedBuf, fRowBytes);
        pipe.InitBuffer(maskedBuf, fRowBytes);
        pipe.InitBuffer(reduceBuf, fRowBytes);
        pipe.InitBuffer(workBuf, fRowBytes);
        pipe.InitBuffer(outCastBuf, scalarBytes);
    }

    __aicore__ inline void CastInputToFloat(LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t cnt)
    {
        if constexpr (std::is_same<T, float>::value) {
            uint32_t cnt8 = ((cnt + 7u) / 8u) * 8u;
            DataCopy(dst, src, cnt8);
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, cnt);
        }
    }

    __aicore__ inline void StoreScalarAsInput(LocalTensor<T>& outLocal, float value)
    {
        if constexpr (std::is_same<T, float>::value) {
            outLocal.SetValue(0, value);
        } else {
            LocalTensor<float> stage = outCastBuf.Get<float>();
            stage.SetValue(0, value);
            PipeBarrier<HardEvent::S_V>();
            if constexpr (std::is_same<T, bfloat16_t>::value) {
                Cast(outLocal, stage, RoundMode::CAST_RINT, 1);
            } else {
                Cast(outLocal, stage, RoundMode::CAST_NONE, 1);
            }
            PipeBarrier<HardEvent::V_S>();
        }
    }

    // Single-event pipe barrier (e.g. HardEvent::V_S) to order scalar/vector accesses.
    template <HardEvent evt>
    __aicore__ inline void PipeBarrier()
    {
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
        SetFlag<evt>(ev);
        WaitFlag<evt>(ev);
    }

    // Copy one row of input and target from GM into local tensors (already DeQue'd).
    __aicore__ inline void CopyInRow(uint32_t row, uint32_t cnt, LocalTensor<T>& xRowIn, LocalTensor<int32_t>& tgtIn)
    {
        LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
        LocalTensor<int32_t> targetLocal = targetQueue.AllocTensor<int32_t>();

        uint64_t rowOff = static_cast<uint64_t>(row) * static_cast<uint64_t>(cnt);

        // Explicit cast: cnt * sizeof(...) is unsigned long; cast to uint32_t avoids the
        // brace-init narrowing (-Wc++11-narrowing) on DataCopyExtParams.blockLen.
        DataCopyExtParams cpInExt{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padInExt{false, 0, 0, 0};
        DataCopyPad(inputLocal, inputGm[rowOff], cpInExt, padInExt);

        DataCopyExtParams cpTgtExt{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padTgtExt{false, 0, 0, 0};
        DataCopyPad(targetLocal, targetGm[rowOff], cpTgtExt, padTgtExt);

        inputQueue.EnQue(inputLocal);
        targetQueue.EnQue(targetLocal);
        xRowIn = inputQueue.DeQue<T>();
        tgtIn = targetQueue.DeQue<int32_t>();
    }

    // Build is_pos / neg_mask from the target row and copy out the is_target row to GM.
    __aicore__ inline void BuildMasks(uint32_t row, uint32_t cnt, LocalTensor<int32_t>& tgtIn,
                                      LocalTensor<float>& isPos, LocalTensor<float>& negMask)
    {
        Duplicate(isPos, 0.0f, cnt);
        LocalTensor<int32_t> isTargetLocal = isTargetOutQueue.AllocTensor<int32_t>();
        Duplicate(isTargetLocal, static_cast<int32_t>(0), cnt);

        // V->S: scalar GetValue/SetValue below depends on Duplicate to isPos.
        PipeBarrier<HardEvent::V_S>();

        // Walk target with -1 sentinel break (PyTorch MultiLabelMarginLoss semantics).
        // tt is the class index; guard against out-of-range labels before using it as offset.
        for (uint32_t t = 0; t < cnt; t++) {
            int32_t tt = tgtIn.GetValue(t);
            if (tt == -1)
                break;
            if (tt < 0 || static_cast<uint32_t>(tt) >= cnt)
                continue;
            isPos.SetValue(static_cast<uint32_t>(tt), 1.0f);
            isTargetLocal.SetValue(static_cast<uint32_t>(tt), static_cast<int32_t>(1));
        }

        // CopyOut is_target row to GM (every reduction mode).
        isTargetOutQueue.EnQue(isTargetLocal);
        LocalTensor<int32_t> isTargetDeq = isTargetOutQueue.DeQue<int32_t>();
        uint64_t rowOff = static_cast<uint64_t>(row) * static_cast<uint64_t>(cnt);
        DataCopyExtParams cpIsTgt{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(isTargetGm[rowOff], isTargetDeq, cpIsTgt);
        isTargetOutQueue.FreeTensor(isTargetDeq);

        // S->V: vector ops below must observe scalar SetValue writes to isPos.
        PipeBarrier<HardEvent::S_V>();

        // neg_mask = 1 - is_pos
        Duplicate(negMask, 1.0f, cnt);
        Sub(negMask, negMask, isPos, cnt);

        // V->S: GetValue on isPos / xRow below depends on prior V writes.
        PipeBarrier<HardEvent::V_S>();
    }

    // Sum over each valid target label position t: sum_k neg_mask[k] * max(0, 1 - xRow[label] + xRow[k]).
    // Iterating target positions (not the dedup'd is_pos set) makes duplicated labels accumulate
    // repeatedly, matching PyTorch MultiLabelMarginLoss.
    __aicore__ inline float AccumulateRowLoss(uint32_t cnt, LocalTensor<float>& xRow, LocalTensor<int32_t>& tgtIn,
                                              LocalTensor<float>& negMask)
    {
        LocalTensor<float> diff = diffBuf.Get<float>();
        LocalTensor<float> clipped = clippedBuf.Get<float>();
        LocalTensor<float> masked = maskedBuf.Get<float>();
        LocalTensor<float> reduceTmp = reduceBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();

        // Walk target positions with -1 sentinel break; guard out-of-range labels.
        float rowLoss = 0.0f;
        for (uint32_t t = 0; t < cnt; t++) {
            int32_t tt = tgtIn.GetValue(t);
            if (tt == -1)
                break;
            if (tt < 0 || static_cast<uint32_t>(tt) >= cnt)
                continue;
            float xj = xRow.GetValue(static_cast<uint32_t>(tt));

            Duplicate(diff, 1.0f - xj, cnt); // diff[k] = (1 - xj) + xRow[k]
            Add(diff, diff, xRow, cnt);
            Maxs(clipped, diff, 0.0f, cnt);     // clipped = max(diff, 0)
            Mul(masked, clipped, negMask, cnt); // masked = clipped * neg_mask
            ReduceSum<float>(reduceTmp, masked, work, cnt);

            // V->S: scalar read of reduceTmp[0] after ReduceSum's V write.
            PipeBarrier<HardEvent::V_S>();
            rowLoss += reduceTmp.GetValue(0);
        }
        return rowLoss;
    }

    __aicore__ inline float ProcessRow(uint32_t row)
    {
        const uint32_t cnt = this->C;

        LocalTensor<T> xRowIn;
        LocalTensor<int32_t> tgtIn;
        CopyInRow(row, cnt, xRowIn, tgtIn);

        LocalTensor<float> xRow = xRowBuf.Get<float>();
        LocalTensor<float> isPos = isPosBuf.Get<float>();
        LocalTensor<float> negMask = negMaskBuf.Get<float>();

        CastInputToFloat(xRow, xRowIn, cnt);
        BuildMasks(row, cnt, tgtIn, isPos, negMask);

        float rowLoss = AccumulateRowLoss(cnt, xRow, tgtIn, negMask);
        rowLoss = (this->C == 0u) ? 0.0f : (rowLoss / static_cast<float>(static_cast<int32_t>(this->C)));

        inputQueue.FreeTensor(xRowIn);
        targetQueue.FreeTensor(tgtIn);
        return rowLoss;
    }

    __aicore__ inline void WriteRowLoss(uint32_t row, float rowLoss)
    {
        LocalTensor<T> outLocal = outputQueue.AllocTensor<T>();
        StoreScalarAsInput(outLocal, rowLoss);
        outputQueue.EnQue(outLocal);
        LocalTensor<T> outDeq = outputQueue.DeQue<T>();
        DataCopyExtParams cpOut{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm[row], outDeq, cpOut);
        outputQueue.FreeTensor(outDeq);
    }

    __aicore__ inline void WritePartial(float coreSum)
    {
        LocalTensor<float> outLocal = workspaceOutQueue.AllocTensor<float>();
        outLocal.SetValue(0, coreSum);
        workspaceOutQueue.EnQue(outLocal);
        LocalTensor<float> outDeq = workspaceOutQueue.DeQue<float>();
        DataCopyExtParams cpWs{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(workspaceGm[this->programId], outDeq, cpWs);
        workspaceOutQueue.FreeTensor(outDeq);
    }

    __aicore__ inline void FinalReduce()
    {
        LocalTensor<float> partials = partialsInQueue.AllocTensor<float>();
        uint32_t partialBlockLen = this->usedCoreNum * sizeof(float);
        DataCopyExtParams cpPart{1, partialBlockLen, 0, 0, 0};
        DataCopyPadExtParams<float> padPart{false, 0, 0, 0};
        DataCopyPad(partials, workspaceGm[0], cpPart, padPart);
        partialsInQueue.EnQue(partials);
        LocalTensor<float> partialsDeq = partialsInQueue.DeQue<float>();

        LocalTensor<float> reduceTmp = reduceBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        ReduceSum<float>(reduceTmp, partialsDeq, work, this->usedCoreNum);

        PipeBarrier<HardEvent::V_S>();
        float total = reduceTmp.GetValue(0);

        float finalVal;
        if (this->reduction == RED_MEAN) {
            finalVal = (this->N == 0u) ? 0.0f : (total / static_cast<float>(static_cast<int32_t>(this->N)));
        } else {
            finalVal = total;
        }

        partialsInQueue.FreeTensor(partialsDeq);

        LocalTensor<T> outLocal = outputQueue.AllocTensor<T>();
        StoreScalarAsInput(outLocal, finalVal);
        outputQueue.EnQue(outLocal);
        LocalTensor<T> outDeq = outputQueue.DeQue<T>();
        DataCopyExtParams cpOut{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm[0], outDeq, cpOut);
        outputQueue.FreeTensor(outDeq);
    }
};

} // namespace NsMultilabelMarginLoss
#endif
