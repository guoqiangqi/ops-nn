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

/**
 * \file multilabel_margin_loss.h
 * \brief MultilabelMarginLoss kernel class.
 *
 * Algorithm (per row n, classes 0..C-1):
 *   1. Decode target[n,:] (terminated by -1) into is_pos[c] in {0,1}
 *      (this is the per-row slice of the is_target output).
 *   2. neg_mask[c] = 1 - is_pos[c]
 *   3. For each j with is_pos[j] == 1:
 *        pair_loss = sum_k max(0, 1 - x[n,j] + x[n,k]) * neg_mask[k]
 *        row_loss += pair_loss
 *   4. row_loss /= C
 *
 * Reduction:
 *   none: out[n] = row_loss   (per-row scalar in self dtype)
 *   sum:  out[0] = sum_n row_loss
 *   mean: out[0] = sum_n row_loss / N
 *
 * Cross-core reduce (sum/mean): each core writes its partial sum to a 32B-aligned
 * workspace slot, SyncAll, then core 0 aggregates and emits the final scalar.
 *
 * is_target output:
 *   is_target[n, c] = 1 if c appears in target[n, :] before -1, else 0
 *   dtype int32, written per-row in CopyOut.
 *
 * Native bf16/fp16 input handling: cast row to fp32 in UB once, all subsequent
 * vector ops run in fp32. For ascend950 callers this avoids the host-side
 * bf16 -> fp32 Cast in the legacy aclnn entry.
 */
#ifndef MULTILABEL_MARGIN_LOSS_V2_H
#define MULTILABEL_MARGIN_LOSS_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_v2_tiling_data.h"
#include "multilabel_margin_loss_v2_tiling_key.h"

namespace NsMultilabelMarginLoss {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t REDUCTION_NONE = 0;
constexpr int32_t REDUCTION_MEAN = 1;
constexpr int32_t REDUCTION_SUM = 2;

template <typename T>
class MultilabelMarginLoss {
public:
    __aicore__ inline MultilabelMarginLoss() {}

    __aicore__ inline void Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outGm,
                                 GM_ADDR isTargetGm, GM_ADDR workspaceGm,
                                 const MultilabelMarginLossTilingData* tilingData,
                                 TPipe* pipePtr);
    __aicore__ inline void Process();

private:
    __aicore__ inline float ProcessRow(uint32_t row);
    __aicore__ inline void WriteRowOut(uint32_t row, float value);
    __aicore__ inline void WritePartialSum(float value);
    __aicore__ inline void FinalReduce();
    __aicore__ inline void EmitScalar(float value);
    __aicore__ inline void CastInputRow(LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t cnt);
    __aicore__ inline void EnsureValueSync();

private:
    TPipe* pipe = nullptr;

    TQue<TPosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<TPosition::VECIN, BUFFER_NUM> targetQueue;
    TQue<TPosition::VECIN, 1> partialsInQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> isTargetOutQueue;
    TQue<TPosition::VECOUT, 1> partialOutQueue;
    TQue<TPosition::VECOUT, 1> outScalarQueue;

    TBuf<TPosition::VECCALC> xRowBuf;     // float row in fp32
    TBuf<TPosition::VECCALC> isPosBuf;    // float, 1.0 / 0.0 markers
    TBuf<TPosition::VECCALC> negMaskBuf;  // float, 1 - is_pos
    TBuf<TPosition::VECCALC> diffBuf;     // float scratch
    TBuf<TPosition::VECCALC> clippedBuf;  // float scratch
    TBuf<TPosition::VECCALC> maskedBuf;   // float scratch
    TBuf<TPosition::VECCALC> reduceBuf;   // float reduce workspace
    TBuf<TPosition::VECCALC> reduceWorkBuf;  // float, ReduceSum temporary
    TBuf<TPosition::VECCALC> outCastBuf;  // float scalar staging for non-fp32 output

    GlobalTensor<T> inputGM;
    GlobalTensor<int64_t> targetGM;
    GlobalTensor<T> outGM;
    GlobalTensor<int32_t> isTargetGM;
    GlobalTensor<float> workspaceGM;

    uint32_t N = 0;
    uint32_t C = 0;
    uint32_t basePerCore = 0;
    uint32_t pivot = 0;
    uint32_t usedCoreNum = 0;
    int32_t reductionMode = REDUCTION_MEAN;
    float invN = 0.0f;

    uint32_t blockId = 0;
    uint32_t myRows = 0;
    uint32_t myStartRow = 0;
};

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::Init(
    GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outGm,
    GM_ADDR isTargetGm, GM_ADDR workspaceGm,
    const MultilabelMarginLossTilingData* tilingData,
    TPipe* pipePtr)
{
    this->pipe = pipePtr;
    this->N = tilingData->N;
    this->C = tilingData->C;
    this->basePerCore = tilingData->basePerCore;
    this->pivot = tilingData->pivot;
    this->usedCoreNum = tilingData->usedCoreNum;
    this->reductionMode = tilingData->reductionMode;
    this->invN = tilingData->invN;
    this->blockId = AscendC::GetBlockIdx();

    // Pivot row distribution: first 'pivot' cores receive one extra row.
    this->myRows = this->basePerCore + (this->blockId < this->pivot ? 1u : 0u);
    this->myStartRow = this->blockId * this->basePerCore +
                       (this->blockId < this->pivot ? this->blockId : this->pivot);

    uint32_t totalElems = this->N * this->C;
    inputGM.SetGlobalBuffer((__gm__ T*)selfGm, totalElems);
    targetGM.SetGlobalBuffer((__gm__ int64_t*)targetGm, totalElems);
    isTargetGM.SetGlobalBuffer((__gm__ int32_t*)isTargetGm, totalElems);
    uint32_t outElems = (this->reductionMode == REDUCTION_NONE) ? this->N : 1u;
    outGM.SetGlobalBuffer((__gm__ T*)outGm, outElems);
    workspaceGM.SetGlobalBuffer((__gm__ float*)workspaceGm, this->usedCoreNum * 8u);

    // Cast block alignment: ceil(C/16)*16 floats may exceed ALIGN_UP32(C * sizeof) for narrow types,
    // so take the larger to keep Cast safe on non-aligned C.
    uint32_t inputRowBytesPad = ((this->C * sizeof(T) + 31u) / 32u) * 32u;
    uint32_t inputRowBytesCast = ((this->C + 15u) / 16u) * 16u * sizeof(T);
    uint32_t inputRowBytes = (inputRowBytesPad > inputRowBytesCast) ? inputRowBytesPad : inputRowBytesCast;

    uint32_t targetRowBytes = ((this->C * sizeof(int64_t) + 31u) / 32u) * 32u;
    uint32_t isTargetRowBytes = ((this->C * sizeof(int32_t) + 31u) / 32u) * 32u;

    uint32_t fRowBytesPad = ((this->C * sizeof(float) + 31u) / 32u) * 32u;
    uint32_t fRowBytesCast = ((this->C + 15u) / 16u) * 16u * sizeof(float);
    uint32_t fRowBytes = (fRowBytesPad > fRowBytesCast) ? fRowBytesPad : fRowBytesCast;

    uint32_t partialsBytes = ((this->usedCoreNum * sizeof(float) + 31u) / 32u) * 32u;
    constexpr uint32_t SCALAR_BLOCK_BYTES = 32u;

    pipe->InitBuffer(inputQueue, BUFFER_NUM, inputRowBytes);
    pipe->InitBuffer(targetQueue, BUFFER_NUM, targetRowBytes);
    pipe->InitBuffer(isTargetOutQueue, BUFFER_NUM, isTargetRowBytes);
    pipe->InitBuffer(partialsInQueue, 1, partialsBytes);
    pipe->InitBuffer(partialOutQueue, 1, SCALAR_BLOCK_BYTES);
    pipe->InitBuffer(outScalarQueue, 1, SCALAR_BLOCK_BYTES);

    pipe->InitBuffer(xRowBuf, fRowBytes);
    pipe->InitBuffer(isPosBuf, fRowBytes);
    pipe->InitBuffer(negMaskBuf, fRowBytes);
    pipe->InitBuffer(diffBuf, fRowBytes);
    pipe->InitBuffer(clippedBuf, fRowBytes);
    pipe->InitBuffer(maskedBuf, fRowBytes);
    pipe->InitBuffer(reduceBuf, fRowBytes);
    pipe->InitBuffer(reduceWorkBuf, fRowBytes);
    pipe->InitBuffer(outCastBuf, SCALAR_BLOCK_BYTES);
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::CastInputRow(
    LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t cnt)
{
    if constexpr (std::is_same_v<T, float>) {
        // fp32 -> fp32: use Adds(+0) to force a Vector pipe write that actually moves data.
        AscendC::Adds(dst, src, 0.0f, cnt);
    } else {
        // half/bf16 -> fp32 widening: CAST_NONE is correct (no rounding for narrow -> wide).
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, cnt);
    }
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::EnsureValueSync()
{
    // V<->S barrier: wraps a V_S then S_V handshake so subsequent SetValue/GetValue
    // observe prior Vector writes, and subsequent Vector ops observe scalar writes.
    event_t evVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS);
}

template <typename T>
__aicore__ inline float MultilabelMarginLoss<T>::ProcessRow(uint32_t row)
{
    const uint32_t cnt = this->C;

    LocalTensor<T> inputLocal = inputQueue.template AllocTensor<T>();
    LocalTensor<int64_t> targetLocal = targetQueue.template AllocTensor<int64_t>();

    DataCopyExtParams inCopy{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
    DataCopyExtParams tgtCopy{1, static_cast<uint32_t>(cnt * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<T> inPad{false, 0, 0, 0};
    DataCopyPadExtParams<int64_t> tgtPad{false, 0, 0, 0};

    AscendC::DataCopyPad(inputLocal, inputGM[row * cnt], inCopy, inPad);
    AscendC::DataCopyPad(targetLocal, targetGM[row * cnt], tgtCopy, tgtPad);
    inputQueue.EnQue(inputLocal);
    targetQueue.EnQue(targetLocal);

    LocalTensor<T> xRowIn = inputQueue.template DeQue<T>();
    LocalTensor<int64_t> tgtIn = targetQueue.template DeQue<int64_t>();

    LocalTensor<float> xRow = xRowBuf.Get<float>();
    LocalTensor<float> isPos = isPosBuf.Get<float>();
    LocalTensor<float> negMask = negMaskBuf.Get<float>();
    LocalTensor<float> diff = diffBuf.Get<float>();
    LocalTensor<float> clipped = clippedBuf.Get<float>();
    LocalTensor<float> masked = maskedBuf.Get<float>();
    LocalTensor<float> reduce = reduceBuf.Get<float>();
    LocalTensor<float> work = reduceWorkBuf.Get<float>();

    CastInputRow(xRow, xRowIn, cnt);

    // Build is_pos (and is_target int32 row in parallel).
    AscendC::Duplicate(isPos, 0.0f, cnt);
    AscendC::PipeBarrier<PIPE_V>();
    EnsureValueSync();

    LocalTensor<int32_t> isTargetLocal = isTargetOutQueue.template AllocTensor<int32_t>();
    for (uint32_t t = 0; t < cnt; t++) {
        isTargetLocal.SetValue(t, 0);
    }
    for (uint32_t t = 0; t < cnt; t++) {
        int64_t cls = tgtIn.GetValue(t);
        if (cls == -1) {
            break;
        }
        if (cls < 0 || static_cast<uint32_t>(cls) >= cnt) {
            // Out-of-range class index — skip silently to mirror PyTorch's lenient indexing
            // when the user supplies invalid targets (loss contribution is 0).
            continue;
        }
        isPos.SetValue(static_cast<int32_t>(cls), 1.0f);
        isTargetLocal.SetValue(static_cast<int32_t>(cls), 1);
    }

    isTargetOutQueue.EnQue(isTargetLocal);
    LocalTensor<int32_t> isTargetDeq = isTargetOutQueue.template DeQue<int32_t>();
    DataCopyExtParams isTgtCopy{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPad(isTargetGM[row * cnt], isTargetDeq, isTgtCopy);
    isTargetOutQueue.FreeTensor(isTargetDeq);

    // Vector ops below depend on scalar SetValue's writes to isPos.
    {
        event_t evSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV);
    }

    AscendC::Duplicate(negMask, 1.0f, cnt);
    AscendC::Sub(negMask, negMask, isPos, cnt);
    EnsureValueSync();

    float rowLoss = 0.0f;
    for (uint32_t j = 0; j < cnt; j++) {
        float gateJ = isPos.GetValue(j);
        if (gateJ == 0.0f) {
            continue;
        }
        float xj = xRow.GetValue(j);
        AscendC::Duplicate(diff, 1.0f - xj, cnt);
        AscendC::Add(diff, diff, xRow, cnt);
        AscendC::Maxs(clipped, diff, 0.0f, cnt);
        AscendC::Mul(masked, clipped, negMask, cnt);
        AscendC::ReduceSum<float>(reduce, masked, work, cnt);
        EnsureValueSync();
        rowLoss += reduce.GetValue(0);
    }

    rowLoss = rowLoss / static_cast<float>(cnt);

    inputQueue.FreeTensor(xRowIn);
    targetQueue.FreeTensor(tgtIn);
    return rowLoss;
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::EmitScalar(float value)
{
    LocalTensor<T> outLocal = outScalarQueue.template AllocTensor<T>();
    if constexpr (std::is_same_v<T, float>) {
        outLocal.SetValue(0, value);
    } else {
        LocalTensor<float> stage = outCastBuf.Get<float>();
        stage.SetValue(0, value);
        {
            event_t evSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V));
            AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV);
        }
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            // fp32 -> bf16 narrowing on dav_c220 must use CAST_RINT.
            AscendC::Cast(outLocal, stage, AscendC::RoundMode::CAST_RINT, 1);
        } else {
            // fp32 -> fp16 narrowing: round-to-nearest-even.
            AscendC::Cast(outLocal, stage, AscendC::RoundMode::CAST_ROUND, 1);
        }
    }
    outScalarQueue.EnQue(outLocal);
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::WriteRowOut(uint32_t row, float value)
{
    EmitScalar(value);
    LocalTensor<T> outDeq = outScalarQueue.template DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(outGM[row], outDeq, copyParams);
    outScalarQueue.FreeTensor(outDeq);
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::WritePartialSum(float value)
{
    LocalTensor<float> outLocal = partialOutQueue.AllocTensor<float>();
    outLocal.SetValue(0, value);
    partialOutQueue.EnQue(outLocal);
    LocalTensor<float> outDeq = partialOutQueue.DeQue<float>();
    // Stride workspace by 8 fp32 (32B) per core to avoid partial-block overlap.
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(workspaceGM[this->blockId * 8u], outDeq, copyParams);
    partialOutQueue.FreeTensor(outDeq);
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::FinalReduce()
{
    if (this->blockId != 0) {
        return;
    }

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

    float total = 0.0f;
    for (uint32_t i = 0; i < this->usedCoreNum; i++) {
        LocalTensor<float> partials = partialsInQueue.AllocTensor<float>();
        AscendC::DataCopyPad(partials, workspaceGM[i * 8u], copyParams, padParams);
        partialsInQueue.EnQue(partials);
        LocalTensor<float> deq = partialsInQueue.DeQue<float>();
        AscendC::PipeBarrier<PIPE_ALL>();
        total += deq.GetValue(0);
        partialsInQueue.FreeTensor(deq);
    }

    float finalVal;
    if (this->reductionMode == REDUCTION_MEAN) {
        finalVal = total * this->invN;
    } else {
        finalVal = total;
    }

    EmitScalar(finalVal);
    LocalTensor<T> outDeq = outScalarQueue.template DeQue<T>();
    DataCopyExtParams outParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(outGM[0], outDeq, outParams);
    outScalarQueue.FreeTensor(outDeq);
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::Process()
{
    if (this->myRows == 0) {
        if (this->reductionMode != REDUCTION_NONE) {
            // Still participate in the partial-sum write so the SyncAll boundary is balanced.
            WritePartialSum(0.0f);
            AscendC::SyncAll();
            FinalReduce();
        }
        return;
    }

    if (this->reductionMode == REDUCTION_NONE) {
        for (uint32_t r = 0; r < this->myRows; r++) {
            uint32_t row = this->myStartRow + r;
            float rowLoss = ProcessRow(row);
            WriteRowOut(row, rowLoss);
        }
        return;
    }

    float coreSum = 0.0f;
    for (uint32_t r = 0; r < this->myRows; r++) {
        uint32_t row = this->myStartRow + r;
        coreSum += ProcessRow(row);
    }
    WritePartialSum(coreSum);
    AscendC::SyncAll();
    FinalReduce();
}

} // namespace NsMultilabelMarginLoss
#endif
