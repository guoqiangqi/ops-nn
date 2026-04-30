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
constexpr int32_t RED_SUM  = 2;

template <typename T>
class KernelMultilabelMarginLoss {
private:
    TPipe pipe;

    TQue<TPosition::VECIN,  1> inputQueue;
    TQue<TPosition::VECIN,  1> targetQueue;
    TQue<TPosition::VECIN,  1> partialsInQueue;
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

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR y,
                                GM_ADDR isTarget, GM_ADDR workspace,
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
        this->myStartRow = this->programId * basePerCore +
                           (this->programId < pivot ? this->programId : pivot);

        uint64_t outputElems = (reduction == RED_NONE) ? static_cast<uint64_t>(N) : 1ULL;
        uint64_t nc = static_cast<uint64_t>(N) * static_cast<uint64_t>(C);
        inputGm.SetGlobalBuffer((__gm__ T*)input, nc);
        targetGm.SetGlobalBuffer((__gm__ int32_t*)target, nc);
        outputGm.SetGlobalBuffer((__gm__ T*)y, outputElems);
        isTargetGm.SetGlobalBuffer((__gm__ int32_t*)isTarget, nc);
        workspaceGm.SetGlobalBuffer((__gm__ float*)workspace, usedCoreNum);

        uint32_t inputRowBytesPad = ((C * sizeof(T) + 31u) / 32u) * 32u;
        uint32_t inputRowBytesCast = ((C + 15u) / 16u) * 16u * sizeof(T);
        uint32_t inputRowBytes = (inputRowBytesPad > inputRowBytesCast) ? inputRowBytesPad : inputRowBytesCast;

        uint32_t intRowBytesPad = ((C * sizeof(int32_t) + 31u) / 32u) * 32u;
        uint32_t intRowBytesCast = ((C + 15u) / 16u) * 16u * sizeof(int32_t);
        uint32_t intRowBytes = (intRowBytesPad > intRowBytesCast) ? intRowBytesPad : intRowBytesCast;

        uint32_t fRowBytesPad = ((C * sizeof(float) + 31u) / 32u) * 32u;
        uint32_t fRowBytesCast = ((C + 15u) / 16u) * 16u * sizeof(float);
        uint32_t fRowBytes = (fRowBytesPad > fRowBytesCast) ? fRowBytesPad : fRowBytesCast;

        uint32_t partialsBytes = ((usedCoreNum * sizeof(float) + 31u) / 32u) * 32u;
        if (partialsBytes < 32u) partialsBytes = 32u;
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

    __aicore__ inline void Process()
    {
        if (this->reduction == RED_NONE) {
            for (uint32_t r = 0; r < this->myRows; r++) {
                uint32_t row = this->myStartRow + r;
                float rowLoss = ProcessRow(row);
                LocalTensor<T> outLocal = outputQueue.AllocTensor<T>();
                StoreScalarAsInput<T>(outLocal, rowLoss);
                outputQueue.EnQue(outLocal);
                LocalTensor<T> outDeq = outputQueue.DeQue<T>();
                DataCopyExtParams cp1{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
                DataCopyPad(outputGm[row], outDeq, cp1);
                outputQueue.FreeTensor(outDeq);
            }
        } else {
            float mySum = 0.0f;
            for (uint32_t r = 0; r < this->myRows; r++) {
                uint32_t row = this->myStartRow + r;
                mySum += ProcessRow(row);
            }
            LocalTensor<float> wsLocal = workspaceOutQueue.AllocTensor<float>();
            wsLocal.SetValue(0, mySum);
            workspaceOutQueue.EnQue(wsLocal);
            LocalTensor<float> wsDeq = workspaceOutQueue.DeQue<float>();
            DataCopyExtParams cpWs{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(workspaceGm[this->programId], wsDeq, cpWs);
            workspaceOutQueue.FreeTensor(wsDeq);

            if (this->programId == 0) {
                ReduceAndEmitScalar();
            }
        }
    }

private:
    __aicore__ inline float ProcessRow(uint32_t row)
    {
        uint64_t offset = static_cast<uint64_t>(row) * static_cast<uint64_t>(this->C);
        LocalTensor<T> xIn = inputQueue.AllocTensor<T>();
        DataCopyExtParams cpIn{1, static_cast<uint32_t>(this->C * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padIn{false, 0, 0, 0};
        DataCopyPad(xIn, inputGm[offset], cpIn, padIn);
        inputQueue.EnQue(xIn);

        LocalTensor<int32_t> tgtIn = targetQueue.AllocTensor<int32_t>();
        DataCopyExtParams cpTgt{1, static_cast<uint32_t>(this->C * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padTgt{false, 0, 0, 0};
        DataCopyPad(tgtIn, targetGm[offset], cpTgt, padTgt);
        targetQueue.EnQue(tgtIn);

        LocalTensor<T> xDeq = inputQueue.DeQue<T>();
        LocalTensor<int32_t> tgtDeq = targetQueue.DeQue<int32_t>();

        LocalTensor<float> xRow = xRowBuf.Get<float>();
        LocalTensor<float> isPos = isPosBuf.Get<float>();
        LocalTensor<float> negMask = negMaskBuf.Get<float>();
        LocalTensor<float> diff = diffBuf.Get<float>();
        LocalTensor<float> clipped = clippedBuf.Get<float>();
        LocalTensor<float> masked = maskedBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();

        Cast<float, T>(xRow, xDeq, RoundMode::CAST_NONE, this->C);

        Duplicate(isPos, static_cast<float>(0.0f), this->C);
        for (uint32_t i = 0; i < this->C; i++) {
            int32_t val = tgtDeq.GetValue(i);
            if (val >= 0 && static_cast<uint32_t>(val) < this->C) {
                isPos.SetValue(static_cast<uint32_t>(val), 1.0f);
            }
        }

        Duplicate(negMask, static_cast<float>(1.0f), this->C);
        Sub(negMask, negMask, isPos, this->C);

        float rowLoss = 0.0f;
        for (uint32_t p = 0; p < this->C; p++) {
            int32_t tgtVal = tgtDeq.GetValue(p);
            if (tgtVal < 0 || static_cast<uint32_t>(tgtVal) >= this->C) {
                continue;
            }
            uint32_t posIdx = static_cast<uint32_t>(tgtVal);
            float xPos = xRow.GetValue(posIdx);

            Duplicate(diff, 1.0f - xPos, this->C);
            Add(diff, diff, xRow, this->C);
            Relu(clipped, diff, this->C);
            Mul(masked, clipped, negMask, this->C);

            LocalTensor<float> reduceTmp = reduceBuf.Get<float>();
            ReduceSum<float>(reduceTmp, masked, work, this->C);
            event_t evVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            rowLoss += reduceTmp.GetValue(0);
        }

        LocalTensor<int32_t> isTargetOut = isTargetOutQueue.AllocTensor<int32_t>();
        for (uint32_t i = 0; i < this->C; i++) {
            isTargetOut.SetValue(i, static_cast<int32_t>(isPos.GetValue(i)));
        }
        isTargetOutQueue.EnQue(isTargetOut);
        LocalTensor<int32_t> isTargetDeq = isTargetOutQueue.DeQue<int32_t>();
        DataCopyExtParams cpIsTgt{1, static_cast<uint32_t>(this->C * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(isTargetGm[offset], isTargetDeq, cpIsTgt);
        isTargetOutQueue.FreeTensor(isTargetDeq);

        inputQueue.FreeTensor(xDeq);
        targetQueue.FreeTensor(tgtDeq);

        return rowLoss;
    }

    __aicore__ inline void ReduceAndEmitScalar()
    {
        LocalTensor<float> partialsDeq = partialsInQueue.AllocTensor<float>();
        DataCopyExtParams cpPart{1, static_cast<uint32_t>(this->usedCoreNum * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padPart{false, 0, 0, 0};
        DataCopyPad(partialsDeq, workspaceGm[0], cpPart, padPart);
        partialsInQueue.EnQue(partialsDeq);
        partialsDeq = partialsInQueue.DeQue<float>();

        LocalTensor<float> reduceTmp = reduceBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        ReduceSum<float>(reduceTmp, partialsDeq, work, this->usedCoreNum);

        event_t evVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float total = reduceTmp.GetValue(0);

        float finalVal;
        if (this->reduction == RED_MEAN) {
            finalVal = (this->N == 0u) ? 0.0f : (total / static_cast<float>(static_cast<int32_t>(this->N)));
        } else {
            finalVal = total;
        }

        partialsInQueue.FreeTensor(partialsDeq);

        LocalTensor<T> outLocal = outputQueue.AllocTensor<T>();
        StoreScalarAsInput<T>(outLocal, finalVal);
        outputQueue.EnQue(outLocal);
        LocalTensor<T> outDeq = outputQueue.DeQue<T>();
        DataCopyExtParams cpOut{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm[0], outDeq, cpOut);
        outputQueue.FreeTensor(outDeq);
    }

    template <typename DstT>
    __aicore__ inline void StoreScalarAsInput(LocalTensor<DstT>& dst, float val)
    {
        if constexpr (std::is_same_v<DstT, float>) {
            dst.SetValue(0, val);
        } else {
            LocalTensor<float> tmpCast = outCastBuf.Get<float>();
            tmpCast.SetValue(0, val);
            Cast<DstT, float>(dst, tmpCast, RoundMode::CAST_NONE, 1);
        }
    }
};

} // namespace NsMultilabelMarginLoss
#endif
