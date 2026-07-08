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
 * \file index_fill_tail_p.h
 * \brief tail axis and N < core num * 256. core will split P.
 */
#ifndef INDEX_FILL_TAIL_P_H
#define INDEX_FILL_TAIL_P_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "index_fill_base.h"
#include <type_traits>

namespace IndexFillNS {
using namespace AscendC;
constexpr uint32_t N_LIMIT = 1024;
constexpr uint32_t P_UB_LENGTH_MIN = 4096;
constexpr uint32_t P_UB_LENGTH_MAX = 12288;

template <typename T, typename U>
class IndexFillTailP : public IndexFillBase<T, U> {
public:
    __aicore__ inline void Process()
    {
        this->ExecIndicesTask();
        this->ReadValue();
        TailAxisP();
    }

    __aicore__ inline void TailAxisP()
    {
        uint32_t qCount = (sizeof(T) == 8) ? 2 : 1;

        if constexpr (sizeof(T) == 8) {
            this->pUbLength = 4096;
        } else {
            this->pUbLength = this->N <= N_LIMIT ? P_UB_LENGTH_MIN : P_UB_LENGTH_MAX;
        }

        this->pBlockLength = this->pUbLength / this->N;
        if (this->pBlockLength == 0)
            this->pBlockLength = 1;

        uint32_t alignedMaxNums = this->AlignedToTarget(this->pBlockLength * this->N, COMPARE_ALIGNED);

        this->compareMaskStart = 0;
        uint64_t compareMaskSize = this->AlignedToTarget(alignedMaxNums * qCount * sizeof(uint8_t), COMPARE_ALIGNED);
        compareMaskSize = (compareMaskSize == 0 ? COMPARE_ALIGNED : compareMaskSize);

        this->valueTensorStart = this->compareMaskStart + compareMaskSize;
        uint64_t valueTensorSize =
            (sizeof(T) == 8) ? this->AlignedToTarget(alignedMaxNums * sizeof(T), COMPARE_ALIGNED) : 0;

        this->xLocalHalfStart = this->valueTensorStart + valueTensorSize;
        uint64_t xLocalHalfSize =
            (sizeof(T) == 1) ? this->AlignedToTarget(alignedMaxNums * sizeof(half), COMPARE_ALIGNED) : 0;

        this->xLocalStart = this->xLocalHalfStart + xLocalHalfSize;
        uint64_t xLocalSize = this->AlignedToTarget(alignedMaxNums * sizeof(T), COMPARE_ALIGNED);

        this->wsPNLocalStart = this->xLocalStart + xLocalSize;
        uint64_t wsPNSize = this->AlignedToTarget(alignedMaxNums * qCount * sizeof(half), COMPARE_ALIGNED);

        this->wsLocalStart = this->wsPNLocalStart + wsPNSize;

        uint64_t corePStart = 0;
        uint64_t corePNums = 0;
        this->SliceP(corePStart, corePNums);

        InitSelect(corePNums);

        uint64_t pBlocks = corePNums / this->pBlockLength;
        uint64_t leftP = corePNums - pBlocks * this->pBlockLength;

        for (uint64_t i = 0; i <= pBlocks; i++) {
            if (i == pBlocks && leftP == 0)
                break;
            ProcessTailPBlock(i, pBlocks, leftP, corePStart);
        }
    }

    __aicore__ inline void ProcessTailPBlock(uint64_t i, uint64_t pBlocks, uint64_t leftP, uint64_t corePStart)
    {
        uint64_t pNums = (i == pBlocks ? leftP : this->pBlockLength);
        uint64_t gmStartInt8 = (corePStart * this->N + i * this->pBlockLength * this->N) * sizeof(T);
        uint64_t mteNumsInt8 = pNums * this->N * sizeof(T);

        this->CopyIn(this->xGm, gmStartInt8, this->xLocalStart, mteNumsInt8);
        this->PIPE_MTE2_S();

        uint32_t alignedOrigNums = this->AlignedToTarget(pNums * this->N, COMPARE_ALIGNED);
        uint32_t alignedQCount = this->AlignedToTarget(pNums * this->N * 2, COMPARE_ALIGNED);

        this->ExecuteDataSelect(
            this->xLocalStart, this->xLocalHalfStart, this->valueTensorStart, this->compareMaskLocal, alignedOrigNums,
            alignedQCount);

        this->CopyOut(this->yGm, gmStartInt8, this->xLocalStart, mteNumsInt8);
        this->PIPE_MTE3_S();
    }

    __aicore__ inline void InitSelect(uint64_t corePNums)
    {
        this->compareMaskLocal = this->allUbLocal[this->compareMaskStart].template ReinterpretCast<uint8_t>();
        auto wsPNLocal = this->allUbLocal[this->wsPNLocalStart].template ReinterpretCast<half>();
        this->wsLocal = this->allUbLocal[this->wsLocalStart].template ReinterpretCast<half>();

        uint32_t qCount = (sizeof(T) == 8) ? 2 : 1;
        uint32_t totalElements = this->pBlockLength * this->N * qCount;
        uint32_t alignedElements = this->AlignedToTarget(totalElements, COMPARE_ALIGNED);

        this->CopyInWsGm(0, this->wsLocal, this->N);
        this->PIPE_MTE2_S();

        Duplicate(wsPNLocal, static_cast<half>(0), alignedElements);
        this->PIPE_V_S();

        if constexpr (sizeof(T) == 8) {
            InitSelect8B(wsPNLocal);
        } else {
            InitSelectOther(wsPNLocal);
        }

        CompareScalar(this->compareMaskLocal, wsPNLocal, static_cast<half>(0), CMPMODE::EQ, alignedElements);
        this->PIPE_V_S();

        if constexpr (sizeof(T) == 8) {
            uint32_t alignedTotalElements = this->AlignedToTarget(this->pBlockLength * this->N, COMPARE_ALIGNED);
            this->BroadcastValueTensor8B(this->valueTensorStart, alignedTotalElements);
        }
    }

    __aicore__ inline void InitSelect8B(const LocalTensor<half>& wsPNLocal)
    {
        for (uint32_t j = 0; j < this->N; j++) {
            half val = this->wsLocal.GetValue(j);
            wsPNLocal.SetValue(j * 2, val);
            wsPNLocal.SetValue(j * 2 + 1, val);
        }

        uint32_t copyTimes = HALF_ALIGNED_NUM;
        for (uint32_t i = 0; i < copyTimes; i++) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->N * 2 * sizeof(half)), 0, 0, 0};
            DataCopyPad(this->repeatGm[i * this->N * 2], wsPNLocal, copyParams);
            this->PIPE_MTE3_S();
        }

        uint64_t mteTimes = this->pBlockLength / copyTimes;
        uint64_t leftP = this->pBlockLength - mteTimes * copyTimes;

        for (uint64_t i = 0; i <= mteTimes; i++) {
            if (i == mteTimes && leftP == 0) {
                break;
            }
            uint64_t mteLength = (i == mteTimes ? leftP * this->N * 2 : copyTimes * this->N * 2);
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteLength * sizeof(half)), 0, 0, 0};
            DataCopyPadExtParams<half> padParams{true, 0, 0, 0};
            DataCopyPad(wsPNLocal[i * copyTimes * this->N * 2], this->repeatGm, copyParams, padParams);
            this->PIPE_MTE2_S();
        }
    }

    __aicore__ inline void InitSelectOther(const LocalTensor<half>& wsPNLocal)
    {
        uint32_t copyTimes = HALF_ALIGNED_NUM;
        for (uint32_t i = 0; i < copyTimes; i++) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->N * sizeof(half)), 0, 0, 0};
            DataCopyPad(this->repeatGm[i * this->N], this->wsLocal, copyParams);
            this->PIPE_MTE3_S();
        }

        uint64_t mteTimes = this->pBlockLength / copyTimes;
        uint64_t leftP = this->pBlockLength - mteTimes * copyTimes;

        for (uint64_t i = 0; i <= mteTimes; i++) {
            if (i == mteTimes && leftP == 0) {
                break;
            }
            uint64_t mteLength = (i == mteTimes ? leftP * this->N : copyTimes * this->N);
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteLength * sizeof(half)), 0, 0, 0};
            DataCopyPadExtParams<half> padParams{true, 0, 0, 0};
            DataCopyPad(wsPNLocal[i * copyTimes * this->N], this->repeatGm, copyParams, padParams);
            this->PIPE_MTE2_S();
        }
    }

protected:
    LocalTensor<uint8_t> compareMaskLocal;
    LocalTensor<T> valueTensorLocal;

    uint64_t pUbLength = 0;
    uint64_t pBlockLength = 0;

    uint64_t compareMaskStart = 0;
    uint64_t valueTensorStart = 0;
    uint64_t xLocalHalfStart = 0;
    uint64_t xLocalStart = 0;
    uint64_t wsPNLocalStart = 0;
    uint64_t wsLocalStart = 0;
};

template <typename T, typename U>
__aicore__ void index_fill_tail_p(
    GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling,
    const IndexFillTilingData* tilingData, TPipe* tPipe)
{
    if (sizeof(T) == sizeof(half)) {
        IndexFillTailP<half, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    } else if (sizeof(T) == sizeof(float)) {
        IndexFillTailP<float, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    } else if (sizeof(T) == sizeof(int8_t)) {
        IndexFillTailP<int8_t, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    } else if (sizeof(T) == sizeof(int64_t)) {
        IndexFillTailP<int64_t, U> op;
        op.Init(x, indices, value, y, workspace, tiling, tilingData, tPipe);
        op.Process();
    }
}
} // namespace IndexFillNS
#endif
