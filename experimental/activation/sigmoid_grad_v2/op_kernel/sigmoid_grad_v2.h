/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file sigmoid_grad_v2.h
 */
#ifndef SIGMOID_GRAD_V2_H_
#define SIGMOID_GRAD_V2_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sigmoid_grad_v2_tiling_data.h"

namespace NsSigmoidGradV2 {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_BYTES = 32;

template <typename T>
class KernelSigmoidGradV2 {
public:
    __aicore__ inline KernelSigmoidGradV2() = default;

    __aicore__ inline void Init(GM_ADDR y, GM_ADDR dy, GM_ADDR dx, GM_ADDR workspace,
        const SigmoidGradV2TilingData* tilingData)
    {
        (void)workspace;
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero");
        const uint64_t coreIdx = GetBlockIdx();
        uint64_t globalOffset = 0;
        uint64_t scheduledCoreDataNum = 0;

        if (coreIdx < tilingData->tailBlockNum) {
            scheduledCoreDataNum = tilingData->bigCoreDataNum;
            globalOffset = static_cast<uint64_t>(scheduledCoreDataNum) * coreIdx;
            tileNum = tilingData->finalBigTileNum;
            tailDataNum = tilingData->bigTailDataNum;
        } else {
            scheduledCoreDataNum = tilingData->smallCoreDataNum;
            globalOffset = static_cast<uint64_t>(tilingData->bigCoreDataNum) * tilingData->tailBlockNum +
                static_cast<uint64_t>(scheduledCoreDataNum) * (coreIdx - tilingData->tailBlockNum);
            tileNum = tilingData->finalSmallTileNum;
            tailDataNum = tilingData->smallTailDataNum;
        }

        tileDataNum = tilingData->tileDataNum;
        const uint64_t remaining =
            globalOffset < tilingData->totalDataNum ? tilingData->totalDataNum - globalOffset : 0;
        coreDataNum = remaining < scheduledCoreDataNum ? remaining : scheduledCoreDataNum;
        if (coreDataNum != scheduledCoreDataNum) {
            tileNum = coreDataNum == 0 ? 0 : (coreDataNum + tileDataNum - 1) / tileDataNum;
            tailDataNum = coreDataNum == 0 ? 0 : coreDataNum - (tileNum - 1) * tileDataNum;
        }

        yGm.SetGlobalBuffer((__gm__ T*)y + globalOffset, coreDataNum);
        dyGm.SetGlobalBuffer((__gm__ T*)dy + globalOffset, coreDataNum);
        dxGm.SetGlobalBuffer((__gm__ T*)dx + globalOffset, coreDataNum);

        const uint32_t tileBytes = static_cast<uint32_t>(tileDataNum * sizeof(T));
        pipe.InitBuffer(yQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(dyQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(dxQueue, BUFFER_NUM, tileBytes);
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            const uint32_t fp32TileBytes = static_cast<uint32_t>(tileDataNum * sizeof(float));
            pipe.InitBuffer(yFp32Buf, fp32TileBytes);
            pipe.InitBuffer(dyFp32Buf, fp32TileBytes);
            pipe.InitBuffer(tmpFp32Buf, fp32TileBytes);
        }
    }

    __aicore__ inline void Process()
    {
        for (uint64_t i = 0; i < tileNum; ++i) {
            processDataNum = static_cast<uint32_t>((i + 1 == tileNum) ? tailDataNum : tileDataNum);
            processAlignedNum = AlignToBlock(processDataNum);
            CopyIn(i);
            Compute();
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t AlignToBlock(uint32_t num) const
    {
        const uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(T);
        return (num + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
    }

    __aicore__ inline void CopyIn(uint64_t progress)
    {
        LocalTensor<T> yLocal = yQueue.AllocTensor<T>();
        LocalTensor<T> dyLocal = dyQueue.AllocTensor<T>();
        const uint32_t dataBytes = static_cast<uint32_t>(processDataNum * sizeof(T));
        const uint8_t rightPadding = static_cast<uint8_t>(processAlignedNum - processDataNum);
        DataCopyExtParams copyParams{1, dataBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rightPadding, static_cast<T>(0)};
        DataCopyPad(yLocal, yGm[progress * tileDataNum], copyParams, padParams);
        DataCopyPad(dyLocal, dyGm[progress * tileDataNum], copyParams, padParams);
        yQueue.EnQue(yLocal);
        dyQueue.EnQue(dyLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<T> yLocal = yQueue.DeQue<T>();
        LocalTensor<T> dyLocal = dyQueue.DeQue<T>();
        LocalTensor<T> dxLocal = dxQueue.AllocTensor<T>();

        if constexpr (IsSameType<T, bfloat16_t>::value) {
            LocalTensor<float> yFp32 = yFp32Buf.Get<float>();
            LocalTensor<float> dyFp32 = dyFp32Buf.Get<float>();
            LocalTensor<float> tmpFp32 = tmpFp32Buf.Get<float>();
            Cast(yFp32, yLocal, RoundMode::CAST_NONE, processAlignedNum);
            Cast(dyFp32, dyLocal, RoundMode::CAST_NONE, processAlignedNum);
            PipeBarrier<PIPE_V>();
            Muls(tmpFp32, yFp32, -1.0f, processAlignedNum);
            Adds(tmpFp32, tmpFp32, 1.0f, processAlignedNum);
            Mul(tmpFp32, tmpFp32, yFp32, processAlignedNum);
            Mul(tmpFp32, tmpFp32, dyFp32, processAlignedNum);
            Cast(dxLocal, tmpFp32, RoundMode::CAST_RINT, processAlignedNum);
        } else {
            Muls(dxLocal, yLocal, static_cast<T>(-1), processAlignedNum);
            Adds(dxLocal, dxLocal, static_cast<T>(1), processAlignedNum);
            Mul(dxLocal, dxLocal, yLocal, processAlignedNum);
            Mul(dxLocal, dxLocal, dyLocal, processAlignedNum);
        }

        dxQueue.EnQue(dxLocal);
        yQueue.FreeTensor(yLocal);
        dyQueue.FreeTensor(dyLocal);
    }

    __aicore__ inline void CopyOut(uint64_t progress)
    {
        LocalTensor<T> dxLocal = dxQueue.DeQue<T>();
        const uint32_t dataBytes = static_cast<uint32_t>(processDataNum * sizeof(T));
        DataCopyExtParams copyParams{1, dataBytes, 0, 0, 0};
        DataCopyPad(dxGm[progress * tileDataNum], dxLocal, copyParams);
        dxQueue.FreeTensor(dxLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> yQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> dyQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dxQueue;
    TBuf<TPosition::VECCALC> yFp32Buf;
    TBuf<TPosition::VECCALC> dyFp32Buf;
    TBuf<TPosition::VECCALC> tmpFp32Buf;
    GlobalTensor<T> yGm;
    GlobalTensor<T> dyGm;
    GlobalTensor<T> dxGm;
    uint64_t coreDataNum = 0;
    uint64_t tileNum = 0;
    uint64_t tileDataNum = 0;
    uint64_t tailDataNum = 0;
    uint32_t processDataNum = 0;
    uint32_t processAlignedNum = 0;
};
}  // namespace NsSigmoidGradV2

#endif  // SIGMOID_GRAD_V2_H_
