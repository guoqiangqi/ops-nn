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

/*!
 * \file in_training_reduce_v2.h
 * \brief Kernel class for InTrainingReduceV2.
 *
 * Semantics: for x of shape (N, C, H, W), per (n, c) reduce over (H, W) to two
 * fp32 scalars (sum, square_sum). Outputs are ALWAYS fp32 regardless of input
 * dtype (matches reg_op.h schema and downstream INTrainingUpdateV2).
 *
 * Two reduction paths chosen by host based on rowSize = H * W:
 *
 *   Path A (rowSize <= 64): batched-row WholeReduceSum.
 *     Pack rowsPerTile rows into one wide UB tile of size
 *     rowsPerTile * effRowStride (effRowStride = ceil(rowSize/8)*8).
 *     One call to WholeReduceSum (mask=rowSize, repeat=rowsPerTile,
 *     dstRepStride=1) produces rowsPerTile fp32 sums in consecutive lanes.
 *     Same pattern for x * x.
 *
 *   Path B (rowSize > 64): per-row 2-stage hierarchical reduce.
 *     Stage 1: WholeReduceSum<Wchunk, H> over W axis -> H partials.
 *     Stage 2: ReduceSum on H partials.
 *     Wchunk is the largest W in {64, 56, ..., 8} that divides rowSize.
 *     The 2-stage tree halves per-element rounding error vs single-shot
 *     Level-2 ReduceSum and matches torch's NPU x.sum(dim=(2,3)) behavior
 *     for fp32 long-HW shapes (unet 4096, resnet 3136).
 *     Fallback for non-aligned rowSize: monolithic Level-2 ReduceSum.
 */

#ifndef __IN_TRAINING_REDUCE_V2_H__
#define __IN_TRAINING_REDUCE_V2_H__

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "in_training_reduce_v2_tiling_data.h"
#include "in_training_reduce_v2_tiling_key.h"

namespace NsInTrainingReduceV2 {
using namespace AscendC;

template <typename T>
class InTrainingReduceV2 {
public:
    __aicore__ inline InTrainingReduceV2() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                 const InTrainingReduceV2TilingData* tilingData)
    {
        this->totalRows = tilingData->totalRows;
        this->rowSize = tilingData->rowSize;
        this->baseRows = tilingData->baseRows;
        this->pivot = tilingData->pivot;
        this->tileSize = tilingData->tileSize;
        this->innerLoops = tilingData->innerLoops;
        this->nUsed = tilingData->nUsed;
        this->pathSelect = tilingData->pathSelect;
        this->rowsPerTile = tilingData->rowsPerTile;
        this->batchTiles = tilingData->batchTiles;
        this->blockId = GetBlockIdx();

        this->myRows = this->baseRows + (this->blockId < this->pivot ? 1U : 0U);
        this->myRowStart = this->blockId * this->baseRows +
                           (this->blockId < this->pivot ? this->blockId : this->pivot);

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), this->totalRows * this->rowSize);
        sumGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sum), this->totalRows);
        sqsumGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(squareSum), this->totalRows);

        // Path A: each row padded to next multiple of 8 fp32 lanes (= 32 bytes).
        this->rowStrideElts = ((this->rowSize + 7U) / 8U) * 8U;
        this->pathATileElts = this->rowsPerTile * this->rowStrideElts;
        this->blocksPerTile = (this->tileSize + 7U) / 8U;

        uint32_t outCount = (this->myRows == 0U) ? 8U
                            : ((this->myRows + 7U) / 8U) * 8U;
        this->outBufCount = outCount;
        uint32_t outBytes = outCount * sizeof(float);

        // xQueue: input tile in native dtype.
        //   Path A: rowsPerTile * rowStrideElts elements (T).
        //   Path B: tileSize elements (T).
        uint32_t xqCntElts =
            (this->pathSelect == 1U) ? this->pathATileElts : this->tileSize;
        uint32_t xqBytes = xqCntElts * sizeof(T);
        xqBytes = ((xqBytes + 31U) / 32U) * 32U;
        pipe.InitBuffer(xQueue, 1, xqBytes);

        pipe.InitBuffer(sumOutQueue, 1, outBytes);
        pipe.InitBuffer(sqsumOutQueue, 1, outBytes);

        uint32_t xFloatBytes = xqCntElts * sizeof(float);
        xFloatBytes = ((xFloatBytes + 31U) / 32U) * 32U;
        pipe.InitBuffer(xFloatBuf, xFloatBytes);
        pipe.InitBuffer(sqBuf, xFloatBytes);

        // blockBuf: max(Path-A need, Path-B need).
        //   Path A: rowsPerTile * 8 fp32 lanes (8-lane stride per WholeReduceSum repeat).
        //   Path B: blocksPerTile fp32 partials.
        uint32_t blockBytesPathB = this->blocksPerTile * sizeof(float);
        uint32_t blockBytesPathA = this->rowsPerTile * 8U * sizeof(float);
        uint32_t blockBytes = (blockBytesPathA > blockBytesPathB)
                              ? blockBytesPathA : blockBytesPathB;
        blockBytes = ((blockBytes + 31U) / 32U) * 32U;
        if (blockBytes < 32U) { blockBytes = 32U; }
        pipe.InitBuffer(blockBuf, blockBytes);

        uint32_t sharedBytes = (xFloatBytes > 256U) ? xFloatBytes : 256U;
        pipe.InitBuffer(sharedBuf, sharedBytes);
    }

    __aicore__ inline void Process()
    {
        if (this->myRows == 0U) { return; }

        LocalTensor<float> sumLocal = sumOutQueue.AllocTensor<float>();
        LocalTensor<float> sqsumLocal = sqsumOutQueue.AllocTensor<float>();

        if (this->pathSelect == 1U) {
            ProcessPathABatchedRows(sumLocal, sqsumLocal);
        } else {
            ProcessPathBPerRowTwoStage(sumLocal, sqsumLocal);
        }

        sumOutQueue.EnQue(sumLocal);
        sqsumOutQueue.EnQue(sqsumLocal);
        LocalTensor<float> sumOut = sumOutQueue.DeQue<float>();
        LocalTensor<float> sqsumOut = sqsumOutQueue.DeQue<float>();

        DataCopyExtParams sumCopy{1, static_cast<uint32_t>(this->myRows * sizeof(float)), 0, 0, 0};
        DataCopyPad(sumGm[this->myRowStart], sumOut, sumCopy);
        DataCopyPad(sqsumGm[this->myRowStart], sqsumOut, sumCopy);
        sumOutQueue.FreeTensor(sumOut);
        sqsumOutQueue.FreeTensor(sqsumOut);
    }

private:
    // ---------------- Path A: batched-row WholeReduceSum ----------------
    __aicore__ inline void ProcessPathABatchedRows(LocalTensor<float>& sumLocal,
                                                    LocalTensor<float>& sqsumLocal)
    {
        uint32_t rowsLeft = this->myRows;
        uint32_t outCursor = 0;
        uint32_t globalRow = this->myRowStart;

        while (rowsLeft > 0U) {
            uint32_t R = (rowsLeft < this->rowsPerTile) ? rowsLeft : this->rowsPerTile;
            CopyInPathA(globalRow, R);
            ComputePathA(R, sumLocal, sqsumLocal, outCursor);
            outCursor += R;
            globalRow += R;
            rowsLeft -= R;
        }
    }

    __aicore__ inline void CopyInPathA(uint32_t globalRow, uint32_t R)
    {
        LocalTensor<T> xLocal = xQueue.AllocTensor<T>();

        const uint32_t blockLen = this->rowSize * sizeof(T);
        const uint32_t paddedLen = ((blockLen + 31U) / 32U) * 32U;
        const uint8_t rightPad =
            static_cast<uint8_t>((paddedLen - blockLen) / sizeof(T));

        for (uint32_t r = 0; r < R; ++r) {
            const uint64_t gmOff = static_cast<uint64_t>(globalRow + r) * this->rowSize;
            const uint32_t ubOff = r * this->rowStrideElts;
            DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, rightPad, 0};
            DataCopyPad(xLocal[ubOff], xGm[gmOff], copyParams, padParams);
        }
        xQueue.EnQue(xLocal);
    }

    __aicore__ inline void ComputePathA(uint32_t R,
                                         LocalTensor<float>& sumLocal,
                                         LocalTensor<float>& sqsumLocal,
                                         uint32_t outCursor)
    {
        LocalTensor<T> xLocal = xQueue.DeQue<T>();
        LocalTensor<float> sqLocal = sqBuf.Get<float>();
        LocalTensor<float> reduceDst = blockBuf.Get<float>();
        LocalTensor<float> xFloat = ToFloatView(xLocal, this->pathATileElts);

        Mul(sqLocal, xFloat, xFloat, this->pathATileElts);

        // WholeReduceSum: dstRepStride=1 -> outputs land in consecutive lanes.
        const int32_t srcRepStride = static_cast<int32_t>(this->rowStrideElts / 8U);
        WholeReduceSum<float>(
            reduceDst, xFloat,
            static_cast<int32_t>(this->rowSize),
            static_cast<int32_t>(R),
            1, 1, srcRepStride);
        PipeBarrier<PIPE_V>();

        event_t eVS1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eVS1);
        WaitFlag<HardEvent::V_S>(eVS1);
        for (uint32_t r = 0; r < R; ++r) {
            sumLocal.SetValue(outCursor + r, reduceDst.GetValue(r));
        }

        event_t eSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eSV);
        WaitFlag<HardEvent::S_V>(eSV);

        WholeReduceSum<float>(
            reduceDst, sqLocal,
            static_cast<int32_t>(this->rowSize),
            static_cast<int32_t>(R),
            1, 1, srcRepStride);
        PipeBarrier<PIPE_V>();

        event_t eVS2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eVS2);
        WaitFlag<HardEvent::V_S>(eVS2);
        for (uint32_t r = 0; r < R; ++r) {
            sqsumLocal.SetValue(outCursor + r, reduceDst.GetValue(r));
        }

        xQueue.FreeTensor(xLocal);
    }

    // ---------------- Path B: per-row 2-stage tree reduce ----------------
    __aicore__ inline void ProcessPathBPerRowTwoStage(LocalTensor<float>& sumLocal,
                                                      LocalTensor<float>& sqsumLocal)
    {
        for (uint32_t r = 0; r < this->myRows; ++r) {
            uint32_t rowIdx = this->myRowStart + r;
            float rowSum = 0.0f;
            float rowSqSum = 0.0f;

            for (uint32_t i = 0; i < this->innerLoops; ++i) {
                uint32_t colStart = i * this->tileSize;
                if (colStart >= this->rowSize) { break; }
                uint32_t cnt = (colStart + this->tileSize <= this->rowSize)
                             ? this->tileSize
                             : (this->rowSize - colStart);

                float ts = 0.0f;
                float tss = 0.0f;
                CopyInPathB(rowIdx, colStart, cnt);
                ComputePathBTile(cnt, ts, tss);
                rowSum += ts;
                rowSqSum += tss;
            }
            sumLocal.SetValue(r, rowSum);
            sqsumLocal.SetValue(r, rowSqSum);
        }
    }

    __aicore__ inline void CopyInPathB(uint32_t rowIdx, uint32_t colStart, uint32_t cnt)
    {
        LocalTensor<T> xLocal = xQueue.AllocTensor<T>();
        const uint32_t blockLen = cnt * sizeof(T);
        const uint32_t paddedLen = ((blockLen + 31U) / 32U) * 32U;
        const uint8_t rightPad =
            static_cast<uint8_t>((paddedLen - blockLen) / sizeof(T));
        const uint64_t gmOff =
            static_cast<uint64_t>(rowIdx) * this->rowSize + colStart;
        DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rightPad, 0};
        DataCopyPad(xLocal, xGm[gmOff], copyParams, padParams);
        xQueue.EnQue(xLocal);
    }

    __aicore__ inline void ComputePathBTile(uint32_t cnt, float& tileSum, float& tileSqSum)
    {
        LocalTensor<T> xLocal = xQueue.DeQue<T>();
        LocalTensor<float> sqLocal = sqBuf.Get<float>();
        LocalTensor<float> workLoc = sharedBuf.Get<float>();
        LocalTensor<float> partials = blockBuf.Get<float>();
        LocalTensor<float> xFloat = ToFloatView(xLocal, cnt);

        // Pick largest W in {64, 56, ..., 8} that divides cnt for the 2-stage tree.
        uint32_t Wchunk = 0;
        for (uint32_t w = 64; w >= 8; w -= 8) {
            if (cnt % w == 0U) { Wchunk = w; break; }
        }

        if (Wchunk > 0U) {
            uint32_t H = cnt / Wchunk;
            const int32_t srcRepStride = static_cast<int32_t>(Wchunk / 8U);

            WholeReduceSum<float>(
                partials, xFloat,
                static_cast<int32_t>(Wchunk),
                static_cast<int32_t>(H),
                1, 1, srcRepStride);
            Mul(sqLocal, xFloat, xFloat, cnt);
            PipeBarrier<PIPE_V>();

            ReduceSum(workLoc, partials, workLoc, static_cast<int32_t>(H));
            PipeBarrier<PIPE_V>();
            event_t eVS1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eVS1);
            WaitFlag<HardEvent::V_S>(eVS1);
            tileSum = workLoc.GetValue(0);
            event_t eSV1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eSV1);
            WaitFlag<HardEvent::S_V>(eSV1);

            WholeReduceSum<float>(
                partials, sqLocal,
                static_cast<int32_t>(Wchunk),
                static_cast<int32_t>(H),
                1, 1, srcRepStride);
            PipeBarrier<PIPE_V>();

            ReduceSum(workLoc, partials, workLoc, static_cast<int32_t>(H));
            PipeBarrier<PIPE_V>();
            event_t eVS2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eVS2);
            WaitFlag<HardEvent::V_S>(eVS2);
            tileSqSum = workLoc.GetValue(0);
        } else {
            // Fallback for non-aligned rowSize (e.g. 17*17 = 289):
            // monolithic Level-2 ReduceSum.
            ReduceSum(workLoc, xFloat, workLoc, static_cast<int32_t>(cnt));
            PipeBarrier<PIPE_V>();
            event_t eVS1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eVS1);
            WaitFlag<HardEvent::V_S>(eVS1);
            tileSum = workLoc.GetValue(0);
            event_t eSV1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eSV1);
            WaitFlag<HardEvent::S_V>(eSV1);

            Mul(sqLocal, xFloat, xFloat, cnt);
            ReduceSum(workLoc, sqLocal, workLoc, static_cast<int32_t>(cnt));
            PipeBarrier<PIPE_V>();
            event_t eVS2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eVS2);
            WaitFlag<HardEvent::V_S>(eVS2);
            tileSqSum = workLoc.GetValue(0);
        }

        xQueue.FreeTensor(xLocal);
    }

    // fp16 -> fp32 widening via CAST_NONE (lossless: fp16 sub-set of fp32).
    // For T == float, return xLocal directly (already fp32).
    __aicore__ inline LocalTensor<float> ToFloatView(LocalTensor<T>& xLocal, uint32_t cnt)
    {
        if constexpr (std::is_same<T, float>::value) {
            return xLocal;
        } else {
            const uint32_t castCnt = ((cnt + 15U) / 16U) * 16U;
            LocalTensor<float> xFloat = xFloatBuf.Get<float>();
            Cast(xFloat, xLocal, RoundMode::CAST_NONE, castCnt);
            return xFloat;
        }
    }

private:
    TPipe pipe;

    TQue<QuePosition::VECIN, 1> xQueue;
    TQue<QuePosition::VECOUT, 1> sumOutQueue;
    TQue<QuePosition::VECOUT, 1> sqsumOutQueue;

    TBuf<QuePosition::VECCALC> xFloatBuf;
    TBuf<QuePosition::VECCALC> sqBuf;
    TBuf<QuePosition::VECCALC> blockBuf;
    TBuf<QuePosition::VECCALC> sharedBuf;

    GlobalTensor<T> xGm;
    GlobalTensor<float> sumGm;
    GlobalTensor<float> sqsumGm;

    uint32_t totalRows{0};
    uint32_t rowSize{0};
    uint32_t baseRows{0};
    uint32_t pivot{0};
    uint32_t tileSize{0};
    uint32_t innerLoops{0};
    uint32_t nUsed{0};
    uint32_t pathSelect{0};
    uint32_t rowsPerTile{0};
    uint32_t batchTiles{0};

    uint32_t myRows{0};
    uint32_t myRowStart{0};
    uint32_t blockId{0};
    uint32_t outBufCount{0};
    uint32_t rowStrideElts{0};
    uint32_t pathATileElts{0};
    uint32_t blocksPerTile{0};
};

}  // namespace NsInTrainingReduceV2

#endif  // __IN_TRAINING_REDUCE_V2_H__
