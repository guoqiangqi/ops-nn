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
 * \file scatter_nd_update_dma.h
 * \brief 5162 (arch51) ScatterNdUpdate ND-DMA implementation:
 *        phase 1: full var -> varRef copy through UB (DataCopyPad GM<->UB);
 *        phase 2: indices -> byte offsets (Reg C-API, shared offset utils with scatter_nd arch51)
 *                 -> ScatterDataCopy updates into varRef with ASSIGN semantics (no SetAtomicAdd -
 *                 unsupported on dav-516r2). scatter_ubuf_to_gm writes rows in offset order
 *                 deterministically, so duplicate indices resolve to last-wins (reproducible),
 *                 matching the TF ScatterNdUpdate spec (duplicate winner unspecified) and the
 *                 deterministic-mode contract "later writes overwrite earlier writes".
 *        No simt/sort dependency (simt types unavailable on dav-516r2; sort family float forms
 *        are excluded on 5162).
 */

#ifndef SCATTER_ND_UPDATE_DMA_51_H
#define SCATTER_ND_UPDATE_DMA_51_H

#include "kernel_operator.h"
#include "../arch35/scatter_nd_update_struct.h"
#include "scatter_offset_utils.h"

namespace ScatterNdUpdateDma51 {
using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint16_t MAX_RANK_COUNT = 7;
constexpr uint16_t MAX_SHAPE_RANK = 8;

template <typename PARAMS_T, typename INDICES_T, typename OFFSET_T>
class ScatterNdUpdateDma {
public:
    __aicore__ inline ScatterNdUpdateDma() {}
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef,
                                const ScatterNdUpdateRegBaseTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process(const ScatterNdUpdateRegBaseTilingData* __restrict tilingData);

private:
    __aicore__ inline void CopyVarToRef(const ScatterNdUpdateRegBaseTilingData* __restrict tilingData);
    __aicore__ inline void ScatterUpdates(const ScatterNdUpdateRegBaseTilingData* __restrict tilingData);

    TPipe* pipe;
    GlobalTensor<PARAMS_T> varGm;
    GlobalTensor<PARAMS_T> updGm;
    GlobalTensor<PARAMS_T> outGm;
    GlobalTensor<INDICES_T> idxGm;

    TQue<QuePosition::VECIN, BUFFER_NUM> idxQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> offQue; // offsets: OFFSET_T (int32 key100 / int64 key200)
    TQue<QuePosition::VECIN, BUFFER_NUM> updQue;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> copyQue;
    TBuf<TPosition::VECCALC> strideListBuf;
    TBuf<TPosition::VECCALC> outputShapeBuf;
};

template <typename PARAMS_T, typename INDICES_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDma<PARAMS_T, INDICES_T, OFFSET_T>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef,
    const ScatterNdUpdateRegBaseTilingData* __restrict tilingData, TPipe* pipeIn)
{
    pipe = pipeIn;
    varGm.SetGlobalBuffer((__gm__ PARAMS_T*)var);
    updGm.SetGlobalBuffer((__gm__ PARAMS_T*)updates);
    outGm.SetGlobalBuffer((__gm__ PARAMS_T*)varRef);
    idxGm.SetGlobalBuffer((__gm__ INDICES_T*)indices);

    pipe->InitBuffer(copyQue, BUFFER_NUM, tilingData->ndDmaCopyBlockElems * sizeof(PARAMS_T));
    pipe->InitBuffer(idxQue, BUFFER_NUM, tilingData->ndDmaUbIndicesSize);
    pipe->InitBuffer(offQue, BUFFER_NUM, tilingData->ndDmaUbOffsetSize);
    pipe->InitBuffer(updQue, BUFFER_NUM, tilingData->ndDmaUbUpdateSize);
    pipe->InitBuffer(strideListBuf, MAX_RANK_COUNT * sizeof(OFFSET_T));
    pipe->InitBuffer(outputShapeBuf, MAX_SHAPE_RANK * sizeof(OFFSET_T));
}

template <typename PARAMS_T, typename INDICES_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDma<PARAMS_T, INDICES_T, OFFSET_T>::CopyVarToRef(
    const ScatterNdUpdateRegBaseTilingData* __restrict tilingData)
{
    const uint64_t total = tilingData->outputStorageShapeSize;
    const uint64_t blk = static_cast<uint64_t>(tilingData->ndDmaCopyBlockElems);
    if (blk == 0) {
        return;
    }
    for (uint64_t off = 0; off < total; off += blk) {
        uint64_t remain = total - off;
        uint32_t n = static_cast<uint32_t>(remain > blk ? blk : remain);
        LocalTensor<PARAMS_T> local = copyQue.AllocTensor<PARAMS_T>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(n * sizeof(PARAMS_T)), 0, 0, 0};
        DataCopyPadExtParams<PARAMS_T> pad{false, 0, 0, 0};
        DataCopyPad(local, varGm[off], cp, pad);
        copyQue.EnQue(local);
        local = copyQue.DeQue<PARAMS_T>();
        DataCopyPad(outGm[off], local, cp);
        copyQue.FreeTensor(local);
    }
}

template <typename PARAMS_T, typename INDICES_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDma<PARAMS_T, INDICES_T, OFFSET_T>::ScatterUpdates(
    const ScatterNdUpdateRegBaseTilingData* __restrict tilingData)
{
    const uint64_t rows = static_cast<uint64_t>(tilingData->ndDmaTotalIndices);
    if (rows == 0) {
        return;
    }
    const uint32_t rankSize = tilingData->rankSize;
    const uint64_t sliceSize = tilingData->sliceSize;
    const uint64_t oneSliceAlign = static_cast<uint64_t>(tilingData->ndDmaOneSliceAlign);
    const uint64_t idxFactor = static_cast<uint64_t>(tilingData->ndDmaUbIndicesFactor);
    const uint64_t sliceFactor = static_cast<uint64_t>(tilingData->ndDmaUbSliceFactor);

    LocalTensor<OFFSET_T> strideList = strideListBuf.Get<OFFSET_T>();
    LocalTensor<OFFSET_T> outputShape = outputShapeBuf.Get<OFFSET_T>();
    for (uint32_t i = 0; i < MAX_RANK_COUNT; i++) {
        strideList.SetValue(i, static_cast<OFFSET_T>(tilingData->strideList[i]));
    }
    for (uint32_t i = 0; i < MAX_SHAPE_RANK; i++) {
        outputShape.SetValue(i, static_cast<OFFSET_T>(tilingData->outPutShape[i]));
    }
    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);

    ScatterParams scatterParams;
    scatterParams.burstLen = sliceSize * sizeof(PARAMS_T);
    scatterParams.srcStride = oneSliceAlign * sizeof(PARAMS_T);

    uint64_t done = 0;
    while (done < rows) {
        uint32_t curRows = static_cast<uint32_t>((rows - done) > idxFactor ? idxFactor : (rows - done));
        LocalTensor<INDICES_T> idxLocal = idxQue.AllocTensor<INDICES_T>();
        DataCopyExtParams idxCp{1, static_cast<uint32_t>(curRows * rankSize * sizeof(INDICES_T)), 0, 0, 0};
        DataCopyPadExtParams<INDICES_T> idxPad{false, 0, 0, 0};
        DataCopyPad(idxLocal, idxGm[done * rankSize], idxCp, idxPad);
        idxQue.EnQue(idxLocal);
        idxLocal = idxQue.DeQue<INDICES_T>();

        LocalTensor<OFFSET_T> offLocal = offQue.AllocTensor<OFFSET_T>();
        ScatterOffsetUtils::ComputeOutOfset<INDICES_T, OFFSET_T>(idxLocal, offLocal, strideList, outputShape, curRows,
                                                                 rankSize,
                                                                 static_cast<uint32_t>(sliceSize * sizeof(PARAMS_T)));
        offQue.EnQue(offLocal);
        offLocal = offQue.DeQue<OFFSET_T>();

        uint64_t sDone = 0;
        while (sDone < curRows) {
            uint32_t n = static_cast<uint32_t>((curRows - sDone) > sliceFactor ? sliceFactor : (curRows - sDone));
            LocalTensor<PARAMS_T> updLocal = updQue.AllocTensor<PARAMS_T>();
            DataCopyExtParams updCp{static_cast<uint16_t>(n), static_cast<uint32_t>(sliceSize * sizeof(PARAMS_T)), 0, 0,
                                    0};
            DataCopyPadExtParams<PARAMS_T> updPad{false, 0, 0, 0};
            DataCopyPad(updLocal, updGm[(done + sDone) * sliceSize], updCp, updPad);
            updQue.EnQue(updLocal);
            updLocal = updQue.DeQue<PARAMS_T>();

            scatterParams.offsetNum = n;
            // ASSIGN semantics (no SetAtomicAdd - unsupported on dav-516r2); rows are written in
            // offset order deterministically, so duplicates resolve to last-wins (reproducible).
            ScatterDataCopy(outGm, updLocal, offLocal[sDone], scatterParams);
            updQue.FreeTensor(updLocal);
            sDone += n;
        }
        offQue.FreeTensor(offLocal);
        idxQue.FreeTensor(idxLocal);
        done += curRows;
    }
}

template <typename PARAMS_T, typename INDICES_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDma<PARAMS_T, INDICES_T, OFFSET_T>::Process(
    const ScatterNdUpdateRegBaseTilingData* __restrict tilingData)
{
    CopyVarToRef(tilingData);
    SyncAll();
    ScatterUpdates(tilingData);
}

} // namespace ScatterNdUpdateDma51

#endif // SCATTER_ND_UPDATE_DMA_51_H
