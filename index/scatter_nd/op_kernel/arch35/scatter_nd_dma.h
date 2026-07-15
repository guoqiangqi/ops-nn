/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_dma.h
 * \brief
 */

#ifndef SCATTER_ND_DMA_SMID_H
#define SCATTER_ND_DMA_SMID_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "scatter_offset_utils.h"

namespace ScatterNdDmaSimd {
using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;
#else
constexpr uint32_t THREAD_NUM = 1024;
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 1024;
#endif
constexpr uint16_t MAX_RANK_COUNT = 7;
constexpr uint16_t MAX_SHAPE_RANK = 8;

template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
class ScatterNdDma {
public:
    __aicore__ inline ScatterNdDma(){};
    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR x, GM_ADDR shape, GM_ADDR y,
                                const ScatterNdTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process(const ScatterNdTilingData* __restrict tilingData);

private:
    __aicore__ inline void ParseTilingData(const ScatterNdTilingData* __restrict tilingData);
    __aicore__ inline void CopyIn(LocalTensor<INDICES_T>& idxLocal, LocalTensor<PARAMS_T>& xLocal);
    __aicore__ inline void SimdFree(LocalTensor<INDICES_T>& idxLocal, LocalTensor<PARAMS_T>& xLocal);

private:
    TPipe* pipe;
    GlobalTensor<INDICES_T> idxGm;
    GlobalTensor<PARAMS_T> xGm;
    GlobalTensor<PARAMS_T> clrGm, outputGm;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueIdx;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> inQueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> inQueXOffset;
    TBuf<TPosition::VECCALC> strideListBuf;
    TBuf<TPosition::VECCALC> outputShapeBuf;

    TYPE_T currClrBlockTilingSize = 0;
    uint32_t blockIdx;
    uint32_t ubTilingSize = 0;
    uint32_t currUbTilingSize = 0;
    uint32_t currIdxTilingSize = 0;
    uint64_t indicesOffset = 0;
    uint64_t indicesLoop = 0;
    uint32_t indicesTailNum = 0;
    uint32_t updateTailLoopNum = 0;
    uint32_t updateTailTailNum = 0;
};

template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
__aicore__ inline void ScatterNdDma<INDICES_T, PARAMS_T, TYPE_T>::Init(GM_ADDR indices, GM_ADDR x, GM_ADDR shape,
                                                                       GM_ADDR y,
                                                                       const ScatterNdTilingData* __restrict tilingData,
                                                                       TPipe* pipeIn)
{
    blockIdx = GetBlockIdx();

    // calculate indice offset size by x offset size

    if (blockIdx == tilingData->clrBlockNum - 1) {
        this->currClrBlockTilingSize = static_cast<TYPE_T>(tilingData->clrTailBlockTilingSize);
    } else {
        this->currClrBlockTilingSize = static_cast<TYPE_T>(tilingData->clrBlockTilingSize);
    }
    if (blockIdx < tilingData->tailDmaBlockFactor) {
        indicesOffset = (tilingData->dmaBlockFactor + 1) * blockIdx;
        indicesLoop = tilingData->normBlockIndicesLoop;
        indicesTailNum = tilingData->normBlockIndicesTailNum;
        updateTailLoopNum = tilingData->normBlockTailLoop;
        updateTailTailNum = tilingData->normBlockTailTailNum;
    } else {
        indicesOffset = tilingData->dmaBlockFactor * blockIdx + tilingData->tailDmaBlockFactor;
        indicesLoop = tilingData->tailBlockIndicesLoop;
        indicesTailNum = tilingData->tailBlockIndicesTailNum;
        updateTailLoopNum = tilingData->tailBlockTailLoop;
        updateTailTailNum = tilingData->tailBlockTailTailNum;
    }

    idxGm.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    xGm.SetGlobalBuffer((__gm__ PARAMS_T*)x);
    clrGm.SetGlobalBuffer((__gm__ PARAMS_T*)y);
    outputGm.SetGlobalBuffer((__gm__ PARAMS_T*)y);
    pipe = pipeIn;
    pipe->InitBuffer(inQueIdx, BUFFER_NUM, tilingData->ubIndicesSize);
    pipe->InitBuffer(inQueXOffset, BUFFER_NUM, tilingData->ubOutOffsetFactor);
    pipe->InitBuffer(inQueX, BUFFER_NUM, tilingData->ubUpdateSize);
    pipe->InitBuffer(strideListBuf, MAX_RANK_COUNT * sizeof(TYPE_T));
    pipe->InitBuffer(outputShapeBuf, MAX_SHAPE_RANK * sizeof(TYPE_T));
}

template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
__aicore__ inline void ScatterNdDma<INDICES_T, PARAMS_T, TYPE_T>::Process(
    const ScatterNdTilingData* __restrict tilingData)
{
    if (blockIdx < tilingData->clrBlockNum) {
        InitOutput<PARAMS_T>(clrGm[tilingData->clrBlockTilingSize * blockIdx], this->currClrBlockTilingSize, 0);
    }
    SyncAll();
    if (blockIdx < tilingData->blockNum) {
        LocalTensor<TYPE_T> strideList = strideListBuf.Get<TYPE_T>();
        LocalTensor<TYPE_T> outputShape = outputShapeBuf.Get<TYPE_T>();
        for (uint32_t i = 0; i < MAX_RANK_COUNT; i++) {
            strideList.SetValue(i, static_cast<TYPE_T>(tilingData->strideList[i]));
        }
        for (uint32_t i = 0; i < MAX_SHAPE_RANK; i++) {
            outputShape.SetValue(i, static_cast<TYPE_T>(tilingData->outPutShape[i]));
        }
        // DataSyncBarrier<MemDsbT::UB>();

        for (auto loop = 0; loop < indicesLoop; loop++) {
            uint32_t curIndicesNum = 0;
            uint32_t updateLoopNum = 0;
            uint32_t updateTailNum = 0;
            if (loop != indicesLoop - 1) {
                curIndicesNum = tilingData->ubIndicesFactor;
                updateLoopNum = tilingData->normBlockUbLoop;
                updateTailNum = tilingData->normBlockUbTailNum;
            } else {
                curIndicesNum = indicesTailNum;
                updateLoopNum = updateTailLoopNum;
                updateTailNum = updateTailTailNum;
            }
            LocalTensor<INDICES_T> idxLocal = inQueIdx.AllocTensor<INDICES_T>();
            DataCopyExtParams idxCopyParams{
                1, static_cast<uint32_t>(curIndicesNum * tilingData->rankSize * sizeof(INDICES_T)), 0, 0, 0};
            DataCopyPadExtParams<INDICES_T> idxPadParams{false, 0, 0, 0};
            DataCopyPad(idxLocal, idxGm[(indicesOffset + loop * tilingData->ubIndicesFactor) * tilingData->rankSize],
                        idxCopyParams, idxPadParams);
            inQueIdx.EnQue(idxLocal);
            idxLocal = inQueIdx.DeQue<INDICES_T>();
            event_t eventIdMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToS);
            WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToS);
            // event_t eventIdMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
            // SetFlag<HardEvent::MTE3_S>(eventIdMTE3ToS);
            // WaitFlag<HardEvent::MTE3_S>(eventIdMTE3ToS);
            // todo：在这里插入同步，要等所有索引搬完
            // todo：使用regbase编程计算真实的地址。使用循环进行测试
            LocalTensor<TYPE_T> xOffsetLocal = inQueXOffset.AllocTensor<TYPE_T>();
            ScatterOffsetUtils::ComputeOutOfset<INDICES_T, TYPE_T>(idxLocal, xOffsetLocal, strideList, outputShape,
                                                                   curIndicesNum * tilingData->rankSize,
                                                                   tilingData->rankSize);
            // for (uint32_t idxToOffset = 0; idxToOffset < curIndicesNum; idxToOffset++) {
            //     TYPE_T idx = 0;
            //     bool outOfBound = false;
            //     for (TYPE_T dim = 0; dim < tilingData->rankSize; ++dim) {
            //         INDICES_T indiceVal = idxLocal.GetValue(idxToOffset * tilingData->rankSize + dim);
            //         outOfBound |= (static_cast<TYPE_T>(indiceVal) < 0 ||
            //                        static_cast<TYPE_T>(indiceVal) >= outputShape.GetValue(dim));
            //         idx += static_cast<TYPE_T>(indiceVal) * static_cast<TYPE_T>(strideList.GetValue(dim));
            //     }
            //     if (!outOfBound) {
            //         TYPE_T dst = static_cast<TYPE_T>(idx * tilingData->sliceSize);
            //         xOffsetLocal(idxToOffset) = dst;
            //     } else {
            //         xOffsetLocal(idxToOffset) = static_cast<TYPE_T>(-1);
            //     }
            // }
            // event_t eventIdSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
            // SetFlag<HardEvent::S_MTE3>(eventIdSToMTE3);
            // WaitFlag<HardEvent::S_MTE3>(eventIdSToMTE3);

            // todo：插入 v_s 同步，等待计算完成
            inQueXOffset.EnQue(xOffsetLocal);
            xOffsetLocal = inQueXOffset.DeQue<TYPE_T>();

            for (auto updateloop = 0; updateloop < updateLoopNum; updateloop++) {
                uint64_t updateOffset = (indicesOffset + loop * tilingData->ubIndicesFactor +
                                         updateloop * tilingData->ubSliceFactor) *
                                        tilingData->sliceSize;
                uint32_t curUpdateNum = updateloop == updateLoopNum - 1 ? updateTailNum : tilingData->ubSliceFactor;
                LocalTensor<PARAMS_T> xLocal = inQueX.AllocTensor<PARAMS_T>();
                DataCopyExtParams xCopyParams{static_cast<uint16_t>(curUpdateNum),
                                              static_cast<uint32_t>(tilingData->sliceSize * sizeof(PARAMS_T)), 0, 0, 0};
                DataCopyPadExtParams<PARAMS_T> xPadParams{false, 0, 0, 0};
                DataCopyPad(xLocal, xGm[updateOffset], xCopyParams, xPadParams);
                inQueX.EnQue(xLocal);
                xLocal = inQueX.DeQue<PARAMS_T>();
                for (uint32_t i = 0; i < curUpdateNum; i++) {
                    int64_t dstOffset = xOffsetLocal.GetValue(updateloop * tilingData->ubSliceFactor + i);
                    if (dstOffset != -1) {
                        SetAtomicAdd<PARAMS_T>();
                        DataCopyExtParams copyParams = {
                            static_cast<uint16_t>(1), static_cast<uint32_t>(tilingData->sliceSize * sizeof(PARAMS_T)),
                            static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
                        DataCopyPad(outputGm[dstOffset], xLocal[i * tilingData->oneSliceAlign], copyParams);
                        SetAtomicNone();
                    }
                }
                inQueX.FreeTensor(xLocal);
            }
            inQueXOffset.FreeTensor(xOffsetLocal);
            inQueIdx.FreeTensor(idxLocal);
            event_t eventIdSToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(eventIdSToMTE2);
            WaitFlag<HardEvent::V_MTE2>(eventIdSToMTE2);
        }
    }
}

} // namespace ScatterNdDmaSimd

#endif // SCATTER_ND_SMIT_H
