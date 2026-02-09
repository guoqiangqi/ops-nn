/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file masked_scatter_v2.h
 * \brief
 */
#ifndef __MASKED_SCATTER_V2_H__
#define __MASKED_SCATTER_V2_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "masked_scatter_v2_tiling_data.h"
#include "masked_scatter_v2_tiling_key.h"

namespace NsMaskedScatterV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class MaskedScatterV2 {
public:
    __aicore__ inline MaskedScatterV2() {};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mask, GM_ADDR updates, const MaskedScatterV2TilingData* tilingData)
    {
        BaseMemberDataInit(tilingData);
        xGm.SetGloalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(x) + xOffset, xBlockLength);
        maskGm.SetGloalBuffer(reinterpret_cast<__gm__ bool*>(mask) + maskOffset, maskBlockLength);
        updatesGm.SetGloalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(updates), updatesBlockLength);
        preMaskGm.SetGloalBuffer(reinterpret_cast<__gm__ bool*>(mask), preMaskBlockLength);

        pipe.InitBuffer(inQueuePreMask, BUFFER_NUM, preMaskTileLength * sizeof(bool));
        pipe.InitBuffer(inQueueMask, BUFFER_NUM, maskTileLength * sizeof(bool));
        pipe.InitBuffer(inQueueUpdates, BUFFER_NUM, maskTileLength * updatesLineLength * sizeof(dType));
        pipe.InitBuffer(outQueueX, BUFFER_NUM, maskTileLength * updatesLineLength * sizeof(dType));
        pipe.InitBuffer(maskBuf, BUFFER_NUM, totalMaskLength * sizeof(bool));
        pipe.InitBuffer(preMaskFp32Buf, BUFFER_NUM, totalMaskLength * sizeof(bool));
        pipe.InitBuffer(trueBuf, BUFFER_NUM, totalMaskLength * sizeof(float));
        pipe.InitBuffer(reduceWorkBuf, BUFFER_NUM, totalMaskLength * sizeof(float));
    }

    template <typename T>
    __aicore__ inline void MaskedScatterV2<T>::Process()
    {
        // 先计算前部分mask中True的数量
        PreMaskIndexProcess();
        int64_t tempMaskOffset = 0;
        int64_t updateOffset = updatesIndex * updatesLineLength;
        int64_t tempMaskTileLength = maskTileLength;
        for (uint32_t i = 0; i < circleNum; i++) {
            if (i == circleNum - 1 && tailMaskTileLength != 0) {
                tempMaskTileLength = tailMaskTileLength;
            }
            CommonCopyIn<bool>(inQueueMask, maskGm, offset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            Compute(updateOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            CopyOut(tempMaskOffset);
            tempMaskOffset = tempMaskOffset + tempMaskTileLength;
        }  
    }

private:
    _aicore__ inline void BaseMemberDataInit(const MaskedScatterV2TilingData* tilingData)
    {
        // 先从tilingData中获取数据
        loopNum = tilingData->loopNum;
        remainNum = tilingData->remainNum;
        isUpdateLengthExceed = tilingData->isUpdateLengthExceed;
        updatesLineLength = tilingData->updatesLineLength;
        maskTileLength = tilingData->maskTileLength;
        totalMaskLength = tilingData->totalMaskLength;

        if (remainNum == 0) {
            // premask
            totalPreMaskLength = loopNum * GetBlockIdx();
            // mask
            maskBlockLength = loopNum;
            maskOffset = loopNum * GetBlockIdx();
            // x
            xBlockLength = loopNum * updateLineLength;
            xOffset = loopNum * GetBlockIdx() * updateLineLength;
        } else {
            // premask
            totalPreMaskLength = GetBlockIdx() <= remainNum ?
                (loopNum + 1) * GetBlockIdx() : loopNum * GetBlockIdx() + remainNum;
            // mask
            maskBlockLength = GetBlockIdx() < remainNum ? loopNum + 1 : loopNum;
            maskOffset = GetBlockIdx() <= remainNum ?
                (loopNum + 1) * GetBlockIdx() : loopNum * GetBlockIdx() + remainNum;
            // x
            xBlockLength = GetBlockIdx() < remainNum ? (loopNum + 1) * updateLineLength : loopNum * updateLineLength;
            xOffset = GetBlockIdx() <= remainNum ? (loopNum + 1) * GetBlockIdx() * updateLineLength :
                (loopNum * GetBlockIdx() + remainNum) * updateLineLength;
        }

        // updates和preMask的blockLength为总长，offset为0
        updatesBlockLength = tilingData->totalMaskLength * updatesLineLength;
        preMaskBlockLength = tilingData->totalMaskLength;

        // 核内按照mask-x切分
        circleNum = CeilDiv(maskBlockLength, maskTileLength);
        tailMaskTileLength = maskBlockLength % maskTileLength;
    }

    __aicore__ inline int64_t ComputeMaskTrue(TQue<QuePosition::VECIN, BUFFER_NUM>& inQueueData, uint32_t calCount)
    {
        LocalTensor<uint8_t> maskTemp = maskBuf.Get<uint8_t>();
        LocalTensor<float> maskFp32Temp = preMaskFp32Buf.Get<float>();
        trueTensor = trueBuf.Get<bool>();
        LocalTensor<bool> maskLocal = inQueueData.DeQue<bool>();
        Duplicate(zeroTensor, 0.0f, calCount);
        Duplicate(oneTensor, 1.0f, calCount);

        Compare(maskTemp, maskLocal, trueTensor, CMPMODE::EQ, calCount);      
        Select(maskFp32Temp, maskTemp, oneTensor, zeroTensor, SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
        
        LocalTensor<float> reduceLocalBuf = reduceWorkBuf.Get<float>();
        ReduceSum<float>(maskFp32Temp, maskFp32Temp, reduceLocalBuf, calCount); // 使用存疑

        inQueueData.FreeTensor(maskLocal);
        return maskFp32Temp.GetValue(0);
    }
    
    __aicore__ inline void PreMaskIndexProcess()
    {
        // 初始化preMaskTileLength @todo：需要考虑32字节对齐
        int64_t totalPreMaskDataLength = totalPreMaskLength * sizeof(bool);
        int64_t preMaskLoopNum = 0;
        int64_t tailPreMaskTileLength = 0;
        if (totalPreMaskDataLength <= ubSize) {
            preMaskLoopNum = 1;
            preMaskTileLength = totalPreMaskLength / sizeof(bool);
            tailPreMaskTileLength = preMaskTileLength;            
        } else {
            preMaskLoopNum = CeilDiv(totalPreMaskDataLength, ubSize);
            preMaskTileLength = ubSize / sizeof(bool);
            tailPreMaskTileLength = ubSize % totalPreMaskDataLength / sizeof(bool);
        }
        
        int64_t offset = 0;
        int64_t tempMaskTileLength = preMaskTileLength;
        for (uint32_t i = 0; i < preMaskLoopNum; i++) {
            if (i == preMaskLoopNum - 1 && tailPreMaskTileLength != 0) {
                tempMaskTileLength = tailPreMaskTileLength;
            }         
            CommonCopyIn<bool>(inQueuePreMask, preMaskGm, offset, tempMaskTileLength);
            offset = offset + tempMaskTileLength;
            updatesIndex = updatesIndex + ComputeMaskTrue(inQueuePreMask, tempMaskTileLength);
        }       
    }

    template <typename T>
    __aicore__ inline void MaskedScatterV2<T>::CopyOut(int64_t tempMaskOffset)
    {
        LocalTensor<dtype> xLocal = outQueueX.DeQue<dtype>();
        LocalTensor<bool> maskLocal = inQueueMask.DeQue<bool>();
        DataCopyExtParams outCopyOutParams;
        outCopyOutParams.blockCount = 1;
        outCopyOutParams.blockLength = updatesLineLength * sizeof(dtype);
        outCopyOutParams.dstStride = 0;
        outCopyOutParams.srcStride = 0;
        outCopyOutParams.rsv = 0;
        for (uint32_t i = 0; i < maskLocal.GetSize();i++) {
            if (maskLocal.GetValue(i)) {
                DataCopyPad(xGm[(tempMaskOffset + i) * updatesLineLength], xLocal[updatesIndex * updatesLineLength], outCopyOutParams);
                updatesIndex++;
            }
        }
        
        outQueueX.FreeTensor(xLocal);
    }

    template <typename T>
    __aicore__ inline void MaskedScatterV2<T>::Compute(int64_t updateOffset, int64_t maskTileNum)
    {
        if (isUpdateLengthExceed) {

        } else {
            // 根据true的数量单次搬入多行updates
            int64_t trueNum = ComputeMaskTrue(inQueueMask, maskTileNum);
            int64_t tempUpdatesLength = updatesTileLength * trueNum;
            CommonCopyIn(inQueueUpdates, updatesGm, updateOffset, tempUpdatesLength);
            updateOffset = updateOffset + tempUpdatesLength;
            LocalTensor<dtype> xLocal = inQueueUpdates.DeQue<dtype>();
            outQueueX.EnQue<dtype>(xLocal); // todo: 存疑       
        }
    }

private:

    int64_t xOffset, xBlockLength, maskOffset, maskBlockLength, updatesOffset, updatesBlockLength, preMaskBlockLength;
    int64_t preMaskTileLength, tailPreMaskTileLength, maskTileLength, xTileLength, tailMaskTileLenth;
    int64_t updatesIndex, preMaskLoopNum; // 前部分mask中True的数量
    LocalTensor<float> zeroTensor, oneTensor;
    int64_t remainNum, loopNum, ubSize, circleNum;

    // --------------------
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePreMask;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueMask;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueUpdates;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueX;

    GlobalTensor<dType> xGm, maskGm, updatesGm, preMaskGm;

    int64_t xOffset, xBlockLength, maskOffset, maskBlockLength, updatesBlockLength, preMaskBlockLength;
    int64_t maskTileLength, updatesLineLength, totalPreMaskLength, preMaskTileLength, totalMaskLength;
    int64_t updatesIndex = 0;
    TBuf<QuePosition::VECCALC> maskBuf, preMaskFp32Buf, trueBuf, reduceWorkBuf;
};

} // namespace NsMaskedScatterV2
#endif // MASKED_SCATTER_V2_H