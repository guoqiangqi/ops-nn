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
#include "masked_scatter_v2_base.h"

namespace MaskedScatterV2NS {

using namespace AscendC;

class MaskedScatterV2 {
public:
    __aicore__ inline MaskedScatterV2() {};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y, const MaskedScatterV2TilingData* tilingData)
    {
        AscendC::PRINTF("MaskedScatterV2 kernerl start");
        BaseMemberDataInit(tilingData);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(x) + xOffset, xBlockLength);
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask) + maskOffset, maskBlockLength);
        updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(updates), updatesBlockLength);
        preMaskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask), preMaskBlockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(x) + xOffset, xBlockLength);

        pipe.InitBuffer(inQueuePreMask, BUFFER_NUM, preMaskTileLength * sizeof(bool));
        pipe.InitBuffer(inQueueMask, BUFFER_NUM, maskTileLength * sizeof(bool));
        pipe.InitBuffer(inQueueUpdates, BUFFER_NUM, maskTileLength * updateLineLength * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueX, BUFFER_NUM, maskTileLength * updateLineLength * sizeof(DTYPE_X));
        pipe.InitBuffer(oneBuf, BUFFER_NUM * totalMaskLength * sizeof(float));
        pipe.InitBuffer(zeroBuf, BUFFER_NUM * totalMaskLength * sizeof(float));
        pipe.InitBuffer(maskBuf, BUFFER_NUM * totalMaskLength * sizeof(bool));
        pipe.InitBuffer(preMaskFp32Buf, BUFFER_NUM * totalMaskLength * sizeof(bool));
        pipe.InitBuffer(trueBuf, BUFFER_NUM * totalMaskLength * sizeof(float));
        pipe.InitBuffer(reduceWorkBuf, BUFFER_NUM * totalMaskLength * sizeof(float));
        pipe.InitBuffer(calInt32Buf, BUFFER_NUM * totalMaskLength * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        // 先计算前部分mask中True的数量
        PreMaskIndexProcess();
        uint64_t tempMaskOffset = 0;
        uint64_t updateOffset = updatesIndex * updateLineLength;
        uint64_t tempMaskTileLength = maskTileLength;
        for (uint64_t i = 0; i < circleNum; i++) {
            if (i == circleNum - 1 && tailMaskTileLength != 0) {
                tempMaskTileLength = tailMaskTileLength;
            }
            CommonCopyIn<bool>(inQueueMask, maskGm, tempMaskOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            Compute(updateOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            CopyOut(tempMaskOffset);
            tempMaskOffset = tempMaskOffset + tempMaskTileLength;
        }  
    }

private:
    __aicore__ inline void BaseMemberDataInit(const MaskedScatterV2TilingData* tilingData)
    {
        // 先从tilingData中获取数据
        loopNum = tilingData->loopNum;
        remainNum = tilingData->remainNum;
        isUpdateLengthExceed = tilingData->isUpdateLengthExceed;
        updateLineLength = tilingData->updateLineLength;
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
        updatesBlockLength = tilingData->totalMaskLength * updateLineLength;
        preMaskBlockLength = tilingData->totalMaskLength;

        // 核内按照mask-x切分
        circleNum = CeilDiv(maskBlockLength, maskTileLength);
        tailMaskTileLength = maskBlockLength % maskTileLength;
    }

    __aicore__ inline uint64_t ComputeMaskTrue(TQue<QuePosition::VECIN, BUFFER_NUM>& inQueueData, uint64_t calCount)
    {
        LocalTensor<uint8_t> maskTemp = maskBuf.Get<uint8_t>();
        LocalTensor<float> maskFp32Temp = preMaskFp32Buf.Get<float>();
        LocalTensor<bool> trueTensor = trueBuf.Get<bool>();
        LocalTensor<bool> maskLocal = inQueueData.DeQue<bool>();
        LocalTensor<float> zeroTensor = zeroBuf.Get<float>();
        LocalTensor<float> oneTensor = oneBuf.Get<float>();
        LocalTensor<int32_t> calInt32Temp = calInt32Buf.Get<int32_t>();
        Duplicate(zeroTensor, 0.0f, calCount);
        Duplicate(oneTensor, 1.0f, calCount);

        Compare(maskTemp, maskLocal, trueTensor, CMPMODE::EQ, calCount);      
        Select(maskFp32Temp, maskTemp, oneTensor, zeroTensor, SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
        
        LocalTensor<float> reduceLocalBuf = reduceWorkBuf.Get<float>();
        ReduceSum<float>(maskFp32Temp, maskFp32Temp, reduceLocalBuf, calCount); // 使用存疑
        Cast(calInt32Temp, maskFp32Temp, RoundMode::CAST_RINT, calCount);

        inQueueData.FreeTensor(maskLocal);
        return static_cast<uint64_t>(calInt32Temp.GetValue(0));

        LocalTensor<float> maskFp32Temp = preMaskFp32Buf.Get<float>();
        LocalTensor<float> reduceLocalBuf = reduceWorkBuf.Get<float>();
        LocalTensor<bool> maskLocal = inQueueData.DeQue<bool>();
        LocalTensor<float> maskLocalFp32 = maskLocal.ReinterpretCast<float>();
        LocalTensor<int32_t> calInt32Temp = calInt32Buf.Get<int32_t>();

        ReduceSum<float>(maskFp32Temp, maskLocalFp32, reduceLocalBuf, calCount);
        Cast(calInt32Temp, maskFp32Temp, RoundMode::CAST_RINT, calCount);

        inQueueData.FreeTensor(maskLocal);
        return static_cast<uint64_t>(calInt32Temp.GetValue(0));
    }
    
    __aicore__ inline void PreMaskIndexProcess()
    {
        // 初始化preMaskTileLength @todo：需要考虑32字节对齐
        uint64_t totalPreMaskDataLength = totalPreMaskLength * sizeof(bool);
        uint64_t preMaskLoopNum = 0;
        uint64_t tailPreMaskTileLength = 0;
        if (totalPreMaskDataLength <= ubSize) {
            preMaskLoopNum = 1;
            preMaskTileLength = totalPreMaskLength / sizeof(bool);
            tailPreMaskTileLength = preMaskTileLength;            
        } else {
            preMaskLoopNum = CeilDiv(totalPreMaskDataLength, ubSize);
            preMaskTileLength = ubSize / sizeof(bool);
            tailPreMaskTileLength = ubSize % totalPreMaskDataLength / sizeof(bool);
        }
        
        uint64_t offset = 0;
        uint64_t tempMaskTileLength = preMaskTileLength;
        for (uint64_t i = 0; i < preMaskLoopNum; i++) {
            if (i == preMaskLoopNum - 1 && tailPreMaskTileLength != 0) {
                tempMaskTileLength = tailPreMaskTileLength;
            }         
            CommonCopyIn<bool>(inQueuePreMask, preMaskGm, offset, tempMaskTileLength);
            offset = offset + tempMaskTileLength;
            updatesIndex = updatesIndex + ComputeMaskTrue(inQueuePreMask, tempMaskTileLength);
        }       
    }

    __aicore__ inline void CopyOut(uint64_t tempMaskOffset)
    {
        LocalTensor<DTYPE_X> xLocal = outQueueX.DeQue<DTYPE_X>();
        LocalTensor<bool> maskLocal = inQueueMask.DeQue<bool>();
        DataCopyExtParams outCopyOutParams;
        outCopyOutParams.blockCount = 1;
        outCopyOutParams.blockLen = updateLineLength * sizeof(DTYPE_X);
        outCopyOutParams.dstStride = 0;
        outCopyOutParams.srcStride = 0;
        outCopyOutParams.rsv = 0;
        for (uint64_t i = 0; i < maskLocal.GetSize();i++) {
            if (maskLocal.GetValue(i)) {
                DataCopyPad(yGm[(tempMaskOffset + i) * updateLineLength], xLocal[updatesIndex * updateLineLength], outCopyOutParams);
                updatesIndex++;
            }
        }
        
        outQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void Compute(uint64_t updateOffset, uint64_t maskTileNum)
    {
        if (isUpdateLengthExceed) {
            return;
        } else {
            // 根据true的数量单次搬入多行updates
            uint64_t trueNum = ComputeMaskTrue(inQueueMask, maskTileNum);
            uint64_t tempUpdateLength = updateTileLength * trueNum;
            CommonCopyIn(inQueueUpdates, updatesGm, updateOffset, tempUpdateLength);
            updateOffset = updateOffset + tempUpdateLength;
            LocalTensor<DTYPE_X> xLocal = inQueueUpdates.DeQue<DTYPE_X>();
            outQueueX.EnQue<DTYPE_X>(xLocal); // todo: 存疑       
        }
    }

private:
    TPipe pipe;    
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePreMask;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueMask;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueUpdates;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueX;
    TBuf<QuePosition::VECCALC> oneBuf, zeroBuf, maskBuf, preMaskFp32Buf, trueBuf, reduceWorkBuf, calInt32Buf;

    GlobalTensor<DTYPE_X> xGm, updatesGm, yGm;
    GlobalTensor<bool> maskGm, preMaskGm;

    uint64_t xOffset, xBlockLength, maskOffset, maskBlockLength, updatesBlockLength, preMaskBlockLength;
    uint64_t maskTileLength, tailMaskTileLength, updateLineLength, updateTileLength, totalPreMaskLength, preMaskTileLength, totalMaskLength;
    uint64_t circleNum, loopNum, remainNum, ubSize;
    uint64_t updatesIndex = 0;
    bool isUpdateLengthExceed;
};

} // namespace NsMaskedScatterV2
#endif // MASKED_SCATTER_V2_H