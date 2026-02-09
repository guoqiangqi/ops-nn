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

class MaskedScatterV2 : public MaskedScatterV2Base {
public:
    __aicore__ inline MaskedScatterV2(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y, const MaskedScatterV2TilingData* tilingData)
    {
        AscendC::PRINTF("MaskedScatterjjwV2 kernerl start");
        BaseMemberDataInit(tilingData);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(x) + xBlockOffset, xBlockLength);
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask) + maskBlockOffset, maskBlockLength);
        updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(updates), totalUpdatesNum);
        preMaskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask), totalPreMaskLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(y) + xBlockOffset, xBlockLength);

        pipe.InitBuffer(inQueuePreMask, BUFFER_NUM, alignedPreMaskTileLength * sizeof(bool));
        pipe.InitBuffer(inQueueMask, BUFFER_NUM, alignedTotalMaskLengthB * sizeof(bool));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, alignedTotalUpdatesNum * sizeof(DTYPE_X));
        pipe.InitBuffer(maskFp32Buf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(float));
        pipe.InitBuffer(reduceWorkBuf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(float));
        pipe.InitBuffer(calInt32Buf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(int32_t));
        pipe.InitBuffer(maskLocalHfBuf, BUFFER_NUM * alignedTotalMaskLengthHf * sizeof(half));
        pipe.InitBuffer(maskLocalFp32Buf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(float));
        if (updatesLineNum == 1) {
            pipe.InitBuffer(outQueueX, BUFFER_NUM, alignedTotalUpdatesNum * sizeof(DTYPE_X));
        }
    }

    __aicore__ inline void Process()
    {
        maskLocal = inQueueMask.AllocTensor<bool>();
        preMaskLocal = inQueuePreMask.AllocTensor<bool>();
        updatesLocal = outQueueY.AllocTensor<DTYPE_X>();
        if (updatesLineNum == 1) {
            xLocal = outQueueX.AllocTensor<DTYPE_X>();
        }
        PreparePreMaskIndex();
        uint32_t tempMaskOffset = 0;
        uint32_t updateOffset = updatesIndex * updatesLineNum;
        uint32_t tempMaskTileLength = maskTileLength;

        for (uint32_t i = 0; i < circleNum; i++) {
            if (i == circleNum - 1 && tailMaskTileLength != 0) {
                tempMaskTileLength = tailMaskTileLength;
            }
            CommonCopyIn<bool>(maskLocal, maskGm, tempMaskOffset, tempMaskTileLength);
            if (updatesLineNum == 1) { 
                PipeBarrier<PIPE_ALL>();
                CommonCopyIn<DTYPE_X>(xLocal, xGm, tempMaskOffset, tempMaskTileLength);
            }
            PipeBarrier<PIPE_ALL>();
            Compute(updateOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            CopyOut(tempMaskOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            tempMaskOffset += tempMaskTileLength;
        }
        inQueueMask.FreeTensor(maskLocal);
        inQueuePreMask.FreeTensor(preMaskLocal);
        outQueueY.FreeTensor(updatesLocal);
        if (updatesLineNum == 1) {
            outQueueX.FreeTensor(xLocal);
        }
    }

private:
    __aicore__ inline void BaseMemberDataInit(const MaskedScatterV2TilingData* tilingData)
    {
        // 先从tilingData中获取数据
        loopNum = tilingData->loopNum;
        remainNum = tilingData->remainNum;
        updatesLineNum = tilingData->updatesLineNum;
        maskTileLength = tilingData->maskTileLength;
        totalUpdatesNum = tilingData->totalUpdatesNum;

        uint32_t blockIdx = GetBlockIdx();

        if (updatesLineNum == 1) {
            maskTileLength = 1024;
        }

        uint32_t blockIdx = GetBlockIdx();
        if (remainNum == 0) {
            totalPreMaskLength = loopNum * blockIdx;
            maskBlockLength = loopNum;
            maskBlockOffset = loopNum * blockIdx;
            xBlockLength = loopNum * updatesLineNum;
            xBlockOffset = loopNum * blockIdx * updatesLineNum;
        } else {
            totalPreMaskLength = blockIdx <= remainNum ? (loopNum + 1) * blockIdx : loopNum * blockIdx + remainNum;
            maskBlockLength = blockIdx < remainNum ? loopNum + 1 : loopNum;
            maskBlockOffset = blockIdx <= remainNum ? (loopNum + 1) * blockIdx : loopNum * blockIdx + remainNum;
            xBlockLength = blockIdx < remainNum ? (loopNum + 1) * updatesLineNum : loopNum * updatesLineNum;
            xBlockOffset = blockIdx <= remainNum ? (loopNum + 1) * blockIdx * updatesLineNum : (loopNum * blockIdx + remainNum) * updatesLineNum;
        }

        // prepare preMask compute
        if (totalPreMaskLength < MAX_MASK_CYCLE_NUM) {
            preMaskComputeNum = totalPreMaskLength;
            preMaskLoopNum = 1;
            tailPreMaskNum = 0;
        } else {
            preMaskComputeNum = MAX_MASK_CYCLE_NUM;
            preMaskLoopNum = CeilDiv(totalPreMaskLength, MAX_MASK_CYCLE_NUM);
            tailPreMaskNum = totalPreMaskLength % MAX_MASK_CYCLE_NUM;
        }

        // prepare mask compute
        circleNum = CeilDiv(maskBlockLength, maskTileLength);
        tailMaskTileLength = maskBlockLength % maskTileLength;

        uint32_t maxMaskComputeNum = maskTileLength >= preMaskComputeNum > maskTileLength : preMaskComputeNum;
        alignedPreMaskTileLength = CeilAlign(preMaskComputeNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(bool)));
        alignedUpdatesLineNum = CeilAlign(updatesLineNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(DTYPE_X)));
        alignedTotalMaskLengthB = CeilAlign(maskTileLength, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(bool)));
        alignedTotalMaskLengthFp32 = CeilAlign(maxMaskComputeNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(float)));
        alignedTotalMaskLengthHf = CeilAlign(maxMaskComputeNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(half)));
        alignedTotalUpdatesNum = CeilAlign(maskTileLength * updatesLineNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(DTYPE_X)));
    }

    __aicore__ inline void Compute(uint32_t& updateOffset, uint32_t maskCount)
    {
        uint32_t maskTrueCount = ComputeMaskTrueCount(maskLocal, maskCount);
        PipeBarrier<PIPE_ALL>();
        uint32_t tempUpdateLength = updatesLineNum * maskTrueCount;
        if (updatesLineNum == 1) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(maskTrueCount * updatesLineNum * sizeof(DTYPE_X)), 0, 0, 0};
            DataCopyPadExtParams<DTYPE_X> padParams{false, 0, 0, 0};
            DataCopyPad(updatesLocal, updatesGm[updateOffset], copyParams, padParams);
        } else {
            DataCopyExtParams copyParams{static_cast<uint16_t>(maskTrueCount), static_cast<uint32_t>(updatesLineNum * sizeof(DTYPE_X)), 0, 0, 0};
            DataCopyPadExtParams<DTYPE_X> padParams{false, 0, 0, 0};
            DataCopyPad(updatesLocal, updatesGm[updateOffset], copyParams, padParams);
        }
        
        PipeBarrier<PIPE_ALL>();
        updateOffset = updateOffset + tempUpdateLength;
    }

    __aicore__ inline void CopyOut(uint32_t maskOffset, uint32_t maskCount)
    {
        if (updatesLineNum == 1) {
            const uin32_t LOOP_SIZE = 8;
            DTYPE_X updatesCache[LOOP_SIZE];
            uint64_t loopNum = CeilDiv(maskCount, LOOP_SIZE);
            auto maskUbAddress = reinterpret_cast<__ubuf__ bool *>(maskLocal.GetPhyAddr(0));
            auto xUbAddress = reinterpret_cast<__ubuf__ DTYPE_X *>(xLocal.GetPhyAddr(0));
            auto updatesUbAddress = reinterpret_cast<__ubuf__ DTYPE_X *>(updatesLocal.GetPhyAddr(0));
            uint32_t index = 0;
            uint32_t xOffset = 0;
            for(uint32_t i = 0; i < loopNum; i++) {
                for (uint32_t j = 0; j < LOOP_SIZE; j++) {
                    bool isUpdate = *(maskUbAddress + (i * LOOP_SIZE + j));
                    if (isUpdate) {
                        updatesCache[j] = *(updatesUbAddress + index);
                        index++;
                    } else {
                        updatesCache[j] = *(xUbAddress + (i * LOOP_SIZE + j));
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outCopyOutParams;
            outCopyOutParams.blockCount = 1;
            outCopyOutParams.blockLen = maskCount * sizeof(DTYPE_X);
            outCopyOutParams.dstStride = 0;
            outCopyOutParams.srcStride = 0;
            outCopyOutParams.rsv = 0;
            DataCopyPad(yGm[maskOffset], xLocal, outCopyOutParams);
        } else {
            DataCopyExtParams outCopyOutParams;
            outCopyOutParams.blockCount = 1;
            outCopyOutParams.blockLen = updatesLineNum * sizeof(DTYPE_X);
            outCopyOutParams.dstStride = 0;
            outCopyOutParams.srcStride = 0;
            outCopyOutParams.rsv = 0;

            uint32_t index = 0;
            for (uint32_t i = 0; i < maskCount; i++) {
                if (maskLocal.GetValue(i)) {
                    DataCopyPad(
                        yGm[(maskOffset + i) * updatesLineNum], updatesLocal[index * alignedUpdatesLineNum], outCopyOutParams);
                    index++;
                }
            }
        }
    }

private:
    uint32_t maskTileLength, alignedTotalUpdatesNum;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueX;
    LocalTensor<bool> xLocal;
};

} // namespace MaskedScatterV2NS
#endif // MASKED_SCATTER_V2_H