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
 * \file masked_scatter_v2_exceed.h
 * \brief
 */
#ifndef __MASKED_SCATTER_V2_EXCEED_H__
#define __MASKED_SCATTER_V2_EXCEED_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "masked_scatter_v2_base.h"

namespace MaskedScatterV2NS {

class MaskedScatterV2Exceed : public MaskedScatterV2Base {
public:
    __aicore__ inline MaskedScatterV2Exceed(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y, const MaskedScatterV2TilingData* tilingData)
    {
        BaseMemberDataInit(tilingData);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(x) + xBlockOffset, xBlockLength);
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask) + maskBlockOffset, maskBlockLength);
        updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(updates), totalUpdatesNum);
        preMaskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask), totalPreMaskLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(y) + xBlockOffset, xBlockLength);

        pipe.InitBuffer(inQueuePreMask, BUFFER_NUM, alignedPreMaskTileLength * sizeof(bool));
        pipe.InitBuffer(inQueueMask, BUFFER_NUM, alignedMaskLengthB * sizeof(bool));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, MAX_UPDATES_CYCLE_LEN);
        pipe.InitBuffer(maskFp32Buf, BUFFER_NUM * alignedMaskLengthFp32 * sizeof(float));
        pipe.InitBuffer(reduceWorkBuf, BUFFER_NUM * alignedMaskLengthFp32 * sizeof(float));
        pipe.InitBuffer(calInt32Buf, BUFFER_NUM * alignedMaskLengthFp32 * sizeof(int32_t));
        pipe.InitBuffer(maskLocalHfBuf, BUFFER_NUM * alignedMaskLengthHf * sizeof(half));
        pipe.InitBuffer(maskLocalFp32Buf, BUFFER_NUM * alignedMaskLengthFp32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        maskLocal = inQueueMask.AllocTensor<bool>();
        preMaskLocal = inQueuePreMask.AllocTensor<bool>();
        updatesLocal = outQueueY.AllocTensor<DTYPE_X>();
        PreparePreMaskIndex();
        uint32_t tempmaskBlockOffset = 0;
        uint32_t updateOffset = updatesIndex * updatesLineNum;
        uint32_t tempMaskTileLength = MAX_MASK_CYCLE_NUM;

        for (uint32_t i = 0; i < circleNum; i++) {
            if (i == circleNum - 1 && tailMaskTileLength != 0) {
                tempMaskTileLength = tailMaskTileLength;
            }
            Compute(updateOffset, tempmaskBlockOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
        }
        inQueueMask.FreeTensor(maskLocal);
        inQueuePreMask.FreeTensor(preMaskLocal);
        outQueueY.FreeTensor(updatesLocal);
    }

private:
    __aicore__ inline void BaseMemberDataInit(const MaskedScatterV2TilingData* tilingData)
    {
        loopNum = tilingData->loopNum;
        remainNum = tilingData->remainNum;
        updatesLineNum = tilingData->updatesLineNum;
        totalUpdatesNum = tilingData->totalUpdatesNum;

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
        circleNum = CeilDiv(maskBlockLength, MAX_MASK_CYCLE_NUM);
        tailMaskTileLength = maskBlockLength % MAX_MASK_CYCLE_NUM;

        // prepare updates compute
        if (updatesLineNum * sizeof(DTYPE_X) <= MAX_UPDATES_CYCLE_LEN) {
            updatesLoopNum = 1;
            updatesComputeNum = updatesLineNum;
            tailUpdatesComputeNum = 0;
        } else {
            updatesComputeNum = MAX_UPDATES_CYCLE_LEN / sizeof(DTYPE_X);
            updatesLoopNum = CeilDiv(updatesLineNum, updatesComputeNum);
            tailUpdatesComputeNum = updatesLineNum % updatesComputeNum;
        }

        alignedPreMaskTileLength = CeilAlign(preMaskComputeNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(bool)));
        alignedUpdatesLineNum = CeilAlign(updatesLineNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(DTYPE_X)));
        alignedMaskLengthB = CeilAlign(MAX_MASK_CYCLE_NUM, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(bool)));
        alignedMaskLengthFp32 = CeilAlign(preMaskComputeNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(float)));
        alignedMaskLengthHf = CeilAlign(preMaskComputeNum, static_cast<uint32_t>(ONE_BLK_SIZE / sizeof(half)));
    }

    __aicore__ inline void Compute(uint32_t& updateOffset, uint32_t& maskOffset, uint32_t maskTileNum)
    {
        CommonCopyIn<bool>(maskLocal, maskGm, maskOffset, maskTileNum);
        for (uint32_t i = 0; i < maskTileNum; i++) {
            if (maskLocal.GetValue(i)) {
                uint32_t tempUpdatesComputeNum = updatesComputeNum;
                uint32_t tempUpdatesOffset = 0;
                for (uint32_t j = 0; j < updatesLoopNum; j++) {
                    if (j == updatesLoopNum - 1 && tailUpdatesComputeNum != 0) {
                        tempUpdatesComputeNum = tailUpdatesComputeNum;
                    }
                    DataCopyExtParams copyParams{1, static_cast<uint32_t>(tempUpdatesComputeNum * sizeof(DTYPE_X)), 0, 0, 0};
                    DataCopyPadExtParams<DTYPE_X> padParams{false, 0, 0, 0};
                    DataCopyPad(updatesLocal, updatesGm[updateOffset + tempUpdatesOffset], copyParams, padParams);
                    PipeBarrier<PIPE_ALL>();
                    CopyOut(maskOffset, maskTileNum, tempUpdatesComputeNum, tempUpdatesOffset);
                    PipeBarrier<PIPE_ALL>();
                    tempUpdatesOffset += tempUpdatesComputeNum;
                }
                updateOffset += updatesLineNum;
            }
            maskOffset++;
        }
    }

    __aicore__ inline void CopyOut(uint32_t maskOffset, uint32_t maskCount, uint32_t updatesCopyNum, uint32_t updatesOffset)
    {
        DataCopyExtParams outCopyOutParams;
        outCopyOutParams.blockCount = 1;
        outCopyOutParams.blockLen = updatesCopyNum * sizeof(DTYPE_X);
        outCopyOutParams.dstStride = 0;
        outCopyOutParams.srcStride = 0;
        outCopyOutParams.rsv = 0;
        DataCopyPad(yGm[maskOffset * updatesLineNum + updatesOffset], updatesLocal, outCopyOutParams);
    }

private:
    uint32_t updatesLoopNum, updatesComputeNum, tailUpdatesComputeNum;
};

} // namespace MaskedScatterV2NS
#endif // __MASKED_SCATTER_V2_EXCEED_H__