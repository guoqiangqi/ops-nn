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

class MaskedScatterV2 {
public:
    __aicore__ inline MaskedScatterV2(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y, const MaskedScatterV2TilingData* tilingData)
    {
        AscendC::PRINTF("MaskedScatterjjwV2 kernerl start");
        BaseMemberDataInit(tilingData);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(x) + xOffset, xBlockLength);
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask) + maskOffset, maskBlockLength);
        updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(updates), updatesBlockLength);
        preMaskGm.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(mask), preMaskBlockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X*>(y) + xOffset, xBlockLength);

        pipe.InitBuffer(inQueuePreMask, BUFFER_NUM, alignedPreMaskTileLength * sizeof(bool));
        pipe.InitBuffer(inQueueMask, BUFFER_NUM, alignedTotalMaskLengthB * sizeof(bool));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, alignedTotalUpdatesNum * sizeof(DTYPE_X));
        pipe.InitBuffer(preMaskFp32Buf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(float));
        pipe.InitBuffer(reduceWorkBuf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(float));
        pipe.InitBuffer(calInt32Buf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(int32_t));
        pipe.InitBuffer(maskLocalHfBuf, BUFFER_NUM * alignedTotalMaskLengthHf * sizeof(half));
        pipe.InitBuffer(maskLocalFp32Buf, BUFFER_NUM * alignedTotalMaskLengthFp32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        maskLocal = inQueueMask.AllocTensor<bool>();
        preMaskLocal = inQueuePreMask.AllocTensor<bool>();
        updatesLocal = outQueueY.AllocTensor<DTYPE_X>();
        PreparePreMaskIndex();
        uint64_t tempMaskOffset = 0;
        uint64_t updateOffset = updatesIndex * updatesLineNum;
        uint64_t tempMaskTileLength = maskTileLength;

        for (uint64_t i = 0; i < circleNum; i++) {
            if (i == circleNum - 1 && tailMaskTileLength != 0) {
                tempMaskTileLength = tailMaskTileLength;
            }
            CommonCopyIn<bool>(maskLocal, maskGm, tempMaskOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            Compute(updateOffset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            CopyOut(tempMaskOffset, tempMaskTileLength);
            tempMaskOffset = tempMaskOffset + tempMaskTileLength;
        }
        inQueueMask.FreeTensor(maskLocal);
        inQueuePreMask.FreeTensor(preMaskLocal);
        outQueueY.FreeTensor(updatesLocal);
    }

private:
    __aicore__ inline void BaseMemberDataInit(const MaskedScatterV2TilingData* tilingData)
    {
        // 先从tilingData中获取数据
        loopNum = tilingData->loopNum;
        remainNum = tilingData->remainNum;
        updatesLineNum = tilingData->updatesLineNum;
        maskTileLength = tilingData->maskTileLength;
        totalMaskLength = tilingData->totalMaskLength;
        ubSize = tilingData->ubSize;
        alignedUpdatesLineNum = CeilAlign(updatesLineNum, static_cast<uint64_t>(ONE_BLK_SIZE / sizeof(DTYPE_X)));
        alignedTotalMaskLengthB = CeilAlign(totalMaskLength, static_cast<uint64_t>(ONE_BLK_SIZE / sizeof(bool)));
        alignedTotalMaskLengthFp32 = CeilAlign(totalMaskLength, static_cast<uint64_t>(ONE_BLK_SIZE / sizeof(float)));
        alignedTotalMaskLengthHf = CeilAlign(totalMaskLength, static_cast<uint64_t>(ONE_BLK_SIZE / sizeof(half)));
        alignedPreMaskTileLength = CeilAlign(totalMaskLength, static_cast<uint64_t>(ONE_BLK_SIZE / sizeof(bool)));
        alignedMaskTileLength = CeilAlign(maskTileLength, static_cast<uint64_t>(ONE_BLK_SIZE / sizeof(bool)));
        alignedTotalUpdatesNum =
            CeilAlign(maskTileLength * updatesLineNum, static_cast<uint64_t>(ONE_BLK_SIZE / sizeof(DTYPE_X)));

        if (remainNum == 0) {
            // premask
            totalPreMaskLength = loopNum * GetBlockIdx();
            // mask
            maskBlockLength = loopNum;
            maskOffset = loopNum * GetBlockIdx();
            // x
            xBlockLength = loopNum * updatesLineNum;
            xOffset = loopNum * GetBlockIdx() * updatesLineNum;
        } else {
            // premask
            totalPreMaskLength =
                GetBlockIdx() <= remainNum ? (loopNum + 1) * GetBlockIdx() : loopNum * GetBlockIdx() + remainNum;
            // mask
            maskBlockLength = GetBlockIdx() < remainNum ? loopNum + 1 : loopNum;
            maskOffset =
                GetBlockIdx() <= remainNum ? (loopNum + 1) * GetBlockIdx() : loopNum * GetBlockIdx() + remainNum;
            // x
            xBlockLength = GetBlockIdx() < remainNum ? (loopNum + 1) * updatesLineNum : loopNum * updatesLineNum;
            xOffset = GetBlockIdx() <= remainNum ? (loopNum + 1) * GetBlockIdx() * updatesLineNum :
                                                   (loopNum * GetBlockIdx() + remainNum) * updatesLineNum;
        }

        // updates和preMask的blockLength为总长，offset为0
        updatesBlockLength = tilingData->totalMaskLength * updatesLineNum;
        preMaskBlockLength = tilingData->totalMaskLength;

        // 核内按照mask-x切分
        circleNum = CeilDiv(maskBlockLength, maskTileLength);
        tailMaskTileLength = maskBlockLength % maskTileLength;
    }

    __aicore__ inline uint64_t ComputeMaskTrue(LocalTensor<bool>& tempMaskLocal, uint64_t calCount)
    {
        LocalTensor<float> maskFp32Temp = preMaskFp32Buf.Get<float>();
        LocalTensor<float> reduceLocalBuf = reduceWorkBuf.Get<float>();
        LocalTensor<half> maskLocalHfTensor = maskLocalHfBuf.Get<half>();
        LocalTensor<float> maskLocalFp32Tensor = maskLocalFp32Buf.Get<float>();
        LocalTensor<int32_t> calInt32Temp = calInt32Buf.Get<int32_t>();

        LocalTensor<uint8_t> maskLocalUint8Tensor = tempMaskLocal.ReinterpretCast<uint8_t>();
        Cast(maskLocalHfTensor, maskLocalUint8Tensor, RoundMode::CAST_NONE, calCount);
        Cast(maskLocalFp32Tensor, maskLocalHfTensor, RoundMode::CAST_NONE, calCount);
        PipeBarrier<PIPE_ALL>();
        ReduceSum<float>(maskFp32Temp, maskLocalFp32Tensor, reduceLocalBuf, calCount);
        PipeBarrier<PIPE_ALL>();
        Cast(calInt32Temp, maskFp32Temp, RoundMode::CAST_RINT, calCount);
        PipeBarrier<PIPE_ALL>();

        return static_cast<uint64_t>(calInt32Temp.GetValue(0));
    }

    __aicore__ inline void PreparePreMaskIndex()
    {
        if (totalPreMaskLength == 0) {
            return;
        }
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
            CommonCopyIn<bool>(preMaskLocal, preMaskGm, offset, tempMaskTileLength);
            PipeBarrier<PIPE_ALL>();
            uint64_t preMaskTrue = ComputeMaskTrue(preMaskLocal, tempMaskTileLength);
            offset = offset + tempMaskTileLength;
            updatesIndex = updatesIndex + preMaskTrue;
        }
    }

    __aicore__ inline void Compute(uint64_t& updateOffset, uint64_t maskTileNum)
    {
        // 根据true的数量单次搬入多行updates
        uint64_t trueNum = ComputeMaskTrue(maskLocal, maskTileNum);
        uint64_t tempUpdateLength = updatesLineNum * trueNum;
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(trueNum), static_cast<uint32_t>(updatesLineNum * sizeof(DTYPE_X)), 0, 0, 0};
        DataCopyPadExtParams<DTYPE_X> padParams{
            true, 0, static_cast<uint8_t>(alignedUpdatesLineNum - updatesLineNum), static_cast<DTYPE_X>(0)};
        DataCopyPad(updatesLocal, updatesGm[updateOffset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();
        updateOffset = updateOffset + tempUpdateLength;
    }

    __aicore__ inline void CopyOut(uint64_t tempMaskOffset, uint64_t maskCount)
    {
        DataCopyExtParams outCopyOutParams;
        outCopyOutParams.blockCount = 1;
        outCopyOutParams.blockLen = updatesLineNum * sizeof(DTYPE_X);
        outCopyOutParams.dstStride = 0;
        outCopyOutParams.srcStride = 0;
        outCopyOutParams.rsv = 0;

        uint64_t index = 0;
        for (uint64_t i = 0; i < maskCount; i++) {
            if (maskLocal.GetValue(i)) {
                DataCopyPad(
                    yGm[(tempMaskOffset + i) * updatesLineNum], updatesLocal[index * alignedUpdatesLineNum],
                    outCopyOutParams);
                index++;
            }
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePreMask;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueMask;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> preMaskFp32Buf, reduceWorkBuf, calInt32Buf, maskLocalHfBuf, maskLocalFp32Buf;

    GlobalTensor<DTYPE_X> xGm, updatesGm, yGm;
    GlobalTensor<bool> maskGm, preMaskGm;

    LocalTensor<bool> maskLocal;
    LocalTensor<bool> preMaskLocal;
    LocalTensor<DTYPE_X> updatesLocal;

    uint64_t xOffset, xBlockLength, maskOffset, maskBlockLength, updatesBlockLength, preMaskBlockLength;
    uint64_t maskTileLength, tailMaskTileLength, updatesLineNum, totalPreMaskLength, preMaskTileLength, totalMaskLength;
    uint64_t alignedUpdatesLineNum, alignedTotalMaskLengthB, alignedTotalMaskLengthFp32, alignedTotalMaskLengthHf,
        alignedPreMaskTileLength, alignedMaskTileLength, alignedTotalUpdatesNum;
    uint64_t circleNum, loopNum, remainNum, ubSize;
    uint64_t updatesIndex = 0;
};

} // namespace MaskedScatterV2NS
#endif // MASKED_SCATTER_V2_H