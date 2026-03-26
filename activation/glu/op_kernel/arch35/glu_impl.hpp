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
 * \file glu_impl.hpp
 * \brief GLU kernel implementation for Ascend950 (arch35)
 */
#ifndef GLU_IMPL_HPP
#define GLU_IMPL_HPP

#include "kernel_operator.h"

namespace Glu {
using namespace AscendC;

template <typename T, uint16_t bufferNum>
class GluVector
{
public:
    __aicore__ inline GluVector() {}
    __aicore__ inline ~GluVector() = default;
    
protected:
    __aicore__ inline void InitUbBuffer(uint64_t tileLength);
    __aicore__ inline void Compute(uint64_t curTileLen);
    
    constexpr static int64_t bufferSize = 8 * 1024;
    constexpr static int32_t BLOCK_BYTES = 32;

    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> inQueueX1;
    TQue<QuePosition::VECIN, bufferNum> inQueueX2;
    TQue<QuePosition::VECOUT, bufferNum> outQueue;

    TBuf<QuePosition::VECCALC> sigmoidTempBuf;
};

template <typename T, uint16_t bufferNum>
__aicore__ inline void GluVector<T, bufferNum>::InitUbBuffer(uint64_t tileLength)
{
    pipe.InitBuffer(inQueueX1, bufferNum, tileLength * sizeof(T));
    pipe.InitBuffer(inQueueX2, bufferNum, tileLength * sizeof(T));
    pipe.InitBuffer(outQueue, bufferNum, tileLength * sizeof(T));
    pipe.InitBuffer(sigmoidTempBuf, tileLength * sizeof(float));
}

template <typename T, uint16_t bufferNum>
__aicore__ inline void GluVector<T, bufferNum>::Compute(uint64_t curTileLen)
{
    LocalTensor<T> ubX1 = inQueueX1.template DeQue<T>();
    LocalTensor<T> ubX2 = inQueueX2.template DeQue<T>();
    LocalTensor<T> out = outQueue.template AllocTensor<T>();
    LocalTensor<uint8_t> tmpBuf = sigmoidTempBuf.Get<uint8_t>();

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        LocalTensor<float> ubX1Fp32 = ubX1.template ReinterpretCast<float>();
        LocalTensor<float> ubX2Fp32 = ubX2.template ReinterpretCast<float>();
        LocalTensor<float> outFp32 = out.template ReinterpretCast<float>();

        Cast(ubX1Fp32, ubX1, RoundMode::CAST_NONE, curTileLen);
        Cast(ubX2Fp32, ubX2, RoundMode::CAST_NONE, curTileLen);
        PipeBarrier<PIPE_V>();

        Sigmoid(outFp32, ubX2Fp32, tmpBuf, curTileLen);
        PipeBarrier<PIPE_V>();

        Mul(outFp32, outFp32, ubX1Fp32, curTileLen);
        PipeBarrier<PIPE_V>();

        Cast(out, outFp32, RoundMode::CAST_RINT, curTileLen);
        PipeBarrier<PIPE_V>();
    } else {
        Sigmoid(out, ubX2, tmpBuf, curTileLen);
        PipeBarrier<PIPE_V>();

        Mul(out, out, ubX1, curTileLen);
        PipeBarrier<PIPE_V>();
    }

    outQueue.template EnQue<T>(out);
    inQueueX1.template FreeTensor(ubX1);
    inQueueX2.template FreeTensor(ubX2);
}

template <typename T, typename VecT, uint16_t bufferNum>
class GluUnified
{
public:
    __aicore__ inline GluUnified() {}
    __aicore__ inline ~GluUnified() = default;
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const GluTilingDataArch35* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInSmall(const int64_t& index, const int64_t& blockCount);
    __aicore__ inline void CopyInBig(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length);
    __aicore__ inline void ProcessSmallPerCore();
    __aicore__ inline void ProcessSmallLastCore();
    __aicore__ inline void ProcessBig();

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    int32_t blockIdx = 0;
    int64_t gmXOffset = 0;
    int64_t gmYOffset = 0;
    int64_t group_ub_num = 0;
    int64_t nlast_tail_ub_num = 0;
    int64_t last_tail_ub_num = 0;
    int64_t one_process_out_stride = 0;
    int64_t one_process_in_stride = 0;

    int64_t splitSize = 0;
    int64_t blockSize = 0;
    int64_t group = 0;
    int64_t realCoreNum = 0;
    int64_t loopNum = 0;
    int64_t tailLoopNum = 0;
    int64_t nLastTailGroup = 0;
    int64_t lastTailGroup = 0;
    int64_t ny = 0;
    int64_t tilingKey = 0;

    bool isLastCore;
    bool isBigShape;

    GluVector<T, bufferNum> vectorOp;
};

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const GluTilingDataArch35* tilingData)
{
    blockIdx = GetBlockIdx();

    splitSize = tilingData->splitSize;
    blockSize = tilingData->blockSize;
    group = tilingData->group;
    realCoreNum = tilingData->realCoreNum;
    loopNum = tilingData->loopNum;
    tailLoopNum = tilingData->tailLoopNum;
    nLastTailGroup = tilingData->nLastTailGroup;
    lastTailGroup = tilingData->lastTailGroup;
    ny = tilingData->ny;
    tilingKey = tilingData->tilingKey;

    xGm.SetGlobalBuffer((__gm__ T*)x);
    yGm.SetGlobalBuffer((__gm__ T*)y);

    isBigShape = (tilingKey == static_cast<int64_t>(GluTilingKey::TILINGKEY_BIGSHAPE));

    if (!isBigShape) {
        int64_t numPerCore = tilingData->numPerCore;
        gmXOffset = blockIdx * numPerCore * splitSize * 2;
        gmYOffset = blockIdx * numPerCore * splitSize;
        one_process_in_stride = group * splitSize * 2;
        one_process_out_stride = group * splitSize;

        if (splitSize % blockSize == 0) {
            group_ub_num = group * splitSize;
            nlast_tail_ub_num = nLastTailGroup * splitSize;
            last_tail_ub_num = lastTailGroup * splitSize;
        } else {
            int64_t splitSizeAlign = (splitSize + blockSize - 1) / blockSize * blockSize;
            group_ub_num = group * splitSizeAlign;
            nlast_tail_ub_num = nLastTailGroup * splitSizeAlign;
            last_tail_ub_num = lastTailGroup * splitSizeAlign;
        }

        isLastCore = (this->blockIdx == realCoreNum - 1) && (tailLoopNum != 0 || lastTailGroup != 0);
    } else {
        one_process_in_stride = ny * 2;
        one_process_out_stride = ny;
    }
    
    vectorOp.InitUbBuffer(bufferSize);
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::Process()
{
    if (this->blockIdx >= this->realCoreNum) {
        return;
    }

    if (this->isBigShape) {
        ProcessBig();
    } else if (this->isLastCore) {
        ProcessSmallLastCore();
    } else {
        ProcessSmallPerCore();
    }
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::ProcessSmallPerCore()
{
    for (int64_t idx = 0; idx < this->loopNum; idx++) {
        CopyInSmall(idx, this->group);
        vectorOp.Compute(this->group_ub_num);
        CopyOutSmall(idx, this->group_ub_num, this->group);
    }

    if (this->nLastTailGroup > 0) {
        CopyInSmall(this->loopNum, this->nLastTailGroup);
        vectorOp.Compute(this->nlast_tail_ub_num);
        CopyOutSmall(this->loopNum, this->nlast_tail_ub_num, this->nLastTailGroup);
    }
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::ProcessSmallLastCore()
{
    for (int64_t idx = 0; idx < this->tailLoopNum; idx++) {
        CopyInSmall(idx, this->group);
        vectorOp.Compute(this->group_ub_num);
        CopyOutSmall(idx, this->group_ub_num, this->group);
    }
    if (this->lastTailGroup > 0) {
        CopyInSmall(this->tailLoopNum, this->lastTailGroup);
        vectorOp.Compute(this->last_tail_ub_num);
        CopyOutSmall(this->tailLoopNum, this->last_tail_ub_num, this->lastTailGroup);
    }
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::ProcessBig()
{
    int64_t actualLoopNum = (this->loopNum + this->realCoreNum - 1) / this->realCoreNum;
    int64_t tailLoopIdx = this->loopNum % this->realCoreNum;

    for (int64_t idx = 0; idx < actualLoopNum; idx++) {
        if (tailLoopIdx != 0 && idx == actualLoopNum - 1) {
            if (this->blockIdx >= tailLoopIdx) {
                return;
            }
        }
        int64_t z = this->realCoreNum * idx + this->blockIdx;
        int64_t idx_x = 0;
        int64_t idx_y = 0;
        int64_t length = 0;
        if (this->tailLoopNum != 0) {
            idx_x = z / (this->group + 1);
            idx_y = z % (this->group + 1);
            length = idx_y == this->group ? this->tailLoopNum : this->splitSize;
        } else {
            idx_x = z / this->group;
            idx_y = z % this->group;
            length = this->splitSize;
        }

        CopyInBig(idx_x, idx_y, length);
        vectorOp.Compute(length);
        CopyOutBig(idx_x, idx_y, length);
    }
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::CopyInSmall(const int64_t& index, const int64_t& blockCount)
{
    LocalTensor<T> ubX1 = vectorOp.inQueueX1.AllocTensor<T>();
    LocalTensor<T> ubX2 = vectorOp.inQueueX2.AllocTensor<T>();

    DataCopyParams intriParams;
    intriParams.blockCount = blockCount;
    intriParams.dstStride = 0;

    if (splitSize % blockSize == 0) {
        intriParams.blockLen = splitSize / blockSize;
        intriParams.srcStride = splitSize / blockSize;
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            DataCopy(ubX1[bufferSize], xGm[gmXOffset + index * one_process_in_stride], intriParams);
            DataCopy(ubX2[bufferSize], xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams);
        } else {
            DataCopy(ubX1, xGm[gmXOffset + index * one_process_in_stride], intriParams);
            DataCopy(ubX2, xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams);
        }
    } else {
        intriParams.blockLen = splitSize * sizeof(T);
        intriParams.srcStride = splitSize * sizeof(T);
        DataCopyPadParams intriPadParams;
        intriPadParams.isPad = true;
        intriPadParams.leftPadding = 0;
        intriPadParams.rightPadding = BLOCK_BYTES / sizeof(T) - splitSize % blockSize;
        intriPadParams.paddingValue = 1;
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            DataCopyPad(ubX1[bufferSize], xGm[gmXOffset + index * one_process_in_stride], intriParams, intriPadParams);
            DataCopyPad(ubX2[bufferSize], xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams, intriPadParams);
        } else {
            DataCopyPad(ubX1, xGm[gmXOffset + index * one_process_in_stride], intriParams, intriPadParams);
            DataCopyPad(ubX2, xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams, intriPadParams);
        }
    }

    vectorOp.inQueueX1.EnQue(ubX1);
    vectorOp.inQueueX2.EnQue(ubX2);
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::CopyInBig(
    const int64_t& idx_x, const int64_t& idx_y, const int64_t& length)
{
    LocalTensor<T> ubX1 = vectorOp.inQueueX1.AllocTensor<T>();
    LocalTensor<T> ubX2 = vectorOp.inQueueX2.AllocTensor<T>();
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = length * sizeof(T);
    DataCopyPadParams intriPadParams;
    intriPadParams.isPad = false;

    int64_t offset_a = idx_x * one_process_in_stride + idx_y * this->splitSize;
    int64_t offset_b = idx_x * one_process_in_stride + this->ny + idx_y * this->splitSize;

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        DataCopyPad(ubX1[bufferSize], xGm[offset_a], intriParams, intriPadParams);
        DataCopyPad(ubX2[bufferSize], xGm[offset_b], intriParams, intriPadParams);
    } else {
        DataCopyPad(ubX1, xGm[offset_a], intriParams, intriPadParams);
        DataCopyPad(ubX2, xGm[offset_b], intriParams, intriPadParams);
    }

    vectorOp.inQueueX1.EnQue(ubX1);
    vectorOp.inQueueX2.EnQue(ubX2);
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::CopyOutSmall(
    const int64_t& index, const int64_t& ub_num, const int64_t& group)
{
    LocalTensor<T> outLocal = vectorOp.outQueue.DeQue<T>();
    if (splitSize % blockSize == 0) {
        DataCopy(yGm[gmYOffset + index * one_process_out_stride], outLocal, ub_num);
    } else {
        DataCopyParams intriParams;
        intriParams.blockCount = group;
        intriParams.dstStride = 0;
        intriParams.srcStride = 0;
        intriParams.blockLen = splitSize * sizeof(T);
        DataCopyPad(yGm[gmYOffset + index * one_process_out_stride], outLocal, intriParams);
    }
    vectorOp.outQueue.FreeTensor(outLocal);
}

template <typename T, typename VecT, uint16_t bufferNum>
__aicore__ inline void GluUnified<T, VecT, bufferNum>::CopyOutBig(
    const int64_t& idx_x, const int64_t& idx_y, const int64_t& length)
{
    LocalTensor<T> outLocal = vectorOp.outQueue.DeQue<T>();
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = length * sizeof(T);

    int64_t offset = idx_x * one_process_out_stride + idx_y * this->splitSize;
    DataCopyPad(yGm[offset], outLocal, intriParams);
    vectorOp.outQueue.FreeTensor(outLocal);
}

} // namespace Glu
#endif // GLU_IMPL_HPP
