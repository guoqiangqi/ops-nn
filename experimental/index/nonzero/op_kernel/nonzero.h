/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file nonzero.h
 * \brief NonZero AscendC kernel — scalar GM reads with batched output
 *
 * Algorithm:
 *   - Host casts fp16/bf16 to fp32 → kernel only handles fp32 and int32
 *   - Scalar GlobalTensor::GetValue for each element (bypasses TQue VECIN issues)
 *   - Batch 2 index pairs (4 int64s = 32 bytes) per output flush for 32B alignment
 *   - Workspace: WS_PER_CORE=8 int32s per core, first element = local non-zero count
 *   - Host reads workspace, computes prefix sum, slices output to [totalK, 2]
 */
#ifndef __NONZERO_H__
#define __NONZERO_H__

#include "kernel_operator.h"

using namespace AscendC;

template<typename T>
class KernelNonzero {
public:
    __aicore__ inline KernelNonzero() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR workspace, GM_ADDR output,
        int64_t totalRows, int64_t cols, int64_t rowsPerCore,
        int64_t tileRows, int64_t colsAlign, int64_t rowStride);

    __aicore__ inline void Process();

private:
    __aicore__ inline void FlushBatch(int64_t& outPos, const int64_t* data);

    TPipe pipe;
    TQue<TPosition::VECOUT, 1> outQueue;
    TQue<TPosition::VECOUT, 1> wsQueue;
    GlobalTensor<T> xGm;
    GlobalTensor<int32_t> wsGm;
    GlobalTensor<int64_t> outGm;
    uint32_t blockIdx;
    int64_t totalRows, cols, rowsPerCore, rowStride, tileRows, colsAlign;
};

// --- Implementation (inlined for single-source kernel build) ---

template<typename T>
__aicore__ inline void KernelNonzero<T>::Init(
    GM_ADDR x, GM_ADDR workspace, GM_ADDR output,
    int64_t totalRows, int64_t cols, int64_t rowsPerCore,
    int64_t tileRows, int64_t colsAlign, int64_t rowStride)
{
    this->blockIdx = GetBlockIdx();
    this->totalRows = totalRows;
    this->cols = cols;
    this->rowsPerCore = rowsPerCore;
    this->rowStride = rowStride;
    this->tileRows = tileRows;
    this->colsAlign = colsAlign;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wsGm.SetGlobalBuffer((__gm__ int32_t*)workspace);
    outGm.SetGlobalBuffer((__gm__ int64_t*)output);
    pipe.InitBuffer(outQueue, 2, 32);   // 4 int64s = 32 bytes
    pipe.InitBuffer(wsQueue, 2, 32);    // 8 int32s = 32 bytes
}

template<typename T>
__aicore__ inline void KernelNonzero<T>::FlushBatch(int64_t& outPos, const int64_t* data)
{
    LocalTensor<int64_t> outLocal = outQueue.AllocTensor<int64_t>();
    outLocal.SetValue(0, data[0]);
    outLocal.SetValue(1, data[1]);
    outLocal.SetValue(2, data[2]);
    outLocal.SetValue(3, data[3]);
    outQueue.EnQue<int64_t>(outLocal);
    LocalTensor<int64_t> outDeq = outQueue.DeQue<int64_t>();
    DataCopy(outGm[outPos], outDeq, 4);
    outPos += 4;
    outQueue.FreeTensor(outDeq);
}

template<typename T>
__aicore__ inline void KernelNonzero<T>::Process()
{
    int64_t startRow = (int64_t)blockIdx * rowsPerCore;
    int64_t endRow = startRow + rowsPerCore;
    if (endRow > totalRows) endRow = totalRows;
    if (startRow >= endRow) return;

    int64_t rowsThisCore = endRow - startRow;
    int64_t totalNonzeros = 0;
    int64_t outPos = 0;
    int64_t batch[4] = {0, 0, 0, 0};
    int32_t batchCount = 0;

    for (int64_t r = 0; r < rowsThisCore; r++) {
        int64_t actualRow = startRow + r;
        int64_t baseOffset = actualRow * rowStride;
        for (int64_t c = 0; c < cols; c++) {
            T val = xGm.GetValue(baseOffset + c);
            if (val != (T)0) {
                totalNonzeros++;
                batch[batchCount * 2] = actualRow;
                batch[batchCount * 2 + 1] = (int64_t)c;
                batchCount++;
                if (batchCount == 2) { FlushBatch(outPos, batch); batchCount = 0; }
            }
        }
    }

    if (batchCount > 0) {
        for (int32_t i = batchCount * 2; i < 4; i++) batch[i] = 0;
        FlushBatch(outPos, batch);
    }

    int32_t wsVals[8] = {totalNonzeros, 0, 0, 0, 0, 0, 0, 0};
    LocalTensor<int32_t> cntLocal = wsQueue.AllocTensor<int32_t>();
    for (int32_t i = 0; i < 8; i++) cntLocal.SetValue(i, wsVals[i]);
    wsQueue.EnQue<int32_t>(cntLocal);
    LocalTensor<int32_t> cntDeq = wsQueue.DeQue<int32_t>();
    DataCopy(wsGm[(int64_t)blockIdx * 8], cntDeq, 8);
    wsQueue.FreeTensor(cntDeq);
}

#endif // __NONZERO_H__
