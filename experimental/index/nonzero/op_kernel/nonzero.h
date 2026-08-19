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
 * \file nonzero.h
 * \brief NonZero AscendC kernel — scalar GM reads with batched output
 *
 * Algorithm:
 *   - dtype is compile-time D_T_X (fp32/fp16/bf16/int32, via the dtype-composed tiling key);
 *     fp32/fp16/int32 compare via float cast, bf16 via vector Cast->float + CompareScalar
 *     (scalar bf16 comparison is unselectable on the backend)
 *   - Scalar GlobalTensor::GetValue for each element (bypasses TQue VECIN issues)
 *   - Batch 2 index pairs (4 int64s = 32 bytes) per output flush for 32B alignment
 *   - Workspace: WS_PER_CORE=8 int32s per core, first element = local non-zero count
 *   - Host reads workspace, computes prefix sum, slices output to [totalK, ndim]
 */
#ifndef __NONZERO_H__
#define __NONZERO_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "nonzero_tiling_data.h"
#include "nonzero_tiling_key.h"

#include <type_traits>

namespace NsNonzero {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t ALIGN_BYTES = 32;
// bf16 vector tile: 1024 elems = 2048B (256B-aligned). Cast buffer: 4096B, uint8 mask: 1024B.
constexpr int32_t TILE_ELEMS = 1024;

template <typename T>
class Nonzero {
public:
    __aicore__ inline Nonzero(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR workspace, GM_ADDR output, const NonzeroTilingData* t);
    __aicore__ inline void Process();

private:
    __aicore__ inline void FlushBatch(int64_t& outPos, const int64_t* data);

    TPipe pipe;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> wsQueue;
    TBuf<TPosition::VECIN> dataBuf;
    TBuf<TPosition::VECCALC> castBuf;
    TBuf<TPosition::VECCALC> maskBuf;
    GlobalTensor<T> xGm;
    GlobalTensor<int32_t> wsGm;
    GlobalTensor<int64_t> outGm;
    uint32_t blockIdx;
    int64_t totalRows, cols, rowsPerCore, rowStride;
};

// --- Implementation (inlined for single-source kernel build) ---

template <typename T>
__aicore__ inline void Nonzero<T>::Init(GM_ADDR x, GM_ADDR workspace, GM_ADDR output, const NonzeroTilingData* t)
{
    this->blockIdx = GetBlockIdx();
    this->totalRows = t->totalRows;
    this->cols = t->cols;
    this->rowsPerCore = t->rowsPerCore;
    this->rowStride = t->rowStride;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wsGm.SetGlobalBuffer((__gm__ int32_t*)workspace);
    outGm.SetGlobalBuffer((__gm__ int64_t*)output);
    pipe.InitBuffer(outQueue, BUFFER_NUM, ALIGN_BYTES); // 4 int64s = 32 bytes
    pipe.InitBuffer(wsQueue, BUFFER_NUM, ALIGN_BYTES);  // 8 int32s = 32 bytes
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        pipe.InitBuffer(dataBuf, TILE_ELEMS * sizeof(bfloat16_t));
        pipe.InitBuffer(castBuf, TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(maskBuf, TILE_ELEMS * sizeof(uint8_t));
    }
}

template <typename T>
__aicore__ inline void Nonzero<T>::FlushBatch(int64_t& outPos, const int64_t* data)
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

template <typename T>
__aicore__ inline void Nonzero<T>::Process()
{
    int64_t startRow = (int64_t)blockIdx * rowsPerCore;
    int64_t endRow = startRow + rowsPerCore;
    if (endRow > totalRows)
        endRow = totalRows;
    if (startRow >= endRow)
        return;

    int64_t rowsThisCore = endRow - startRow;
    int64_t totalNonzeros = 0;
    int64_t outPos = 0;
    int64_t batch[4] = {0, 0, 0, 0};
    int32_t batchCount = 0;

    if constexpr (std::is_same<T, bfloat16_t>::value) {
        // bf16: scalar != folds to an unselectable bf16 setcc on the backend, so compare
        // through the vector unit (Cast bf16->float + CompareScalar). The contiguous core
        // slice is processed in 256B-aligned tiles; DataCopyPad zero-extends the tail, so
        // tail mask bits read 0 and are never emitted.
        int64_t baseOffset = startRow * rowStride;
        int64_t totalElems = rowsThisCore * cols;
        for (int64_t off = 0; off < totalElems; off += TILE_ELEMS) {
            int32_t cur = static_cast<int32_t>(totalElems - off > TILE_ELEMS ? TILE_ELEMS : totalElems - off);
            LocalTensor<bfloat16_t> dataLocal = dataBuf.Get<bfloat16_t>();
            DataCopyParams cp;
            cp.blockCount = 1;
            cp.blockLen = static_cast<uint16_t>(cur * sizeof(bfloat16_t));
            cp.srcStride = 0;
            cp.dstStride = 0;
            DataCopyPad(dataLocal, xGm[baseOffset + off], cp, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            LocalTensor<float> castLocal = castBuf.Get<float>();
            Cast(castLocal, dataLocal, RoundMode::CAST_NONE, TILE_ELEMS);
            LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
            CompareScalar(maskLocal, castLocal, 0.0f, CMPMODE::NE, TILE_ELEMS);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < cur; i++) {
                if (maskLocal.GetValue(i) != 0) {
                    int64_t e = off + i;
                    int64_t row = startRow + e / cols;
                    int64_t col = e % cols;
                    totalNonzeros++;
                    batch[batchCount * 2] = row;
                    batch[batchCount * 2 + 1] = col;
                    batchCount++;
                    if (batchCount == 2) {
                        FlushBatch(outPos, batch);
                        batchCount = 0;
                    }
                }
            }
        }
    } else {
        for (int64_t r = 0; r < rowsThisCore; r++) {
            int64_t actualRow = startRow + r;
            int64_t baseOffset = actualRow * rowStride;
            for (int64_t c = 0; c < cols; c++) {
                T val = xGm.GetValue(baseOffset + c);
                if (static_cast<float>(val) != 0.0f) {
                    totalNonzeros++;
                    batch[batchCount * 2] = actualRow;
                    batch[batchCount * 2 + 1] = (int64_t)c;
                    batchCount++;
                    if (batchCount == 2) {
                        FlushBatch(outPos, batch);
                        batchCount = 0;
                    }
                }
            }
        }
    }

    if (batchCount > 0) {
        for (int32_t i = batchCount * 2; i < 4; i++)
            batch[i] = 0;
        FlushBatch(outPos, batch);
    }

    int32_t wsVals[8] = {static_cast<int32_t>(totalNonzeros), 0, 0, 0, 0, 0, 0, 0};
    LocalTensor<int32_t> cntLocal = wsQueue.AllocTensor<int32_t>();
    for (int32_t i = 0; i < 8; i++)
        cntLocal.SetValue(i, wsVals[i]);
    wsQueue.EnQue<int32_t>(cntLocal);
    LocalTensor<int32_t> cntDeq = wsQueue.DeQue<int32_t>();
    DataCopy(wsGm[(int64_t)blockIdx * 8], cntDeq, 8);
    wsQueue.FreeTensor(cntDeq);
}

} // namespace NsNonzero

#endif // __NONZERO_H__
