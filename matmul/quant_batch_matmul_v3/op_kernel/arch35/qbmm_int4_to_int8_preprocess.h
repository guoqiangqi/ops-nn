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
 * \file qbmm_int4_to_int8_preprocess.h
 * \brief Preprocess class for converting int4 inputs (x1, x2) to int8 before matrix multiplication.
 *        Core splitting: cores are split between x1 and x2 by m:n ratio.
 *        Each core processes ONLY x1 or x2.
 *        Pipeline: CopyIn -> Compute (int4->half->int8) -> CopyOut
 */

#ifndef QBMM_INT4_TO_INT8_PREPROCESS_H
#define QBMM_INT4_TO_INT8_PREPROCESS_H

#include "../quant_batch_matmul_v3_base.h"
#include "quant_batch_matmul_v3_tiling_data.h"

using namespace AscendC;

constexpr uint32_t ALIGN_SIZE = 32;
constexpr uint32_t TILE_ELEMS = 16 * 1024u;
constexpr uint32_t ELEM_ALIGN = 64u;

class QbmmInt4ToInt8Preprocess {
public:
    __aicore__ inline QbmmInt4ToInt8Preprocess() {}

    __aicore__ inline void Init(GM_ADDR x1In, GM_ADDR x2In, GM_ADDR workspace,
                                const void* tilingData, TPipe& pipe);
    __aicore__ inline void Process();

    __aicore__ inline GM_ADDR GetX1Out() const { return x1Out_; }
    __aicore__ inline GM_ADDR GetX2Out() const { return x2Out_; }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    // Queues
    TQue<QuePosition::VECIN,   BUFFER_NUM> inQueueInt4_;
    TQue<QuePosition::VECCALC, BUFFER_NUM> computeQueueHalf_;
    TQue<QuePosition::VECOUT,  BUFFER_NUM> outQueueInt8_;

    // Global tensors (bound to this core's slice of x1 or x2)
    GlobalTensor<int4b_t> srcInt4Global_;
    GlobalTensor<int8_t>  dstInt8Global_;

    // Workspace output addresses (for downstream users)
    GM_ADDR x1Out_;
    GM_ADDR x2Out_;

    // Per-core processing params
    bool    isX1Core_;
    int64_t blockLength_;   // element count this core handles
    int64_t ubLength_;      // tile size in elements
};


__aicore__ inline void QbmmInt4ToInt8Preprocess::Init(GM_ADDR x1In, GM_ADDR x2In, GM_ADDR workspace,
                                                       const void* tilingData, TPipe& pipe)
{
    const auto* td = static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);

    const DequantBmm::BasicAPICubeTiling& cubeTiling = td->matmulTiling;
    uint32_t m      = cubeTiling.m;
    uint32_t n      = cubeTiling.n;
    uint32_t k      = cubeTiling.k;
    uint32_t batchC = td->params.batchC;

    // ---- total element counts (int4 elements) ----
    uint32_t x1TotalElems = batchC * m * k;
    uint32_t x2TotalElems = batchC * k * n;

    // ---- workspace layout: [x1 int8 | x2 int8] ----
    // int8: 1 element = 1 byte, 32-byte aligned between x1 and x2
    x1Out_ = workspace;
    x2Out_ = workspace + DequantBmm::Align(x1TotalElems * sizeof(int8_t), ALIGN_SIZE);

    // ---- core assignment by m:n ratio ----
    uint32_t totalCores = AscendC::GetBlockNum();
    uint32_t coresForX1 = (totalCores * m + (m + n) / 2) / (m + n);
    if (coresForX1 < 1)           coresForX1 = 1;
    if (coresForX1 >= totalCores) coresForX1 = totalCores - 1;
    uint32_t coresForX2 = totalCores - coresForX1;

    uint32_t coreIdx = AscendC::GetBlockIdx();
    isX1Core_ = (coreIdx < coresForX1);

    // ---- compute this core's element range ----
    uint32_t totalElems = isX1Core_ ? x1TotalElems : x2TotalElems;
    uint32_t groupCores = isX1Core_ ? coresForX1   : coresForX2;
    uint32_t localId    = isX1Core_ ? coreIdx       : coreIdx - coresForX1;

    uint32_t totalBlocks = DequantBmm::Align(totalElems, ALIGN_SIZE * sizeof(int4b_t));

    uint32_t basePerCore = totalBlocks / groupCores;
    uint32_t remainder   = totalBlocks % groupCores;

    uint32_t elemStart = localId * basePerCore + DequantBmm::Min(localId, remainder);
    uint32_t elemLen   = basePerCore + (localId < remainder ? 1u : 0u);
    uint32_t elemEnd   = elemStart + elemLen;
    // Ensure byte-boundary alignment for int4 (2 elements per byte)
    elemStart = DequantBmm::FloorAlign(elemStart, 2u);
    elemEnd   = DequantBmm::Align(elemEnd, 2u);

    blockLength_ = static_cast<int64_t>(elemEnd - elemStart);

    ubLength_ = static_cast<int64_t>(DequantBmm::Align(DequantBmm::Min(static_cast<uint32_t>(blockLength_), TILE_ELEMS), ELEM_ALIGN));
    if (ubLength_ < static_cast<int64_t>(ELEM_ALIGN)) {
        ubLength_ = static_cast<int64_t>(ELEM_ALIGN);
    }

    // ---- bind global buffers to this core's slice ----
    if (isX1Core_) {
        srcInt4Global_.SetGlobalBuffer((__gm__ int4b_t*)x1In   + elemStart, blockLength_);
        dstInt8Global_.SetGlobalBuffer((__gm__ int8_t*) x1Out_ + elemStart, blockLength_);
    } else {
        srcInt4Global_.SetGlobalBuffer((__gm__ int4b_t*)x2In   + elemStart, blockLength_);
        dstInt8Global_.SetGlobalBuffer((__gm__ int8_t*) x2Out_ + elemStart, blockLength_);
    }

    // ---- init queues ----
    pipe.InitBuffer(inQueueInt4_,      BUFFER_NUM, static_cast<uint32_t>(ubLength_) / 2);
    pipe.InitBuffer(computeQueueHalf_, BUFFER_NUM, static_cast<uint32_t>(ubLength_) * sizeof(half));
    pipe.InitBuffer(outQueueInt8_,     BUFFER_NUM, static_cast<uint32_t>(ubLength_) * sizeof(int8_t));
}


__aicore__ inline void QbmmInt4ToInt8Preprocess::Process()
{
    if (blockLength_ <= 0) return;

    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t remaining  = blockLength_ - ubLength_ * i;
        int64_t currentNum = (remaining < ubLength_) ? remaining : ubLength_;

        currentNum = static_cast<int64_t>(DequantBmm::FloorAlign(static_cast<uint32_t>(currentNum), 2u));
        if (currentNum <= 0) break;

        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}


/**
 * CopyIn: load int4 elements from GM to UB.
 *
 * srcInt4Global_ is already offset to this core's elemStart, so tile offset
 * is simply progress * ubLength_ (in elements).
 *
 * DataCopyPad blockLen unit: number of 32-byte data blocks.
 *   currentNum int4 elements = currentNum/2 bytes
 *   Number of 32-byte blocks = CeilDiv(currentNum/2, 32)
 */
__aicore__ inline void QbmmInt4ToInt8Preprocess::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<int4b_t> int4Local = inQueueInt4_.AllocTensor<int4b_t>();

    uint32_t byteCount = static_cast<uint32_t>(currentNum) / 2;  // int4: 2 elems per byte
    uint32_t blockLen  = DequantBmm::CeilDiv(byteCount, ALIGN_SIZE);  // ceil to 32-byte blocks
    if (blockLen < 1) blockLen = 1;

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen   = static_cast<uint16_t>(blockLen);
    copyParams.srcStride  = 0;
    copyParams.dstStride  = 0;
    AscendC::DataCopyPad(int4Local, srcInt4Global_[progress * ubLength_], copyParams, {false, 0, 0, 0});

    inQueueInt4_.EnQue<int4b_t>(int4Local);
}


/**
 * Compute: int4 -> half -> int8, entirely in UB.
 *
 * Cast chain preserves signed int4 semantics:
 *   int4b_t [-8,7] -> half -> int8_t [-8,7]
 * RoundMode::CAST_NONE is appropriate for int4->half (exact representation).
 * For half->int8, use CAST_ROUND to handle any rounding (though values are
 * already integral, CAST_ROUND is safer than CAST_NONE for float->int).
 */
__aicore__ inline void QbmmInt4ToInt8Preprocess::Compute(int64_t currentNum)
{
    uint32_t count = static_cast<uint32_t>(currentNum);

    // ---- int4 -> half ----
    LocalTensor<int4b_t> int4Local = inQueueInt4_.DeQue<int4b_t>();
    LocalTensor<half>    halfLocal = computeQueueHalf_.AllocTensor<half>();
    AscendC::Cast<half, int4b_t>(halfLocal, int4Local, RoundMode::CAST_NONE, count);
    inQueueInt4_.FreeTensor(int4Local);
    computeQueueHalf_.EnQue<half>(halfLocal);

    // ---- half -> int8 ----
    LocalTensor<half>   halfSrc   = computeQueueHalf_.DeQue<half>();
    LocalTensor<int8_t> int8Local = outQueueInt8_.AllocTensor<int8_t>();
    AscendC::Cast<int8_t, half>(int8Local, halfSrc, RoundMode::CAST_ROUND, count);
    computeQueueHalf_.FreeTensor(halfSrc);
    outQueueInt8_.EnQue<int8_t>(int8Local);
}


/**
 * CopyOut: write int8 elements from UB to GM.
 *
 * dstInt8Global_ is already offset to this core's elemStart.
 * DataCopyPad blockLen unit: number of 32-byte data blocks.
 *   currentNum int8 elements = currentNum bytes
 *   Number of 32-byte blocks = CeilDiv(currentNum, 32)
 */
__aicore__ inline void QbmmInt4ToInt8Preprocess::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<int8_t> int8Local = outQueueInt8_.DeQue<int8_t>();

    uint32_t byteCount = static_cast<uint32_t>(currentNum * sizeof(int8_t));  // int8: 1 byte per elem
    uint32_t blockLen  = DequantBmm::CeilDiv(byteCount, ALIGN_SIZE);  // ceil to 32-byte blocks
    if (blockLen < 1) blockLen = 1;

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen   = static_cast<uint16_t>(blockLen);
    copyParams.srcStride  = 0;
    copyParams.dstStride  = 0;
    AscendC::DataCopyPad(dstInt8Global_[progress * ubLength_], int8Local, copyParams);

    outQueueInt8_.FreeTensor(int8Local);
}

#endif // QBMM_INT4_TO_INT8_PREPROCESS_H