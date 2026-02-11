/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file qbmm_int4_to_int8_preprocess_cmct.h
 * \brief Preprocessing wrapper for quant_batch_matmul_v3: convert int4 inputs to int8 before
 *        calling the cube matrix computation kernel.
 */

#ifndef QBMM_INT4_TO_INT8_PREPROCESS_CMCT_H
#define QBMM_INT4_TO_INT8_PREPROCESS_CMCT_H

#include "../quant_batch_matmul_v3_base.h"
#include "qbmm_cube_basic_api_cmct.h"

using namespace AscendC;
using namespace DequantBmm;

namespace AscendC {
namespace QuantBatchMatmulV3 {

// Helper function to compute min of two values
__aicore__ inline uint32_t MinUint32(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

// Helper function to divide and round up
__aicore__ inline uint32_t DivInt4Ceil(uint32_t dividend, uint32_t divisor) {
    return (dividend + divisor - 1) / divisor;
}

/**
 * \brief Kernel to preprocess int4 inputs to int8 with multi-core parallelization, then call the cube matmul kernel.
 *
 * This kernel handles the case when x1 and x2 are int4 type. It:
 * 1. Calculates per-core work distribution for A and B matrices
 * 2. Each core converts its assigned portion in parallel: int4 -> half -> int8
 * 3. Writes int8 results to workspace (converted input workspace)
 * 4. All cores call SyncAll() to wait for conversion completion
 * 5. All cores call QbmmCubeBasicApiKernel with int8 inputs
 */
template <class A_TYPE_CONVERTED, class B_TYPE_CONVERTED, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE,
    class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmInt4ToInt8PreprocessKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM,
    GM_ADDR workspaceConverted, const void* tilingData)
{
    AscendC::printf("!!!!! qbmm_int4_to_int8_preprocess_cmct.h !!!!!!\n");

    // Get tiling data to know the data size
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData_ =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    const DequantBmm::BasicAPICubeTiling& matmulTiling = quantBmmTilingData_->matmulTiling;

    uint32_t m = matmulTiling.m;
    uint32_t n = matmulTiling.n;
    uint32_t k = matmulTiling.k;
    uint32_t batchC = quantBmmTilingData_->params.batchC;

    // Calculate data sizes (int4 is packed, so size is half of int8)
    uint32_t aDataSizeBatch = m * k * batchC;
    uint32_t bDataSizeBatch = k * n * batchC;

    // Size in bytes for int8 (converted data)
    uint32_t aInt8SizeBytes = aDataSizeBatch * sizeof(int8_t);
    uint32_t bInt8SizeBytes = bDataSizeBatch * sizeof(int8_t);

    // Size in bytes for int4 (original packed data)
    uint32_t aInt4SizeBytes = aDataSizeBatch / 2;  // int4 is 2 packed per byte
    uint32_t bInt4SizeBytes = bDataSizeBatch / 2;

    // Calculate workspace offset for x1 converted data and x2 converted data
    GM_ADDR aConvertedGm = workspaceConverted;
    GM_ADDR bConvertedGm = workspaceConverted + AscendC::CeilAlign(aInt8SizeBytes, 32);

    // Get core info for parallel processing
    // GetBlockIdx() returns the current block index, which represents the core ID in multi-core scenario
    uint32_t coreId = GetBlockIdx();
    uint32_t totalCores = GetBlockNum();

    AscendC::printf("!!!!! coreId=%u, totalCores=%u, aDataSizeBatch=%u, bDataSizeBatch=%u !!!!!!\n",
                    coreId, totalCores, aDataSizeBatch, bDataSizeBatch);

    // Calculate per-core data offset and size for A matrix conversion
    uint32_t aDataPerCore = DivInt4Ceil(aDataSizeBatch, totalCores);
    uint32_t aCoreStart = coreId * aDataPerCore;
    uint32_t aCoreEnd = MinUint32(aCoreStart + aDataPerCore, aDataSizeBatch);
    uint32_t aCoreSize = aCoreEnd - aCoreStart;

    // Calculate per-core data offset and size for B matrix conversion
    uint32_t bDataPerCore = DivInt4Ceil(bDataSizeBatch, totalCores);
    uint32_t bCoreStart = coreId * bDataPerCore;
    uint32_t bCoreEnd = MinUint32(bCoreStart + bDataPerCore, bDataSizeBatch);
    uint32_t bCoreSize = bCoreEnd - bCoreStart;

    AscendC::printf("!!!!! A: start=%u, size=%u; B: start=%u, size=%u !!!!!!\n",
                    aCoreStart, aCoreSize, bCoreStart, bCoreSize);

    // Set global tensors for original int4 inputs
    GlobalTensor<AscendC::int4b_t> aInt4Global;
    GlobalTensor<AscendC::int4b_t> bInt4Global;
    aInt4Global.SetGlobalBuffer((__gm__ AscendC::int4b_t*)aGM, aInt4SizeBytes);
    bInt4Global.SetGlobalBuffer((__gm__ AscendC::int4b_t*)bGM, bInt4SizeBytes);

    // Set global tensors for converted int8 outputs (to workspace)
    GlobalTensor<int8_t> aInt8Global;
    GlobalTensor<int8_t> bInt8Global;
    aInt8Global.SetGlobalBuffer((__gm__ int8_t*)aConvertedGm, AscendC::CeilAlign(aInt8SizeBytes, 32));
    bInt8Global.SetGlobalBuffer((__gm__ int8_t*)bConvertedGm, AscendC::CeilAlign(bInt8SizeBytes, 32));

    // ========== Convert x1: int4 -> half -> int8 (multi-core parallel) ==========
    if (aCoreSize > 0) {
        AscendC::printf("!!!!! Convert x1: int4 -> half -> int8, core size=%u !!!!!!\n", aCoreSize);

        // Allocate temporary UB buffers for x1 conversion
        TPipe pipe;
        TQue<TPosition::VECIN, 1> aInt4Queue;
        TQue<TPosition::VECCALC, 1> aHalfQueue;
        TQue<TPosition::VECOUT, 1> aInt8Queue;

        // Calculate UB buffer sizes based on core's work (max 16KB per chunk)
        constexpr uint32_t MAX_CHUNK_SIZE = 16 * 1024;  // 16KB chunk size in data elements
        uint32_t aHalfSizeBytes = MinUint32(aCoreSize, MAX_CHUNK_SIZE) * sizeof(half);
        uint32_t aInt8SizeBytesCore = MinUint32(aCoreSize, MAX_CHUNK_SIZE) * sizeof(int8_t);

        pipe.InitBuffer(aInt4Queue, 1, aCoreSize / 2);  // int4 packed
        pipe.InitBuffer(aHalfQueue, 1, aHalfSizeBytes);
        pipe.InitBuffer(aInt8Queue, 1, aInt8SizeBytesCore);

        // Process in chunks
        uint32_t aDataOffset = aCoreStart;
        while (aDataOffset < aCoreEnd) {
            uint32_t currentChunkSize = MinUint32(MAX_CHUNK_SIZE, aCoreEnd - aDataOffset);
            uint32_t currentInt4Bytes = currentChunkSize / 2;
            uint32_t currentHalfBytes = currentChunkSize * sizeof(half);
            uint32_t currentInt8Bytes = currentChunkSize * sizeof(int8_t);

            // Copy int4 data to UB from this core's assigned range
            auto aInt4Local = aInt4Queue.AllocTensor<AscendC::int4b_t>();
            DataCopy(aInt4Local, aInt4Global[aDataOffset / 2], currentInt4Bytes / sizeof(AscendC::int4b_t));
            aInt4Queue.EnQue<AscendC::int4b_t>(aInt4Local);

            // Convert int4 -> half
            auto aInt4ToProcess = aInt4Queue.DeQue<AscendC::int4b_t>();
            auto aHalfLocal = aHalfQueue.AllocTensor<half>();
            Cast<half, AscendC::int4b_t>(aHalfLocal, aInt4ToProcess, RoundMode::CAST_NONE, currentChunkSize);
            aHalfQueue.EnQue<half>(aHalfLocal);
            aInt4Queue.FreeTensor(aInt4ToProcess);

            // Convert half -> int8
            auto aHalfToProcess = aHalfQueue.DeQue<half>();
            auto aInt8Local = aInt8Queue.AllocTensor<int8_t>();
            Cast<int8_t, half>(aInt8Local, aHalfToProcess, RoundMode::CAST_NONE, currentChunkSize);
            aInt8Queue.EnQue<int8_t>(aInt8Local);
            aHalfQueue.FreeTensor(aHalfToProcess);

            // Copy int8 data to workspace at this core's assigned offset
            auto aInt8ToWrite = aInt8Queue.DeQue<int8_t>();
            DataCopy(aInt8Global[aDataOffset], aInt8ToWrite, currentChunkSize);
            aInt8Queue.FreeTensor(aInt8ToWrite);

            aDataOffset += currentChunkSize;
        }
    }

    // ========== Convert x2: int4 -> half -> int8 (multi-core parallel) ==========
    if (bCoreSize > 0) {
        AscendC::printf("!!!!! Convert x2: int4 -> half -> int8, core size=%u !!!!!!\n", bCoreSize);

        // Allocate temporary UB buffers for x2 conversion
        TPipe pipe;
        TQue<TPosition::VECIN, 1> bInt4Queue;
        TQue<TPosition::VECCALC, 1> bHalfQueue;
        TQue<TPosition::VECOUT, 1> bInt8Queue;

        constexpr uint32_t MAX_CHUNK_SIZE = 16 * 1024;  // 16KB chunk size in data elements
        uint32_t bHalfSizeBytes = MinUint32(bCoreSize, MAX_CHUNK_SIZE) * sizeof(half);
        uint32_t bInt8SizeBytesCore = MinUint32(bCoreSize, MAX_CHUNK_SIZE) * sizeof(int8_t);

        pipe.InitBuffer(bInt4Queue, 1, bCoreSize / 2);  // int4 packed
        pipe.InitBuffer(bHalfQueue, 1, bHalfSizeBytes);
        pipe.InitBuffer(bInt8Queue, 1, bInt8SizeBytesCore);

        // Process in chunks
        uint32_t bDataOffset = bCoreStart;
        while (bDataOffset < bCoreEnd) {
            uint32_t currentChunkSize = MinUint32(MAX_CHUNK_SIZE, bCoreEnd - bDataOffset);
            uint32_t currentInt4Bytes = currentChunkSize / 2;
            uint32_t currentHalfBytes = currentChunkSize * sizeof(half);
            uint32_t currentInt8Bytes = currentChunkSize * sizeof(int8_t);

            // Copy int4 data to UB from this core's assigned range
            auto bInt4Local = bInt4Queue.AllocTensor<AscendC::int4b_t>();
            DataCopy(bInt4Local, bInt4Global[bDataOffset / 2], currentInt4Bytes / sizeof(AscendC::int4b_t));
            bInt4Queue.EnQue<AscendC::int4b_t>(bInt4Local);

            // Convert int4 -> half
            auto bInt4ToProcess = bInt4Queue.DeQue<AscendC::int4b_t>();
            auto bHalfLocal = bHalfQueue.AllocTensor<half>();
            Cast<half, AscendC::int4b_t>(bHalfLocal, bInt4ToProcess, RoundMode::CAST_NONE, currentChunkSize);
            bHalfQueue.EnQue<half>(bHalfLocal);
            bInt4Queue.FreeTensor(bInt4ToProcess);

            // Convert half -> int8
            auto bHalfToProcess = bHalfQueue.DeQue<half>();
            auto bInt8Local = bInt8Queue.AllocTensor<int8_t>();
            Cast<int8_t, half>(bInt8Local, bHalfToProcess, RoundMode::CAST_NONE, currentChunkSize);
            bInt8Queue.EnQue<int8_t>(bInt8Local);
            bHalfQueue.FreeTensor(bHalfToProcess);

            // Copy int8 data to workspace at this core's assigned offset
            auto bInt8ToWrite = bInt8Queue.DeQue<int8_t>();
            DataCopy(bInt8Global[bDataOffset], bInt8ToWrite, currentChunkSize);
            bInt8Queue.FreeTensor(bInt8ToWrite);

            bDataOffset += currentChunkSize;
        }
    }

    // ========== SyncAll: Wait for all cores to complete conversion ==========
    AscendC::printf("!!!!! Before SyncAll !!!!!!\n");
    SyncAll();
    AscendC::printf("!!!!! After SyncAll, all cores have completed conversion !!!!!!\n");

    // ========== Call the cube matmul kernel with converted int8 inputs ==========
    // All cores proceed to cube matmul with fully converted int8 data
    QbmmCubeBasicApiKernel<A_TYPE_CONVERTED, B_TYPE_CONVERTED, SCALE_TYPE, C_TYPE, BIAS_TYPE,
        aLayout, bLayout, cLayout, FULL_LOAD_MODE>(aConvertedGm, bConvertedGm, scale, bias, perTokenScale, cGM, tilingData);
}

} // namespace QuantBatchMatmulV3
} // namespace AscendC

#endif // QBMM_INT4_TO_INT8_PREPROCESS_CMCT_H