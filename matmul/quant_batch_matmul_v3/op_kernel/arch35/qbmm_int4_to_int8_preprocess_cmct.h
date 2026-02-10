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

#include "quant_batch_matmul_v3_base.h"
#include "qbmm_cube_basic_api_cmct.h"

using namespace AscendC;
using namespace DequantBmm;

namespace AscendC {
namespace QuantBatchMatmulV3 {

// Helper function to compute min of two values
__aicore__ inline uint32_t MinUint32(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

/**
 * \brief Kernel to preprocess int4 inputs to int8, then call the cube matmul kernel.
 *
 * This kernel handles the case when x1 and/or x2 are int4 type. It:
 * 1. Allocates temporary UB buffers for intermediate half results
 * 2. Converts int4 -> half using Cast
 * 3. Converts half -> int8 using Cast
 * 4. Writes int8 results to workspace (converted input workspace)
 * 5. Calls QbmmCubeBasicApiKernel with int8 inputs
 */
template <class A_TYPE_CONVERTED, class B_TYPE_CONVERTED, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE,
    class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmInt4ToInt8PreprocessKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM,
    GM_ADDR workspaceConverted, const void* tilingData)
{
    // Get tiling data to know the data size
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData_ =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    const DequantBmm::BasicAPICubeTiling& matmulTiling = quantBmmTilingData_->matmulTiling;

    // Calculate data sizes (int4 is packed, so size is half of int8)
    uint32_t aDataSize = matmulTiling.m * matmulTiling.k;
    uint32_t bDataSize = matmulTiling.k * matmulTiling.n;

    // Size in bytes for int8 (converted data)
    uint32_t aInt8SizeBytes = aDataSize * sizeof(int8_t);
    uint32_t bInt8SizeBytes = bDataSize * sizeof(int8_t);

    // Size in bytes for int4 (original packed data)
    uint32_t aInt4SizeBytes = aDataSize / 2;  // int4 is 2 packed per byte
    uint32_t bInt4SizeBytes = bDataSize / 2;

    // Size in bytes for half intermediate buffer
    uint32_t aHalfSizeBytes = aDataSize * sizeof(half);
    uint32_t bHalfSizeBytes = bDataSize * sizeof(half);

    // Total conversion data size (align to 32 bytes)
    uint32_t totalConvertSize = DequantBmm::Align(aInt8SizeBytes) + DequantBmm::Align(bInt8SizeBytes);

    // Calculate workspace offset for x1 converted data and x2 converted data
    GM_ADDR aConvertedGm = workspaceConverted;
    GM_ADDR bConvertedGm = workspaceConverted + DequantBmm::Align(aInt8SizeBytes);

    // Set global tensors for original int4 inputs
    GlobalTensor<AscendC::int4b_t> aInt4Global;
    GlobalTensor<AscendC::int4b_t> bInt4Global;
    aInt4Global.SetGlobalBuffer((__gm__ AscendC::int4b_t*)aGM, aInt4SizeBytes);
    bInt4Global.SetGlobalBuffer((__gm__ AscendC::int4b_t*)bGM, bInt4SizeBytes);

    // Set global tensors for converted int8 outputs (to workspace)
    GlobalTensor<int8_t> aInt8Global;
    GlobalTensor<int8_t> bInt8Global;
    aInt8Global.SetGlobalBuffer((__gm__ int8_t*)aConvertedGm, aInt8SizeBytes);
    bInt8Global.SetGlobalBuffer((__gm__ int8_t*)bConvertedGm, bInt8SizeBytes);

    // Convert x1: int4 -> half -> int8
    {
        // Allocate temporary UB buffers for x1 conversion
        TPipe pipe;
        TQue<TPosition::VECIN, 1> aInt4Queue;
        TQue<TPosition::VECCALC, 1> aHalfQueue;
        TQue<TPosition::VECOUT, 1> aInt8Queue;
        pipe.InitBuffer(aInt4Queue, 1, aInt4SizeBytes);
        pipe.InitBuffer(aHalfQueue, 1, aHalfSizeBytes);
        pipe.InitBuffer(aInt8Queue, 1, aInt8SizeBytes);

        // Process in chunks to handle large data
        constexpr uint32_t MAX_CHUNK_SIZE = 16 * 1024;  // 16KB chunk size
        uint32_t chunkADataSize = MinUint32(aDataSize, MAX_CHUNK_SIZE);
        uint32_t chunkAInt4Bytes = chunkADataSize / 2;
        uint32_t chunkAHalfBytes = chunkADataSize * sizeof(half);
        uint32_t chunkAInt8Bytes = chunkADataSize * sizeof(int8_t);

        for (uint32_t aOffset = 0; aOffset < aDataSize; aOffset += chunkADataSize) {
            uint32_t currentADataSize = MinUint32(chunkADataSize, aDataSize - aOffset);
            uint32_t currentAInt4Bytes = currentADataSize / 2;
            uint32_t currentAHalfBytes = currentADataSize * sizeof(half);
            uint32_t currentAInt8Bytes = currentADataSize * sizeof(int8_t);

            // Copy int4 data to UB
            auto aInt4Local = aInt4Queue.AllocTensor<AscendC::int4b_t>();
            DataCopy(aInt4Local, aInt4Global[aOffset / 2], currentAInt4Bytes / sizeof(AscendC::int4b_t));
            aInt4Queue.EnQue<AscendC::int4b_t>(aInt4Local);

            // Convert int4 -> half
            auto aInt4ToProcess = aInt4Queue.DeQue<AscendC::int4b_t>();
            auto aHalfLocal = aHalfQueue.AllocTensor<half>();
            Cast<half, AscendC::int4b_t>(aHalfLocal, aInt4ToProcess, RoundMode::CAST_NONE, currentADataSize);
            aHalfQueue.EnQue<half>(aHalfLocal);
            aInt4Queue.FreeTensor(aInt4ToProcess);

            // Convert half -> int8
            auto aHalfToProcess = aHalfQueue.DeQue<half>();
            auto aInt8Local = aInt8Queue.AllocTensor<int8_t>();
            Cast<int8_t, half>(aInt8Local, aHalfToProcess, RoundMode::CAST_NONE, currentADataSize);
            aInt8Queue.EnQue<int8_t>(aInt8Local);
            aHalfQueue.FreeTensor(aHalfToProcess);

            // Copy int8 data to workspace
            auto aInt8ToWrite = aInt8Queue.DeQue<int8_t>();
            DataCopy(aInt8Global[aOffset], aInt8ToWrite, currentADataSize);
            aInt8Queue.FreeTensor(aInt8ToWrite);
        }
    }

    // Convert x2: int4 -> half -> int8
    {
        // Allocate temporary UB buffers for x2 conversion
        TPipe pipe;
        TQue<TPosition::VECIN, 1> bInt4Queue;
        TQue<TPosition::VECCALC, 1> bHalfQueue;
        TQue<TPosition::VECOUT, 1> bInt8Queue;
        pipe.InitBuffer(bInt4Queue, 1, bInt4SizeBytes);
        pipe.InitBuffer(bHalfQueue, 1, bHalfSizeBytes);
        pipe.InitBuffer(bInt8Queue, 1, bInt8SizeBytes);

        // Process in chunks to handle large data
        constexpr uint32_t MAX_CHUNK_SIZE = 16 * 1024;  // 16KB chunk size
        uint32_t chunkBDataSize = MinUint32(bDataSize, MAX_CHUNK_SIZE);
        uint32_t chunkBInt4Bytes = chunkBDataSize / 2;
        uint32_t chunkBHalfBytes = chunkBDataSize * sizeof(half);
        uint32_t chunkBInt8Bytes = chunkBDataSize * sizeof(int8_t);

        for (uint32_t bOffset = 0; bOffset < bDataSize; bOffset += chunkBDataSize) {
            uint32_t currentBDataSize = MinUint32(chunkBDataSize, bDataSize - bOffset);
            uint32_t currentBInt4Bytes = currentBDataSize / 2;
            uint32_t currentBHalfBytes = currentBDataSize * sizeof(half);
            uint32_t currentBInt8Bytes = currentBDataSize * sizeof(int8_t);

            // Copy int4 data to UB
            auto bInt4Local = bInt4Queue.AllocTensor<AscendC::int4b_t>();
            DataCopy(bInt4Local, bInt4Global[bOffset / 2], currentBInt4Bytes / sizeof(AscendC::int4b_t));
            bInt4Queue.EnQue<AscendC::int4b_t>(bInt4Local);

            // Convert int4 -> half
            auto bInt4ToProcess = bInt4Queue.DeQue<AscendC::int4b_t>();
            auto bHalfLocal = bHalfQueue.AllocTensor<half>();
            Cast<half, AscendC::int4b_t>(bHalfLocal, bInt4ToProcess, RoundMode::CAST_NONE, currentBDataSize);
            bHalfQueue.EnQue<half>(bHalfLocal);
            bInt4Queue.FreeTensor(bInt4ToProcess);

            // Convert half -> int8
            auto bHalfToProcess = bHalfQueue.DeQue<half>();
            auto bInt8Local = bInt8Queue.AllocTensor<int8_t>();
            Cast<int8_t, half>(bInt8Local, bHalfToProcess, RoundMode::CAST_NONE, currentBDataSize);
            bInt8Queue.EnQue<int8_t>(bInt8Local);
            bHalfQueue.FreeTensor(bHalfToProcess);

            // Copy int8 data to workspace
            auto bInt8ToWrite = bInt8Queue.DeQue<int8_t>();
            DataCopy(bInt8Global[bOffset], bInt8ToWrite, currentBDataSize);
            bInt8Queue.FreeTensor(bInt8ToWrite);
        }
    }

    // Call the cube matmul kernel with converted int8 inputs
    QbmmCubeBasicApiKernel<A_TYPE_CONVERTED, B_TYPE_CONVERTED, SCALE_TYPE, C_TYPE, BIAS_TYPE,
        aLayout, bLayout, cLayout, FULL_LOAD_MODE>(aConvertedGm, bConvertedGm, scale, bias, perTokenScale, cGM, tilingData);
}

/**
 * \brief Preprocess only x1 (int4 -> int8) and call cube kernel with x1 int8, x2 unchanged.
 */
template <class A_TYPE_CONVERTED, class B_TYPE_ORIGINAL, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE,
    class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmX1Int4ToInt8PreprocessKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM,
    GM_ADDR workspaceConverted, const void* tilingData)
{
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData_ =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    const DequantBmm::BasicAPICubeTiling& matmulTiling = quantBmmTilingData_->matmulTiling;

    uint32_t aDataSize = matmulTiling.m * matmulTiling.k;
    uint32_t aInt8SizeBytes = aDataSize * sizeof(int8_t);
    uint32_t aInt4SizeBytes = aDataSize / 2;
    uint32_t aHalfSizeBytes = aDataSize * sizeof(half);

    GM_ADDR aConvertedGm = workspaceConverted;

    GlobalTensor<AscendC::int4b_t> aInt4Global;
    aInt4Global.SetGlobalBuffer((__gm__ AscendC::int4b_t*)aGM, aInt4SizeBytes);

    GlobalTensor<int8_t> aInt8Global;
    aInt8Global.SetGlobalBuffer((__gm__ int8_t*)aConvertedGm, aInt8SizeBytes);

    // Convert x1: int4 -> half -> int8
    {
        TPipe pipe;
        TQue<TPosition::VECIN, 1> aInt4Queue;
        TQue<TPosition::VECCALC, 1> aHalfQueue;
        TQue<TPosition::VECOUT, 1> aInt8Queue;
        pipe.InitBuffer(aInt4Queue, 1, aInt4SizeBytes);
        pipe.InitBuffer(aHalfQueue, 1, aHalfSizeBytes);
        pipe.InitBuffer(aInt8Queue, 1, aInt8SizeBytes);

        constexpr uint32_t MAX_CHUNK_SIZE = 16 * 1024;
        uint32_t chunkADataSize = MinUint32(aDataSize, MAX_CHUNK_SIZE);

        for (uint32_t aOffset = 0; aOffset < aDataSize; aOffset += chunkADataSize) {
            uint32_t currentADataSize = MinUint32(chunkADataSize, aDataSize - aOffset);
            uint32_t currentAInt4Bytes = currentADataSize / 2;

            // Copy int4 -> UB
            auto aInt4Local = aInt4Queue.AllocTensor<AscendC::int4b_t>();
            DataCopy(aInt4Local, aInt4Global[aOffset / 2], currentAInt4Bytes / sizeof(AscendC::int4b_t));
            aInt4Queue.EnQue<AscendC::int4b_t>(aInt4Local);

            // int4 -> half -> int8
            auto aInt4ToProcess = aInt4Queue.DeQue<AscendC::int4b_t>();
            auto aHalfLocal = aHalfQueue.AllocTensor<half>();
            Cast<half, AscendC::int4b_t>(aHalfLocal, aInt4ToProcess, RoundMode::CAST_NONE, currentADataSize);
            aHalfQueue.EnQue<half>(aHalfLocal);
            aInt4Queue.FreeTensor(aInt4ToProcess);

            auto aHalfToProcess = aHalfQueue.DeQue<half>();
            auto aInt8Local = aInt8Queue.AllocTensor<int8_t>();
            Cast<int8_t, half>(aInt8Local, aHalfToProcess, RoundMode::CAST_NONE, currentADataSize);
            aInt8Queue.EnQue<int8_t>(aInt8Local);
            aHalfQueue.FreeTensor(aHalfToProcess);

            // Copy int8 -> workspace
            auto aInt8ToWrite = aInt8Queue.DeQue<int8_t>();
            DataCopy(aInt8Global[aOffset], aInt8ToWrite, currentADataSize);
            aInt8Queue.FreeTensor(aInt8ToWrite);
        }
    }

    // Call cube kernel with x1 converted to int8, x2 unchanged
    QbmmCubeBasicApiKernel<A_TYPE_CONVERTED, B_TYPE_ORIGINAL, SCALE_TYPE, C_TYPE, BIAS_TYPE,
        aLayout, bLayout, cLayout, FULL_LOAD_MODE>(aConvertedGm, bGM, scale, bias, perTokenScale, cGM, tilingData);
}

/**
 * \brief Preprocess only x2 (int4 -> int8) and call cube kernel with x2 int8, x1 unchanged.
 */
template <class A_TYPE_ORIGINAL, class B_TYPE_CONVERTED, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE,
    class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmX2Int4ToInt8PreprocessKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM,
    GM_ADDR workspaceConverted, const void* tilingData)
{
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData_ =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    const DequantBmm::BasicAPICubeTiling& matmulTiling = quantBmmTilingData_->matmulTiling;

    uint32_t bDataSize = matmulTiling.k * matmulTiling.n;
    uint32_t bInt8SizeBytes = bDataSize * sizeof(int8_t);
    uint32_t bInt4SizeBytes = bDataSize / 2;
    uint32_t bHalfSizeBytes = bDataSize * sizeof(half);

    GM_ADDR bConvertedGm = workspaceConverted;

    GlobalTensor<AscendC::int4b_t> bInt4Global;
    bInt4Global.SetGlobalBuffer((__gm__ AscendC::int4b_t*)bGM, bInt4SizeBytes);

    GlobalTensor<int8_t> bInt8Global;
    bInt8Global.SetGlobalBuffer((__gm__ int8_t*)bConvertedGm, bInt8SizeBytes);

    // Convert x2: int4 -> half -> int8
    {
        TPipe pipe;
        TQue<TPosition::VECIN, 1> bInt4Queue;
        TQue<TPosition::VECCALC, 1> bHalfQueue;
        TQue<TPosition::VECOUT, 1> bInt8Queue;
        pipe.InitBuffer(bInt4Queue, 1, bInt4SizeBytes);
        pipe.InitBuffer(bHalfQueue, 1, bHalfSizeBytes);
        pipe.InitBuffer(bInt8Queue, 1, bInt8SizeBytes);

        constexpr uint32_t MAX_CHUNK_SIZE = 16 * 1024;
        uint32_t chunkBDataSize = MinUint32(bDataSize, MAX_CHUNK_SIZE);

        for (uint32_t bOffset = 0; bOffset < bDataSize; bOffset += chunkBDataSize) {
            uint32_t currentBDataSize = MinUint32(chunkBDataSize, bDataSize - bOffset);
            uint32_t currentBInt4Bytes = currentBDataSize / 2;

            // Copy int4 -> UB
            auto bInt4Local = bInt4Queue.AllocTensor<AscendC::int4b_t>();
            DataCopy(bInt4Local, bInt4Global[bOffset / 2], currentBInt4Bytes / sizeof(AscendC::int4b_t));
            bInt4Queue.EnQue<AscendC::int4b_t>(bInt4Local);

            // int4 -> half -> int8
            auto bInt4ToProcess = bInt4Queue.DeQue<AscendC::int4b_t>();
            auto bHalfLocal = bHalfQueue.AllocTensor<half>();
            Cast<half, AscendC::int4b_t>(bHalfLocal, bInt4ToProcess, RoundMode::CAST_NONE, currentBDataSize);
            bHalfQueue.EnQue<half>(bHalfLocal);
            bInt4Queue.FreeTensor(bInt4ToProcess);

            auto bHalfToProcess = bHalfQueue.DeQue<half>();
            auto bInt8Local = bInt8Queue.AllocTensor<int8_t>();
            Cast<int8_t, half>(bInt8Local, bHalfToProcess, RoundMode::CAST_NONE, currentBDataSize);
            bInt8Queue.EnQue<int8_t>(bInt8Local);
            bHalfQueue.FreeTensor(bHalfToProcess);

            // Copy int8 -> workspace
            auto bInt8ToWrite = bInt8Queue.DeQue<int8_t>();
            DataCopy(bInt8Global[bOffset], bInt8ToWrite, currentBDataSize);
            bInt8Queue.FreeTensor(bInt8ToWrite);
        }
    }

    // Call cube kernel with x2 converted to int8, x1 unchanged
    QbmmCubeBasicApiKernel<A_TYPE_ORIGINAL, B_TYPE_CONVERTED, SCALE_TYPE, C_TYPE, BIAS_TYPE,
        aLayout, bLayout, cLayout, FULL_LOAD_MODE>(aGM, bConvertedGm, scale, bias, perTokenScale, cGM, tilingData);
}

} // namespace QuantBatchMatmulV3
} // namespace AscendC

#endif // QBMM_INT4_TO_INT8_PREPROCESS_CMCT_H