/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file batch_mat_mul_v3_vector.h
 * \brief
 */
#ifndef BATCH_MAT_MUL_V3_VECTOR_H
#define BATCH_MAT_MUL_V3_VECTOR_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "batch_mat_mul_v3_tiling_data.h"

using namespace AscendC;
using namespace matmul;
constexpr int32_t BUFFER_NUM = 2;  // tensor num for each queue

class KernelBatchMatmulVector {
public:
    __aicore__ inline KernelBatchMatmulVector() {}

    TBuf<TPosition::VECCALC> aBuf, bBuf, cBuf, indicesOffsetBuf, indicesPairBuf, tempGmBuf;
    GlobalTensor<DTYPE_PROJECTION_MAT> aGm;
    GlobalTensor<DTYPE_PTS_EXTEND> bGm;
    GlobalTensor<DTYPE_POINT_2D> cGm;
    uint64_t coreUsed;
    uint64_t coreData;
    uint64_t copyLoop;
    uint64_t copyTail;
    uint64_t lastCopyLoop;
    uint64_t lastCopyTail;
    uint64_t availableUbSize;
    uint64_t totalResult;
    uint64_t ptsTotal;
    uint64_t dimSizeSecondLast;
    uint64_t dimSizeLast;
    LocalTensor<DTYPE_PROJECTION_MAT> aUb;
    LocalTensor<DTYPE_PROJECTION_MAT> bUb;
    LocalTensor<DTYPE_PROJECTION_MAT> cUb;
    DataCopyPadParams padParams{false, 0, 0, 0};
    int32_t totalKernelSize;
    int32_t dataEachBlock = 8;

    __aicore__ inline void Init(GM_ADDR aGM,
                                GM_ADDR bGM,
                                GM_ADDR cGM,
                                GM_ADDR biasGM,
                                GM_ADDR offsetWGM,
                                GM_ADDR workspaceGM,
                                BatchMatmulTilingData* tilingData, TPipe* pipe)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        // For vector calculation, we need to extract relevant parameters from BatchMatmulTilingData
        this->coreUsed = tilingData->multiBatchInfo.batchUsedCoreNum;
        this->coreData = tilingData->multiBatchInfo.aBatchDimAll;
        this->copyLoop = 1;
        this->copyTail = 0;
        this->lastCopyLoop = 1;
        this->lastCopyTail = 0;
        this->availableUbSize = 64; // Default UB size for vector calculation
        this->totalResult = tilingData->multiBatchInfo.aBatchDimAll * tilingData->matmulTiling.matmulTiling.M * tilingData->matmulTiling.matmulTiling.N;
        this->ptsTotal = tilingData->multiBatchInfo.bBatchDimAll * tilingData->matmulTiling.matmulTiling.Kb * tilingData->matmulTiling.matmulTiling.N;
        this->dimSizeSecondLast = tilingData->matmulTiling.matmulTiling.M;
        this->dimSizeLast = tilingData->matmulTiling.matmulTiling.N;
        aGm.SetGlobalBuffer((__gm__ DTYPE_PROJECTION_MAT*)aGM, this->totalResult);
        bGm.SetGlobalBuffer((__gm__ DTYPE_PTS_EXTEND*)bGm, this->ptsTotal);
        cGm.SetGlobalBuffer((__gm__ DTYPE_POINT_2D*)cGM, this->totalResult);
       
        pipe->InitBuffer(aBuf, this->availableUbSize * dimSizeSecondLast * sizeof(DTYPE_PROJECTION_MAT));
        pipe->InitBuffer(bBuf, this->availableUbSize * dimSizeSecondLast * sizeof(DTYPE_PTS_EXTEND));
        pipe->InitBuffer(cBuf, this->availableUbSize * dimSizeSecondLast * sizeof(DTYPE_POINT_2D));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreId = GetBlockIdx();
        uint64_t startAddress = coreId * this->coreData;
        if (coreId >= this->coreUsed) {
            return;
        }
        if (coreId != (this->coreUsed -1)) {
            for (uint32_t i = 0; i < this->copyLoop; i++) {
                uint64_t address = startAddress + i * this->availableUbSize;
                indicesCompute(this->availableUbSize, address);
            }
            if (this->copyTail != 0) {
                uint64_t address = startAddress + this->copyLoop * this->availableUbSize;
                indicesCompute(this->copyTail, address);
            }
        } else {
            for (uint32_t i = 0; i < this->lastCopyLoop; i++) {
                uint64_t address = startAddress + i * this->availableUbSize;
                indicesCompute(this->availableUbSize, address);
            }
            if (this->lastCopyTail != 0) {
                uint64_t address = startAddress + this->lastCopyLoop * this->availableUbSize;
                indicesCompute(this->lastCopyTail, address);
            }
        }
    }

private:
    __aicore__ inline void indicesCompute(int32_t tensorSize, uint64_t address)
    {
        aUb = aBuf.Get<DTYPE_PROJECTION_MAT>();
        bUb = bBuf.Get<DTYPE_PTS_EXTEND>();
        cUb = cBuf.Get<DTYPE_POINT_2D>();
        DataCopyPadParams proPadParams{true, 0, 4, 0};
        DataCopyParams copyParamsProjUb{1, (uint16_t)(tensorSize * dimSizeSecondLast * sizeof(DTYPE_PROJECTION_MAT)), 0, 0};
        DataCopyPad(bUb, bGm[address * dimSizeLast], copyParamsProjUb, padParams);
        DataCopyPad(aUb, aGm[address * dimSizeLast], copyParamsProjUb, padParams);
        PipeBarrier<PIPE_ALL>();
        Mul(cUb, aUb, bUb, tensorSize * dimSizeLast);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(cGm[address * dimSizeSecondLast], cUb, copyParamsProjUb);
        PipeBarrier<PIPE_ALL>();
    }
};

extern "C" __global__ __aicore__ void batch_matmul_vector(GM_ADDR aGM, GM_ADDR bGM,
                                                        GM_ADDR cGM,
                                                        GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    GET_TILING_DATA(tilingData, tilingGM);
    KernelBatchMatmulVector op;
    TPipe pipe;
    op.Init(aGM, bGM, cGM, nullptr, nullptr, workspaceGM, &tilingData, &pipe);
    op.Process();
}

#endif // BATCH_MAT_MUL_V3_VECTOR_H