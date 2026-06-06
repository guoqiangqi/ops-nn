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
 * \brief vector kernel for batch_mat_mul_v3, used when B matrix last dim is 1
 */
#ifndef BATCH_MAT_MUL_V3_VECTOR_H
#define BATCH_MAT_MUL_V3_VECTOR_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

template <typename A_TYPE, typename B_TYPE, typename C_TYPE>
class BatchMatmulVectorKernel {
public:
    __aicore__ inline BatchMatmulVectorKernel() {}
    using A_T = typename A_TYPE::T;
    using B_T = typename B_TYPE::T;
    using C_T = typename C_TYPE::T;

    TBuf<TPosition::VECIN> aBuf, bBuf;
    TBuf<TPosition::VECOUT> cBuf;
    TBuf<TPosition::VECCALC> sharedTmpBuf, mulBuf;
    GlobalTensor<A_T> aGm;
    GlobalTensor<B_T> bGm;
    GlobalTensor<C_T> cGm;
    uint64_t coreUsed;
    uint64_t coreData;
    uint64_t copyLoop;
    uint64_t copyTail;
    uint64_t lastCopyLoop;
    uint64_t lastCopyTail;
    uint64_t rowsPerIter;
    uint64_t totalResult;
    uint64_t ptsTotal;
    uint64_t dimSizeSecondLast;
    uint64_t dimSizeLast;
    uint64_t bRowsPerBatch;
    uint64_t cTotalSize;
    LocalTensor<A_T> aUb;
    LocalTensor<B_T> bUb;
    LocalTensor<C_T> mulUb;
    LocalTensor<C_T> cUb;
    LocalTensor<C_T> sharedTmpUb;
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
        this->coreUsed = tilingData->vectorTilingInfo.coreUsed;
        this->coreData = tilingData->vectorTilingInfo.coreData;
        this->copyLoop = tilingData->vectorTilingInfo.copyLoop;
        this->copyTail = tilingData->vectorTilingInfo.copyTail;
        this->lastCopyLoop = tilingData->vectorTilingInfo.lastCopyLoop;
        this->lastCopyTail = tilingData->vectorTilingInfo.lastCopyTail;
        this->rowsPerIter = tilingData->vectorTilingInfo.rowsPerIter;
        this->totalResult = tilingData->vectorTilingInfo.totalResult;
        this->ptsTotal = tilingData->vectorTilingInfo.ptsTotal;
        this->dimSizeSecondLast = tilingData->vectorTilingInfo.dimSizeSecondLast;
        this->dimSizeLast = tilingData->vectorTilingInfo.dimSizeLast;
        this->bRowsPerBatch = tilingData->vectorTilingInfo.bRowsPerBatch;
        this->cTotalSize = tilingData->vectorTilingInfo.cTotalSize;
        aGm.SetGlobalBuffer((__gm__ A_T*)aGM, this->totalResult);
        bGm.SetGlobalBuffer((__gm__ B_T*)bGM, this->ptsTotal);
        cGm.SetGlobalBuffer((__gm__ C_T*)cGM, this->cTotalSize);
       
        pipe->InitBuffer(aBuf, this->rowsPerIter * dimSizeLast * sizeof(A_T));
        pipe->InitBuffer(bBuf, this->rowsPerIter * dimSizeLast * sizeof(B_T));
        pipe->InitBuffer(mulBuf, this->rowsPerIter * dimSizeLast * sizeof(C_T));
        pipe->InitBuffer(sharedTmpBuf, this->rowsPerIter * dimSizeLast * sizeof(C_T));
        pipe->InitBuffer(cBuf, this->rowsPerIter * sizeof(C_T));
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
                uint64_t address = startAddress + i * this->rowsPerIter;
                indicesCompute(this->rowsPerIter, address);
            }
            if (this->copyTail != 0) {
                uint64_t address = startAddress + this->copyLoop * this->rowsPerIter;
                indicesCompute(this->copyTail, address);
            }
        } else {
            for (uint32_t i = 0; i < this->lastCopyLoop; i++) {
                uint64_t address = startAddress + i * this->rowsPerIter;
                indicesCompute(this->rowsPerIter, address);
            }
            if (this->lastCopyTail != 0) {
                uint64_t address = startAddress + this->lastCopyLoop * this->rowsPerIter;
                indicesCompute(this->lastCopyTail, address);
            }
        }
    }

private:
    __aicore__ inline void indicesCompute(int32_t tensorSize, uint64_t address)
    {
        aUb = aBuf.Get<A_T>();
        bUb = bBuf.Get<B_T>();
        mulUb = mulBuf.Get<C_T>();
        cUb = cBuf.Get<C_T>();
        sharedTmpUb = sharedTmpBuf.Get<C_T>();
        DataCopyParams copyParamsUb{1, (uint16_t)(tensorSize * dimSizeLast * sizeof(A_T)), 0, 0};
        DataCopyParams copyParamsC{1, (uint16_t)(tensorSize * sizeof(C_T)), 0, 0};
        DataCopyPad(aUb, aGm[address * dimSizeLast], copyParamsUb, padParams);
        for (int32_t i = 0; i < tensorSize; i++) {
            uint64_t curAddress = address + i;
            uint64_t bBatchIdx = curAddress / dimSizeSecondLast;
            uint64_t bOffset = bBatchIdx * bRowsPerBatch;
            DataCopyParams copyParamsBRow{1, (uint16_t)(dimSizeLast * sizeof(B_T)), 0, 0};
            DataCopyPad(bUb[i * dimSizeLast], bGm[bOffset], copyParamsBRow, padParams);
        }
        PipeBarrier<PIPE_ALL>();
        Mul(mulUb, aUb, bUb, tensorSize * dimSizeLast);
        PipeBarrier<PIPE_ALL>();
        ReduceSum(cUb, mulUb, sharedTmpUb, dimSizeLast);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(cGm[address], cUb, copyParamsC);
        PipeBarrier<PIPE_ALL>();
    }
};

#endif // BATCH_MAT_MUL_V3_VECTOR_H
