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
 * \file spmv.h
 * \brief
 */
#ifndef __SPMV_H__
#define __SPMV_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "spmv_tiling_data.h"
#include "spmv_tiling_key.h"

namespace NsSpmv {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class Spmv {
public:
    __aicore__ inline Spmv(){};

    __aicore__ inline void Init(
        GM_ADDR rowPtr, GM_ADDR colIdx, GM_ADDR vals, GM_ADDR x, GM_ADDR y, const SpmvTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t currentRow);
    __aicore__ inline void CopyOut(int32_t currentRow);
    __aicore__ inline void Compute(int32_t currentRow);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueColIdx, inQueueVals;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TQue<AscendC::TPosition::VECCALC, BUFFER_NUM> workQueueX, workQueueReduce, floatQueueReduce;
    AscendC::GlobalTensor<uint32_t> rowPtrGm;
    AscendC::GlobalTensor<uint32_t> colIdxGm;
    AscendC::GlobalTensor<T> valsGm;
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> yGm;

    uint32_t totalRowsNum; // 输入的总行数
    uint32_t totalColsNum; // 输入的总列数
    uint32_t startRow;     // 当前核处理的起始行
    uint32_t endRow;       // 下一个核处理的起始行
    uint32_t blockRowNum;  // 当前核处理的行数（=endRow-startRow）
    uint32_t blockLength;  // 当前核处理vals中元素的个数
    uint32_t tileLength;   // 设置成当前核处理的行中，每行元素的最大值
};

template <typename T>
__aicore__ inline void Spmv<T>::Init(
    GM_ADDR rowPtr, GM_ADDR colIdx, GM_ADDR vals, GM_ADDR x, GM_ADDR y, const SpmvTilingData* tilingData)
{
    this->totalRowsNum = tilingData->totalRowsNum;
    this->totalColsNum = tilingData->totalColsNum;
    uint32_t tempRowNum = totalRowsNum % AscendC::GetBlockNum(); // 均分之后剩下的行数
    if (AscendC::GetBlockIdx() < tempRowNum) {                   // 计算每个核分到多少行，整除后剩下的行分给前面的核
        this->blockRowNum = this->totalRowsNum / AscendC::GetBlockNum() + 1;
        this->startRow = this->blockRowNum * AscendC::GetBlockIdx();
    } else {
        this->blockRowNum = this->totalRowsNum / AscendC::GetBlockNum();
        this->startRow = this->blockRowNum * AscendC::GetBlockIdx() + tempRowNum;
    }
    this->endRow = this->startRow + this->blockRowNum;

    uint32_t startValIdx = reinterpret_cast<__gm__ uint32_t*>(rowPtr)[this->startRow]; // 当前核处理的起始元素下标
    uint32_t endValIdx = reinterpret_cast<__gm__ uint32_t*>(rowPtr)[this->endRow];
    this->blockLength = endValIdx - startValIdx;
    
    this->tileLength = 0;
    for (int i = this->startRow; i < this->endRow; i++) {
        uint32_t rowLength =
            reinterpret_cast<__gm__ uint32_t*>(rowPtr)[i + 1] - reinterpret_cast<__gm__ uint32_t*>(rowPtr)[i];
        this->tileLength = rowLength < this->tileLength ? this->tileLength : rowLength;
    }

    rowPtrGm.SetGlobalBuffer((__gm__ uint32_t*)rowPtr + this->startRow, this->blockRowNum + 1); // 直接从ub访问
    colIdxGm.SetGlobalBuffer((__gm__ uint32_t*)colIdx + startValIdx, this->blockLength);
    valsGm.SetGlobalBuffer((__gm__ T*)vals + startValIdx, this->blockLength);
    xGm.SetGlobalBuffer((__gm__ T*)x, this->totalColsNum); // x不切分，直接从ub访问
    yGm.SetGlobalBuffer((__gm__ T*)y + this->startRow, this->blockRowNum);

    pipe.InitBuffer(inQueueColIdx, BUFFER_NUM, this->tileLength * sizeof(uint32_t));
    pipe.InitBuffer(inQueueVals, BUFFER_NUM, this->tileLength * sizeof(T));
    pipe.InitBuffer(workQueueX, BUFFER_NUM, this->tileLength * sizeof(T));      // 管理localX，不是gmx
    pipe.InitBuffer(workQueueReduce, BUFFER_NUM, this->tileLength * sizeof(float)); // ReduceSum接口用到
    pipe.InitBuffer(floatQueueReduce, BUFFER_NUM, this->tileLength * sizeof(float));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, sizeof(T));                          // 最小需要16
}

template <typename T>
__aicore__ inline void Spmv<T>::CopyIn(int32_t currentRow)
{
    AscendC::LocalTensor<uint32_t> colIdxLocal = inQueueColIdx.AllocTensor<uint32_t>();
    AscendC::LocalTensor<T> valsLocal = inQueueVals.AllocTensor<T>();
    uint32_t copyLengthColIdx = this->tileLength * sizeof(uint32_t);
    uint32_t copyLengthVals = this->tileLength * sizeof(T);
    AscendC::DataCopyExtParams copyParamsColIdx{1, copyLengthColIdx, 0, 0, 0};
    AscendC::DataCopyExtParams copyParamsVals{1, copyLengthVals, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint32_t> padParamsColIdx{false, 0, 0, 0}; 
    AscendC::DataCopyPadExtParams<T> padParamsVals{false, 0, 0, 0};
    AscendC::DataCopyPad(colIdxLocal, colIdxGm[(rowPtrGm(currentRow) - rowPtrGm(0))], copyParamsColIdx, padParamsColIdx);
    // AscendC::printf("colIdxLocal(0)=%d\n", colIdxLocal(0));
    AscendC::DataCopyPad(valsLocal, valsGm[(rowPtrGm(currentRow) - rowPtrGm(0))], copyParamsVals, padParamsVals);

    inQueueColIdx.EnQue(colIdxLocal);
    inQueueVals.EnQue(valsLocal);
}

template <typename T>
__aicore__ inline void Spmv<T>::CopyOut(int32_t currentRow)
{
    AscendC::LocalTensor<T> yLocal = outQueueY.DeQue<T>();
    AscendC::DataCopyExtParams copyParams{1, sizeof(T), 0, 0, 0};
    AscendC::DataCopyPad(yGm[currentRow], yLocal, copyParams);

    outQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Spmv<T>::Compute(int32_t currentRow)
{
    AscendC::LocalTensor<uint32_t> colIdxLocal = inQueueColIdx.DeQue<uint32_t>();
    AscendC::LocalTensor<T> valsLocal = inQueueVals.DeQue<T>();
    AscendC::LocalTensor<T> xLocal = workQueueX.AllocTensor<T>(); // 用来存储xGM中取到的值
    AscendC::LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
    AscendC::LocalTensor<float> sharedTmpBuffer = workQueueReduce.AllocTensor<float>();
    AscendC::LocalTensor<float> floatTmpBuffer = floatQueueReduce.AllocTensor<float>();

    // 将需要计算的值从xgm中取出，存入localtensorX, xLocal.(i) = xGm.(colIdxLocal(i))
    const __gm__ T* xGmPhyAddr = xGm.GetPhyAddr(); // 提升scalar操作的效率
    __ubuf__ T* xLocalUb = (__ubuf__ T*)xLocal.GetPhyAddr();
    __ubuf__ uint32_t* colIdxLocalUb = (__ubuf__ uint32_t*)colIdxLocal.GetPhyAddr();

    int32_t eventIDMTE2ToS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);

    int validNum = rowPtrGm(currentRow + 1) - rowPtrGm(currentRow);
    if(validNum>0){
        for (int i = 0; i < validNum; i++) {
            int xi = colIdxLocalUb[i];
            T x_value = xGmPhyAddr[xi];
            xLocalUb[i] = x_value;
        }

        int32_t eventIDSToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(eventIDSToV);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(eventIDSToV);

        AscendC::Mul(xLocal, xLocal, valsLocal, validNum);
        AscendC::PipeBarrier<PIPE_V>();
        
        if constexpr (std::is_same_v<T, float>){
            AscendC::ReduceSum<float>(yLocal, xLocal, sharedTmpBuffer, validNum);
        }
        else{
            AscendC::Cast<float, T>(floatTmpBuffer, xLocal, AscendC::RoundMode::CAST_ROUND, this->tileLength);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum(floatTmpBuffer, floatTmpBuffer, sharedTmpBuffer, validNum); // 规约
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<T, float>(yLocal, floatTmpBuffer, AscendC::RoundMode::CAST_ROUND, this->tileLength);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    else{
        yLocal.SetValue(0, static_cast<T>(0));
    }
    
    outQueueY.EnQue<T>(yLocal);

    inQueueColIdx.FreeTensor(colIdxLocal);
    inQueueVals.FreeTensor(valsLocal);
    workQueueX.FreeTensor(xLocal);
    workQueueReduce.FreeTensor(sharedTmpBuffer);
    floatQueueReduce.FreeTensor(floatTmpBuffer);
}

template <typename T>
__aicore__ inline void Spmv<T>::Process()
{
    // 循环处理每一行
    for (int32_t m = 0; m < this->blockRowNum; m++) {
        CopyIn(m);
        Compute(m);
        CopyOut(m);
    }
}

} // namespace NsSpmv
#endif // SPMV_H