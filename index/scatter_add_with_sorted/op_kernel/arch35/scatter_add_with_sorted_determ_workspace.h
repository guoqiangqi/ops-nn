/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_ADD_WITH_SORTED_SIMD_DETERM_WORKSPACE_H
#define SCATTER_ADD_WITH_SORTED_SIMD_DETERM_WORKSPACE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "scatter_add_with_sorted_struct.h"

namespace ScatterAddWithSorted {
using namespace AscendC;


template<typename T, typename U>//T var和updates的数据类型 U 	indices的数据类型
class ScatterAddWithSortedSimdDtermWorkspace 
{
public:
    __aicore__ inline ScatterAddWithSortedSimdDtermWorkspace(void){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedSimdTilingData* tilingData);
    __aicore__ inline void CopyInIndicesWorkspace(LocalTensor<U>& indicesWorkspaceLocal);
    __aicore__ inline void CopyIn(LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint32_t nBurst, uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0);
    __aicore__ inline void CopyOut(GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint32_t nBurst, uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0);
    __aicore__ inline void ComputeSumAndCopyOut(LocalTensor<T>& yLocal, int32_t curLoopRows, int32_t curLoopCols, int32_t curLoopColsAlign, int64_t colOffset, U& curId, int64_t row);
    __aicore__ inline void Process();


private:
    GlobalTensor<U> indexWorkspace_;
    GlobalTensor<T> sumWorkspace_;
    GlobalTensor<T> varRefGm_; // 结果var全局内存

    TQue<QuePosition::VECIN, BUFFER_NUM> updatesQueue_; // updates队列
    TBuf<QuePosition::VECCALC> indicesWorkspaceBuf_;
    TBuf<QuePosition::VECCALC> yBuf_;

    const ScatterAddWithSortedSimdTilingData* tilingData_;
    int64_t indexByteOffset = 0;
    int32_t ubStride = 0;
    uint32_t blockIdx_ = 0;
    uint32_t rowCoreIdx_ = 0; // 行核idx
    uint32_t colCoreIdx_ = 0; // 列核idx
    int64_t colUbLoop_ = 0;
    int64_t normalLoopCols_ = 0; // 当前核ub正常循环一次处理的列数
    int64_t tailLoopCols_ = 0; // 当前核ub尾循环一次处理的列数

    int64_t colGmOffset_ = 0;

    constexpr static int32_t blockNumT_ = platform::GetUbBlockSize() / sizeof(T);

};


template <typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDtermWorkspace<T, U>::Init(GM_ADDR var, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedSimdTilingData* tilingData)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();

    if (blockIdx_ >= tilingData_->needCoreNum) {
        return;
    }

    rowCoreIdx_ = blockIdx_ / tilingData_->coreNumInCol;//看当前核处理块的行序号
    colCoreIdx_ = blockIdx_ % tilingData_->coreNumInCol;//看当前核处理块的列序号
    colGmOffset_ = colCoreIdx_ * tilingData_->normalCoreColDetermNum;
    colUbLoop_ = colCoreIdx_ == tilingData_->coreNumInColDeterm - 1 ? tilingData_->tailCoreColUbDetermLoop : tilingData_->normalCoreColUbDetermLoop;//列UB循环次数
    normalLoopCols_ = colCoreIdx_ == tilingData_->coreNumInColDeterm - 1 ? tilingData_->tailCoreNormalLoopDetermCols : tilingData_->normalCoreNormalLoopDetermCols;
    tailLoopCols_ = colCoreIdx_ == tilingData_->coreNumInColDeterm - 1 ? tilingData_->tailCoreTailLoopDetermCols : tilingData_->normalCoreTailLoopDetermCols;
    ubStride = tilingData_->ubBlock / sizeof(U);
    int64_t sumAreaBytes = tilingData_->coreNumInRow * DOUBLE * tilingData_->vecAlignSize;
    int64_t indexAreaOffsetBytes = sumAreaBytes;
    int64_t indexOffset = (indexAreaOffsetBytes + sizeof(U) - 1) / sizeof(U);    

    indexWorkspace_.SetGlobalBuffer((__gm__ U*)workspace + indexOffset);
    sumWorkspace_.SetGlobalBuffer((__gm__ T*)workspace);
    varRefGm_.SetGlobalBuffer((__gm__ T *)(varRef));

    pipeIn.InitBuffer(updatesQueue_, BUFFER_NUM, tilingData_->updatesDeterminBufferSize);
    pipeIn.InitBuffer(indicesWorkspaceBuf_, tilingData_->indicesWorkspaceBufferSize);
    pipeIn.InitBuffer(yBuf_, tilingData_->outBufferDeterminSize);
}


template <typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDtermWorkspace<T, U>::CopyInIndicesWorkspace(LocalTensor<U>& indicesWorkspaceLocal)
{
    DataCopyPadExtParams<U> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    // 一次性读取所有行核的索引
    // 每个cacheline读取两个索引，跳过cacheline的padding部分
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = tilingData_->coreNumInRow;  // 有多少个cacheline
    dataCoptExtParams.blockLen = DOUBLE * sizeof(U);  // 每个cacheline读取两个索引
    dataCoptExtParams.srcStride = cacheLineSize - DOUBLE * sizeof(U);  // 跳过padding
    dataCoptExtParams.dstStride = 0;  // 连续存储到UB  
    // 从索引区的起始位置开始读取
    DataCopyPad(indicesWorkspaceLocal, indexWorkspace_, dataCoptExtParams, dataCopyPadExtParams);
}

/*-----------------------------------------------------------------------------------*/
template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDtermWorkspace<T, U>::CopyIn(
    LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint32_t nBurst, uint32_t copyLen,
    uint32_t srcStride, uint32_t dstStride)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;                // 连续传输块个数
    dataCoptExtParams.blockLen = copyLen * sizeof(T);     // 每块大小
    dataCoptExtParams.srcStride = srcStride * sizeof(T);  // 源地址相邻块间隔
    dataCoptExtParams.dstStride = dstStride * sizeof(T);  // 目的地址相邻块间隔
    DataCopyPad(dstLocal, srcGm[offset], dataCoptExtParams, dataCopyPadExtParams);//目标地址如果是ub，会自动对齐到block
}


template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDtermWorkspace<T, U>::CopyOut(
    GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint32_t nBurst, uint32_t copyLen,
    uint32_t srcStride, uint32_t dstStride)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = dstStride * sizeof(T);
    DataCopyPad(dstGm[offset], srcLocal, dataCoptExtParams);
}

template <typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDtermWorkspace<T, U>::Process()
{
    if (blockIdx_ >= tilingData_->needCoreNum) {
        return;
    }

    LocalTensor<U> indicesWorkspaceLocal = indicesWorkspaceBuf_.Get<U>();
    CopyInIndicesWorkspace(indicesWorkspaceLocal);
    
    // 同步以确保索引数据可用
    event_t syncEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(syncEvent);
    WaitFlag<HardEvent::MTE2_S>(syncEvent);
    
    // 处理每个列块
    for (int64_t col = 0; col < colUbLoop_; col++) {
        int64_t curLoopCols = col == colUbLoop_ - 1 ? tailLoopCols_ : normalLoopCols_;
        int64_t curLoopColsAlign = (curLoopCols + blockNumT_ - 1) / blockNumT_ * blockNumT_;
        int64_t colOffset = colGmOffset_ + col * normalLoopCols_;
        
        // 获取当前行核的头部和尾部索引
        U currentHead = indicesWorkspaceLocal.GetValue(ubStride * rowCoreIdx_);
        U currentTail = indicesWorkspaceLocal.GetValue(ubStride * rowCoreIdx_ + 1);    
        // 获取前后行核的索引
        U prevTail = static_cast<U>(-1);
        U nextHead = static_cast<U>(-1); 
        if (rowCoreIdx_ > 0) {
            prevTail = indicesWorkspaceLocal.GetValue(ubStride * (rowCoreIdx_ - 1) + 1);
        }
        if (rowCoreIdx_ < tilingData_->coreNumInRow - 1) {
            nextHead = indicesWorkspaceLocal.GetValue(ubStride * (rowCoreIdx_ + 1));
        }
        
        // ========== 处理HEAD INDEX ==========
        if (currentHead != static_cast<U>(-1)) {
            // 判断：是否已被上一核处理？(上一核tail == 当前核head)
            bool isHeadHandledByPrev = (rowCoreIdx_ > 0 && prevTail == currentHead);
            
            if (!isHeadHandledByPrev) {
                // 搬入当前行核的头部累加行
                uint64_t headOffset = (rowCoreIdx_ * DOUBLE) * tilingData_->vecAlignSize / sizeof(T) + colOffset;
                LocalTensor<T> updatesLocal = updatesQueue_.AllocTensor<T>();
                CopyIn(updatesLocal, sumWorkspace_, headOffset, 1, curLoopCols);
                updatesQueue_.EnQue(updatesLocal);
                updatesLocal = updatesQueue_.DeQue<T>();
                
                LocalTensor<T> yLocal = yBuf_.Get<T>();
                DataCopy(yLocal, updatesLocal, curLoopColsAlign);
                updatesQueue_.FreeTensor(updatesLocal);
                
                // 同步计算完成
                event_t calcEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(calcEvent);
                WaitFlag<HardEvent::V_MTE3>(calcEvent);
                
                // 原子写入
                SetAtomicAdd<T>();
                uint64_t dstOffset = static_cast<uint64_t>(currentHead) * tilingData_->updatesInner + colOffset;
                CopyOut(varRefGm_, yLocal, dstOffset, 1, curLoopCols);
                SetAtomicNone();
                
                // 同步输出完成
                event_t outEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(outEvent);
                WaitFlag<HardEvent::MTE3_V>(outEvent);
            }
        }
        
        // ========== 处理TAIL INDEX ==========
        if (currentTail != static_cast<U>(-1)) {
            // 判断：当前核的尾部索引是否已经被前一个核处理
            bool isTailHandledByPrev = (rowCoreIdx_ > 0 && prevTail == currentTail);
            
            if (!isTailHandledByPrev) {
                // 当前核的尾部索引没有被前一个核处理，当前核负责处理
                // 搬入当前核的尾部累加行
                uint64_t tailOffset = (rowCoreIdx_ * DOUBLE + 1) * tilingData_->vecAlignSize / sizeof(T) + colOffset;
                LocalTensor<T> updatesLocal = updatesQueue_.AllocTensor<T>();
                CopyIn(updatesLocal, sumWorkspace_, tailOffset, 1, curLoopCols);
                updatesQueue_.EnQue(updatesLocal);
                updatesLocal = updatesQueue_.DeQue<T>();
                
                LocalTensor<T> yLocal = yBuf_.Get<T>();
                DataCopy(yLocal, updatesLocal, curLoopColsAlign);
                updatesQueue_.FreeTensor(updatesLocal);
                
                // 向后查找需要合并的核
                int32_t nextCore = rowCoreIdx_ + 1;
                U currentTailIndex = currentTail;
                
                while (nextCore < tilingData_->coreNumInRow) {
                    U nextCoreHead = indicesWorkspaceLocal.GetValue(ubStride * nextCore);
                    U nextCoreTail = indicesWorkspaceLocal.GetValue(ubStride * nextCore + 1);
                    
                    bool hasMerged = false;
                    
                    // 特殊情况：下一个核的头部是-1，但尾部是相同索引
                    if (nextCoreHead == static_cast<U>(-1) && nextCoreTail == currentTailIndex) {
                        // 搬入下一个核的尾部累加行
                        uint64_t nextTailOffset = (nextCore * DOUBLE + 1) * tilingData_->vecAlignSize / sizeof(T) + colOffset;
                        LocalTensor<T> nextTailLocal = updatesQueue_.AllocTensor<T>();
                        CopyIn(nextTailLocal, sumWorkspace_, nextTailOffset, 1, curLoopCols);
                        updatesQueue_.EnQue(nextTailLocal);
                        nextTailLocal = updatesQueue_.DeQue<T>();
                        
                        Add(yLocal, yLocal, nextTailLocal, curLoopCols);
                        updatesQueue_.FreeTensor(nextTailLocal);
                        hasMerged = true;
                    }
                    // 检查下一个核的头部是否是相同索引
                    else if (nextCoreHead == currentTailIndex && nextCoreHead != static_cast<U>(-1)) {
                        // 搬入下一个核的头部累加行
                        uint64_t nextHeadOffset = (nextCore * DOUBLE) * tilingData_->vecAlignSize / sizeof(T) + colOffset;
                        LocalTensor<T> nextHeadLocal = updatesQueue_.AllocTensor<T>();
                        CopyIn(nextHeadLocal, sumWorkspace_, nextHeadOffset, 1, curLoopCols);
                        updatesQueue_.EnQue(nextHeadLocal);
                        nextHeadLocal = updatesQueue_.DeQue<T>();
                        
                        Add(yLocal, yLocal, nextHeadLocal, curLoopCols);
                        updatesQueue_.FreeTensor(nextHeadLocal);
                        hasMerged = true;
                    }
                    
                    // 如果下一个核的尾部是-1，说明这个核的索引已经处理完
                    if (!hasMerged || nextCoreTail == static_cast<U>(-1)) {
                        break;
                    }                 
                    nextCore++;
                }               
                // 同步计算完成
                event_t calcEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(calcEvent);
                WaitFlag<HardEvent::V_MTE3>(calcEvent);
                
                // 原子写入
                SetAtomicAdd<T>();
                uint64_t dstOffset = static_cast<uint64_t>(currentTailIndex) * tilingData_->updatesInner + colOffset;
                CopyOut(varRefGm_, yLocal, dstOffset, 1, curLoopCols);
                SetAtomicNone();
                
                // 同步输出完成
                event_t outEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(outEvent);
                WaitFlag<HardEvent::MTE3_V>(outEvent);
            }
        }
    }
}
}
#endif