/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License")
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef SCATTER_ADD_WITH_SORTED_SIMD_DETERM_H
#define SCATTER_ADD_WITH_SORTED_SIMD_DETERM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "scatter_add_with_sorted_struct.h"

namespace ScatterAddWithSorted {
using namespace AscendC;

constexpr uint32_t cacheLineSize = 128;
constexpr uint32_t DOUBLE = 2;

template<typename T, typename U>//T var和updates的数据类型 U 	indices的数据类型
class ScatterAddWithSortedSimdDterm {
public:
    __aicore__ inline ScatterAddWithSortedSimdDterm(void){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedSimdTilingData* tilingData);
    __aicore__ inline void CopyIn(LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint32_t nBurst, uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0);
    __aicore__ inline void CopyInIndices(LocalTensor<U> dstLocal, GlobalTensor<U> srcGm, uint64_t offset, uint32_t nBurst, uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0);
    __aicore__ inline void CopyOut(GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint32_t nBurst, uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0);
    __aicore__ inline void ComputeSumAndCopyOut(LocalTensor<T>& yLocal, int32_t curLoopRows, int32_t curLoopCols, int32_t curLoopColsAlign, int64_t colOffset, U& curId, int64_t row);
    __aicore__ inline void Process();
    __aicore__ inline void CopyOutToWorkspace(LocalTensor<T>& dataLocal, int32_t burstLen, int64_t colOffset, int32_t writePosition);
    __aicore__ inline void CopyOutIndexToWorkspace(LocalTensor<U>& tmpLocal);


private:
    GlobalTensor<T> varGm_;// var全局内存
    GlobalTensor<U> indicesGm_;
    GlobalTensor<U> posGm_;
    GlobalTensor<T> updatesGm_;
    GlobalTensor<T> varRefGm_; // 结果var全局内存
    GlobalTensor<T> sumWorkspace_;
    GlobalTensor<U> indexWorkspace_;

    TQue<QuePosition::VECIN, BUFFER_NUM> updatesQueue_; // updates队列
    TQue<QuePosition::VECIN, BUFFER_NUM> indicesQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> posQueue_;
    TQue<QuePosition::VECIN, 1> lastCoreLastIndexQueue_;
    TQue<QuePosition::VECIN, 1> nextCoreFirstIndexQueue_;
    TBuf<QuePosition::VECCALC> yBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;//用于暂时存放行核的首index和尾index的id
    const ScatterAddWithSortedSimdTilingData* tilingData_;


    uint32_t blockIdx_ = 0;
    uint32_t rowCoreIdx_ = 0; // 行核idx
    uint32_t colCoreIdx_ = 0; // 列核idx

    int64_t rowGmOffset_ = 0; // 当前核处理的数据块在GM行上的偏移
    int64_t colGmOffset_ = 0; // 当前核处理的数据块在GM列上的偏移

    int64_t rowUbLoop_ = 0; // 当前核的ub在行上的循环次数
    int64_t colUbLoop_ = 0; // 当前核的ub在列上的循环次数

    int64_t normalLoopRows_ = 0; // 当前核ub正常循环一次处理的行数
    int64_t tailLoopRows_ = 0; // 当前核ub尾循环一次处理的行数
    int64_t normalLoopCols_ = 0; // 当前核ub正常循环一次处理的列数
    int64_t tailLoopCols_ = 0; // 当前核ub尾循环一次处理的列数
    int64_t indexByteOffset = 0;


    U preId_ = -1; 
    U prevCoreLastIndex_ = -2;  
    U nextCoreFirstIndex_ = -2;
    U headIndex_ = -1; 
    U tailIndex_ = -1;
    bool isStartRowCore_ = false;
    bool isEndRowCore_ = false;
    bool headToWorkspace_ = false;
    bool tailToWorkspace_ = false;
    
    constexpr static int32_t blockNumT_ = platform::GetUbBlockSize() / sizeof(T);
};


template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::Init(
    GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedSimdTilingData* tilingData)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();

    if (blockIdx_ >= tilingData_->needCoreNum) {
        return;
    }

    rowCoreIdx_ = blockIdx_ / tilingData_->coreNumInCol;//看当前核处理块的行序号
    colCoreIdx_ = blockIdx_ % tilingData_->coreNumInCol;//看当前核处理块的列序号
    isStartRowCore_ = rowCoreIdx_ == 0; // 首行核
    isEndRowCore_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1; // 尾行核

    rowGmOffset_ = rowCoreIdx_ * tilingData_->normalCoreRowNum;//tilingData_->normalCoreOutterNum：每个正常核处理的行数  rowGmOffset_：当前核处理的起始行在全局内存中的偏移
    colGmOffset_ = colCoreIdx_ * tilingData_->normalCoreColNum;

    rowUbLoop_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1 ? tilingData_->tailCoreRowUbLoop : tilingData_->normalCoreRowUbLoop;//rowUbLoop_：当前核需要执行的行方向UB循环次数
    colUbLoop_ = colCoreIdx_ == tilingData_->coreNumInCol - 1 ? tilingData_->tailCoreColUbLoop : tilingData_->normalCoreColUbLoop;//列UB循环次数

    normalLoopRows_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1 ? tilingData_->tailCoreNormalLoopRows : tilingData_->normalCoreNormalLoopRows;//在行UB循环中，前n-1次循环每次处理的行数
    tailLoopRows_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1 ? tilingData_->tailCoreTailLoopRows : tilingData_->normalCoreTailLoopRows;//尾部行循环处理的行数
    normalLoopCols_ = colCoreIdx_ == tilingData_->coreNumInCol - 1 ? tilingData_->tailCoreNormalLoopCols : tilingData_->normalCoreNormalLoopCols;
    tailLoopCols_ = colCoreIdx_ == tilingData_->coreNumInCol - 1 ? tilingData_->tailCoreTailLoopCols : tilingData_->normalCoreTailLoopCols;

    indexByteOffset = tilingData_->coreNumInRow * DOUBLE * tilingData_->vecAlignSize + rowCoreIdx_ * cacheLineSize;
    
    updatesGm_.SetGlobalBuffer((__gm__ T *)(updates));//设置updates数据的起始地址；
    indicesGm_.SetGlobalBuffer((__gm__ U*)indices);//设置每个核的indices的起始位置
    posGm_.SetGlobalBuffer((__gm__ U*)pos);
    varRefGm_.SetGlobalBuffer((__gm__ T *)(varRef));//记录传入的地址值 设置GlobalTensor的内部指针  准备后续的CopyIn/CopyOut操作 不分配内存，只是建立映射关系
    sumWorkspace_.SetGlobalBuffer((__gm__ T*)workspace + rowCoreIdx_ * DOUBLE * tilingData_->vecAlignSize);
    indexWorkspace_.SetGlobalBuffer((__gm__ U*)workspace + indexByteOffset);

    pipeIn.InitBuffer(updatesQueue_, BUFFER_NUM, tilingData_->updatesBufferSize); // 需要满足double  block对齐
    pipeIn.InitBuffer(indicesQueue_, BUFFER_NUM, tilingData_->indicesBufferSize);
    pipeIn.InitBuffer(posQueue_, BUFFER_NUM, tilingData_->posBufferSize);
    pipeIn.InitBuffer(lastCoreLastIndexQueue_, 1, tilingData_->FrontAndBackIndexSize / 2);
    pipeIn.InitBuffer(nextCoreFirstIndexQueue_, 1, tilingData_->FrontAndBackIndexSize / 2);
    pipeIn.InitBuffer(yBuf_, tilingData_->outBufferSize);
    pipeIn.InitBuffer(tmpBuf_, platform::GetUbBlockSize()); // 放头尾id
}

template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::CopyIn(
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
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::CopyInIndices(
    LocalTensor<U> dstLocal, GlobalTensor<U> srcGm, uint64_t offset, uint32_t nBurst, uint32_t copyLen,
    uint32_t srcStride, uint32_t dstStride)
{
    DataCopyPadExtParams<U> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;                // 连续传输块个数
    dataCoptExtParams.blockLen = copyLen * sizeof(U);     // 每块大小
    dataCoptExtParams.srcStride = srcStride * sizeof(U);  // 源地址相邻块间隔
    dataCoptExtParams.dstStride = dstStride * sizeof(U);  // 目的地址相邻块间隔
    DataCopyPad(dstLocal, srcGm[offset], dataCoptExtParams, dataCopyPadExtParams);//目标地址如果是ub，会自动对齐到block
}

template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::CopyOut(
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

template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::CopyOutToWorkspace(
    LocalTensor<T>& dataLocal, int32_t burstLen, int64_t colOffset, int32_t writePosition)
{
    // writePosition: 0表示头部，1表示尾部
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = 1;
    dataCoptExtParams.blockLen = burstLen * sizeof(T);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    
    // 计算workspace中的偏移
    // vecAlignSize
    // writePosition=0: 第一行，writePosition=1: 第二行
    uint64_t workspaceOffset = writePosition * tilingData_->vecAlignSize + colOffset; 
    DataCopyPad(sumWorkspace_[workspaceOffset], dataLocal, dataCoptExtParams);
}

template <typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::CopyOutIndexToWorkspace(LocalTensor<U>& tmpLocal)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = 1;
    dataCoptExtParams.blockLen = DOUBLE * sizeof(U);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(indexWorkspace_, tmpLocal, dataCoptExtParams);
}


template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::ComputeSumAndCopyOut(
    LocalTensor<T>& yLocal, int32_t curLoopRows, int32_t curLoopCols, int32_t curLoopColsAlign, int64_t colOffset, U& curId, int64_t row)
{
    LocalTensor<U> indicesLocal = indicesQueue_.DeQue<U>();
    LocalTensor<U> posLocal = posQueue_.DeQue<U>();

    // GetValue获取id前需要插同步
    event_t eventId3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId3);
    WaitFlag<HardEvent::MTE2_S>(eventId3);

    // 如果是第一个行循环，记录整个核的第一个索引
    if (row == 0) {
        headIndex_ = indicesLocal.GetValue(0);
        if (headIndex_ == prevCoreLastIndex_ && !isStartRowCore_) {
            headToWorkspace_ = true;
        }
    }

    if (row == rowUbLoop_ - 1) {
        tailIndex_ = indicesLocal.GetValue(curLoopRows - 1);
        if (tailIndex_ == nextCoreFirstIndex_ && !isEndRowCore_) {
            tailToWorkspace_ = true;
        } 
    } 

    for (int32_t i = 0; i < curLoopRows; i++) {//每一次ub的行循环loop处理curLoopRows个indices
        curId = indicesLocal.GetValue(i);//当前的indices的标号
        U posId = posLocal.GetValue(i);//当前indices对应的updates的行索引
        //搬入updates的行
        LocalTensor<T> updatesLocal = updatesQueue_.AllocTensor<T>();
        uint64_t updatesOffset = posId *  tilingData_->updatesInner + colOffset;
        CopyIn(updatesLocal, updatesGm_, updatesOffset, 1, curLoopCols);//这里的地址是Gm的
        updatesQueue_.EnQue(updatesLocal); 
        updatesLocal = updatesQueue_.DeQue<T>(); 
        //然后对搬进来的这一行updates做处理               
        if (curId == preId_) {//当前id与前一个id相同  表示这是同一个segment的连续行
            // PipeBarrier<PIPE_ALL>();
            Add(yLocal, yLocal, updatesLocal, curLoopCols);//执行向量加法：
        } else if (curId != preId_ && preId_ == -1) { //处理第一行indice
            DataCopy(yLocal, updatesLocal, curLoopColsAlign); // copyin的时候，使用的是datacopypad,目标地址是ub的话，会自动对齐到block，所以这里用curLoopColsAlign
            preId_ = curId;//preId_ = 0   preId_ = 0   
            // Add(yLocal, yLocal, xLocal[i * curLoopInnersAlign], curLoopInners); // 也可以yBuf初始清零然后Add
        } else { // curId != preId_
            event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventId);
            WaitFlag<HardEvent::V_MTE3>(eventId); //确保之前的计算（Add操作）已经完成
            if (preId_ == headIndex_ && headToWorkspace_) {
                CopyOutToWorkspace(yLocal, curLoopCols, colOffset, 0);
            } else if (preId_ == tailIndex_ && tailToWorkspace_) {
                CopyOutToWorkspace(yLocal, curLoopCols, colOffset, 1);
            } else {
                SetAtomicAdd<T>();
                uint64_t dstOffset = preId_ * tilingData_->updatesInner + colOffset;
                CopyOut(varRefGm_, yLocal, dstOffset, 1, curLoopCols);
                SetAtomicNone();
            }
            event_t eventId1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventId1);
            WaitFlag<HardEvent::MTE3_V>(eventId1);//确保输出操作（CopyOutY）已经完成
            //将ylocal清零 然后将新的index的updates搬进来
            preId_ = curId;
            DataCopy(yLocal, updatesLocal, curLoopColsAlign);

        }
        updatesQueue_.FreeTensor(updatesLocal);
    }
    indicesQueue_.FreeTensor(indicesLocal);
    posQueue_.FreeTensor(posLocal);
}


template<typename T, typename U>
__aicore__ inline void ScatterAddWithSortedSimdDterm<T, U>::Process()
{
    if (blockIdx_ >= tilingData_->needCoreNum) {
        return;
    }
    // 获取相邻核的边界索引
    if (!isStartRowCore_) {
        LocalTensor<U> lastCoreLastIndexLocal = lastCoreLastIndexQueue_.AllocTensor<U>();
        CopyInIndices(lastCoreLastIndexLocal, indicesGm_, rowCoreIdx_ * tilingData_->normalCoreRowNum - 1, 1, 1);

        event_t syncPrev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(syncPrev);
        WaitFlag<HardEvent::MTE2_S>(syncPrev);

        prevCoreLastIndex_ = lastCoreLastIndexLocal.GetValue(0);
        lastCoreLastIndexQueue_.FreeTensor(lastCoreLastIndexLocal);
    } else {
        prevCoreLastIndex_ = static_cast<U>(-1);
    }   
    if (!isEndRowCore_) {
        LocalTensor<U> nextCoreFirstIndexLocal = nextCoreFirstIndexQueue_.AllocTensor<U>();
        CopyInIndices(nextCoreFirstIndexLocal, indicesGm_,(rowCoreIdx_ + 1) * tilingData_->normalCoreRowNum , 1, 1);

        event_t syncPrev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(syncPrev);
        WaitFlag<HardEvent::MTE2_S>(syncPrev);

        nextCoreFirstIndex_ = nextCoreFirstIndexLocal.GetValue(0);
        nextCoreFirstIndexQueue_.FreeTensor(nextCoreFirstIndexLocal);
    } else {
        nextCoreFirstIndex_ = static_cast<U>(-1);
    } 
    //     //试试直接从GM读取 获取相邻核的边界索引
    // if (!isStartRowCore_) {
    //     int64_t prevIndexPos = rowGmOffset_ - 1;
    //     if (prevIndexPos >= 0) {
    //         // 直接从GM读取前一个核的最后一个索引
    //         prevCoreLastIndex_ = indicesGm_.GetValue(prevIndexPos);
    //     }
    // } else {
    //     prevCoreLastIndex_ = -1;
    // }
    
    // if (!isEndRowCore_) {
    //     int64_t nextIndexPos = (rowCoreIdx_ + 1) * tilingData_->normalCoreRowNum;
    //     if (nextIndexPos < tilingData_->indicesNum) {
    //         // 直接从GM读取下一个核的第一个索引
    //         nextCoreFirstIndex_ = indicesGm_.GetValue(nextIndexPos);
    //     }
    // } else {
    //     nextCoreFirstIndex_ = -1;
    // }    

    LocalTensor<T> yLocal = yBuf_.Get<T>();//获取yBuf_在UB中的起始地址

    for (int64_t col = 0; col < colUbLoop_; col++) {
        preId_ = -1;
        U curId = -1;
        headIndex_ = -1;
        tailIndex_ = -1;
        headToWorkspace_ = false;
        tailToWorkspace_ = false;  

        int64_t curLoopCols = col == colUbLoop_ - 1 ? tailLoopCols_ : normalLoopCols_;//当前行循环处理的列数
        int64_t colOffset = colGmOffset_ + col * normalLoopCols_;
        for (int64_t row = 0; row < rowUbLoop_; row++) {
            int64_t curLoopRows = row == rowUbLoop_ - 1 ? tailLoopRows_ : normalLoopRows_;//当前行循环处理的行数,也就是处理的indices数量
            int64_t curLoopColsAlign = (curLoopCols + blockNumT_ - 1) / blockNumT_ * blockNumT_;//将curLoopInners向上对齐到blockNumT1_的倍数
            int64_t indicesGmOffset = rowGmOffset_ + row * normalLoopRows_;
            //搬入indices 和 pos 
            LocalTensor<U> indicesLocal = indicesQueue_.AllocTensor<U>();
            CopyInIndices(indicesLocal, indicesGm_, indicesGmOffset, 1, curLoopRows);//这里的地址是Gm的
            indicesQueue_.EnQue<U>(indicesLocal);

            LocalTensor<U> posLocal = posQueue_.AllocTensor<U>();
            CopyInIndices(posLocal, posGm_, indicesGmOffset, 1, curLoopRows);//
            posQueue_.EnQue<U>(posLocal);

            //开始累加求和并看情况atomicadd
            ComputeSumAndCopyOut(yLocal, curLoopRows, curLoopCols, curLoopColsAlign, colOffset, curId, row);
        }
        //处理最后一个索引
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);

        if (preId_ != static_cast<U>(-1)) {
            // 判断最后一个索引是头部边界索引、尾部边界索引，还是普通索引
            bool isHeadBoundary = (preId_ == headIndex_ && headToWorkspace_);
            bool isTailBoundary = (preId_ == tailIndex_ && tailToWorkspace_);
            
            if (isHeadBoundary && isTailBoundary) {
                // 特殊情况：同一个索引既是头部边界又是尾部边界
                // 这发生在整个核只有一个索引，且与前后核的边界索引都相同
                // 根这种情况应该写入workspace的第二行
                CopyOutToWorkspace(yLocal, curLoopCols, colOffset, 1);
                headToWorkspace_ = false;  // 不在头部记录
                tailToWorkspace_ = true;   // 在尾部记录
            } else if (isTailBoundary) {
                // 尾部边界，写入workspace位置1
                CopyOutToWorkspace(yLocal, curLoopCols, colOffset, 1);
            } else if (isHeadBoundary) {
                // 头部边界，写入workspace位置0
                CopyOutToWorkspace(yLocal, curLoopCols, colOffset, 0);
            } else {
                // 非边界索引，直接atomicadd到输出
                SetAtomicAdd<T>();
                uint64_t dstOffset = preId_ * tilingData_->updatesInner + colOffset;
                CopyOut(varRefGm_, yLocal, dstOffset, 1, curLoopCols);
                SetAtomicNone();
            }
        }
    }
    // 将边界索引写入workspace索引区
    LocalTensor<U> tmpIndicesLocal = tmpBuf_.Get<U>();
    // 确定最终的索引值
    U headFinalIndex = headToWorkspace_ ? headIndex_ : static_cast<U>(-1);
    U tailFinalIndex = tailToWorkspace_ ? tailIndex_ : static_cast<U>(-1);    
    // 如果头尾是同一个索引且都需要写入workspace，只记录在尾部
    if (headToWorkspace_ && tailToWorkspace_ && headIndex_ == tailIndex_) {
        headFinalIndex = static_cast<U>(-1);
    }    
    tmpIndicesLocal.SetValue(0, headFinalIndex);
    tmpIndicesLocal.SetValue(1, tailFinalIndex);
    
    // 同步
    event_t syncEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(syncEvent);
    WaitFlag<HardEvent::S_MTE3>(syncEvent);
    
    // 拷贝到workspace
    CopyOutIndexToWorkspace(tmpIndicesLocal);    
}
}
#endif