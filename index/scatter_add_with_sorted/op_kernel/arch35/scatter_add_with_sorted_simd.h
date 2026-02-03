/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_ADD_WITH_SORTED_SIMD_H
#define SCATTER_ADD_WITH_SORTED_SIMD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "scatter_add_with_sorted_struct.h"

namespace ScatterAddWithSorted {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

template<typename T, typename U, bool updatesIsScalar>//T var和updates的数据类型 U 	indices的数据类型
class ScatterAddWithSortedSIMD {
public:
    __aicore__ inline ScatterAddWithSortedSIMD(void){};
<<<<<<< HEAD
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedSimdTilingData* tilingData);
=======
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedRegBaseTilingData* tilingData);
>>>>>>> cba58191 (scatter add with sorted)
    __aicore__ inline void CopyIn(LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint32_t nBurst, uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0);
    __aicore__ inline void CopyOut(GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint32_t nBurst, uint32_t copyLen, uint32_t srcStride = 0, uint32_t dstStride = 0);
    __aicore__ inline void BroadcastUpdatesScalar(LocalTensor<T> updatesLocal, GlobalTensor<T> updatesGm, int32_t count);
    __aicore__ inline void ComputeSumAndCopyOut(LocalTensor<T>& yLocal, int32_t curLoopRows, int32_t curLoopCols, int32_t curLoopColsAlign, int64_t colOffset, U& curId);
    __aicore__ inline void Process();

private:
    AscendC::GlobalTensor<T> varGm_;// var全局内存
    AscendC::GlobalTensor<U> indicesGm_;
    AscendC::GlobalTensor<U> posGm_;
    AscendC::GlobalTensor<T> updatesGm_;
    AscendC::GlobalTensor<T> varRefGm_; // 结果var全局内存


    TQue<QuePosition::VECIN, DOUBLE_BUFFER> updatesQueue_; // updates队列
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> indicesQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> posQueue_;  
    TBuf<QuePosition::VECCALC> yBuf_;
    TPipe& pipe_;     // 流水线引用
<<<<<<< HEAD
    const ScatterAddWithSortedSimdTilingData* tilingData_;
=======
    const ScatterAddWithSortedRegBaseTilingData* tilingData_;
>>>>>>> cba58191 (scatter add with sorted)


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


    U preId_ = -1;
    bool isStartRowCore_ = false;
    bool isEndRowCore_ = false;
    bool isFirstId_ = true;
    constexpr static int32_t blockNumT_ = platform::GetUbBlockSize() / sizeof(T);
};


template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterAddWithSortedSIMD<T, U, updatesIsScalar>::Init(
<<<<<<< HEAD
    GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedSimdTilingData* tilingData)
=======
    GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR varRef, GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedRegBaseTilingData* tilingData)
>>>>>>> cba58191 (scatter add with sorted)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();

    if (blockIdx_ >= tilingData_->needCoreNum) {
        return;
    }

    rowCoreIdx_ = blockIdx_ / tilingData_->coreNumInCol;//看当前核处理块的行序号
    colCoreIdx_ = blockIdx_ % tilingData_->coreNumInCol;//看当前核处理块的列序号
    isStartRowCore_ = rowCoreIdx_ == 0; // 首行核
<<<<<<< HEAD
    isEndRowCore_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1; // 尾行核
=======
    isEndRowCore_ = rowCoreIdx_ == tilingData_->blockNumInRow - 1; // 尾行核
>>>>>>> cba58191 (scatter add with sorted)

    rowGmOffset_ = rowCoreIdx_ * tilingData_->normalCoreRowNum;//tilingData_->normalCoreOutterNum：每个正常核处理的行数  rowGmOffset_：当前核处理的起始行在全局内存中的偏移
    colGmOffset_ = colCoreIdx_ * tilingData_->normalCoreColNum;

    rowUbLoop_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1 ? tilingData_->tailCoreRowUbLoop : tilingData_->normalCoreRowUbLoop;//rowUbLoop_：当前核需要执行的行方向UB循环次数
<<<<<<< HEAD
    colUbLoop_ = colCoreIdx_ == tilingData_->coreNumInCol - 1 ? tilingData_->tailCoreColUbLoop : tilingData_->normalCoreColUbLoop;//列UB循环次数
=======
    colUbLoop_ = colCoreIdx_ == tilingData_->blockNumInCol - 1 ? tilingData_->tailCoreColUbLoop : tilingData_->normalCoreColUbLoop;//列UB循环次数
>>>>>>> cba58191 (scatter add with sorted)

    normalLoopRows_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1 ? tilingData_->tailCoreNormalLoopRows : tilingData_->normalCoreNormalLoopRows;//在行UB循环中，前n-1次循环每次处理的行数
    tailLoopRows_ = rowCoreIdx_ == tilingData_->coreNumInRow - 1 ? tilingData_->tailCoreTailLoopRows : tilingData_->normalCoreTailLoopRows;//尾部行循环处理的行数
    normalLoopCols_ = colCoreIdx_ == tilingData_->coreNumInCol - 1 ? tilingData_->tailCoreNormalLoopCols : tilingData_->normalCoreNormalLoopCols;
    tailLoopCols_ = colCoreIdx_ == tilingData_->coreNumInCol - 1 ? tilingData_->tailCoreTailLoopCols : tilingData_->normalCoreTailLoopCols;
    
    updatesGm_.SetGlobalBuffer((__gm__ T *)(updates));//设置updates数据的起始地址；
<<<<<<< HEAD
    indicesGm_.SetGlobalBuffer((__gm__ U*)indices);//设置每个核的indices的起始位置
    posGm_.SetGlobalBuffer((__gm__ U*)pos);
=======
    indicesGm_.SetGlobalBuffer((__gm__ T*)indices);//设置每个核的indices的起始位置
    posGm_.SetGlobalBuffer((__gm__ T*)pos);
>>>>>>> cba58191 (scatter add with sorted)
    varRefGm_.SetGlobalBuffer((__gm__ T *)(varRef));//记录传入的地址值 设置GlobalTensor的内部指针  准备后续的CopyIn/CopyOut操作 不分配内存，只是建立映射关系

    pipeIn.InitBuffer(updatesQueue_, DOUBLE_BUFFER, tilingData_->updatesBufferSize_); // 需要满足double  block对齐
    pipeIn.InitBuffer(indicesQueue_, DOUBLE_BUFFER, tilingData_->indicesBufferSize);
    pipeIn.InitBuffer(posQueue_, DOUBLE_BUFFER, tilingData_->posBufferSize);
<<<<<<< HEAD
    pipeIn.InitBuffer(yBuf_, DOUBLE_BUFFER, tilingData_->outBufferSize);
=======
    pipeIn.InitBuffer(yBuf_, DOUBLE_BUFFER, tilingData_->yBufferSize);
>>>>>>> cba58191 (scatter add with sorted)

}

template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterAddWithSortedSIMD<T, U, updatesIsScalar>::CopyIn(
    LocalTensor<T> dstLocal, GlobalTensor<T> srcGm, uint64_t offset, uint32_t nBurst, uint32_t copyLen,
    uint32_t srcStride = 0, uint32_t dstStride = 0)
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

template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterAddWithSortedSIMD<T, U, updatesIsScalar>::CopyOut(
    GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, uint64_t offset, uint32_t nBurst, uint32_t copyLen,
    uint32_t srcStride = 0, uint32_t dstStride = 0)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = dstStride * sizeof(T);
    DataCopyPad(dstGm[offset], srcLocal, dataCoptExtParams);
}


template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterAddWithSortedSIMD<T, U, updatesIsScalar>::BroadcastUpdatesScalar(LocalTensor<T> updatesLocal, GlobalTensor<T> updatesGm, int32_t count)
{
    T updatesValue = updatesGm.GetValue(0);//从全局内存的第0个位置读取一个值
    auto vWaitSEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));//事件同步
    SetFlag<HardEvent::S_V>(vWaitSEventID);
    WaitFlag<HardEvent::S_V>(vWaitSEventID);
    Duplicate(updatesLocal, updatesValue, count);//将updatesValue复制count次 写入updatesLocal指向的UB空间
}



template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterAddWithSortedSIMD<T, U, updatesIsScalar>::ComputeSumAndCopyOut(LocalTensor<T>& yLocal, int32_t curLoopRows, int32_t curLoopCols, int32_t curLoopColsAlign, int64_t colOffset, U& curId)
{
    LocalTensor<U> indicesLocal = indicesQueue_.DeQue<U>();
    LocalTensor<U> posLocal = posQueue_.DeQue<U>();

    // GetValue获取id前需要插同步
    event_t eventId3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId3);
    WaitFlag<HardEvent::MTE2_S>(eventId3);

    for (int32_t i = 0; i < curLoopRows; i++) {//每一次ub的行循环loop处理curLoopRows个indices
        curId = indicesLocal.GetValue(i);//当前的indices的标号
        U posId = posLocal.GetValue(i);//当前indices对应的updates的行索引
        //搬入updates的行 要对scalar做判断
        if constexpr (updatesIsScalar) { //如果是scalar的话，就先复制normalLoopCols_个，就是正常循环Ub搬入的列数
            LocalTensor<T> updatesLocal = updatesQueue_.AllocTensor<T>();//AllocTensor从updates队列中获取一个缓冲区给updatesLocal
            BroadcastUpdatesScalar(updatesLocal, updatesGm_, curLoopColsAlign);
            updatesQueue_.EnQue(updatesLocal);
        } else {
<<<<<<< HEAD
            LocalTensor<T> updatesLocal = updatesQueue_.AllocTensor<T>();
=======
            LocalTensor<T> updatesLocal = updatesQueue_.AllocTensor<U>();
>>>>>>> cba58191 (scatter add with sorted)
            uint64_t updatesOffset = posId *  tilingData_->updatesInner + colOffset;
            CopyIn(updatesLocal, updatesGm_, updatesOffset, 1, curLoopCols);//这里的地址是Gm的
            updatesQueue_.EnQue(updatesLocal); 
        }
        LocalTensor<T> updatesLocal = updatesQueue_.DeQue<T>(); 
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
            SetAtomicAdd<T>();
            uint64_t dstOffset = preId_ * tilingData_->updatesInner + colOffset;
            CopyOut(varRefGm_, yLocal, dstOffset, 1, curLoopCols);
            SetAtomicNone();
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


template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterAddWithSortedSIMD<T, U, updatesIsScalar>::Process()
{
    if (blockIdx_ >= tilingData_->needCoreNum) {
        return;
    } 

    LocalTensor<T> yLocal = yBuf_.Get<T>();//获取yBuf_在UB中的起始地址

    for (int64_t col = 0; col < colUbLoop_; col++) {
        isFirstId_ = true;
        preId_ = -1;
        U curId;
        int64_t curLoopCols;
        int64_t colOffset = col * normalLoopCols_;
        for (int64_t row = 0; row < rowUbLoop_; row++) {
            int64_t curLoopRows = row == rowUbLoop_ - 1 ? tailLoopRows_ : normalLoopRows_;//当前行循环处理的行数,也就是处理的indices数量
            curLoopCols = col == colUbLoop_ - 1 ? tailLoopCols_ : normalLoopCols_;//当前行循环处理的列数
            int64_t curLoopColsAlign = (curLoopCols + blockNumT_ - 1) / blockNumT_ * blockNumT_;//将curLoopInners向上对齐到blockNumT1_的倍数
            int64_t indicesGmOffset = row * normalLoopRows_;
            //搬入indices 和 pos 
            LocalTensor<U> indicesLocal = indicesQueue_.AllocTensor<U>();
            CopyIn(indicesLocal, indicesGm_, indicesGmOffset, 1, curLoopRows);//这里的地址是Gm的
            indicesQueue_.EnQue<U>(indicesLocal);

            LocalTensor<U> posLocal = posQueue_.AllocTensor<U>();
            CopyIn(posLocal, posGm_, indicesGmOffset, 1, curLoopRows);//
<<<<<<< HEAD
            posQueue_.EnQue<U>(posLocal);
=======
            posQueue_.EnQue<U>(indicesLocal);
>>>>>>> cba58191 (scatter add with sorted)

            //开始累加求和并看情况atomicadd
            ComputeSumAndCopyOut(yLocal, curLoopRows, curLoopCols, curLoopColsAlign, colOffset, curId);

            event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventId);
            WaitFlag<HardEvent::V_MTE3>(eventId);
            // PipeBarrier<PIPE_ALL>(); double buffer
        }
        SetAtomicAdd<T>();
        uint64_t dstOffset = preId_ * tilingData_->updatesInner + colOffset;
        CopyOut(varRefGm_, yLocal, dstOffset, 1, curLoopCols);
        SetAtomicNone();
    }
}

}



















