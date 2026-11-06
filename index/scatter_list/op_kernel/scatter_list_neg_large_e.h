/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_list_neg_large_e.h
 * \brief
 */
#ifndef SCATTER_LIST_NEG_LARGE_E_H_
#define SCATTER_LIST_NEG_LARGE_E_H_

#include "scatter_list_base.h"

namespace ScatterList {
using namespace AscendC;

template <typename T1, typename T2>
class ScatterListNegLargeE : public ScatterListBase<T1> {
public:
    __aicore__ inline ScatterListNegLargeE(){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indice, GM_ADDR update, GM_ADDR mask, GM_ADDR tempOut,
                                GM_ADDR workspace, const ScatterListTilingData* tilingData);
    __aicore__ inline void Process();

private:
    struct copyOutLargeParams {
        int64_t inner_loop_idx = 0;
        int64_t copyNum = 0;
        int64_t eachCoreBatchIdx = 0;
        int64_t allCoreBatchIdx = 0;
        int64_t dim0Idx = 0;
    };
    constexpr static int32_t bufferNum = 1;
    __aicore__ inline void CopyIn(const int64_t& numPerCore);

    __aicore__ inline void CopyOut(const int64_t& numPerCore);
    __aicore__ inline void CopyLast(copyOutLargeParams& params, LocalTensor<T1>& updatesUb, LocalTensor<T2>& indiceUb);
    __aicore__ inline void CopyOnce(copyOutLargeParams& params, LocalTensor<T1>& updatesUb, LocalTensor<T2>& indiceUb);
    __aicore__ inline void CopyLargeEPad(copyOutLargeParams& params, LocalTensor<T1>& updatesUb,
                                         LocalTensor<T2>& indiceUb, const int64_t& dim1Idx);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) // issue#1: A5 边界防御, 非 A5 原路径
    __aicore__ inline void CopyInExactLen(LocalTensor<T1>& updatesUb, int64_t srcOffset, int64_t len);
    __aicore__ inline void CopyOutBounded(const GlobalTensor<T1>& dstGm, LocalTensor<T1>& updatesUb, int64_t len);
#endif
    __aicore__ inline void ProcessPerCore(const int64_t& numPerCore);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> indiceInQueue;
    TQue<QuePosition::VECIN, bufferNum> updatesInQueue;
    TQue<QuePosition::VECIN, bufferNum> maskInQueue;
    GlobalTensor<T2> indiceGM;
    GlobalTensor<T1> updatesGM;
    GlobalTensor<uint8_t> maskGM;
    GlobalTensor<T1> varGm;
    bool maskIsNull = false;
    int64_t blockIdx = 0;
    GM_ADDR varPtr = nullptr;
    ScatterListTilingData m_tilingData;
};

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::Init(GM_ADDR var, GM_ADDR indice, GM_ADDR updates, GM_ADDR mask,
                                                          GM_ADDR tempOut, GM_ADDR workspace,
                                                          const ScatterListTilingData* tilingData)
{
    this->ParseTilingData(tilingData, m_tilingData);
    blockIdx = GetBlockIdx();
    varPtr = var;
    indiceGM.SetGlobalBuffer((__gm__ T2*)indice);
    updatesGM.SetGlobalBuffer((__gm__ T1*)updates);
    if (mask != nullptr) {
        maskGM.SetGlobalBuffer((__gm__ uint8_t*)mask);
        pipe.InitBuffer(maskInQueue, bufferNum, m_tilingData.maskUbSize);
    } else {
        maskIsNull = true;
    }

    pipe.InitBuffer(indiceInQueue, bufferNum, m_tilingData.indiceUbSize);
    pipe.InitBuffer(updatesInQueue, bufferNum, m_tilingData.updatesUbSize);
}

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::Process()
{
    if (blockIdx >= m_tilingData.useCoreNum) {
        return;
    }
    if (blockIdx == m_tilingData.useCoreNum - 1) {
        ProcessPerCore(m_tilingData.lastCoreBatchNum);
    } else {
        ProcessPerCore(m_tilingData.preCoreBatchNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::ProcessPerCore(const int64_t& numPerCore)
{
    CopyIn(numPerCore);
    CopyOut(numPerCore);
}

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::CopyIn(const int64_t& numPerCore)
{
    LocalTensor<T2> indiceUb = indiceInQueue.AllocTensor<T2>();
    DataCopy(indiceUb, indiceGM, m_tilingData.indiceCount);
    LocalTensor<T1> updatesUb = updatesInQueue.AllocTensor<T1>();
    if (!maskIsNull) {
        LocalTensor<uint8_t> maskUb = maskInQueue.AllocTensor<uint8_t>();
        DataCopy(maskUb, maskGM, m_tilingData.maskCount);
        maskInQueue.EnQue(maskUb);
    }
    updatesInQueue.EnQue(updatesUb);
    indiceInQueue.EnQue(indiceUb);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// issue#1(operator-artifacts#1): 越界防御在 CopyOut 段循环入口按 tiling 边界字段统一校准
// (key106 语境 dim1Count×varDim3Count = var 单 tensor 元素数), 完全越界的轮次不进搬运;
// 仅尾轮按边界内前缀(golden 语义)做精确字节搬运。非 A5 编译原路径不受影响。
template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::CopyInExactLen(LocalTensor<T1>& updatesUb, int64_t srcOffset,
                                                                    int64_t len)
{
    if ((len * static_cast<int64_t>(sizeof(T1))) % 32 == 0) {
        DataCopy(updatesUb, updatesGM[srcOffset], len);
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(len * sizeof(T1));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T1> padParams{false, 0, 0, 0};
        DataCopyPad(updatesUb, updatesGM[srcOffset], copyParams, padParams);
    }
}

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::CopyOutBounded(const GlobalTensor<T1>& dstGm,
                                                                    LocalTensor<T1>& updatesUb, int64_t len)
{
    if ((len * static_cast<int64_t>(sizeof(T1))) % 32 == 0) {
        DataCopy(dstGm, updatesUb, len);
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(len * sizeof(T1));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(dstGm, updatesUb, copyParams);
    }
}
#endif

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::CopyOnce(copyOutLargeParams& params, LocalTensor<T1>& updatesUb,
                                                              LocalTensor<T2>& indiceUb)
{
    this->Mte3ToMte2();
    int64_t srcOffset = blockIdx * m_tilingData.preCoreBatchNum * m_tilingData.dim3Count +
                        params.eachCoreBatchIdx * m_tilingData.dim3Count +
                        params.inner_loop_idx * m_tilingData.eachPreLoopEle;
    DataCopy(updatesUb, updatesGM[srcOffset], params.copyNum);

    varGm.SetGlobalBuffer(this->GetTensorAddr(varPtr, params.dim0Idx));
    int64_t dim1Idx = params.allCoreBatchIdx % m_tilingData.dim1Count;
    if constexpr (IsDataCopyPadSupport()) {
        int64_t dim2OffsetIdx = indiceUb.GetValue(params.dim0Idx);
        int64_t dstGmOffset = dim1Idx * m_tilingData.varDim3Count + dim2OffsetIdx +
                              params.inner_loop_idx * m_tilingData.eachPreLoopEle;

        this->Mte2ToMte3();
        DataCopy(varGm[dstGmOffset], updatesUb, params.copyNum);
    } else {
        int64_t dim2OffsetIdx = indiceUb.GetValue(params.dim0Idx);
        int64_t dstGmOffset = dim1Idx * m_tilingData.varDim3Count + dim2OffsetIdx +
                              params.inner_loop_idx * m_tilingData.eachPreLoopEle;

        this->Mte2ToMte3();
        DataCopy(varGm[dstGmOffset], updatesUb, params.copyNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::CopyLargeEPad(copyOutLargeParams& params,
                                                                   LocalTensor<T1>& updatesUb,
                                                                   LocalTensor<T2>& indiceUb, const int64_t& dim1Idx)
{
    int64_t src_offset = blockIdx * m_tilingData.preCoreBatchNum * m_tilingData.dim3Count +
                         params.eachCoreBatchIdx * m_tilingData.dim3Count +
                         params.inner_loop_idx * m_tilingData.eachPreLoopEle;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // 尾轮长度已由 CopyOut 段循环入口按 var 张量边界校准(params.copyNum): 完全越界不进入,
    // 跨边界段取边界内前缀(golden 语义)。此处仅做精确字节搬运: 读侧避 eachLastLoopEleAlign
    // 上取越读 updates 尾, 写侧避 32B 取整越写 var 尾。
    int64_t dim2OffsetIdx = indiceUb.GetValue(params.dim0Idx);
    int64_t dstGmOffset = dim1Idx * m_tilingData.varDim3Count + dim2OffsetIdx +
                          params.inner_loop_idx * m_tilingData.eachPreLoopEle;
    CopyInExactLen(updatesUb, src_offset, params.copyNum);
    this->Mte2ToMte3();
    CopyOutBounded(varGm[dstGmOffset], updatesUb, params.copyNum);
#else
    DataCopyExtParams copyParams;
    DataCopy(updatesUb, updatesGM[src_offset], m_tilingData.eachLastLoopEleAlign);

    int64_t dim2OffsetIdx = indiceUb.GetValue(params.dim0Idx);
    int64_t dstGmOffset = dim1Idx * m_tilingData.varDim3Count + dim2OffsetIdx +
                          params.inner_loop_idx * m_tilingData.eachPreLoopEle;
    copyParams.blockCount = 1;
    copyParams.blockLen = m_tilingData.eachLastSize;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    this->Mte2ToMte3();
    DataCopyPad(varGm[dstGmOffset], updatesUb, copyParams);
#endif
}

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::CopyLast(copyOutLargeParams& params, LocalTensor<T1>& updatesUb,
                                                              LocalTensor<T2>& indiceUb)
{
    this->Mte3ToMte2();

    varGm.SetGlobalBuffer(this->GetTensorAddr(varPtr, params.dim0Idx));
    int64_t dim1Idx = params.allCoreBatchIdx % m_tilingData.dim1Count;
    if constexpr (IsDataCopyPadSupport()) {
        CopyLargeEPad(params, updatesUb, indiceUb, dim1Idx);
    } else {
        int64_t src_offset = blockIdx * m_tilingData.preCoreBatchNum * m_tilingData.dim3Count +
                             params.eachCoreBatchIdx * m_tilingData.dim3Count +
                             params.inner_loop_idx * m_tilingData.eachPreLoopEle;
        DataCopy(updatesUb, updatesGM[src_offset], m_tilingData.eachLastLoopEle);
        int64_t dim2OffsetIdx = indiceUb.GetValue(params.dim0Idx);
        int64_t dstGmOffset = dim1Idx * m_tilingData.varDim3Count + dim2OffsetIdx +
                              params.inner_loop_idx * m_tilingData.eachPreLoopEle;
        this->Mte2ToMte3();
        DataCopy(varGm[dstGmOffset], updatesUb, m_tilingData.eachLastLoopEle);
    }
}

template <typename T1, typename T2>
__aicore__ inline void ScatterListNegLargeE<T1, T2>::CopyOut(const int64_t& eachCoreBatchNum)
{
    LocalTensor<T2> indiceUb = indiceInQueue.DeQue<T2>();
    LocalTensor<T1> updatesUb = updatesInQueue.DeQue<T1>();
    LocalTensor<uint8_t> maskUb;
    if (!maskIsNull) {
        maskUb = maskInQueue.DeQue<uint8_t>();
    }
    this->Mte2ToS();

    for (int64_t eachCoreBatchIdx = 0; eachCoreBatchIdx < eachCoreBatchNum; eachCoreBatchIdx++) {
        int64_t allCoreBatchIdx = blockIdx * m_tilingData.preCoreBatchNum + eachCoreBatchIdx;
        int64_t dim0Idx = allCoreBatchIdx / m_tilingData.dim1Count;
        if ((!maskIsNull) && (maskUb.GetValue(dim0Idx) == 0)) {
            continue;
        }
        copyOutLargeParams params;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        // issue#1: 平坦写窗口可伸出 var 张量尾(伸出量由 indice 起点运行时值决定, host tiling
        // 只见 shape 拿不到内容)。按 tiling 边界字段(key106 语境 dim1Count×varDim3Count 即 var
        // 单 tensor 元素数)在段循环入口统一校准: 完全越界的轮次不进搬运, 尾轮收敛为边界内
        // 前缀(golden 语义); CopyOnce/写点不再做任何补偿。
        const int64_t dim1IdxB = allCoreBatchIdx % m_tilingData.dim1Count;
        const int64_t dstBase = dim1IdxB * m_tilingData.varDim3Count + indiceUb.GetValue(dim0Idx);
        const int64_t remainNumel = m_tilingData.dim1Count * m_tilingData.varDim3Count - dstBase;
        const int64_t chunkLen = m_tilingData.eachLoopNum * m_tilingData.eachPreLoopEle + m_tilingData.eachLastLoopEle;
        int64_t innerCap = m_tilingData.eachLoopNum;
        int64_t tailLen = m_tilingData.eachLastLoopEle;
        if (remainNumel < chunkLen) {
            innerCap = remainNumel > 0 ? remainNumel / m_tilingData.eachPreLoopEle : 0;
            tailLen = remainNumel - innerCap * m_tilingData.eachPreLoopEle;
            if (tailLen < 0) {
                tailLen = 0;
            }
        }
#else
        const int64_t innerCap = m_tilingData.eachLoopNum;
        const int64_t tailLen = m_tilingData.eachLastLoopEle;
#endif
        for (int64_t inner_loop_idx = 0; inner_loop_idx < innerCap; inner_loop_idx++) {
            params.inner_loop_idx = inner_loop_idx;
            params.copyNum = m_tilingData.eachPreLoopEle;
            params.eachCoreBatchIdx = eachCoreBatchIdx;
            params.allCoreBatchIdx = allCoreBatchIdx;
            params.dim0Idx = dim0Idx;
            CopyOnce(params, updatesUb, indiceUb);
        }
        if (tailLen > 0) {
            params.inner_loop_idx = innerCap; // 源/目的尾偏移按实际完成的轮数推进
            params.copyNum = tailLen;
            params.eachCoreBatchIdx = eachCoreBatchIdx;
            params.allCoreBatchIdx = allCoreBatchIdx;
            params.dim0Idx = dim0Idx;
            CopyLast(params, updatesUb, indiceUb);
        }
    }
    indiceInQueue.FreeTensor(indiceUb);
    updatesInQueue.FreeTensor(updatesUb);
    if (!maskIsNull) {
        maskInQueue.FreeTensor(maskUb);
    }
}

} // namespace ScatterList

#endif // SCATTER_LIST_NEG_LARGE_E_H_
