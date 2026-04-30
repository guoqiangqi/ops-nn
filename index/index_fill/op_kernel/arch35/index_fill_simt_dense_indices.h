/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_fill_simt_dense_indices.h
 * \brief
 */

#ifndef CANN_INDEX_FILL_SIMT_DENSE_INDICES_H
#define CANN_INDEX_FILL_SIMT_DENSE_INDICES_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "index_fill_common.h"
#include "index_fill_struct.h"

namespace IndexFill {
using namespace AscendC;

constexpr int64_t DUP_ELEMENTS_MIN_THRESHOLD = 256;
constexpr int64_t INDICES_UB_FACTOR_MIN_THRESHOLD = 512;

template <typename T, typename INDEX_TYPE, typename COM_T>
 __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SetMaskSimt(__local_mem__ INDEX_TYPE* indicesLocalAddr, __local_mem__ int32_t* uniqueIndicesAddr, __gm__ int8_t* mask, COM_T indicesNum, COM_T n, int64_t length);

template <typename T, typename INDEX_TYPE, typename COM_T>
 __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SetMaskSimtRaw(__local_mem__ INDEX_TYPE* indicesLocalAddr, __gm__ int8_t* mask, int64_t processNum, COM_T n);

template <typename T, typename INDEX_TYPE, typename COM_T>
 __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtDenseIndicesCompute(__gm__ T* y, __gm__ int8_t* mask, T value, COM_T total_num, COM_T n,
     COM_T shift_n, COM_T magic_n, COM_T shift_q, COM_T magic_q);

template <typename T, typename INDEX_TYPE, typename COM_T>
class IndexFillSimtDenseIndicesImpl {
public:
    __aicore__ inline IndexFillSimtDenseIndicesImpl(const IndexFillSimtDenseIndicesTilingData* __restrict tilingData, TPipe *pipe): pipe_(pipe), tilingData_(tilingData), blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum()) {
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace);
    __aicore__ inline void Process(__gm__ T* y);

private:
    __aicore__ inline void InitMask(uint64_t length);
    __aicore__ inline void CopyTensor();
    __aicore__ inline void CopyIn(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyOut(int64_t offset, int64_t dataLen);
    __aicore__ inline void DeduplicateIndices();
    __aicore__ inline void DeduplicateIndicesOnFullLoadN();
    __aicore__ inline void DeduplicateIndicesOnSplitN();
    __aicore__ inline void ProcessMaskFragment(int64_t maskOffset, int64_t maskSize);
    __aicore__ inline void CopyInIndices(int64_t offset, int64_t dataLen);
    __aicore__ inline void FillMaskUb(int64_t indicesNum, LocalTensor<int8_t>& maskUb);
    __aicore__ inline void FillMaskRaw(int64_t indicesNum, LocalTensor<int8_t>& maskUb);
    __aicore__ inline void CopyOutMask(LocalTensor<int8_t>& maskUb, int64_t offset, int64_t size);

private:
    TPipe *pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DB_BUFFER> dataQueue_;
    TQue<QuePosition::VECIN, DB_BUFFER> indicesQueue_;
    TBuf<TPosition::VECCALC> maskBuff_;
    TBuf<QuePosition::VECCALC> indicesBuff_;
    TBuf<QuePosition::VECCALC> uniqueIdBuff_;

    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<T> valueGm_;
    AscendC::GlobalTensor<INDEX_TYPE> indices_;
    AscendC::GlobalTensor<int8_t> maskGm_;

    const IndexFillSimtDenseIndicesTilingData* tilingData_;
    uint32_t blockIdx_ = 0;
    uint64_t offset_ = 0;
    uint32_t blockNum_ = 0;
    T fillValue;
};

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::InitMask(uint64_t length)
{
    InitOutput<int8_t>(maskGm_, length, int8_t(0));
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::CopyInIndices(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams inParams = {
        static_cast<uint16_t>(1),
        static_cast<uint32_t>(dataLen * sizeof(INDEX_TYPE)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<INDEX_TYPE> padParams = { false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<INDEX_TYPE>(0) };
    LocalTensor<INDEX_TYPE> indicesLocal = indicesQueue_.AllocTensor<INDEX_TYPE>();
    DataCopyPad(indicesLocal, indices_[offset], inParams, padParams);
    indicesQueue_.EnQue(indicesLocal);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
 __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SetMaskSimt(__local_mem__ INDEX_TYPE* indicesLocalAddr,
    __local_mem__ int32_t* uniqueIndicesAddr, __gm__ int8_t* mask, COM_T processNum, COM_T n, int64_t length)
{
    COM_T threadIdx = static_cast<COM_T>(Simt::GetThreadIdx());
    COM_T threadNum = static_cast<COM_T>(Simt::GetThreadNum());
    for (COM_T i = threadIdx; i < processNum; i += threadNum) {
        int32_t id = uniqueIndicesAddr[i];
        if (id < 0 || id >= length) {
            continue;
        }
        INDEX_TYPE index = indicesLocalAddr[id];
        index = index < 0 ? index + n : index;
        if (index < 0 || index >= n) {
            continue;
        }
        mask[index] = 1;
    }
}

template <typename T, typename INDEX_TYPE, typename COM_T>
 __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SetMaskSimtRaw(__local_mem__ INDEX_TYPE* indicesLocalAddr,
    __gm__ int8_t* mask, int64_t processNum, COM_T n)
{
    COM_T threadIdx = static_cast<COM_T>(Simt::GetThreadIdx());
    COM_T threadNum = static_cast<COM_T>(Simt::GetThreadNum());
    for (COM_T i = threadIdx; i < processNum; i += threadNum) {
        INDEX_TYPE index = indicesLocalAddr[i];
        index = index < 0 ? index + n : index;
        if (index < 0 || index >= n) {
            continue;
        }
        mask[index] = 1;
    }
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::FillMaskUb(int64_t length, LocalTensor<int8_t>& maskUb)
{
    // sortedOut输出结果的ub布局: 32字节前哨兵区 + length * sizeof(INDEX_TYPE) + 1个sizeof(INDEX_TYPE)后哨兵区
    int64_t shiftOffset = UB_AGLIN_VALUE / sizeof(INDEX_TYPE);
    LocalTensor<INDEX_TYPE> sortedOut = indicesBuff_.Get<INDEX_TYPE>();
    LocalTensor<int32_t> uniqueIndicesOut = uniqueIdBuff_.Get<int32_t>();
    LocalTensor<INDEX_TYPE> indicesLocal = indicesQueue_.DeQue<INDEX_TYPE>();
    uint32_t uniqueNum = SortAndUnique(sortedOut, uniqueIndicesOut, indicesLocal, length);

    COM_T n = static_cast<COM_T>(tilingData_->n);
    __local_mem__ INDEX_TYPE* actualSortOut = ((__local_mem__ INDEX_TYPE*)sortedOut.GetPhyAddr()) + shiftOffset;
    AscendC::Simt::VF_CALL<SetMaskSimt<T, INDEX_TYPE, COM_T>>(AscendC::Simt::Dim3{THREAD_NUM}, actualSortOut,
        (__local_mem__ int32_t*)uniqueIndicesOut.GetPhyAddr(), (__gm__ int8_t*)maskGm_.GetPhyAddr(), uniqueNum, n, length);

    indicesQueue_.FreeTensor(indicesLocal);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::FillMaskRaw(int64_t length, LocalTensor<int8_t>& maskUb)
{
    LocalTensor<INDEX_TYPE> indicesLocal = indicesQueue_.DeQue<INDEX_TYPE>();

    COM_T n = static_cast<COM_T>(tilingData_->n);
    __local_mem__ INDEX_TYPE* indicesLocalAddr = (__local_mem__ INDEX_TYPE*)indicesLocal.GetPhyAddr();
    AscendC::Simt::VF_CALL<SetMaskSimtRaw<T, INDEX_TYPE, COM_T>>(AscendC::Simt::Dim3{THREAD_NUM}, indicesLocalAddr,
        (__gm__ int8_t*)maskGm_.GetPhyAddr(), length, n);

    indicesQueue_.FreeTensor(indicesLocal);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::CopyOutMask(LocalTensor<int8_t>& maskUb, int64_t offset, int64_t size)
{
    SetAtomicAdd<int8_t>();
    DataCopyExtParams outParams = {
        static_cast<uint16_t>(1),
        static_cast<uint32_t>(size * sizeof(int8_t)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPad(maskGm_[offset], maskUb, outParams);
    SetAtomicNone();
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::DeduplicateIndicesOnFullLoadN()
{
    // n全载场景: 此时mask整个大小能存放到ub中.
    int64_t maskUbFactor = tilingData_->maskUbFactor;
    int64_t indicesUbFactor = AscendC::Std::min(tilingData_->indicesUbFactor, tilingData_->indicesNum);

    /**
     * indiceNum根据indicesUbFactor大小进行切块。indicesUbFactor尽量大，如此才能更有效的达到去重和防同地址写冲突的效果；
     * 同时，尽量多的核并行处理。
     * 然后将切分的块分核；每个核对分到的块中索引进行去重，去重后的结果写入mask
     */
    while (indicesUbFactor > INDICES_UB_FACTOR_MIN_THRESHOLD && indicesUbFactor > tilingData_->n + DUP_ELEMENTS_MIN_THRESHOLD) {
        // 说明每次ub处理，最少有256个重复元素.
        indicesUbFactor = AscendC::Std::max(tilingData_->n + DUP_ELEMENTS_MIN_THRESHOLD, INDICES_UB_FACTOR_MIN_THRESHOLD);
    }

    int64_t totalBlocks = ops::Ceil(tilingData_->indicesNum, indicesUbFactor);
    int64_t usedCoreNum = AscendC::Std::min(totalBlocks, static_cast<int64_t>(blockNum_));
    int64_t tailIndicesUbFactor = tilingData_->indicesNum - (totalBlocks - 1) * indicesUbFactor; // 得到尾块大小
    if (blockIdx_ >= usedCoreNum) {
        return;
    }

    int64_t tailBlocksPerCore = totalBlocks / usedCoreNum;
    int64_t frontBlocksPerCore = totalBlocks % usedCoreNum == 0 ? tailBlocksPerCore : tailBlocksPerCore + 1;
    int64_t frontCoreNum = totalBlocks % usedCoreNum;
    int64_t tailCoreNum = usedCoreNum - frontCoreNum;

    // 表示当前核要处理的块数, 处理的块的索引范围: [start, end)
    uint64_t loop = 0;
    uint64_t start = 0;
    uint64_t end = 0;
    if (blockIdx_ < frontCoreNum) {
        loop = frontBlocksPerCore;
        start = frontBlocksPerCore * blockIdx_;
        end = start + loop;
    } else {
        loop = tailBlocksPerCore;
        start = frontBlocksPerCore * frontCoreNum + (blockIdx_ - frontCoreNum) * tailBlocksPerCore;
        end = start + loop;
    }

    pipe_->Reset();
    pipe_->InitBuffer(indicesQueue_, DB_BUFFER, indicesUbFactor * sizeof(INDEX_TYPE));
    pipe_->InitBuffer(maskBuff_, maskUbFactor * sizeof(int8_t));
    pipe_->InitBuffer(indicesBuff_, (indicesUbFactor + 1) * sizeof(INDEX_TYPE) + UB_AGLIN_VALUE);
    pipe_->InitBuffer(uniqueIdBuff_, indicesUbFactor * sizeof(int32_t));

    LocalTensor<int8_t> maskUb = maskBuff_.Get<int8_t>();
    Duplicate(maskUb, static_cast<int8_t>(0), static_cast<int32_t>(maskUbFactor));
    PIPE_V_S();

    int64_t offset = 0;
    for (int64_t i = start; i < end; i++) {
        offset = i * indicesUbFactor;
        // 尾块场景
        if (i == totalBlocks - 1) {
            CopyInIndices(offset, tailIndicesUbFactor);
            FillMaskUb(tailIndicesUbFactor, maskUb);
            break;
        }

        CopyInIndices(offset, indicesUbFactor);
        FillMaskUb(indicesUbFactor, maskUb);
    }
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::ProcessMaskFragment(int64_t maskOffset, int64_t maskSize)
{
    LocalTensor<int8_t> maskUb = maskBuff_.Get<int8_t>(maskSize);
    Duplicate(maskUb, static_cast<int8_t>(0), static_cast<int32_t>(maskSize));
    PIPE_V_S();

    // 迭代所有索引
    uint64_t indicesBlocks = tilingData_->indicesNum / tilingData_->indicesUbFactor;
    uint64_t indicesLeft = tilingData_->indicesNum - indicesBlocks * tilingData_->indicesUbFactor;
    for (uint64_t i = 0; i <= indicesBlocks; i++) {
        if (i == indicesBlocks && indicesLeft == 0) {
            break;
        }
        uint64_t indicesNums = (i == indicesBlocks ? indicesLeft : tilingData_->indicesUbFactor);
        uint64_t indicesOffset = tilingData_->indicesUbFactor * i;
        CopyInIndices(indicesOffset, indicesNums);
        FillMaskUb(indicesNums, maskUb);
    }
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::DeduplicateIndicesOnSplitN()
{
    // n切分场景: 此时将maskGm[n]分给各个核处理各处理一个片段.
    uint64_t nBlockSize = 0; // 表示当前核要处理的mask[n]中的片段范围为:[nStart, nEnd]
    uint64_t nStart = 0;
    uint64_t nEnd = 0;
    if (GetBlockIdx() < tilingData_->frontCoreNumN) {
        nBlockSize = tilingData_->frontN;
        nStart = tilingData_->frontN * GetBlockIdx();
        nEnd = nStart + nBlockSize;
    } else {
        nBlockSize = tilingData_->tailN;
        nStart = tilingData_->frontN * tilingData_->frontCoreNumN + (GetBlockIdx() - tilingData_->frontCoreNumN) * tilingData_->tailN;
        nEnd = nStart + nBlockSize;
    }

    pipe_->Reset();
    pipe_->InitBuffer(indicesQueue_, DB_BUFFER, tilingData_->indicesUbFactor * sizeof(INDEX_TYPE));
    pipe_->InitBuffer(maskBuff_, tilingData_->maskUbFactor * sizeof(int8_t));
    pipe_->InitBuffer(indicesBuff_, (tilingData_->indicesUbFactor + 1) * sizeof(INDEX_TYPE) + UB_AGLIN_VALUE);
    pipe_->InitBuffer(uniqueIdBuff_, tilingData_->indicesUbFactor * sizeof(int32_t));

    int64_t offset = nStart;
    // 对当前核要处理的mask[n]中的片段:[nStart, nEnd]，进行ub切分
    int64_t loop = (nBlockSize + tilingData_->maskUbFactor - 1) / tilingData_->maskUbFactor;
    for (int64_t i = 0; i < loop - 1; i++) {
        offset = nStart + i * tilingData_->maskUbFactor;
        ProcessMaskFragment(offset, tilingData_->maskUbFactor);
    }

    // 尾块处理
    offset = nStart + (loop - 1) * tilingData_->maskUbFactor;
    int64_t tailMaskUbFactor = nBlockSize - (loop - 1) * tilingData_->maskUbFactor;
    ProcessMaskFragment(offset, tailMaskUbFactor);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::DeduplicateIndices()
{
    if (tilingData_->indicesProcessMode == 0) {
        DeduplicateIndicesOnFullLoadN();
    } else {
        DeduplicateIndicesOnSplitN();
    }
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace)
{
    valueGm_.SetGlobalBuffer((__gm__ T*)(value));
    indices_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    maskGm_.SetGlobalBuffer((__gm__ int8_t*)(workspace), tilingData_->n * sizeof(int8_t));
    InitMask(tilingData_->n);
    fillValue = valueGm_.GetValue(0);

    // 只有当前核的id位于[0, simdUsedCoreNum)内时，才需下面搬运相关的初始化逻辑.
    if (blockIdx_ >= tilingData_->simdUsedCoreNum) {
        return;
    }

    if (blockIdx_ < tilingData_->frontCoreNum) {
        offset_ = blockIdx_ * tilingData_->loopsPerFrontCore * tilingData_->blockSize;
    } else {
        offset_ = (tilingData_->frontCoreNum * tilingData_->loopsPerFrontCore * tilingData_->blockSize) + ((blockIdx_ - tilingData_->frontCoreNum) * tilingData_->loopsPerTailCore * tilingData_->blockSize);
    }

    xGm_.SetGlobalBuffer((__gm__ T*)(x) + offset_);
    yGm_.SetGlobalBuffer((__gm__ T*)(y) + offset_);
    pipe_->InitBuffer(dataQueue_, DB_BUFFER, tilingData_->blockSize * sizeof(T));
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::CopyIn(int64_t offset, int64_t dataLen)
{
  DataCopyExtParams inParams = {
    static_cast<uint16_t>(1),
    static_cast<uint32_t>(dataLen * sizeof(T)),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0)
  };
  DataCopyPadExtParams<T> padParams = { false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0) };
  LocalTensor<T> xLocal = dataQueue_.AllocTensor<T>();
  DataCopyPad(xLocal, xGm_[offset], inParams, padParams);
  dataQueue_.EnQue(xLocal);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::CopyOut(int64_t offset, int64_t dataLen)
{
  DataCopyExtParams outParams = {
    static_cast<uint16_t>(1),
    static_cast<uint32_t>(dataLen * sizeof(T)),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0)
  };
  LocalTensor<T> yLocal = dataQueue_.DeQue<T>();
  DataCopyPad(yGm_[offset], yLocal, outParams);
  dataQueue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::CopyTensor()
{
    if (blockIdx_ >= tilingData_->simdUsedCoreNum) {
        return;
    }

    int64_t loopSize = blockIdx_ < tilingData_->frontCoreNum ? tilingData_->loopsPerFrontCore : tilingData_->loopsPerTailCore;
    int64_t offset = 0;
    for (int64_t idx = 0; idx < loopSize - 1; idx++) {
        offset = idx * tilingData_->blockSize;
        CopyIn(offset, tilingData_->blockSize);
        CopyOut(offset, tilingData_->blockSize);
    }

    // 尾块搬运
    offset = (loopSize - 1) * tilingData_->blockSize;
    int64_t dataLen = tilingData_->blockSize;
    if (blockIdx_ == tilingData_->simdUsedCoreNum - 1) {
        dataLen = tilingData_->tailBlockSize;
    }
    CopyIn(offset, dataLen);
    CopyOut(offset, dataLen);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillSimtDenseIndicesImpl<T, INDEX_TYPE, COM_T>::Process(__gm__ T* y)
{
    // 将x复制搬运到y上
    CopyTensor();

    // 同步等待
    SyncAll();

    // 索引去重
    DeduplicateIndices();

    // 同步等待
    SyncAll();

    COM_T p = static_cast<COM_T>(tilingData_->p);
    COM_T q = static_cast<COM_T>(tilingData_->q);
    COM_T n = static_cast<COM_T>(tilingData_->n);
    COM_T process_num = static_cast<COM_T>(tilingData_->n * p * q);

    COM_T shift_n = 0;
    COM_T magic_n = 0;
    GetUintDivMagicAndShift(magic_n, shift_n, n);

    COM_T shift_q = 0;
    COM_T magic_q = 0;
    GetUintDivMagicAndShift(magic_q, shift_q, q);

    // 执行index_fill核心逻辑
    AscendC::Simt::VF_CALL<IndexFillSimtDenseIndicesCompute<T, INDEX_TYPE, COM_T>>(AscendC::Simt::Dim3{THREAD_NUM}, y,
        (__gm__ int8_t*)maskGm_.GetPhyAddr(), fillValue, process_num, n, shift_n, magic_n, shift_q, magic_q);
}

template <typename T, typename INDEX_TYPE, typename COM_T>
 __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtDenseIndicesCompute(__gm__ T* y, __gm__ int8_t* mask, T value, COM_T total_num, COM_T n,
    COM_T shift_n, COM_T magic_n, COM_T shift_q, COM_T magic_q)
{
    COM_T threadIdx = static_cast<COM_T>(Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx());
    COM_T threadNum = static_cast<COM_T>(Simt::GetBlockNum() * Simt::GetThreadNum());

    for (COM_T i = threadIdx; i < total_num; i += threadNum) {
        COM_T pnIdx = Simt::UintDiv(i, magic_q, shift_q);
        COM_T pIdx = Simt::UintDiv(pnIdx, magic_n, shift_n);
        COM_T nIdx = pnIdx - (pIdx * n);
        if (mask[nIdx] == 0) {
            continue;
        }
        y[i] = value;
    }
}

} // namespace IndexFill

#endif // CANN_INDEX_FILL_SIMT_DENSE_INDICES_H
