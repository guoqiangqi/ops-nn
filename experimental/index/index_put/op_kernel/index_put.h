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
 * \file index_put.h
 * \brief IndexPut kernel implementation (single operator, 910b SIMD)
 *        API usage aligned with gather_elements_v3 (same dir, verified on 910b).
 */
#ifndef INDEX_PUT_H
#define INDEX_PUT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "index_put_tiling_data.h"
#include "index_put_tiling_key.h"

namespace IndexPut {
using namespace AscendC;

constexpr uint32_t ALIGN_BYTES = 32; // UB align
constexpr uint32_t MAX_ROWS_PER_BATCH = 64; // 行块批处理上限(单核流水)
constexpr uint32_t UB_SIZE_BYTES = 192 * 1024; // 910B UB 容量

// MTE2(读入UB) 完成后才可使用 UB
__aicore__ inline void PipeSyncMTE2S()
{
    event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(e);
    WaitFlag<HardEvent::MTE2_S>(e);
}

// MTE3(UB写回GM) 完成后才可复用 UB
__aicore__ inline void PipeSyncMTE3S()
{
    event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(e);
    WaitFlag<HardEvent::MTE3_S>(e);
}

// calc params: per-index-tensor GM address list + indexed-dim strides in self
template <typename P>
struct CalcParams {
    uint64_t indexList_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t indexedDimStride_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

// replace: self[offset..) = value (UB -> GM, 3-arg DataCopyPad)
template <typename T>
struct IndexPutAssign {
    __aicore__ inline void operator()(GlobalTensor<T> &dst, uint64_t offset, LocalTensor<T> &src,
                                      uint32_t count) const {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], src, copyParams);
    }
};

// accumulate: self[offset..) += value (atomic)
template <typename T>
struct IndexPutAdd {
    __aicore__ inline void operator()(GlobalTensor<T> &dst, uint64_t offset, LocalTensor<T> &src,
                                      uint32_t count) const {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        SetAtomicAdd<T>();
        DataCopyPad(dst[offset], src, copyParams);
        SetAtomicNone(); // MUST close immediately
    }
};

/**
 * @brief Single operator kernel class: for each index point compute linear offset from
 *        indexed_sizes/indexed_strides, gather slice from value, scatter/atomic-add back to self.
 */
template <typename T, typename F, typename P>
class KernelIndex {
public:
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes,
                                GM_ADDR indexedStrides, GM_ADDR indices,
                                const IndexPutTilingData *t, GM_ADDR value = nullptr);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeStrides();
    __aicore__ inline __gm__ P *GetIndexTensorAddr(uint16_t index);
    __aicore__ inline uint64_t ComputeOffset(uint32_t k);

    TPipe pipe;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECIN> valueBufA_;  // 双缓冲 A(行块批处理)
    TBuf<TPosition::VECIN> valueBufB_;  // 双缓冲 B
    GlobalTensor<T> outputGm_;
    GlobalTensor<T> valueGm_;
    GlobalTensor<int64_t> indexedSizes_;
    GM_ADDR inTensorPtr_ = nullptr;

    uint64_t indexSize_{1};
    uint32_t inputDimNum_{1};
    uint32_t indexedDimNum_{1};
    uint32_t indexedSizesNum_{0};
    uint64_t sliceSize_{1};
    uint64_t inputShape_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t coreStart_{0};
    uint32_t coreEnd_{0};
    uint32_t rowsPerBatch_{1};
    uint64_t rowStrideElements_{1}; // 批内每行 32B 对齐后的行步长(元素单位)

    bool accumulateMode_{false};
    __ubuf__ CalcParams<P> *calcParamsPtr_ = nullptr;
};

template <typename T, typename F, typename P>
__aicore__ inline __gm__ P *KernelIndex<T, F, P>::GetIndexTensorAddr(uint16_t index)
{
    __gm__ uint64_t *dataAddr = reinterpret_cast<__gm__ uint64_t *>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t *tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ P *>(*(tensorPtr + index));
}

template <typename T, typename F, typename P>
__aicore__ inline void KernelIndex<T, F, P>::ComputeStrides()
{
    // backward pass: stride of dim i = product of dims after i;
    // indexed dims are the first indexedDimNum_ dims (op_api normalizes permute/mask/None to front)
    uint64_t currentStride = 1;
    for (int32_t i = static_cast<int32_t>(inputDimNum_) - 1; i >= 0; --i) {
        bool isIndexed = false;
        uint32_t idxDim = 0;
        if (static_cast<uint32_t>(i) < indexedSizesNum_) {
            int64_t sz = indexedSizes_.GetValue(i);
            if (sz != 0) {
                isIndexed = true;
                idxDim = static_cast<uint32_t>(i) < indexedDimNum_ ? static_cast<uint32_t>(i) : 0;
            }
        }
        if (isIndexed) {
            calcParamsPtr_->indexedDimStride_[idxDim] = currentStride;
        }
        if (i > 0) {
            currentStride *= inputShape_[i];
        }
    }
}

template <typename T, typename F, typename P>
__aicore__ inline void KernelIndex<T, F, P>::Init(
    GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
    const IndexPutTilingData *t, GM_ADDR value)
{
    accumulateMode_ = (t->accumulateMode != 0);
    indexSize_ = t->indexSize;
    inputDimNum_ = t->inputDimNum;
    indexedDimNum_ = t->indexedDimNum;
    indexedSizesNum_ = t->indexedSizesNum;
    sliceSize_ = t->sliceSize;
    inputShape_[0] = 1;
    for (uint32_t i = 0; i < inputDimNum_ && i < 8; ++i) {
        inputShape_[i] = t->inputShape[i];
    }

    outputGm_.SetGlobalBuffer((__gm__ T *)(output), t->inputLength);
    valueGm_.SetGlobalBuffer((__gm__ T *)(value), t->outputLength);
    indexedSizes_.SetGlobalBuffer((__gm__ int64_t *)(indexedSizes), t->inputDimNum);
    inTensorPtr_ = indices;

    // core split by index point count K (former/tail)
    uint32_t blockId = GetBlockIdx();
    uint64_t frontNum = t->frontCoreIndicesNums;
    uint32_t frontCores = t->frontCoreNums;
    if (blockId < frontCores) {
        coreStart_ = blockId * frontNum;
        coreEnd_ = coreStart_ + frontNum;
    } else {
        coreStart_ = frontCores * frontNum;
        coreEnd_ = coreStart_ + t->tailCoreIndicesNums;
    }

    pipe.InitBuffer(calcBuf_, sizeof(CalcParams<P>));
    LocalTensor<int64_t> calcParamsUb = calcBuf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ CalcParams<P> *)calcParamsUb.GetPhyAddr();

    // 行块批处理: rowsPerBatch 按 UB 容量规划(双缓冲, 每批 rowsPerBatch 行)
    // 注: UB 需同时容纳双缓冲 + calcBuf, 故单缓冲上限取 UB/4, 且每行 DataCopyPad 单次搬入(blockLen=sliceSize*sizeof(T))
    uint64_t rowByteSize = sliceSize_ * sizeof(T);
    uint64_t rowAllocSize = (rowByteSize + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    if (rowAllocSize < 32) {
        rowAllocSize = 32;
    }
    uint32_t rowsPerBatch = static_cast<uint32_t>((UB_SIZE_BYTES / 4) / rowAllocSize);
    if (rowsPerBatch > MAX_ROWS_PER_BATCH) {
        rowsPerBatch = MAX_ROWS_PER_BATCH;
    }
    if (rowsPerBatch < 1) {
        rowsPerBatch = 1;
    }
    rowsPerBatch_ = rowsPerBatch;
    rowStrideElements_ = rowAllocSize / sizeof(T); // 批内行步长(32B 对齐, DataCopyPad dst 需对齐)
    uint64_t batchBytes = rowAllocSize * rowsPerBatch_;
    pipe.InitBuffer(valueBufA_, batchBytes);
    pipe.InitBuffer(valueBufB_, batchBytes);

    // dynamic input tensor list: resolve per-index-tensor GM addresses
    for (uint32_t j = 0; j < indexedDimNum_; ++j) {
        calcParamsPtr_->indexList_[j] = (uint64_t)GetIndexTensorAddr(j);
    }
    ComputeStrides();
}

template <typename T, typename F, typename P>
__aicore__ inline uint64_t KernelIndex<T, F, P>::ComputeOffset(uint32_t k)
{
    uint64_t offset = 0;
    for (uint32_t j = 0; j < indexedDimNum_; ++j) {
        __gm__ P *idxGm = reinterpret_cast<__gm__ P *>(calcParamsPtr_->indexList_[j]);
        int64_t idx = static_cast<int64_t>(idxGm[k]);
        /* 负索引转正(对齐 torch.index_put / aclnn v2 HandleIndices) */
        int64_t dimSize = static_cast<int64_t>(inputShape_[j]);
        if (idx < 0) {
            idx += dimSize;
        }
        /* 越界标记: 有效范围 [0, dimSize-1], 越界返回 -1 由 Process 跳过
         * (host/aclnn 层另有 IndexCheck 越界预校验, 此处兜底) */
        if (idx < 0 || idx >= dimSize) {
            return static_cast<uint64_t>(-1);
        }
        offset += static_cast<uint64_t>(idx) * calcParamsPtr_->indexedDimStride_[j];
    }
    return offset;
}

template <typename T, typename F, typename P>
__aicore__ inline void KernelIndex<T, F, P>::Process()
{
    if (indexSize_ == 0 || coreEnd_ <= coreStart_) {
        return;
    }
    uint32_t count = static_cast<uint32_t>(sliceSize_);
    DataCopyPadExtParams<T> padParams{true, 0, 0, static_cast<T>(0)};
    F op;

    /* 行块批处理 + 双缓冲: 每批 rowsPerBatch_ 行, MTE2 预取下一批与当前批 MTE3 写回重叠,
     * 同步次数从逐行 2 次降为每批 2 次(修复 Step4 诊断的固定开销 bound)
     * 搬入/预取均逐行 DataCopyPad(blockLen=sliceSize*sizeof(T), 与原实现一致, 避免单次超限) */
    LocalTensor<T> bufA = valueBufA_.Get<T>();
    LocalTensor<T> bufB = valueBufB_.Get<T>();
    uint32_t rowBytes = static_cast<uint32_t>(sliceSize_ * sizeof(T));
    DataCopyExtParams copyParams{1, rowBytes, 0, 0, 0};
    DataCopyExtParams nextCopyParams{1, rowBytes, 0, 0, 0};

    uint32_t k = coreStart_;
    uint32_t curRows = coreEnd_ - k;
    if (curRows > rowsPerBatch_) {
        curRows = rowsPerBatch_;
    }
    // 预取第一批到 bufA(逐行搬入, 行步长 32B 对齐)
    for (uint32_t r = 0; r < curRows; ++r) {
        LocalTensor<T> rowDst = bufA[(uint64_t)r * rowStrideElements_];
        DataCopyPad(rowDst, valueGm_[(uint64_t)(k + r) * sliceSize_], copyParams, padParams);
    }
    PipeSyncMTE2S();
    uint32_t curBuf = 0; // 0->A, 1->B

    while (k < coreEnd_) {
        LocalTensor<T> curLocal = (curBuf == 0) ? bufA : bufB;
        LocalTensor<T> nxtLocal = (curBuf == 0) ? bufB : bufA;
        uint32_t nextRows = coreEnd_ - (k + curRows);
        if (nextRows > rowsPerBatch_) {
            nextRows = rowsPerBatch_;
        }
        // 预取下一批到另一缓冲(与当前批写回重叠, 逐行搬入)
        if (nextRows > 0) {
            for (uint32_t r = 0; r < nextRows; ++r) {
                LocalTensor<T> rowDst = nxtLocal[(uint64_t)r * rowStrideElements_];
                DataCopyPad(rowDst, valueGm_[(uint64_t)(k + curRows + r) * sliceSize_], nextCopyParams, padParams);
            }
        }
        // 处理当前批: 逐行合一 + 散射/原子写回
        for (uint32_t r = 0; r < curRows; ++r) {
            uint32_t kk = k + r;
            uint64_t offset = ComputeOffset(kk);
            if (offset == static_cast<uint64_t>(-1)) {
                continue; /* 越界索引跳过(与 torch 语义一致) */
            }
            uint64_t ubRowOffset = (uint64_t)r * rowStrideElements_;
            LocalTensor<T> rowView = curLocal[ubRowOffset]; /* 批内行子视图(左值) */
            op(outputGm_, offset, rowView, count);
        }
        PipeSyncMTE3S(); // 当前批写回完成, 缓冲可复用
        if (nextRows > 0) {
            PipeSyncMTE2S(); // 下一批读入完成
        }
        k += curRows;
        curRows = nextRows;
        curBuf = 1 - curBuf;
    }
}

} // namespace IndexPut
#endif // INDEX_PUT_H
