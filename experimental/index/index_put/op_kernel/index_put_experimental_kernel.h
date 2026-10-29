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
 * \file index_put_experimental_kernel.h
 * \brief IndexPut kernel implementation (single operator, 910b SIMD)
 *        API usage aligned with gather_elements_v3 (same dir, verified on 910b).
 */
#ifndef INDEX_PUT_EXPERIMENTAL_KERNEL_H
#define INDEX_PUT_EXPERIMENTAL_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "index_put_tiling_data.h"
#include "index_put_tiling_key.h"

namespace IndexPut {
using namespace AscendC;

// ---- 常量(命名化, 消除魔法数字) ----
constexpr uint32_t ALIGN_BYTES = 32;                   // UB 对齐粒度
constexpr uint32_t MAX_ROWS_PER_BATCH = 64;            // 批内 chunk 数上限(单核流水)
constexpr uint32_t MAX_DIM = 8;                        // 最大维数(与 tiling 侧一致)
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;              // 双缓冲缓冲数
constexpr uint64_t DEFAULT_UB_SIZE_BYTES = 192 * 1024; // 默认 UB 容量(910B); 运行时由 host GetCoreMemSize 下传

// calc params: per-index-tensor GM address list + indexed-dim strides in self
template <typename P>
struct CalcParams {
    uint64_t indexList_[MAX_DIM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t indexedDimStride_[MAX_DIM] = {0, 0, 0, 0, 0, 0, 0, 0};
};

// replace: self[offset..) = value (UB -> GM, 3-arg DataCopyPad)
template <typename T>
struct IndexPutAssign {
    __aicore__ inline void operator()(GlobalTensor<T>& dst, uint64_t offset, LocalTensor<T>& src, uint32_t count) const
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], src, copyParams);
    }
};

// accumulate: self[offset..) += value (atomic)
template <typename T>
struct IndexPutAdd {
    __aicore__ inline void operator()(GlobalTensor<T>& dst, uint64_t offset, LocalTensor<T>& src, uint32_t count) const
    {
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
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, const IndexPutTilingData* t, GM_ADDR value = nullptr);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeStrides();
    __aicore__ inline __gm__ P* GetIndexTensorAddr(uint16_t index);
    __aicore__ inline uint64_t ComputeOffset(uint32_t k);
    // MTE2(读入UB) 完成后才可使用 UB; MTE3(UB写回GM) 完成后才可复用 UB。
    // 事件 ID 由 InitEventId 显式分配并复用(替代 FetchEventID 隐式复用, 避免同流水同事件连续
    // SetFlag 的未定义行为隐患, 见 cpp-secure 1.3), Process 结束时 ReleaseEventId 配对释放。
    __aicore__ inline void InitEventId();
    __aicore__ inline void ReleaseEventId();
    __aicore__ inline void PipeSyncMTE2S()
    {
        SetFlag<HardEvent::MTE2_S>(mte2EventId_);
        WaitFlag<HardEvent::MTE2_S>(mte2EventId_);
    }
    __aicore__ inline void PipeSyncMTE3S()
    {
        SetFlag<HardEvent::MTE3_S>(mte3EventId_);
        WaitFlag<HardEvent::MTE3_S>(mte3EventId_);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> indexedSizesBuf_; // indexed_sizes 的 UB 副本(≤MAX_DIM×8B)
    TBuf<TPosition::VECIN> valueBufA_;         // 双缓冲 A(chunk 批处理)
    TBuf<TPosition::VECIN> valueBufB_;         // 双缓冲 B
    GlobalTensor<T> outputGm_;
    GlobalTensor<T> valueGm_;
    GlobalTensor<int64_t> indexedSizes_;
    GM_ADDR inTensorPtr_ = nullptr;
    LocalTensor<int64_t> indexedSizesUb_;

    uint64_t indexSize_{1};
    uint32_t inputDimNum_{1};
    uint32_t indexedDimNum_{1};
    uint32_t indexedSizesNum_{0};
    uint64_t sliceSize_{1};
    uint64_t inputShape_[MAX_DIM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t coreStart_{0};
    uint32_t coreEnd_{0};
    uint32_t rowsPerBatch_{1};      // 批内 chunk 数(双缓冲粒度)
    uint32_t chunkElems_{1};        // 每 chunk 元素数(32B 对齐)
    uint32_t chunksPerRow_{1};      // 每行分块数(大行 >UB 双缓冲预算时 >1)
    uint64_t rowStrideElements_{1}; // 批内 chunk 步长(32B 对齐槽位, 元素单位)

    bool accumulateMode_{false};
    bool deterministicMode_{false};
    __ubuf__ CalcParams<P>* calcParamsPtr_ = nullptr;
    event_t mte2EventId_{}; // MTE2_S 同步事件 ID(InitEventId 分配)
    event_t mte3EventId_{}; // MTE3_S 同步事件 ID(InitEventId 分配)
};

template <typename T, typename F, typename P>
__aicore__ inline void KernelIndex<T, F, P>::InitEventId()
{
    mte2EventId_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_S>());
    mte3EventId_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_S>());
}

template <typename T, typename F, typename P>
__aicore__ inline void KernelIndex<T, F, P>::ReleaseEventId()
{
    pipe_.ReleaseEventID<HardEvent::MTE2_S>(mte2EventId_);
    pipe_.ReleaseEventID<HardEvent::MTE3_S>(mte3EventId_);
}

template <typename T, typename F, typename P>
__aicore__ inline __gm__ P* KernelIndex<T, F, P>::GetIndexTensorAddr(uint16_t index)
{
    // ListTensor 布局(框架约定, 同 gather_elements_v3):
    // [0] tensorPtr 数组字节偏移(以 8B 为单位), [1..] 各索引张量 GM 地址, 末尾为实际索引数据。
    // 依赖头 8B 对齐假设; 若框架布局变更需同步适配。
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P>
__aicore__ inline void KernelIndex<T, F, P>::ComputeStrides()
{
    // backward pass: stride of dim i = product of dims after i;
    // indexed dims are the first indexedDimNum_ dims (op_api normalizes permute/mask/None to front)
    uint64_t currentStride = 1;
    for (int32_t i = static_cast<int32_t>(inputDimNum_) - 1; i >= 0; --i) {
        bool isIndexed = false;
        if (static_cast<uint32_t>(i) < indexedSizesNum_) {
            int64_t sz = indexedSizesUb_.GetValue(i);
            // 索引维必须是前 indexedDimNum_ 维(host 归一化保证); 若出现非前部非零标记属契约违例,
            // 直接跳过不写, 避免错误写入槽位 0(静默污染首个索引维 stride)
            if (sz != 0 && static_cast<uint32_t>(i) < indexedDimNum_) {
                isIndexed = true;
            }
        }
        if (isIndexed) {
            calcParamsPtr_->indexedDimStride_[static_cast<uint32_t>(i)] = currentStride;
        }
        if (i > 0) {
            currentStride *= inputShape_[i];
        }
    }
}

template <typename T, typename F, typename P>
__aicore__ inline void KernelIndex<T, F, P>::Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes,
                                                  GM_ADDR indexedStrides, GM_ADDR indices, const IndexPutTilingData* t,
                                                  GM_ADDR value)
{
    accumulateMode_ = (t->accumulateMode != 0);
    deterministicMode_ = (t->deterministicMode != 0);
    indexSize_ = t->indexSize;
    inputDimNum_ = t->inputDimNum;
    indexedDimNum_ = t->indexedDimNum;
    indexedSizesNum_ = t->indexedSizesNum;
    sliceSize_ = t->sliceSize;
    inputShape_[0] = 1;
    for (uint32_t i = 0; i < inputDimNum_ && i < MAX_DIM; ++i) {
        inputShape_[i] = t->inputShape[i];
    }
    InitEventId(); // 显式分配 MTE2/MTE3 同步事件(替代 FetchEventID 隐式复用)

    outputGm_.SetGlobalBuffer((__gm__ T*)(output), t->inputLength);
    valueGm_.SetGlobalBuffer((__gm__ T*)(value), t->outputLength);
    indexedSizes_.SetGlobalBuffer((__gm__ int64_t*)(indexedSizes), t->indexedSizesNum);
    inTensorPtr_ = indices;

    // core split by index point count K: 整除切分 (blockId*K/cores, 64位中间运算防溢出)。
    // 保证 [coreStart_, coreEnd_) 严格落在 [0, K) 内, 修复 cores 被 coreNum 封顶时
    // front/tail 切分 (cores-1)*ceil(K/cores) > K 导致的越界读。
    uint32_t blockId = GetBlockIdx();
    uint32_t cores = t->coreNums;
    if (cores == 0) {
        cores = 1;
    }
    coreStart_ = static_cast<uint32_t>((static_cast<uint64_t>(blockId) * indexSize_) / cores);
    coreEnd_ = static_cast<uint32_t>((static_cast<uint64_t>(blockId + 1) * indexSize_) / cores);
    if (static_cast<uint64_t>(coreEnd_) > indexSize_) {
        coreEnd_ = static_cast<uint32_t>(indexSize_);
    }

    pipe_.InitBuffer(calcBuf_, sizeof(CalcParams<P>));
    LocalTensor<int64_t> calcParamsUb = calcBuf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ CalcParams<P>*)calcParamsUb.GetPhyAddr();

    // indexed_sizes UB 副本: 最多 MAX_DIM 维 × 8B, 32B 对齐取整
    uint32_t indexedSizesBytes = static_cast<uint32_t>(indexedSizesNum_ * sizeof(int64_t));
    uint32_t indexedSizesAlloc = (indexedSizesBytes + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    if (indexedSizesAlloc < ALIGN_BYTES) {
        indexedSizesAlloc = ALIGN_BYTES;
    }
    pipe_.InitBuffer(indexedSizesBuf_, indexedSizesAlloc);

    // UB 容量: host GetCoreMemSize(UB) 下传(tilingData.ubSize), 缺失时用默认 910B 值
    uint64_t ubSize = (t->ubSize > 0) ? t->ubSize : DEFAULT_UB_SIZE_BYTES;

    // 行块批处理: 以 chunk(32B 对齐) 为双缓冲流水粒度, 保证 A+B+固定开销 ≤ UB。
    // 大行(sliceSize 超单缓冲预算)按 chunk 切分, 消除 sliceSize 无上限导致的 UB 超配。
    uint64_t rowByteSize = sliceSize_ * sizeof(T);
    uint64_t rowAllocSize = (rowByteSize + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    if (rowAllocSize < ALIGN_BYTES) {
        rowAllocSize = ALIGN_BYTES;
    }
    uint64_t fixedOverhead = sizeof(CalcParams<P>) + indexedSizesAlloc;
    uint64_t perBufferBudget = (ubSize > fixedOverhead) ? (ubSize - fixedOverhead) / DOUBLE_BUFFER_NUM : ALIGN_BYTES;
    // chunk 大小: 不超过单缓冲预算, 32B 对齐; 行小时为整行对齐大小
    uint64_t chunkBytes = rowAllocSize;
    if (chunkBytes > perBufferBudget) {
        chunkBytes = (perBufferBudget / ALIGN_BYTES) * ALIGN_BYTES;
        if (chunkBytes < ALIGN_BYTES) {
            chunkBytes = ALIGN_BYTES;
        }
    }
    uint64_t chunkElems = chunkBytes / sizeof(T);
    if (chunkElems < 1) {
        chunkElems = 1;
    }
    chunkElems_ = static_cast<uint32_t>(chunkElems);
    chunksPerRow_ = static_cast<uint32_t>((sliceSize_ + chunkElems_ - 1) / chunkElems_);
    // 每缓冲可容纳的 chunk 数(双缓冲粒度)
    uint32_t rowsPerBatch = static_cast<uint32_t>(perBufferBudget / (chunkElems_ * sizeof(T)));
    if (rowsPerBatch > MAX_ROWS_PER_BATCH) {
        rowsPerBatch = MAX_ROWS_PER_BATCH;
    }
    if (rowsPerBatch < 1) {
        rowsPerBatch = 1;
    }
    rowsPerBatch_ = rowsPerBatch;
    rowStrideElements_ = chunkElems_; // 批内 chunk 步长(32B 对齐槽位, 元素单位)
    uint64_t batchBytes = chunkElems_ * sizeof(T) * rowsPerBatch_;
    pipe_.InitBuffer(valueBufA_, batchBytes);
    pipe_.InitBuffer(valueBufB_, batchBytes);

    // dynamic input tensor list: resolve per-index-tensor GM addresses
    for (uint32_t j = 0; j < indexedDimNum_; ++j) {
        calcParamsPtr_->indexList_[j] = (uint64_t)GetIndexTensorAddr(j);
    }

    // indexed_sizes 一次性搬入 UB (≤MAX_DIM×8B 固定小量), ComputeStrides 读 UB, 避免 GM 逐元素 GetValue
    indexedSizesUb_ = indexedSizesBuf_.Get<int64_t>();
    if (indexedSizesNum_ > 0) {
        DataCopyExtParams cp{1, static_cast<uint32_t>(indexedSizesNum_ * sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> padParams{true, 0, 0, 0};
        DataCopyPad(indexedSizesUb_, indexedSizes_, cp, padParams);
        PipeSyncMTE2S();
    }
    ComputeStrides();
}

template <typename T, typename F, typename P>
__aicore__ inline uint64_t KernelIndex<T, F, P>::ComputeOffset(uint32_t k)
{
    uint64_t offset = 0;
    for (uint32_t j = 0; j < indexedDimNum_; ++j) {
        __gm__ P* idxGm = reinterpret_cast<__gm__ P*>(calcParamsPtr_->indexList_[j]);
        int64_t idx = static_cast<int64_t>(idxGm[k]);
        // 负索引转正(对齐 torch.index_put / aclnn v2 HandleIndices)
        int64_t dimSize = static_cast<int64_t>(inputShape_[j]);
        if (idx < 0) {
            idx += dimSize;
        }
        // 越界标记: 有效范围 [0, dimSize-1], 越界返回 -1 由 Process 跳过
        // (host/aclnn 层另有 IndexCheck 越界预校验, 此处兜底)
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
        ReleaseEventId();
        return;
    }
    DataCopyPadExtParams<T> padParams{true, 0, 0, static_cast<T>(0)};
    F op;
    LocalTensor<T> bufA = valueBufA_.Get<T>();
    LocalTensor<T> bufB = valueBufB_.Get<T>();

    if (chunksPerRow_ == 1) {
        // 快速路径: 每行 1 个 chunk(常见小行场景), 逐行双缓冲, 避免逐 chunk div/mod 与 cp 构造开销
        uint32_t rowBytes = static_cast<uint32_t>(sliceSize_ * sizeof(T));
        DataCopyExtParams copyParams{1, rowBytes, 0, 0, 0};
        DataCopyExtParams nextCopyParams{1, rowBytes, 0, 0, 0};
        uint32_t k = coreStart_;
        uint32_t curRows = coreEnd_ - k;
        if (curRows > rowsPerBatch_) {
            curRows = rowsPerBatch_;
        }
        // 预取第一批到 bufA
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
            if (nextRows > 0) {
                for (uint32_t r = 0; r < nextRows; ++r) {
                    LocalTensor<T> rowDst = nxtLocal[(uint64_t)r * rowStrideElements_];
                    DataCopyPad(rowDst, valueGm_[(uint64_t)(k + curRows + r) * sliceSize_], nextCopyParams, padParams);
                }
            }
            for (uint32_t r = 0; r < curRows; ++r) {
                uint32_t kk = k + r;
                uint64_t offset = ComputeOffset(kk);
                if (offset == static_cast<uint64_t>(-1)) {
                    continue; // 越界索引跳过
                }
                uint64_t ubRowOffset = (uint64_t)r * rowStrideElements_;
                LocalTensor<T> rowView = curLocal[ubRowOffset];
                op(outputGm_, offset, rowView, static_cast<uint32_t>(sliceSize_));
                if (deterministicMode_) {
                    PipeSyncMTE3S(); // 确定性模式下逐索引串行写回, 保证重复索引累加顺序
                }
            }
            PipeSyncMTE3S(); // 当前批写回完成, 缓冲可复用
            if (nextRows > 0) {
                PipeSyncMTE2S(); // 下一批读入完成
            }
            k += curRows;
            curRows = nextRows;
            curBuf = 1 - curBuf;
        }
        ReleaseEventId();
        return;
    }

    // chunk 路径: 大行(sliceSize 超单缓冲预算)按 chunk 切分, 双缓冲流水
    uint64_t chunkStart = (uint64_t)coreStart_ * chunksPerRow_;
    uint64_t chunkEnd = (uint64_t)coreEnd_ * chunksPerRow_;
    uint64_t chunk = chunkStart;
    uint32_t curChunks = static_cast<uint32_t>(chunkEnd - chunk);
    if (curChunks > rowsPerBatch_) {
        curChunks = rowsPerBatch_;
    }
    // 预取第一批到 bufA
    for (uint32_t r = 0; r < curChunks; ++r) {
        uint64_t g = chunk + r;
        uint64_t k = g / chunksPerRow_;
        uint32_t ci = static_cast<uint32_t>(g % chunksPerRow_);
        uint32_t cnt = sliceSize_ - (uint64_t)ci * chunkElems_;
        if (cnt > chunkElems_) {
            cnt = chunkElems_;
        }
        DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        LocalTensor<T> rowDst = bufA[(uint64_t)r * rowStrideElements_];
        DataCopyPad(rowDst, valueGm_[(uint64_t)k * sliceSize_ + (uint64_t)ci * chunkElems_], cp, padParams);
    }
    PipeSyncMTE2S();
    uint32_t curBuf = 0; // 0->A, 1->B

    while (chunk < chunkEnd) {
        LocalTensor<T> curLocal = (curBuf == 0) ? bufA : bufB;
        LocalTensor<T> nxtLocal = (curBuf == 0) ? bufB : bufA;
        uint32_t nextChunks = static_cast<uint32_t>(chunkEnd - (chunk + curChunks));
        if (nextChunks > rowsPerBatch_) {
            nextChunks = rowsPerBatch_;
        }
        // 预取下一批到另一缓冲(与当前批写回重叠)
        if (nextChunks > 0) {
            for (uint32_t r = 0; r < nextChunks; ++r) {
                uint64_t g = chunk + curChunks + r;
                uint64_t k = g / chunksPerRow_;
                uint32_t ci = static_cast<uint32_t>(g % chunksPerRow_);
                uint32_t cnt = sliceSize_ - (uint64_t)ci * chunkElems_;
                if (cnt > chunkElems_) {
                    cnt = chunkElems_;
                }
                DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
                LocalTensor<T> rowDst = nxtLocal[(uint64_t)r * rowStrideElements_];
                DataCopyPad(rowDst, valueGm_[(uint64_t)k * sliceSize_ + (uint64_t)ci * chunkElems_], cp, padParams);
            }
        }
        // 处理当前批: 逐 chunk 散射/原子写回
        for (uint32_t r = 0; r < curChunks; ++r) {
            uint64_t g = chunk + r;
            uint64_t k = g / chunksPerRow_;
            uint32_t ci = static_cast<uint32_t>(g % chunksPerRow_);
            uint64_t offset = ComputeOffset(static_cast<uint32_t>(k));
            if (offset == static_cast<uint64_t>(-1)) {
                continue; // 越界索引跳过(与 torch 语义一致)
            }
            uint32_t cnt = sliceSize_ - (uint64_t)ci * chunkElems_;
            if (cnt > chunkElems_) {
                cnt = chunkElems_;
            }
            uint64_t ubChunkOffset = (uint64_t)r * rowStrideElements_;
            LocalTensor<T> rowView = curLocal[ubChunkOffset]; // 批内 chunk 子视图(左值)
            op(outputGm_, offset + (uint64_t)ci * chunkElems_, rowView, cnt);
            if (deterministicMode_) {
                PipeSyncMTE3S(); // 确定性模式下逐索引串行写回, 保证重复索引累加顺序
            }
        }
        PipeSyncMTE3S(); // 当前批写回完成, 缓冲可复用
        if (nextChunks > 0) {
            PipeSyncMTE2S(); // 下一批读入完成
        }
        chunk += curChunks;
        curChunks = nextChunks;
        curBuf = 1 - curBuf;
    }
    ReleaseEventId();
}

} // namespace IndexPut
#endif // INDEX_PUT_EXPERIMENTAL_KERNEL_H
