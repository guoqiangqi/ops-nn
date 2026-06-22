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
 * \file embedding_dense_grad_unique.h
 * \brief key 2（UNIQUE 近唯一索引）路径的成员函数实现（被 embedding_dense_grad_kernel.h 在类声明后 include）。
 */

#ifndef __EMBEDDING_DENSE_GRAD_UNIQUE_H__
#define __EMBEDDING_DENSE_GRAD_UNIQUE_H__

#include "embedding_dense_grad_kernel.h"

namespace NsEmbeddingDenseGrad {
using namespace AscendC;

template <bool SCALE, bool UNIQUE>
__aicore__ inline bool EmbeddingDenseGradKernel<SCALE, UNIQUE>::TryUniqueContiguousRun(
    LocalTensor<int32_t>& idxLocal, LocalTensor<float>& row, LocalTensor<float>& acc, uint64_t n, uint64_t lead,
    uint64_t cOff, uint64_t w, uint64_t& i, int64_t id, int64_t& curIdx, uint64_t& segCnt, uint64_t& accRows,
    bool& rowDirty)
{
    // maximal contiguous-increasing-by-1 run (all unique, out rows contiguous)
    int64_t prev = id;
    uint64_t j = i + 1;
    while (j < n) {
        const int64_t cur = static_cast<int64_t>(idxLocal.GetValue(lead + j));
        if (cur != prev + 1 || cur == t_->paddingIdx) {
            break;
        }
        prev = cur;
        ++j;
    }
    const uint64_t runLen = j - i;
    if (runLen >= 2) {
        FlushSegment(acc, curIdx, segCnt, accRows, cOff, w);
        curIdx = EDG_INVALID_IDX;
        segCnt = 0;
        accRows = 0;
        AtomicAddChunk(row, i * w, id, runLen * w);
        rowDirty = true;
        i = j;
        return true;
    }
    // runLen == 1: isolated singleton (next id differs from id) -> direct write;
    // a duplicate (next id == id) falls through to accumulate.
    if ((i + 1) >= n || static_cast<int64_t>(idxLocal.GetValue(lead + i + 1)) != id) {
        FlushSegment(acc, curIdx, segCnt, accRows, cOff, w);
        AtomicAddRowDirect(row, i * w, id, w);
        rowDirty = true;
        curIdx = EDG_INVALID_IDX;
        segCnt = 0;
        accRows = 0;
        ++i;
        return true;
    }
    return false;
}

template <bool SCALE, bool UNIQUE>
__aicore__ inline void EmbeddingDenseGradKernel<SCALE, UNIQUE>::ProcessUniqueBlock(
    LocalTensor<int32_t>& idxLocal, LocalTensor<float>& row, LocalTensor<float>& acc, uint64_t n, uint64_t lead,
    uint64_t blkStart, uint64_t cOff, uint64_t w, bool contiguousChunk, int64_t& curIdx, uint64_t& segCnt,
    uint64_t& accRows, bool& rowDirty)
{
    // sparse / near-unique: batch contiguous-id runs into one atomic chunk copy;
    // isolated singletons direct-write; dups fall back to accumulate.
    uint64_t i = 0;
    while (i < n) {
        const int64_t id = static_cast<int64_t>(idxLocal.GetValue(lead + i));
        if (id == t_->paddingIdx) {
            FlushSegment(acc, curIdx, segCnt, accRows, cOff, w);
            curIdx = EDG_INVALID_IDX;
            segCnt = 0;
            accRows = 0;
            ++i;
            continue;
        }
        if (contiguousChunk) {
            if (TryUniqueContiguousRun(
                    idxLocal, row, acc, n, lead, cOff, w, i, id, curIdx, segCnt, accRows, rowDirty)) {
                continue;
            }
        }
        // accumulate fallback (duplicates, or non-contiguous large-D chunk)
        if (id != curIdx) {
            FlushSegment(acc, curIdx, segCnt, accRows, cOff, w);
            curIdx = id;
            segCnt = 0;
            accRows = 0;
        }
        if (contiguousChunk) {
            Add(acc, acc, row[i * w], w);
        } else {
            DataCopy(row, gradGm_[(blkStart + i) * dim_ + cOff], w);
            PipeBarrier<PIPE_ALL>();
            Add(acc, acc, row, w);
        }
        ++segCnt;
        ++accRows;
        if (accRows >= EDG_FLUSH_LIMIT) {
            AtomicAddOutput(acc, curIdx, cOff, w);
            Duplicate(acc, 0.0f, w);
            PipeBarrier<PIPE_ALL>();
            accRows = 0;
        }
        ++i;
    }
}

} // namespace NsEmbeddingDenseGrad

#endif // __EMBEDDING_DENSE_GRAD_UNIQUE_H__
