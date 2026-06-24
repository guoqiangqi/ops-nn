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
 * \file embedding_dense_grad_default.h
 * \brief key 0（DEFAULT 默认/对齐主路径）的块处理成员函数实现（被 embedding_dense_grad_kernel.h 在类声明后 include）。
 */

#ifndef __EMBEDDING_DENSE_GRAD_DEFAULT_H__
#define __EMBEDDING_DENSE_GRAD_DEFAULT_H__

#include "embedding_dense_grad_kernel.h"

namespace NsEmbeddingDenseGrad {
using namespace AscendC;

template <bool SCALE, bool UNIQUE>
__aicore__ inline void EmbeddingDenseGradKernel<SCALE, UNIQUE>::ProcessShortSegBlock(
    LocalTensor<int32_t>& idxLocal, LocalTensor<float>& row, uint64_t n, uint64_t lead, uint64_t w, bool& rowDirty)
{
    // Short-segment fast path: each equal-id run is one whole out row, reduced
    // in UB, then atomic-added directly to out[id*dim]. Atomic mode is set once
    // per block to avoid repeated scalar atomic configuration; the only GM writes
    // in this loop
    // are these atomic out copies, so it is safe to leave atomic mode on.
    // Cross-block same-id splits stay correct via atomic-add associativity.
    SetAtomicAdd<float>();
    uint64_t i = 0;
    while (i < n) {
        const int64_t id = static_cast<int64_t>(idxLocal.GetValue(lead + i));
        if (id == t_->paddingIdx) {
            ++i;
            continue;
        }
        // hybrid run-end detect: short runs
        // use a cheap linear probe (fewer scalar ops than binary mid-math);
        // if the run is longer than the probe window, binary-search the rest
        // so long-run cases (e.g. aligned guards) stay O(log L).
        uint64_t j = i + 1;
        const uint64_t probeEnd = (i + 8 < n) ? (i + 8) : n;
        while (j < probeEnd && static_cast<int64_t>(idxLocal.GetValue(lead + j)) == id) {
            ++j;
        }
        if (j == probeEnd && j < n && static_cast<int64_t>(idxLocal.GetValue(lead + j)) == id) {
            uint64_t lo = j + 1;
            uint64_t hi = n;
            while (lo < hi) {
                const uint64_t mid = (lo + hi) >> 1;
                if (static_cast<int64_t>(idxLocal.GetValue(lead + mid)) == id) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            j = lo;
        }
        const uint64_t runLen = j - i;
        if (runLen > 1) {
            TreeReduceRunLight(row, i, runLen, w);
        }
        rowDirty = true;
        AtomicCopyRowNoToggle(row, i * w, id, w, runLen > 1);
        i = j;
    }
    SetAtomicNone();
}

template <bool SCALE, bool UNIQUE>
__aicore__ inline void EmbeddingDenseGradKernel<SCALE, UNIQUE>::ProcessDefaultBlock(
    LocalTensor<int32_t>& idxLocal, LocalTensor<float>& row, LocalTensor<float>& acc, uint64_t n, uint64_t lead,
    uint64_t blkStart, uint64_t cOff, uint64_t w, bool contiguousChunk, int64_t& curIdx, uint64_t& segCnt,
    uint64_t& accRows, bool& rowDirty)
{
    // default: group equal-id runs and tree-reduce each run's rows in UB,
    // turning L per-row Adds into ~log2(L) wide Adds.
    uint64_t i = 0;
    while (i < n) {
        const int64_t id = static_cast<int64_t>(idxLocal.GetValue(lead + i));
        if (id == t_->paddingIdx) {
            ++i;
            continue;
        }
        // indices are sorted: equal ids are contiguous, so binary-search
        // the run end (first position > i whose id differs) in O(log L) reads.
        uint64_t lo = i + 1;
        uint64_t hi = n;
        while (lo < hi) {
            const uint64_t mid = (lo + hi) >> 1;
            if (static_cast<int64_t>(idxLocal.GetValue(lead + mid)) == id) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const uint64_t j = lo;
        const uint64_t runLen = j - i;
        if (id != curIdx) {
            FlushSegment(acc, curIdx, segCnt, accRows, cOff, w);
            curIdx = id;
            segCnt = 0;
            accRows = 0;
        }
        if (contiguousChunk) {
            TreeReduceRun(row, i, runLen, w);
            rowDirty = true;
            Add(acc, acc, row[i * w], w);
        } else {
            for (uint64_t k = i; k < j; ++k) {
                DataCopy(row, gradGm_[(blkStart + k) * dim_ + cOff], w);
                PipeBarrier<PIPE_ALL>();
                Add(acc, acc, row, w);
            }
        }
        segCnt += runLen;
        accRows += runLen;
        if constexpr (!SCALE) {
            if (accRows >= EDG_FLUSH_LIMIT) {
                AtomicAddOutput(acc, curIdx, cOff, w);
                Duplicate(acc, 0.0f, w);
                PipeBarrier<PIPE_ALL>();
                accRows = 0;
            }
        }
        i = j;
    }
}

} // namespace NsEmbeddingDenseGrad

#endif // __EMBEDDING_DENSE_GRAD_DEFAULT_H__
