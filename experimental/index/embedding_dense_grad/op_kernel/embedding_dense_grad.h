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
 * \file embedding_dense_grad.h
 * \brief EmbeddingDenseGrad ascend310p kernel（第一阶段：原子加路径，正确性优先）
 *
 * 输入 grad 行与升序 sort_indices 同序，同索引段在 grad 上连续：
 * 段内 UB Add 累加，段切换/核尾 SetAtomicAdd<float>+DataCopy 写 out[idx*D]。
 * D%8==0 走 32B 对齐主路径；非对齐 D 单核标量 fallback。
 * SCALE：段计数原子加到 counts workspace，SyncAll 后按 numWeights 均分核 Muls(1/count)。
 */

#ifndef __EMBEDDING_DENSE_GRAD_H__
#define __EMBEDDING_DENSE_GRAD_H__

#include "kernel_operator.h"
#include "embedding_dense_grad_tiling_data.h"

namespace NsEmbeddingDenseGrad {
using namespace AscendC;

constexpr int64_t EDG_INVALID_IDX = -0x7FFFFFFF;
constexpr uint64_t EDG_BLOCK_FP32 = 8;       // 32B / sizeof(float)
constexpr uint64_t EDG_FLUSH_LIMIT = 256;    // 段内累加上限，兼顾长段写回次数与精度漂移
constexpr uint64_t EDG_D64_ACC_NUM = 4;      // D=64 hot path: break long dependency chain
constexpr uint64_t EDG_CNT_CHUNK = 2048;

template <bool SCALE, bool UNIQUE>
class EmbeddingDenseGradKernel {
public:
    __aicore__ inline EmbeddingDenseGradKernel() {}

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR sortIndices, GM_ADDR out, GM_ADDR usrWs,
                                const EmbeddingDenseGradTilingData* t)
    {
        t_ = t;
        blockIdx_ = static_cast<uint64_t>(GetBlockIdx());
        dim_ = t_->embeddingDim;
        if (blockIdx_ < t_->formerRowRepTime) {
            rowCnt_ = t_->formerRowNum;
            rowStart_ = blockIdx_ * t_->formerRowNum;
        } else {
            rowCnt_ = t_->tailRowNum;
            rowStart_ = t_->formerRowRepTime * t_->formerRowNum + (blockIdx_ - t_->formerRowRepTime) * t_->tailRowNum;
        }
        chunkCnt_ = t_->formerDimRepTime + (t_->tailEmbeddingDim > 0 ? 1 : 0);

        gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad));
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sortIndices));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out));
        if constexpr (SCALE) {
            cntGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(usrWs));
            // 同步区紧跟 counts 之后（host tiling: [counts][sync usedCoreNum*32B]）
            syncGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(usrWs + t_->countWsLen),
                                    t_->usedCoreNum * EDG_BLOCK_FP32);
        }

        pipe_.InitBuffer(idxBuf_, (t_->idxPerLoop + 2 * EDG_BLOCK_FP32) * sizeof(int32_t));
        pipe_.InitBuffer(rowBuf_, t_->rowsPerLoop * t_->formerEmbeddingDim * sizeof(float));
        pipe_.InitBuffer(accBuf_, t_->formerEmbeddingDim * sizeof(float));
        pipe_.InitBuffer(acc4Buf_, EDG_D64_ACC_NUM * 64 * sizeof(float));
        if constexpr (SCALE) {
            pipe_.InitBuffer(cntBuf_, EDG_CNT_CHUNK * sizeof(float));
            pipe_.InitBuffer(zeroBuf_, EDG_CNT_CHUNK * sizeof(float));
            pipe_.InitBuffer(syncBuf_, t_->usedCoreNum * EDG_BLOCK_FP32 * sizeof(int32_t));
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (SCALE) {
            ClearCounts();
            SoftSync();
        }
        if (t_->tailDim == 0) {
            AlignedAccumulate();
        } else {
            ScalarAccumulate();
        }
        if constexpr (SCALE) {
            SoftSync();
            ScalePhase();
        }
    }

private:
    // ------------------ 对齐主路径：D%8==0，多核 ------------------
    __aicore__ inline void AlignedAccumulate()
    {
        if (rowCnt_ == 0) {
            return;
        }
        LocalTensor<int32_t> idxLocal = idxBuf_.Get<int32_t>();
        LocalTensor<float> row = rowBuf_.Get<float>();
        LocalTensor<float> acc = accBuf_.Get<float>();
        for (uint64_t c = 0; c < chunkCnt_; ++c) {
            const uint64_t cOff = c * t_->formerEmbeddingDim;
            const uint64_t w = (c == t_->formerDimRepTime) ? t_->tailEmbeddingDim : t_->formerEmbeddingDim;
            int64_t curIdx = EDG_INVALID_IDX;
            uint64_t segCnt = 0;
            uint64_t accRows = 0;
            Duplicate(acc, 0.0f, w);
            PipeBarrier<PIPE_ALL>();
            uint64_t done = 0;
            while (done < rowCnt_) {
                uint64_t n = rowCnt_ - done;
                if (n > t_->idxPerLoop) {
                    n = t_->idxPerLoop;
                }
                if (n > t_->rowsPerLoop) {
                    n = t_->rowsPerLoop;
                }
                const uint64_t blkStart = rowStart_ + done;
                const uint64_t base = blkStart / EDG_BLOCK_FP32 * EDG_BLOCK_FP32;
                const uint64_t lead = blkStart - base;
                const uint64_t copyLen = (lead + n + EDG_BLOCK_FP32 - 1) / EDG_BLOCK_FP32 * EDG_BLOCK_FP32;
                const bool contiguousChunk = (w == dim_);
                DataCopy(idxLocal, idxGm_[base], copyLen);
                if (contiguousChunk) {
                    DataCopy(row, gradGm_[blkStart * dim_ + cOff], n * w);
                }
                PipeBarrier<PIPE_ALL>();
                bool rowDirty = false;
                if constexpr (UNIQUE) {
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
                                continue;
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
                } else if (contiguousChunk && !SCALE) {
                    // P4 (cluster-A short-seg): scalar-bound fast path. Each equal-id run is
                    // one whole out row -> tree-reduce in UB then atomic-add straight to
                    // out[id*dim]. Atomic mode is set ONCE per block (saving 2 scalar config
                    // ops per segment vs toggling each write); the only GM writes in this loop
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
                        // hybrid run-end detect: short runs (the cluster-A common case)
                        // use a cheap linear probe (fewer scalar ops than binary mid-math);
                        // if the run is longer than the probe window, binary-search the rest
                        // so long-run cases (e.g. aligned guards) stay O(log L).
                        uint64_t j = i + 1;
                        const uint64_t probeEnd = (i + 8 < n) ? (i + 8) : n;
                        while (j < probeEnd && static_cast<int64_t>(idxLocal.GetValue(lead + j)) == id) {
                            ++j;
                        }
                        if (j == probeEnd && j < n &&
                            static_cast<int64_t>(idxLocal.GetValue(lead + j)) == id) {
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
                } else {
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
                if (rowDirty) {
                    PipeBarrier<PIPE_ALL>();
                }
                done += n;
            }
            FlushSegment(acc, curIdx, segCnt, accRows, cOff, w);
        }
    }

    // Pairwise in-place tree reduction of `runLen` contiguous rows starting at
    // row[startRow*w]; the summed [w] vector ends up at row[startRow*w .. +w).
    // All VEC ops on the row buffer are in-pipe ordered, no barrier needed between folds.
    __aicore__ inline void TreeReduceRun(LocalTensor<float>& row, uint64_t startRow, uint64_t runLen, uint64_t w)
    {
        const uint64_t a = startRow * w;
        uint64_t L = runLen;
        while (L > 1) {
            const uint64_t h = L >> 1;
            Add(row[a], row[a], row[a + h * w], h * w);
            if (L & 1) {
                Add(row[a], row[a], row[a + (L - 1) * w], w);
            }
            PipeBarrier<PIPE_ALL>();  // next level's src1 reads this level's just-written region
            L = h;
        }
    }

    // P3: like TreeReduceRun but the LAST fold's V->MTE3 ordering is left to a
    // SetFlag/WaitFlag<HardEvent::V_MTE3> issued by the caller's atomic copy,
    // not a full PIPE_ALL. Inter-fold reads still need ordering (level N+1 reads
    // level N's write) so keep PIPE_ALL between non-final folds only.
    __aicore__ inline void TreeReduceRunLight(LocalTensor<float>& row, uint64_t startRow, uint64_t runLen, uint64_t w)
    {
        const uint64_t a = startRow * w;
        uint64_t L = runLen;
        while (L > 1) {
            const uint64_t h = L >> 1;
            Add(row[a], row[a], row[a + h * w], h * w);
            if (L & 1) {
                Add(row[a], row[a], row[a + (L - 1) * w], w);
            }
            const uint64_t nextL = h;
            if (nextL > 1) {
                PipeBarrier<PIPE_ALL>();  // intermediate level: next fold reads this write
            }
            L = nextL;
        }
    }

    // P4: atomic-add a reduced row to out[id*dim] WITHOUT toggling atomic mode
    // (caller sets SetAtomicAdd once per block, SetAtomicNone after the loop).
    // V->MTE3 ordering via a lightweight V_MTE3 flag when the row was VEC-folded.
    __aicore__ inline void AtomicCopyRowNoToggle(LocalTensor<float>& row, uint64_t rowOff, int64_t idx, uint64_t w,
                                                 bool reduced)
    {
        if (reduced) {
            const event_t e = static_cast<event_t>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(e);
            WaitFlag<HardEvent::V_MTE3>(e);
        }
        DataCopy(outGm_[static_cast<uint64_t>(idx) * dim_], row[rowOff], w);
    }

    __aicore__ inline void ClearD64Acc4(LocalTensor<float>& acc4)
    {
        Duplicate(acc4, 0.0f, EDG_D64_ACC_NUM * 64);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void FlushD64Acc4(LocalTensor<float>& acc4, LocalTensor<float>& acc, int64_t idx,
                                        uint64_t segCnt, uint64_t accRows)
    {
        if (idx == EDG_INVALID_IDX || segCnt == 0 || accRows == 0) {
            return;
        }
        Duplicate(acc, 0.0f, 64);
        PipeBarrier<PIPE_ALL>();
        for (uint64_t lane = 0; lane < EDG_D64_ACC_NUM; ++lane) {
            Add(acc, acc, acc4[lane * 64], 64);
        }
        AtomicAddOutput(acc, idx, 0, 64);
        ClearD64Acc4(acc4);
    }

    __aicore__ inline void AtomicAddOutput(LocalTensor<float>& acc, int64_t idx, uint64_t cOff, uint64_t w)
    {
        SetAtomicAdd<float>();
        DataCopy(outGm_[static_cast<uint64_t>(idx) * dim_ + cOff], acc, w);
        SetAtomicNone();
        PipeBarrier<PIPE_ALL>();
    }

    // P0-1: direct atomic writeback of one grad row (length-1 segment), skipping the
    // accumulator and the per-row PIPE_ALL barrier. Only valid when w == dim_ (contiguous
    // single chunk, cOff == 0). Atomic keeps cross-core segment-split correctness; the
    // block-end PIPE_ALL barrier protects the row UB from WAR on reload.
    __aicore__ inline void AtomicAddRowDirect(LocalTensor<float>& row, uint64_t rowOff, int64_t idx, uint64_t w)
    {
        SetAtomicAdd<float>();
        DataCopy(outGm_[static_cast<uint64_t>(idx) * dim_], row[rowOff], w);
        SetAtomicNone();
    }

    // P1: atomic-add a contiguous block of grad rows to the contiguous out region
    // out[startId .. startId+count/w). Used for runs of contiguous unique ids.
    __aicore__ inline void AtomicAddChunk(LocalTensor<float>& row, uint64_t rowOff, int64_t startId, uint64_t count)
    {
        SetAtomicAdd<float>();
        DataCopy(outGm_[static_cast<uint64_t>(startId) * dim_], row[rowOff], count);
        SetAtomicNone();
    }

    __aicore__ inline void FlushSegment(LocalTensor<float>& acc, int64_t idx, uint64_t segCnt, uint64_t accRows,
                                        uint64_t cOff, uint64_t w)
    {
        if (idx == EDG_INVALID_IDX || segCnt == 0) {
            return;
        }
        if (accRows > 0) {
            if constexpr (SCALE) {
                if (segCnt > 1) {
                    Muls(acc, acc, 1.0f / static_cast<float>(static_cast<int64_t>(segCnt)), w);
                    PipeBarrier<PIPE_ALL>();
                }
            }
            AtomicAddOutput(acc, idx, cOff, w);
            Duplicate(acc, 0.0f, w);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // ------------------ 非对齐 D fallback：单核标量（可粗糙但正确） ------------------
    __aicore__ inline void ScalarAccumulate()
    {
        if (blockIdx_ != 0 || rowCnt_ == 0) {
            return;
        }
        LocalTensor<float> acc = accBuf_.Get<float>();
        for (uint64_t c = 0; c < chunkCnt_; ++c) {
            const uint64_t cOff = c * t_->formerEmbeddingDim;
            const uint64_t w = (c == t_->formerDimRepTime) ? t_->tailEmbeddingDim : t_->formerEmbeddingDim;
            int64_t curIdx = EDG_INVALID_IDX;
            uint64_t segCnt = 0;
            Duplicate(acc, 0.0f, w);
            PipeBarrier<PIPE_ALL>();
            for (uint64_t r = 0; r < rowCnt_; ++r) {
                const int64_t id = static_cast<int64_t>(idxGm_.GetValue(r));
                if (id == t_->paddingIdx) {
                    continue;
                }
                if (id != curIdx) {
                    ScalarFlushSegment(acc, curIdx, segCnt, cOff, w);
                    curIdx = id;
                    segCnt = 0;
                }
                for (uint64_t j = 0; j < w; ++j) {
                    acc.SetValue(j, acc.GetValue(j) + gradGm_.GetValue(r * dim_ + cOff + j));
                }
                ++segCnt;
            }
            ScalarFlushSegment(acc, curIdx, segCnt, cOff, w);
        }
    }

    __aicore__ inline void ScalarFlushSegment(LocalTensor<float>& acc, int64_t idx, uint64_t segCnt,
                                              uint64_t cOff, uint64_t w)
    {
        if (idx == EDG_INVALID_IDX || segCnt == 0) {
            return;
        }
        const uint64_t outOff = static_cast<uint64_t>(idx) * dim_ + cOff;
        float scale = 1.0f;
        if constexpr (SCALE) {
            if (segCnt > 1) {
                scale = 1.0f / static_cast<float>(static_cast<int64_t>(segCnt));
            }
        }
        for (uint64_t j = 0; j < w; ++j) {
            outGm_.SetValue(outOff + j, outGm_.GetValue(outOff + j) + acc.GetValue(j) * scale);
            acc.SetValue(j, 0.0f);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // ------------------ SCALE：跨核软同步（310P 无硬件 SyncAll，用 GM workspace 软同步） ------------------
    __aicore__ inline void SoftSync()
    {
        LocalTensor<int32_t> syncUb = syncBuf_.Get<int32_t>();
        SyncAll<false>(syncGm_, syncUb, static_cast<int>(t_->usedCoreNum));
    }

    // ------------------ SCALE：counts 清零 + 第二阶段 Muls(1/count) ------------------
    __aicore__ inline void ClearCounts()
    {
        const uint64_t total = t_->countWsLen / sizeof(float); // 8 的整数倍
        const uint64_t blocks = total / EDG_BLOCK_FP32;
        const uint64_t per = (blocks + t_->usedCoreNum - 1) / t_->usedCoreNum;
        uint64_t b0 = blockIdx_ * per;
        uint64_t b1 = (b0 + per < blocks) ? (b0 + per) : blocks;
        if (b0 >= b1) {
            return;
        }
        LocalTensor<float> zero = zeroBuf_.Get<float>();
        Duplicate(zero, 0.0f, EDG_CNT_CHUNK);
        PipeBarrier<PIPE_ALL>();
        uint64_t e0 = b0 * EDG_BLOCK_FP32;
        const uint64_t e1 = b1 * EDG_BLOCK_FP32;
        while (e0 < e1) {
            uint64_t n = e1 - e0;
            if (n > EDG_CNT_CHUNK) {
                n = EDG_CNT_CHUNK;
            }
            DataCopy(cntGm_[e0], zero, n);
            e0 += n;
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ScalePhase()
    {
        const uint64_t w0 = blockIdx_ * t_->scaleWeightPerCore;
        uint64_t w1 = w0 + t_->scaleWeightPerCore;
        if (w1 > t_->numWeights) {
            w1 = t_->numWeights;
        }
        if (w0 >= w1) {
            return;
        }
        LocalTensor<float> cnt = cntBuf_.Get<float>();
        LocalTensor<float> row = rowBuf_.Get<float>();
        uint64_t base = w0;
        while (base < w1) {
            uint64_t n = w1 - base;
            if (n > EDG_CNT_CHUNK) {
                n = EDG_CNT_CHUNK;
            }
            const uint64_t copyLen = (n + EDG_BLOCK_FP32 - 1) / EDG_BLOCK_FP32 * EDG_BLOCK_FP32;
            DataCopy(cnt, cntGm_[base], copyLen); // base 8 对齐（scaleWeightPerCore 为 8 倍数）
            PipeBarrier<PIPE_ALL>();
            for (uint64_t i = 0; i < n; ++i) {
                const float c = cnt.GetValue(i);
                if (c <= 1.0f) {
                    continue;
                }
                const float recip = 1.0f / c;
                const uint64_t wRow = base + i;
                if (t_->tailDim == 0) {
                    for (uint64_t ck = 0; ck < chunkCnt_; ++ck) {
                        const uint64_t cOff = ck * t_->formerEmbeddingDim;
                        const uint64_t w = (ck == t_->formerDimRepTime) ? t_->tailEmbeddingDim : t_->formerEmbeddingDim;
                        DataCopy(row, outGm_[wRow * dim_ + cOff], w);
                        PipeBarrier<PIPE_ALL>();
                        Muls(row, row, recip, w);
                        PipeBarrier<PIPE_ALL>();
                        DataCopy(outGm_[wRow * dim_ + cOff], row, w);
                        PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    for (uint64_t j = 0; j < dim_; ++j) {
                        outGm_.SetValue(wRow * dim_ + j, outGm_.GetValue(wRow * dim_ + j) * recip);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
            base += n;
        }
    }

    TPipe pipe_;
    GlobalTensor<float> gradGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<float> outGm_;
    GlobalTensor<float> cntGm_;
    GlobalTensor<int32_t> syncGm_;
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> rowBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> acc4Buf_;
    TBuf<TPosition::VECCALC> cntBuf_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> syncBuf_;
    const EmbeddingDenseGradTilingData* t_ = nullptr;
    uint64_t blockIdx_ = 0;
    uint64_t rowStart_ = 0;
    uint64_t rowCnt_ = 0;
    uint64_t dim_ = 0;
    uint64_t chunkCnt_ = 0;
};
} // namespace NsEmbeddingDenseGrad

#endif // __EMBEDDING_DENSE_GRAD_H__
