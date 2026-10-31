/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software under CANN Open Software License Agreement Version 2.0.
 */
#ifndef UNION_SPARSE_META_ARCH22_SIMD_H
#define UNION_SPARSE_META_ARCH22_SIMD_H
#include "kernel_operator.h"
#include "../union_sparse_meta_tiling_data.h"

namespace UnionSparseMetaArch22 {
using namespace AscendC;
// Candidate builds may override this for controlled same-interface A/B. The
// production default is the generic integer tree until dispatch is calibrated.
#ifndef UNION_SPARSE_META_SIMD_ALGORITHM
#define UNION_SPARSE_META_SIMD_ALGORITHM 0
#endif
constexpr int32_t kMetaWindow = 128;
constexpr int32_t kMetaStride = 136;
constexpr int32_t kMaxRows = 32;

class UnionSparseMeta {
public:
    __aicore__ inline void Init(GM_ADDR sparseIdx, GM_ADDR sparseCount, GM_ADDR cuQ, GM_ADDR cuKv,
        GM_ADDR usedQ, GM_ADDR usedKv, GM_ADDR unionIdx, GM_ADDR unionCount, GM_ADDR exactMask,
        GM_ADDR workspace, const UnionSparseMetaTilingData& t)
    {
        (void)workspace;
        input_.SetGlobalBuffer((__gm__ int32_t*)sparseIdx);
        counts_.SetGlobalBuffer((__gm__ int32_t*)sparseCount);
        cuQ_.SetGlobalBuffer((__gm__ int32_t*)cuQ);
        cuKv_.SetGlobalBuffer((__gm__ int32_t*)cuKv);
        usedQ_.SetGlobalBuffer((__gm__ int32_t*)usedQ);
        usedKv_.SetGlobalBuffer((__gm__ int32_t*)usedKv);
        indices_.SetGlobalBuffer((__gm__ int32_t*)unionIdx);
        outCounts_.SetGlobalBuffer((__gm__ int32_t*)unionCount);
        mask_.SetGlobalBuffer((__gm__ int32_t*)exactMask);
        batch_ = t.batchSize; totalQ_ = t.totalQ; topK_ = t.topK;
        groups_ = t.numGroups; capacity_ = t.unionCapacity;
        width_ = t.unionSize; by_ = t.blockY;
        usedCore_ = t.usedCoreNum; workPerCore_ = t.workPerCore; workTail_ = t.workTail;
        hasQ_ = t.hasSeqUsedQ != 0; hasKv_ = t.hasSeqUsedKv != 0;
        window_ = t.simdInputWindow; tile_ = t.simdTileBlocks;
        algorithmBytes_ = t.simdAlgorithmBytes;
        pipe_.InitBuffer(metaBuf_, 4 * kMetaStride * sizeof(int32_t));
        pipe_.InitBuffer(inputBuf_, kMaxRows * window_ * sizeof(int32_t));
        pipe_.InitBuffer(countBuf_, kMaxRows * sizeof(int32_t));
        pipe_.InitBuffer(pairBuf_, 2 * tile_ * 2 * sizeof(int32_t));
        pipe_.InitBuffer(outputBuf_, 2 * tile_ * by_ * sizeof(int32_t));
        pipe_.InitBuffer(algorithmBuf_, algorithmBytes_ > 0 ? algorithmBytes_ : 32);
        meta_ = metaBuf_.Get<int32_t>();
        rowData_ = inputBuf_.Get<int32_t>();
        cnt_ = countBuf_.Get<int32_t>();
        metaStart_ = -1; request_ = 0; requestGroup_ = 0;
        pending_[0] = false; pending_[1] = false;
    }

    __aicore__ inline void Process()
    {
        const int64_t block = GetBlockIdx();
        if (block >= usedCore_ || groups_ == 0) return;
        const int64_t first = block * workPerCore_ + (block < workTail_ ? block : workTail_);
        const int64_t n = workPerCore_ + (block < workTail_ ? 1 : 0);
        for (int64_t flat = first; flat < first + n; ++flat) {
            head_ = flat / groups_;
            if (!Locate(flat % groups_)) continue;
            outputBase_ = flat * capacity_;
            Merge();
        }
        WaitSlot(0); WaitSlot(1);
        SetMaskNorm(); ResetMask();
    }

private:
    template<HardEvent E> __aicore__ inline void Fence()
    { SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }

    __aicore__ inline void Read(LocalTensor<int32_t> dst, GlobalTensor<int32_t> src, uint32_t n)
    {
        // All UB destinations are 32-byte aligned. GM addresses need only element alignment.
        Fence<HardEvent::S_MTE2>();
        DataCopyPad(dst, src, DataCopyExtParams{1, n * 4U, 0, 0, 0},
            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Fence<HardEvent::MTE2_S>();
    }
    __aicore__ inline void Write(GlobalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t n)
    { if (n) DataCopyPad(dst, src, DataCopyExtParams{1, n * 4U, 0, 0, 0}); }

    __aicore__ inline void WaitSlot(int32_t slot)
    {
        if (!pending_[slot]) return;
        const event_t event = slot == 0 ? EVENT_ID1 : EVENT_ID2;
        WaitFlag<HardEvent::MTE3_S>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
        pending_[slot] = false;
    }
    __aicore__ inline void BeginTile()
    {
        WaitSlot(slot_);
        auto pairs = pairBuf_.Get<int32_t>();
        pairIdx_ = pairs[slot_ * tile_ * 2];
        pairMask_ = pairs[slot_ * tile_ * 2 + tile_].ReinterpretCast<uint32_t>();
        out_ = outputBuf_.Get<uint32_t>()[slot_ * tile_ * by_];
    }
    __aicore__ inline void LoadMeta(int64_t request)
    {
        const int64_t start = (request / kMetaWindow) * kMetaWindow;
        if (start == metaStart_) return;
        const int32_t n = batch_ - start < kMetaWindow ? batch_ - start : kMetaWindow;
        Read(meta_, cuQ_[start], n + 1);
        Read(meta_[kMetaStride], cuKv_[start], n + 1);
        if (hasQ_) Read(meta_[kMetaStride * 2], usedQ_[start], n);
        if (hasKv_) Read(meta_[kMetaStride * 3], usedKv_[start], n);
        metaStart_ = start;
    }
    __aicore__ inline bool Locate(int64_t target)
    {
        if (target < requestGroup_) { request_ = 0; requestGroup_ = 0; }
        while (request_ < batch_) {
            LoadMeta(request_);
            const int32_t r = request_ - metaStart_;
            const int64_t qBase = meta_.GetValue(r);
            qLen_ = hasQ_ ? meta_.GetValue(2 * kMetaStride + r) :
                int64_t(meta_.GetValue(r + 1)) - qBase;
            kvLen_ = hasKv_ ? meta_.GetValue(3 * kMetaStride + r) :
                int64_t(meta_.GetValue(kMetaStride + r + 1)) - meta_.GetValue(kMetaStride + r);
            const int64_t n = (qLen_ + width_ - 1) / width_;
            if (target < requestGroup_ + n) {
                q0_ = (target - requestGroup_) * width_;
                rows_ = qLen_ - q0_ < width_ ? qLen_ - q0_ : width_;
                qStart_ = qBase + q0_;
                logicalBlocks_ = (kvLen_ + by_ - 1) / by_;
                causal_ = kvLen_ - qLen_ + q0_;
                return true;
            }
            requestGroup_ += n; ++request_;
        }
        return false;
    }
    __aicore__ inline void Next(int32_t row)
    {
        live_[row] = false;
        while (pos_[row] < limit_[row]) {
            const int32_t s = pos_[row] % window_;
            if (s == 0) {
                const int32_t remain = limit_[row] - pos_[row];
                const int32_t n = remain < window_ ? remain : window_;
                Read(rowData_[row * window_],
                    input_[(head_ * totalQ_ + qStart_ + row) * topK_ + pos_[row]], n);
            }
            const int32_t value = rowData_.GetValue(row * window_ + s);
            ++pos_[row];
            if (value >= 0 && int64_t(value) < logicalBlocks_) {
                value_[row] = value; live_[row] = true; return;
            }
        }
    }
    __aicore__ inline int32_t Winner(int32_t a, int32_t b)
    {
        if (a < 0) return b;
        if (b < 0) return a;
        return value_[a] <= value_[b] ? a : b;
    }
    __aicore__ inline void Update(int32_t row)
    {
        int32_t node = width_ + row;
        tree_[node] = live_[row] ? row : -1;
        for (node >>= 1; node; node >>= 1)
            tree_[node] = Winner(tree_[node * 2], tree_[node * 2 + 1]);
    }
    __aicore__ inline void Flush(int32_t n, bool padding = false)
    {
        if (padding) {
            Fence<HardEvent::S_V>();
            Duplicate(pairIdx_, int32_t(-1), uint32_t(n));
            Duplicate(out_, uint32_t(0), uint32_t(n * by_));
        } else {
            bool boundary = false;
            for (int32_t i = 0; i < n; ++i) {
                const int64_t p = int64_t(pairIdx_.GetValue(i)) * by_;
                if (p >= causal_ + rows_ || p >= kvLen_) pairMask_.SetValue(i, 0U);
                else if (p + by_ - 1 > causal_ || p + by_ - 1 >= kvLen_) boundary = true;
            }
            const int32_t aligned = (n + 7) / 8 * 8;
            for (int32_t i = n; i < aligned; ++i) pairMask_.SetValue(i, 0U);
            Fence<HardEvent::S_V>();
            if (by_ == 8 || by_ == 16) {
                const int32_t parts = by_ / 8;
                for (int32_t part = 0; part < parts; ++part)
                    Brcb(out_[part * 8], pairMask_, uint8_t(aligned / 8),
                        BrcbRepeatParams{uint16_t(parts), uint16_t(parts * 8)});
            } else {
                for (int32_t i = 0; i < n; ++i)
                    Duplicate(out_[i * by_], pairMask_.GetValue(i), uint32_t(by_));
            }
            if (boundary) {
                Fence<HardEvent::V_S>();
                for (int32_t i = 0; i < n; ++i) {
                    const int64_t p = int64_t(pairIdx_.GetValue(i)) * by_;
                    if (p + by_ - 1 <= causal_ && p + by_ - 1 < kvLen_) continue;
                    if (p >= causal_ + rows_ || p >= kvLen_) continue;
                    const uint32_t membership = pairMask_.GetValue(i);
                    for (int32_t t = 0; t < by_; ++t) {
                        const int64_t shift = p + t - causal_;
                        const uint32_t value = p + t >= kvLen_ || shift >= rows_ ? 0U :
                            (shift <= 0 ? membership : membership & (0xffffffffU << uint32_t(shift)));
                        out_.SetValue(i * by_ + t, value);
                    }
                }
            }
        }
        Fence<HardEvent::S_MTE3>();
        Fence<HardEvent::V_MTE3>();
        Write(indices_[outputBase_ + rank_], pairIdx_, n);
        Write(mask_[(outputBase_ + rank_) * by_], out_.ReinterpretCast<int32_t>(), n * by_);
        const event_t event = slot_ == 0 ? EVENT_ID1 : EVENT_ID2;
        SetFlag<HardEvent::MTE3_S>(event);
        SetFlag<HardEvent::MTE3_V>(event);
        pending_[slot_] = true;
        rank_ += n; buffered_ = 0; slot_ ^= 1;
        BeginTile();
    }
    __aicore__ inline void Emit(int32_t id, uint32_t membership)
    {
        pairIdx_.SetValue(buffered_, id); pairMask_.SetValue(buffered_, membership);
        ++buffered_;
        if (buffered_ == tile_) Flush(buffered_);
    }
    __aicore__ inline void Tree()
    {
        for (int32_t r = 0; r < width_; ++r) tree_[width_ + r] = live_[r] ? r : -1;
        for (int32_t p = width_ - 1; p > 0; --p) tree_[p] = Winner(tree_[2*p], tree_[2*p+1]);
        while (tree_[1] >= 0) {
            const int32_t id = value_[tree_[1]];
            uint32_t bits = 0;
            while (tree_[1] >= 0 && value_[tree_[1]] == id) {
                const int32_t r = tree_[1]; bits |= 1U << uint32_t(r);
                do { Next(r); } while (live_[r] && value_[r] == id);
                Update(r);
            }
            Emit(id, bits);
        }
    }
    __aicore__ inline void Table()
    {
        auto table = algorithmBuf_.Get<uint32_t>();
        Duplicate(table, uint32_t(0), uint32_t(logicalBlocks_)); Fence<HardEvent::V_S>();
        for (int32_t r = 0; r < rows_; ++r) {
            while (live_[r]) {
                const int32_t id = value_[r];
                table.SetValue(id, table.GetValue(id) | (1U << uint32_t(r)));
                do { Next(r); } while (live_[r] && value_[r] == id);
            }
        }
        // Integer membership is never interpreted numerically as FP32.
        for (int32_t id = 0; id < logicalBlocks_; ++id) {
            const uint32_t bits = table.GetValue(id);
            if (bits != 0) Emit(id, bits);
        }
    }
    __aicore__ inline void VectorMerge()
    {
        const int32_t runLength = (topK_ + 31) / 32 * 32;
        const int32_t total = width_ * runLength;
        auto src = algorithmBuf_.Get<float>();
        auto dst = src[total * 2];
        auto words = src.ReinterpretCast<uint32_t>();
        for (int32_t r = 0; r < width_; ++r) {
            int32_t j = 0;
            while (live_[r]) {
                const int32_t id = value_[r];
                // Legal int32 token lengths imply IDs <2^28 for supported blockY.
                // This subtraction encodes order into finite NORMAL float bits;
                // no integer-to-float numeric conversion or NaN/subnormal key.
                words.SetValue((r * runLength + j) * 2, 0x7effffffU - uint32_t(id));
                words.SetValue((r * runLength + j) * 2 + 1, 1U << uint32_t(r));
                ++j; do { Next(r); } while (live_[r] && value_[r] == id);
            }
            for (; j < runLength; ++j) {
                words.SetValue((r * runLength + j) * 2, 0U);
                words.SetValue((r * runLength + j) * 2 + 1, 0U);
            }
        }
        Fence<HardEvent::S_V>();
        int32_t runs = width_, run = runLength;
        while (runs > 1) {
            const int32_t nextRuns = (runs + 3) / 4;
            for (int32_t p = 0; p < nextRuns; ++p) {
                const int32_t n = runs - p * 4 < 4 ? runs - p * 4 : 4;
                uint16_t lens[4] = {}; for (int32_t s = 0; s < n; ++s) lens[s] = run;
                auto first = src[p * 4 * run * 2];
                MrgSortSrcList<float> list(first, src[(p*4+(n>1?1:0))*run*2],
                    src[(p*4+(n>2?2:0))*run*2], src[(p*4+(n>3?3:0))*run*2]);
                MrgSort(dst[p*4*run*2], list, MrgSort4Info(lens, false, uint16_t((1U<<n)-1), 1));
            }
            PipeBarrier<PIPE_V>(); auto tmp = src; src = dst; dst = tmp;
            runs = nextRuns; run *= 4;
        }
        Fence<HardEvent::V_S>(); words = src.ReinterpretCast<uint32_t>();
        int32_t at = 0;
        while (at < total && words.GetValue(at*2) != 0) {
            const uint32_t key = words.GetValue(at*2); uint32_t bits = 0;
            do { bits |= words.GetValue(at*2+1); ++at; }
            while (at < total && words.GetValue(at*2) == key);
            Emit(int32_t(0x7effffffU - key), bits);
        }
    }
    __aicore__ inline void Merge()
    {
        rank_ = 0; buffered_ = 0; slot_ = 0; BeginTile();
        Read(cnt_, counts_[head_ * totalQ_ + qStart_], rows_);
        int32_t active = 0, single = -1; int64_t entries = 0;
        for (int32_t r = 0; r < width_; ++r) {
            pos_[r] = 0; limit_[r] = r < rows_ ? cnt_.GetValue(r) : 0;
            if (limit_[r] < 0) limit_[r] = 0;
            if (limit_[r] > topK_) limit_[r] = topK_;
            entries += limit_[r]; Next(r);
            if (live_[r]) { ++active; single = r; }
        }
        if (active == 1) {
            while (live_[single]) {
                const int32_t id = value_[single]; Emit(id, 1U << uint32_t(single));
                do { Next(single); } while (live_[single] && value_[single] == id);
            }
        } else if (active > 1) {
            const int64_t proposals = width_ * ((topK_ + 31) / 32 * 32);
            if (UNION_SPARSE_META_SIMD_ALGORITHM == 1 && logicalBlocks_ * 4 <= algorithmBytes_)
                Table();
            else if (UNION_SPARSE_META_SIMD_ALGORITHM == 2 && proposals * 16 <= algorithmBytes_ &&
                proposals < 65536) VectorMerge();
            else Tree();
        }
        if (buffered_) Flush(buffered_);
        const int64_t count = rank_;
        while (rank_ < capacity_) {
            const int32_t n = capacity_ - rank_ < tile_ ? capacity_ - rank_ : tile_;
            Flush(n, true);
        }
        WaitSlot(0); WaitSlot(1);
        cnt_.SetValue(0, int32_t(count)); Fence<HardEvent::S_MTE3>();
        Write(outCounts_[outputBase_ / capacity_], cnt_, 1);
        Fence<HardEvent::MTE3_MTE2>(); Fence<HardEvent::MTE3_S>();
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> metaBuf_, inputBuf_, countBuf_, pairBuf_, outputBuf_, algorithmBuf_;
    GlobalTensor<int32_t> input_, counts_, cuQ_, cuKv_, usedQ_, usedKv_, indices_, outCounts_, mask_;
    LocalTensor<int32_t> meta_, rowData_, cnt_, pairIdx_;
    LocalTensor<uint32_t> pairMask_, out_;
    int64_t batch_, totalQ_, topK_, groups_, capacity_, width_, by_, usedCore_, workPerCore_, workTail_;
    int64_t head_, qStart_, q0_, qLen_, kvLen_, logicalBlocks_, causal_, outputBase_, rank_;
    int64_t metaStart_, request_, requestGroup_, algorithmBytes_;
    int32_t rows_, window_, tile_, buffered_, slot_;
    bool hasQ_, hasKv_, pending_[2];
    int32_t pos_[kMaxRows], limit_[kMaxRows], value_[kMaxRows], tree_[2*kMaxRows];
    bool live_[kMaxRows];
};
} // namespace UnionSparseMetaArch22
#endif