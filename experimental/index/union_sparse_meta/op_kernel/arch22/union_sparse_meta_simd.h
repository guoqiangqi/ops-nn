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
// production dispatch uses a bounded integer table and an exact tree fallback.
#ifndef UNION_SPARSE_META_SIMD_ALGORITHM
#define UNION_SPARSE_META_SIMD_ALGORITHM 15
#endif
#ifndef UNION_SPARSE_META_SIMD_BRCB128
#define UNION_SPARSE_META_SIMD_BRCB128 1
#endif
#ifndef UNION_SPARSE_META_SIMD_CAUSAL_RANGE
#define UNION_SPARSE_META_SIMD_CAUSAL_RANGE 1
#endif
#ifndef UNION_SPARSE_META_SIMD_REUSE_PADDING
#define UNION_SPARSE_META_SIMD_REUSE_PADDING 1
#endif
#ifndef UNION_SPARSE_META_SIMD_BULK_PROPOSAL_ZERO
#define UNION_SPARSE_META_SIMD_BULK_PROPOSAL_ZERO 1
#endif
#ifndef UNION_SPARSE_META_SIMD_STRIDED_B1
#define UNION_SPARSE_META_SIMD_STRIDED_B1 1
#endif
#ifndef UNION_SPARSE_META_SIMD_TABLE_FAST
#define UNION_SPARSE_META_SIMD_TABLE_FAST 1
#endif
#ifndef UNION_SPARSE_META_SIMD_TABLE_UNROLL
#define UNION_SPARSE_META_SIMD_TABLE_UNROLL 2
#endif
#ifndef UNION_SPARSE_META_SIMD_VECTOR_PATH
#define UNION_SPARSE_META_SIMD_VECTOR_PATH 3
#endif
constexpr int32_t kMetaWindow = 128;
constexpr int32_t kMetaStride = 136;
constexpr int32_t kMaxRows = 32;

template<int32_t GroupWidth = 0, int32_t VectorWidth = 0> class UnionSparseMeta {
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
        pipe_.InitBuffer(inputBuf_, InputRows() * window_ * sizeof(int32_t));
        pipe_.InitBuffer(countBuf_, kMaxRows * sizeof(int32_t));
        pipe_.InitBuffer(pairBuf_, 2 * tile_ * 2 * sizeof(int32_t));
        pipe_.InitBuffer(outputBuf_, 2 * tile_ * by_ * sizeof(int32_t));
        pipe_.InitBuffer(algorithmBuf_, algorithmBytes_ > 0 ? algorithmBytes_ : 32);
        meta_ = metaBuf_.Get<int32_t>();
        rowData_ = inputBuf_.Get<int32_t>();
        cnt_ = countBuf_.Get<int32_t>();
        metaStart_ = -1; request_ = 0; requestGroup_ = 0;
        pending_[0] = false; pending_[1] = false;
        paddingReady_[0] = false; paddingReady_[1] = false;
        if constexpr (VectorWidth > 0) {
            vectorOffsetsReady_ = false;
            vectorScratchOffset_ = -1;
        }
    }

    __aicore__ inline void Process()
    {
        const int64_t block = GetBlockIdx();
        if (block >= usedCore_ || groups_ == 0) return;
        // Real prefill has a large count gradient across its query sequence.
        // Interleave a single request without paying multi-request relocation;
        // retain contiguous intervals for the general packed-request path.
        const bool strided = UNION_SPARSE_META_SIMD_STRIDED_B1 && batch_ == 1 && groups_ >= usedCore_;
        const int64_t first = strided ? block :
            block * workPerCore_ + (block < workTail_ ? block : workTail_);
        const int64_t step = strided ? usedCore_ : 1;
        const int64_t n = workPerCore_ + (block < workTail_ ? 1 : 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t flat = first + i * step;
            head_ = flat / groups_;
            if (!Locate(flat % groups_)) continue;
            outputBase_ = flat * capacity_;
            Merge();
        }
        WaitSlot(0); WaitSlot(1);
        SetMaskNorm(); ResetMask();
    }

private:
    __aicore__ inline int64_t Width() const
    { return GroupWidth == 0 ? width_ : int64_t(GroupWidth); }
    __aicore__ inline int64_t InputRows() const
    { return VectorWidth == 0 ? kMaxRows : Width(); }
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
            const int64_t n = (qLen_ + Width() - 1) / Width();
            if (target < requestGroup_ + n) {
                q0_ = (target - requestGroup_) * Width();
                rows_ = qLen_ - q0_ < Width() ? qLen_ - q0_ : Width();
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
        if (residentInput_) {
            if (pos_[row] < limit_[row]) {
                value_[row] = resident_.GetValue(row * residentStride_ + pos_[row]++);
                live_[row] = true;
            }
            return;
        }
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
        int32_t node = Width() + row;
        tree_[node] = live_[row] ? row : -1;
        for (node >>= 1; node; node >>= 1)
            tree_[node] = Winner(tree_[node * 2], tree_[node * 2 + 1]);
    }
    __aicore__ inline int32_t CausalRank(int32_t n, bool zero)
    {
        int32_t low = 0, high = n;
        while (low < high) {
            const int32_t mid = (low + high) / 2;
            const int64_t p = int64_t(pairIdx_.GetValue(mid)) * by_;
            const bool before = zero ? p < causal_ + rows_ : p + by_ - 1 <= causal_;
            if (before) low = mid + 1; else high = mid;
        }
        return low;
    }
    __aicore__ inline void Flush(int32_t n, bool padding = false)
    {
        if (padding) {
            // A fully padded slot is immutable across subsequent padding DMA
            // reads, including the next group. Valid writes invalidate it.
            if (!UNION_SPARSE_META_SIMD_REUSE_PADDING || !paddingReady_[slot_]) {
                Fence<HardEvent::S_V>();
                Duplicate(pairIdx_, int32_t(-1), uint32_t(n));
                Duplicate(out_, uint32_t(0), uint32_t(n * by_));
                paddingReady_[slot_] = n == tile_;
            }
        } else {
            paddingReady_[slot_] = false;
            bool boundary = false;
            int32_t boundaryFirst = 0, boundaryEnd = n, zeroAligned = 0;
            if (UNION_SPARSE_META_SIMD_CAUSAL_RANGE) {
                // Sorted IDs delimit one full-keep prefix, <=31 transition
                // tokens and an all-zero suffix. No per-block scalar scan.
                boundaryFirst = CausalRank(n, false);
                boundaryEnd = CausalRank(n, true);
                boundary = boundaryFirst < boundaryEnd;
                zeroAligned = (boundaryEnd + 7) / 8 * 8;
                const int32_t end = zeroAligned < n ? zeroAligned : n;
                for (int32_t i = boundaryEnd; i < end; ++i) pairMask_.SetValue(i, 0U);
            } else for (int32_t i = 0; i < n; ++i) {
                const int64_t p = int64_t(pairIdx_.GetValue(i)) * by_;
                if (p >= causal_ + rows_ || p >= kvLen_) pairMask_.SetValue(i, 0U);
                else if (p + by_ - 1 > causal_ || p + by_ - 1 >= kvLen_) boundary = true;
            }
            const int32_t aligned = (n + 7) / 8 * 8;
            for (int32_t i = n; i < aligned; ++i) pairMask_.SetValue(i, 0U);
            Fence<HardEvent::S_V>();
            if (UNION_SPARSE_META_SIMD_CAUSAL_RANGE && zeroAligned < aligned) {
                Duplicate(pairMask_[zeroAligned], uint32_t(0), uint32_t(aligned - zeroAligned));
                PipeBarrier<PIPE_V>();
            }
            if (by_ == 8 || by_ == 16 || UNION_SPARSE_META_SIMD_BRCB128) {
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
                for (int32_t i = boundaryFirst; i < boundaryEnd; ++i) {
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
        for (int32_t r = 0; r < Width(); ++r) tree_[Width() + r] = live_[r] ? r : -1;
        for (int32_t p = Width() - 1; p > 0; --p) tree_[p] = Winner(tree_[2*p], tree_[2*p+1]);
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
    #include "union_sparse_meta_vector.h"
    __aicore__ inline void TableUpdate(int32_t id, __ubuf__ uint32_t* table,
        uint32_t upper, uint32_t bit, int32_t& last)
    {
        // Effective KV lengths are int32; supported blockY makes L <2^28.
        // One unsigned comparison also rejects every negative int32 input.
        if (uint32_t(id) < upper && id != last) {
            table[id] = table[id] | bit;
            last = id;
        }
    }
    __aicore__ inline void TableFast(LocalTensor<uint32_t> table)
    {
        auto* tableAddress = (__ubuf__ uint32_t*)table.GetPhyAddr();
        const uint32_t upper = uint32_t(logicalBlocks_);
        const int32_t windowSize = window_;
        for (int32_t r = 0; r < rows_; ++r) {
            if (!live_[r]) continue;
            const uint32_t bit = 1U << uint32_t(r);
            int32_t last = value_[r];
            tableAddress[last] |= bit;
            auto row = rowData_[r * windowSize];
            auto* rowAddress = (__ubuf__ int32_t*)row.GetPhyAddr();
            const int64_t inputBase = (head_ * totalQ_ + qStart_ + r) * topK_;
            const int32_t limit = limit_[r];
            int32_t at = pos_[r], loaded = (at - 1) / windowSize;
            while (at < limit) {
                const int32_t window = at / windowSize;
                const int32_t start = window * windowSize;
                const int32_t available = limit - start;
                const int32_t n = available < windowSize ? available : windowSize;
                if (window != loaded) {
                    Read(row, input_[inputBase + start], n);
                    loaded = window;
                }
                int32_t i = at - start;
                for (; i + UNION_SPARSE_META_SIMD_TABLE_UNROLL <= n;
                    i += UNION_SPARSE_META_SIMD_TABLE_UNROLL) {
                    #pragma unroll
                    for (int32_t j = 0; j < UNION_SPARSE_META_SIMD_TABLE_UNROLL; ++j)
                        TableUpdate(rowAddress[i+j], tableAddress, upper, bit, last);
                }
                for (; i < n; ++i) TableUpdate(rowAddress[i], tableAddress, upper, bit, last);
                at = start + n;
            }
        }
    }
    __aicore__ inline void Table()
    {
        if constexpr (VectorWidth > 0) vectorOffsetsReady_ = false;
        auto table = algorithmBuf_.Get<uint32_t>()[residentWords_];
        // Include one extra64-lane block in the budgeted table allocation.
        // Short output tiles may round their final bitmap read past ceil(L/64).
        Duplicate(table, uint32_t(0), uint32_t((logicalBlocks_ + 63) / 64 * 64 + 64));
        Fence<HardEvent::V_S>();
        if (UNION_SPARSE_META_SIMD_TABLE_FAST) TableFast(table);
        else if (UNION_SPARSE_META_SIMD_ALGORITHM >= 11) for (int32_t r = 0; r < rows_; ++r) {
            if (!live_[r]) continue;
            int32_t last = value_[r];
            const uint32_t bit = 1U << uint32_t(r);
            table.SetValue(last, table.GetValue(last) | bit);
            int32_t at = pos_[r], loaded = (at - 1) / window_;
            while (at < limit_[r]) {
                const int32_t window = at / window_, offset = at % window_;
                const int32_t available = limit_[r] - window * window_;
                const int32_t n = available < window_ ? available : window_;
                if (window != loaded) {
                    Read(rowData_[r * window_],
                        input_[(head_ * totalQ_ + qStart_ + r) * topK_ + window * window_], n);
                    loaded = window;
                }
                // Keep cursor, window and duplicate state in scalar locals;
                // update the integer table once per distinct valid row ID.
                for (int32_t i = offset; i < n; ++i) {
                    const int32_t id = rowData_.GetValue(r * window_ + i);
                    if (id >= 0 && int64_t(id) < logicalBlocks_ && id != last) {
                        table.SetValue(id, table.GetValue(id) | bit); last = id;
                    }
                }
                at = window * window_ + n;
            }
        } else for (int32_t r = 0; r < rows_; ++r) {
            while (live_[r]) {
                const int32_t id = value_[r];
                table.SetValue(id, table.GetValue(id) | (1U << uint32_t(r)));
                do { Next(r); } while (live_[r] && value_[r] == id);
            }
        }
        if (UNION_SPARSE_META_SIMD_ALGORITHM >= 13) {
            CompactTable(table); return;
        }
        // A2 int32 CompareScalar supports EQ. Inspect an integer zero bitmap,
        // then enumerate only nonzero lanes; bit31 never becomes a float/NaN.
        if (UNION_SPARSE_META_SIMD_ALGORITHM >= 4) {
            const int32_t aligned = (logicalBlocks_ + 63) / 64 * 64;
            for (int32_t i = logicalBlocks_; i < aligned; ++i) table.SetValue(i, 0U);
            auto zero = table[aligned].ReinterpretCast<uint8_t>();
            Fence<HardEvent::S_V>();
            CompareScalar(zero, table.ReinterpretCast<int32_t>(), int32_t(0), CMPMODE::EQ, aligned);
            Fence<HardEvent::V_S>();
            auto flags = zero.ReinterpretCast<uint32_t>();
            for (int32_t word = 0; word < aligned / 32; ++word) {
                uint32_t remaining = ~flags.GetValue(word);
                while (remaining != 0) {
                    const int32_t lane = __builtin_ctz(remaining);
                    const int32_t id = word * 32 + lane;
                    Emit(id, table.GetValue(id));
                    remaining &= remaining - 1;
                }
            }
        } else {
            for (int32_t id = 0; id < logicalBlocks_; ++id) {
                const uint32_t bits = table.GetValue(id);
                if (bits != 0) Emit(id, bits);
            }
        }
    }
    __aicore__ inline void CompactTable(LocalTensor<uint32_t> table)
    {
        const int32_t aligned = (logicalBlocks_ + 63) / 64 * 64 + 64;
        auto selected = table[aligned].ReinterpretCast<uint8_t>();
        if (logicalBlocks_ <= 128) {
            Duplicate(selected.ReinterpretCast<uint16_t>(), uint16_t(0), uint32_t(16));
            PipeBarrier<PIPE_V>();
        }
        // The input windows are dead after the table update. Reuse their UB for
        // exact int32 IDs; no full-L sequence or additional persistent buffer.
        const int32_t chunk = tile_ < InputRows() * window_ ? tile_ : InputRows() * window_;
        for (int32_t start = 0; start < logicalBlocks_; start += chunk) {
            const int32_t n = logicalBlocks_ - start < chunk ? logicalBlocks_ - start : chunk;
            Fence<HardEvent::S_V>();
            // All rounded reads remain inside the initialized table, including
            // a last tile shorter than64 lanes. GatherMask consumes actual n.
            CompareScalar(selected, table[start].ReinterpretCast<int32_t>(), int32_t(0),
                CMPMODE::EQ, uint32_t((n + 63) / 64 * 64));
            PipeBarrier<PIPE_V>();
            auto shorts = selected.ReinterpretCast<uint16_t>();
            Not(shorts, shorts, uint32_t((n + 63) / 64 * 4));
            PipeBarrier<PIPE_V>();
            CreateVecIndex(rowData_, int32_t(start), uint32_t(n));
            PipeBarrier<PIPE_V>();
            uint64_t indicesCount = 0, membershipCount = 0;
            GatherMask(pairIdx_, rowData_, selected.ReinterpretCast<uint32_t>(), true, uint32_t(n),
                GatherMaskParams{1,1,8,8}, indicesCount);
            PipeBarrier<PIPE_V>();
            GatherMask(pairMask_, table[start], selected.ReinterpretCast<uint32_t>(), true, uint32_t(n),
                GatherMaskParams{1,1,8,8}, membershipCount);
            Fence<HardEvent::V_S>();
            ResetMask();
            // Identical bitmaps and lengths imply identical retained counts.
            if (indicesCount != 0) {
                buffered_ = int32_t(membershipCount);
                Flush(buffered_);
            }
        }
    }
    __aicore__ inline void PreloadRows()
    {
        if constexpr (VectorWidth > 0) vectorOffsetsReady_ = false;
        residentStride_ = (topK_ + 7) / 8 * 8;
        residentWords_ = Width() * residentStride_;
        resident_ = algorithmBuf_.Get<int32_t>();
        uniqueEntries_ = 0; maxUnique_ = 0;
        for (int32_t r = 0; r < Width(); ++r) {
            const int32_t n = limit_[r], base = r * residentStride_;
            if (n != 0) Read(resident_[base], input_[(head_ * totalQ_ + qStart_ + r) * topK_], n);
            int32_t unique = 0, last = -1;
            for (int32_t i = 0; i < n; ++i) {
                const int32_t id = resident_.GetValue(base + i);
                if (id < 0 || int64_t(id) >= logicalBlocks_ || id == last) continue;
                resident_.SetValue(base + unique++, id); last = id;
            }
            limit_[r] = unique; uniqueEntries_ += unique;
            if (unique > maxUnique_) maxUnique_ = unique;
        }
        residentInput_ = true;
    }
    __aicore__ inline void VectorMerge()
    {
        if constexpr (VectorWidth > 0) vectorOffsetsReady_ = false;
        const int32_t runLength = ((residentInput_ ? maxUnique_ : topK_) + 31) / 32 * 32;
        const int32_t total = Width() * runLength;
        auto src = algorithmBuf_.Get<float>();
        auto dst = src[total * 2];
        auto words = src.ReinterpretCast<uint32_t>();
        if (UNION_SPARSE_META_SIMD_BULK_PROPOSAL_ZERO && !residentInput_) {
            Duplicate(words, uint32_t(0), total * 2);
            Fence<HardEvent::V_S>();
        }
        if (residentInput_) {
            // First repack rows without clobbering unread IDs, then expand
            // backwards to key/payload proposals in the SAME UB allocation.
            const bool shrink = runLength <= residentStride_;
            for (int32_t step = 0; step < Width(); ++step) {
                const int32_t r = shrink ? step : Width() - 1 - step;
                for (int32_t j = 0; j < limit_[r]; ++j) {
                    const int32_t at = shrink ? j : limit_[r] - 1 - j;
                    resident_.SetValue(r * runLength + at, resident_.GetValue(r * residentStride_ + at));
                }
                for (int32_t j = limit_[r]; j < runLength; ++j) resident_.SetValue(r * runLength+j, -1);
            }
            for (int32_t i = total - 1; i >= 0; --i) {
                const int32_t id = resident_.GetValue(i);
                words.SetValue(i*2, id >= 0 ? 0x7effffffU - uint32_t(id) : 0U);
                words.SetValue(i*2+1, id >= 0 ? 1U << uint32_t(i / runLength) : 0U);
            }
        } else for (int32_t r = 0; r < Width(); ++r) {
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
            for (; !UNION_SPARSE_META_SIMD_BULK_PROPOSAL_ZERO && j < runLength; ++j) {
                words.SetValue((r * runLength + j) * 2, 0U);
                words.SetValue((r * runLength + j) * 2 + 1, 0U);
            }
        }
        Fence<HardEvent::S_V>();
        int32_t runs = Width(), run = runLength;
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
    // Fixed-window proposal cascade. Each level exposes a sorted prefix and
    // resumes exactly at the four hardware-reported consumption counts. Leaves
    // hold a UB-budgeted power-of-two proposal window, up to256. Every level
    // occupies W*leaf proposals, so the complete cascade fits the runtime UB.
    // No global scratch, full-U intermediate, recursion or floating conversion.
    __aicore__ inline int32_t StreamStart(int32_t node)
    {
        if (node < 32) return node * streamLeaf_ * 2;
        if (node < 40) return Width() * streamLeaf_ * 2 + (node - 32) * streamLeaf_ * 8;
        if (node < 42) return Width() * streamLeaf_ * 4 + (node - 40) * streamLeaf_ * 32;
        return Width() * streamLeaf_ * 6;
    }
    __aicore__ inline void FillLeaf(int32_t row)
    {
        if constexpr (VectorWidth > 0) {
            if (vectorStreaming_) { FillVectorLeaf(row); return; }
        }
        const int32_t base = StreamStart(row);
        int32_t n = 0;
        while (n < streamLeaf_ && live_[row]) {
            const int32_t id = value_[row];
            stream_.SetValue(base + n * 2, 0x7effffffU - uint32_t(id));
            stream_.SetValue(base + n * 2 + 1, 1U << uint32_t(row));
            ++n; do { Next(row); } while (live_[row] && value_[row] == id);
        }
        streamLength_[row] = n; streamOffset_[row] = 0;
    }
    __aicore__ inline void MergeStreams(int32_t node, int32_t first, int32_t children)
    {
        if constexpr (VectorWidth > 0) {
            if (vectorStreaming_) { MergeVectorStreams(node,first,children); return; }
        }
        int32_t sources[4] = {}; uint16_t lens[4] = {}; int32_t active = 0;
        auto floats = stream_.ReinterpretCast<float>();
        for (int32_t child = first; child < first + children; ++child) {
            const int32_t n = streamLength_[child];
            if (n == 0) continue;
            const int32_t base = StreamStart(child), offset = streamOffset_[child];
            // MrgSort sources must start at aligned UB addresses. Move only the
            // unconsumed suffix; ascending scalar copy permits overlap safely.
            if (offset != 0) {
                for (int32_t i = 0; i < n * 2; ++i)
                    stream_.SetValue(base + i, stream_.GetValue(base + offset * 2 + i));
            }
            streamOffset_[child] = 0;
            sources[active] = child; lens[active] = n; ++active;
        }
        streamLength_[node] = 0; streamOffset_[node] = 0;
        if (active == 0) return;
        const int32_t destination = StreamStart(node);
        if (active == 1) {
            const int32_t child = sources[0], base = StreamStart(child), n = lens[0];
            for (int32_t i = 0; i < n * 2; ++i)
                stream_.SetValue(destination + i, stream_.GetValue(base + i));
            streamLength_[node] = n; streamLength_[child] = 0;
            return;
        }
        auto a = floats[StreamStart(sources[0])];
        auto b = floats[StreamStart(sources[1])];
        auto c = floats[StreamStart(sources[active > 2 ? 2 : 0])];
        auto d = floats[StreamStart(sources[active > 3 ? 3 : 0])];
        Fence<HardEvent::S_V>();
        MrgSort(floats[destination], MrgSortSrcList<float>(a,b,c,d),
            MrgSort4Info(lens, true, uint16_t((1U << active) - 1), 1));
        PipeBarrier<PIPE_V>();
        uint16_t consumed[4] = {};
        GetMrgSortResult(consumed[0], consumed[1], consumed[2], consumed[3]);
        Fence<HardEvent::V_S>();
        int32_t n = 0;
        for (int32_t i = 0; i < active; ++i) {
            streamLength_[sources[i]] -= consumed[i];
            streamOffset_[sources[i]] = consumed[i]; n += consumed[i];
        }
        streamLength_[node] = n;
    }
    __aicore__ inline void FillLevel1(int32_t group)
    {
        for (int32_t r = group * 4; r < group * 4 + 4; ++r)
            if (streamLength_[r] == 0) FillLeaf(r);
        MergeStreams(32 + group, group * 4, 4);
    }
    __aicore__ inline void FillLevel2(int32_t group)
    {
        const int32_t available = Width() / 4 - group * 4;
        const int32_t n = available < 4 ? available : 4;
        for (int32_t i = group * 4; i < group * 4 + n; ++i)
            if (streamLength_[32 + i] == 0) FillLevel1(i);
        MergeStreams(40 + group, 32 + group * 4, n);
    }
    __aicore__ inline void StreamingMerge()
    {
        if constexpr (VectorWidth > 0) vectorOffsetsReady_ = false;
        stream_ = algorithmBuf_.Get<uint32_t>()[residentWords_];
        const int32_t levels = Width() <= 16 ? 3 : 4;
        streamLeaf_ = 32;
        while (streamLeaf_ < 256 && Width() * (streamLeaf_ * 2) * 8 * levels <=
            algorithmBytes_ - residentWords_ * 4) streamLeaf_ *= 2;
        for (int32_t i = 0; i < 43; ++i) { streamLength_[i] = 0; streamOffset_[i] = 0; }
        int32_t lastId = -1; uint32_t bits = 0;
        const int32_t root = Width() <= 16 ? 40 : 42;
        while (true) {
            if (Width() <= 16) FillLevel2(0);
            else {
                for (int32_t i = 0; i < 2; ++i)
                    if (streamLength_[40+i] == 0) FillLevel2(i);
                MergeStreams(42, 40, 2);
            }
            const int32_t n = streamLength_[root];
            if (n == 0) break;
            const int32_t base = StreamStart(root);
            for (int32_t i = 0; i < n; ++i) {
                const int32_t id = int32_t(0x7effffffU - stream_.GetValue(base+i*2));
                if (id != lastId) {
                    if (lastId >= 0) Emit(lastId, bits);
                    lastId = id; bits = 0;
                }
                bits |= stream_.GetValue(base+i*2+1);
            }
            streamLength_[root] = 0;
        }
        if (lastId >= 0) Emit(lastId,bits);
    }
    __aicore__ inline int64_t TableWork(int64_t entries, int32_t active) const
    {
        // The short-domain calibration accounts for at most two 64-ID blocks.
        // Both table/tree and vector/table decisions use the same estimate.
        if (logicalBlocks_ <= 128)
            return entries + ((logicalBlocks_ + 63) / 64 * 64 + 64) / 8 + 8 * active;
        return entries + (logicalBlocks_ + 7) / 8 + 64 * active;
    }
    __aicore__ inline bool PreferTable(int64_t entries, int32_t active)
    {
        if (logicalBlocks_ > 128 && entries < 512) return false;
        return 10 * TableWork(entries, active) < 9 * (2 * entries);
    }
    __aicore__ inline void Merge()
    {
        if constexpr (VectorWidth > 0) vectorStreaming_ = false;
        rank_ = 0; buffered_ = 0; slot_ = 0; BeginTile();
        Read(cnt_, counts_[head_ * totalQ_ + qStart_], rows_);
        int32_t active = 0, single = -1, countActive = 0; int64_t entries = 0, inputRuns = 0, packedProposals = 0;
        residentInput_ = false; residentWords_ = 0; uniqueEntries_ = 0; maxUnique_ = 0;
        for (int32_t r = 0; r < Width(); ++r) {
            pos_[r] = 0; limit_[r] = r < rows_ ? cnt_.GetValue(r) : 0;
            if (limit_[r] < 0) limit_[r] = 0;
            if (limit_[r] > topK_) limit_[r] = topK_;
            entries += limit_[r];
            if constexpr (VectorWidth > 0) countActive += limit_[r] != 0;
        }
        // Vector preprocessing validates and deduplicates its own input. Avoid
        // priming scalar cursors (and re-reading their first GM windows) first.
        bool vectorDone = entries == 0;
        if constexpr (VectorWidth > 0) {
        const bool residentVector = UNION_SPARSE_META_SIMD_VECTOR_PATH && CanVectorResident();
        if (UNION_SPARSE_META_SIMD_VECTOR_PATH && entries >= 512 && countActive > 1) {
            for (int32_t r = 0; r < Width(); ++r) {
                inputRuns += (int64_t(limit_[r])+kVectorLanes-1)/kVectorLanes;
                packedProposals += (int64_t(limit_[r])+7)/8*8;
            }
        }
        if (UNION_SPARSE_META_SIMD_VECTOR_PATH && entries >= 512 && countActive > 1 &&
            (residentVector ? PreferVectorWork(entries,countActive,inputRuns,packedProposals,false) :
                PreferStreamingVectorWork(entries,countActive,inputRuns,packedProposals))) {
            if (residentVector) { VectorResident(); vectorDone = true; }
            else if ((UNION_SPARSE_META_SIMD_VECTOR_PATH == 2 ||
                (UNION_SPARSE_META_SIMD_VECTOR_PATH >= 3 && PreferVectorStream(entries,countActive))) &&
                VectorLeafSize() != 0) {
                VectorStream(); vectorDone = true;
            }
        }
        } // optional batched vector preparation
        if (!vectorDone) {
        const int64_t preloadBytes = Width() * ((topK_ + 7) / 8 * 8) * 4;
        if (UNION_SPARSE_META_SIMD_ALGORITHM >= 4 && UNION_SPARSE_META_SIMD_ALGORITHM <= 8 &&
            preloadBytes <= algorithmBytes_ &&
            (UNION_SPARSE_META_SIMD_ALGORITHM != 7 ||
                preloadBytes + Width() * 32 * 8 * (Width() <= 16 ? 3 : 4) <= algorithmBytes_))
            PreloadRows();
        for (int32_t r = 0; r < Width(); ++r) {
            Next(r);
            if (live_[r]) { ++active; single = r; }
        }
        if (active == 1) {
            while (live_[single]) {
                const int32_t id = value_[single]; Emit(id, 1U << uint32_t(single));
                do { Next(single); } while (live_[single] && value_[single] == id);
            }
        } else if (active > 1) {
            const int64_t proposals = Width() * (((residentInput_ ? maxUnique_ : topK_) + 31) / 32 * 32);
            const int64_t tableLength = (logicalBlocks_ + 63) / 64 * 64 + 64;
            const int64_t tableBytes = tableLength * 4 + ((tableLength / 8 + 31) / 32 * 32);
            if ((UNION_SPARSE_META_SIMD_ALGORITHM == 1 && tableBytes <= algorithmBytes_) ||
                ((UNION_SPARSE_META_SIMD_ALGORITHM == 5 || UNION_SPARSE_META_SIMD_ALGORITHM == 9 ||
                    UNION_SPARSE_META_SIMD_ALGORITHM == 11 || UNION_SPARSE_META_SIMD_ALGORITHM == 13 ||
                    ((UNION_SPARSE_META_SIMD_ALGORITHM == 14 ||
                        UNION_SPARSE_META_SIMD_ALGORITHM == 15) && PreferTable(entries, active))) &&
                    residentWords_ * 4 + tableBytes <= algorithmBytes_))
                Table();
            // A table-ineligible request may use exact resident proposals only
            // when both proposal buffers fit. The ordinary table/tree region
            // keeps its previously measured dispatch; no preprocessing pass.
            else if ((UNION_SPARSE_META_SIMD_ALGORITHM == 2 || UNION_SPARSE_META_SIMD_ALGORITHM == 6 ||
                (UNION_SPARSE_META_SIMD_ALGORITHM == 15 && tableBytes > algorithmBytes_ && entries >= 512)) &&
                proposals * 16 <= algorithmBytes_ &&
                proposals < 65536) VectorMerge();
            else if ((UNION_SPARSE_META_SIMD_ALGORITHM == 3 || UNION_SPARSE_META_SIMD_ALGORITHM == 7) &&
                algorithmBytes_ - residentWords_ * 4 >= Width() * 32 * 8 * (Width() <= 16 ? 3 : 4))
                StreamingMerge();
            else Tree();
        }
        } // direct merge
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
    bool hasQ_, hasKv_, pending_[2], paddingReady_[2];
    int32_t pos_[kMaxRows], limit_[kMaxRows], value_[kMaxRows], tree_[2*kMaxRows];
    bool live_[kMaxRows];
    LocalTensor<uint32_t> stream_;
    LocalTensor<int32_t> resident_;
    bool residentInput_;
    int32_t residentStride_, residentWords_, maxUnique_;
    int64_t uniqueEntries_;
    int32_t streamLength_[43], streamOffset_[43], streamLeaf_;
    bool vectorOffsetsReady_;
    int64_t vectorScratchOffset_;
    bool vectorStreaming_;
};
} // namespace UnionSparseMetaArch22
#endif
