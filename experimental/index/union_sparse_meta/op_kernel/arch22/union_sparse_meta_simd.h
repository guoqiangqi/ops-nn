/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef UNION_SPARSE_META_ARCH22_SIMD_H
#define UNION_SPARSE_META_ARCH22_SIMD_H

#include "kernel_operator.h"
#include "../union_sparse_meta_tiling_data.h"

namespace UnionSparseMetaArch22 {
using namespace AscendC;

constexpr int32_t kWindow = 128;
constexpr int32_t kMetaStride = 136; // 129 prefix values, rounded up to a 32-byte boundary.
constexpr int32_t kMaxRows = 32;
constexpr int32_t kOutputTile = 4096;

class UnionSparseMeta {
public:
    __aicore__ inline void Init(GM_ADDR sparseIdx, GM_ADDR sparseCount, GM_ADDR cuQ, GM_ADDR cuKv,
        GM_ADDR usedQ, GM_ADDR usedKv, GM_ADDR unionIdx, GM_ADDR unionCount, GM_ADDR exactMask,
        GM_ADDR workspace, const UnionSparseMetaTilingData& t)
    {
        (void)workspace;
        sparseIdx_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseIdx));
        sparseCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseCount));
        cuQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuQ));
        cuKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuKv));
        usedQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(usedQ));
        usedKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(usedKv));
        unionIdx_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(unionIdx));
        unionCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(unionCount));
        exactMask_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(exactMask));
        batch_ = t.batchSize;
        heads_ = t.headCount;
        totalQ_ = t.totalQ;
        topK_ = t.topK;
        groups_ = t.numGroups;
        maxBlocks_ = t.maxLogicalBlocks;
        capacity_ = t.unionCapacity;
        unionSize_ = t.unionSize;
        blockY_ = t.blockY;
        usedCore_ = t.usedCoreNum;
        workPerCore_ = t.workPerCore;
        workTail_ = t.workTail;
        hasUsedQ_ = t.hasSeqUsedQ != 0;
        hasUsedKv_ = t.hasSeqUsedKv != 0;
        pipe_.InitBuffer(metaBuf_, static_cast<uint32_t>(4 * kMetaStride * sizeof(int32_t)));
        pipe_.InitBuffer(inputBuf_, static_cast<uint32_t>(kMaxRows * kWindow * sizeof(int32_t)));
        pipe_.InitBuffer(countBuf_, static_cast<uint32_t>(kMaxRows * sizeof(int32_t)));
        pipe_.InitBuffer(idxBuf_, static_cast<uint32_t>(kOutputTile * sizeof(int32_t)));
        pipe_.InitBuffer(maskBuf_, static_cast<uint32_t>(128 * sizeof(uint32_t)));
        metaLocal_ = metaBuf_.Get<int32_t>();
        metaQ_ = metaLocal_;
        metaKv_ = metaLocal_[kMetaStride];
        usedQLocal_ = metaLocal_[2 * kMetaStride];
        usedKvLocal_ = metaLocal_[3 * kMetaStride];
        inputLocal_ = inputBuf_.Get<int32_t>();
        countLocal_ = countBuf_.Get<int32_t>();
        idxLocal_ = idxBuf_.Get<int32_t>();
        maskLocal_ = maskBuf_.Get<uint32_t>();
        metaStart_ = -1;
    }

    __aicore__ inline void Process()
    {
        const int64_t block = static_cast<int64_t>(GetBlockIdx());
        if (block >= usedCore_ || groups_ <= 0 || heads_ <= 0) {
            return;
        }
        const int64_t begin = block * workPerCore_ + (block < workTail_ ? block : workTail_);
        const int64_t length = workPerCore_ + (block < workTail_ ? 1 : 0);
        for (int64_t work = 0; work < length; ++work) {
            const int64_t flat = begin + work;
            const int64_t head = flat / groups_;
            const int64_t group = flat - head * groups_;
            ProcessGroup(head, group, flat);
        }
    }

private:
    template<HardEvent E> __aicore__ inline void Fence()
    {
        SetFlag<E>(EVENT_ID0);
        WaitFlag<E>(EVENT_ID0);
    }

    __aicore__ inline void CopyIn(LocalTensor<int32_t> dst, const GlobalTensor<int32_t>& src,
        int64_t offset, uint32_t bytes)
    {
        DataCopyPad(dst, src[offset], DataCopyExtParams{1, bytes, 0, 0, 0},
            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Fence<HardEvent::MTE2_S>();
    }

    __aicore__ inline void CopyOut(GlobalTensor<int32_t>& dst, int64_t offset,
        LocalTensor<int32_t> src, uint32_t bytes)
    {
        Fence<HardEvent::S_MTE3>();
        DataCopyPad(dst[offset], src, DataCopyExtParams{1, bytes, 0, 0, 0});
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void CopyOutMask(int64_t offset, uint32_t bytes)
    {
        Fence<HardEvent::S_MTE3>();
        DataCopyPad(exactMask_[offset], maskLocal_.ReinterpretCast<int32_t>(),
            DataCopyExtParams{1, bytes, 0, 0, 0});
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void LoadMeta(int32_t request)
    {
        const int32_t start = (request / kWindow) * kWindow;
        if (start == metaStart_) {
            return;
        }
        const int32_t n = static_cast<int32_t>(batch_ - start < kWindow ? batch_ - start : kWindow);
        const int32_t prefixN = n + 1;
        CopyIn(metaQ_, cuQ_, start, static_cast<uint32_t>(prefixN * sizeof(int32_t)));
        CopyIn(metaKv_, cuKv_, start, static_cast<uint32_t>(prefixN * sizeof(int32_t)));
        if (hasUsedQ_) {
            CopyIn(usedQLocal_, usedQ_, start, static_cast<uint32_t>(n * sizeof(int32_t)));
        }
        if (hasUsedKv_) {
            CopyIn(usedKvLocal_, usedKv_, start, static_cast<uint32_t>(n * sizeof(int32_t)));
        }
        metaStart_ = start;
    }

    __aicore__ inline bool FindGroup(int64_t target, int32_t& qStart, int32_t& rows,
        int32_t& qLocalStart, int32_t& kvLen)
    {
        int64_t seen = 0;
        for (int32_t request = 0; request < batch_; ++request) {
            LoadMeta(request);
            const int32_t local = request - metaStart_;
            const int32_t qBase = metaQ_.GetValue(local);
            const int32_t qEnd = metaQ_.GetValue(local + 1);
            const int32_t kvBase = metaKv_.GetValue(local);
            const int32_t kvEnd = metaKv_.GetValue(local + 1);
            const int32_t effectiveQ = hasUsedQ_ ? usedQLocal_.GetValue(local) : qEnd - qBase;
            const int32_t effectiveKv = hasUsedKv_ ? usedKvLocal_.GetValue(local) : kvEnd - kvBase;
            const int32_t count = effectiveQ > 0 ?
                (effectiveQ + static_cast<int32_t>(unionSize_) - 1) / static_cast<int32_t>(unionSize_) : 0;
            if (target < seen + count) {
                qLocalStart = static_cast<int32_t>((target - seen) * unionSize_);
                qStart = qBase + qLocalStart;
                effectiveQ_ = effectiveQ;
                validBlocks_ = (static_cast<int64_t>(effectiveKv) + blockY_ - 1) / blockY_;
                const int64_t remain = effectiveQ - qLocalStart;
                rows = static_cast<int32_t>(remain < unionSize_ ? remain : unionSize_);
                kvLen = effectiveKv;
                return rows > 0;
            }
            seen += count;
        }
        return false;
    }

    __aicore__ inline void LoadRow(int32_t row, int32_t qStart, int32_t pos, int32_t limit)
    {
        const int32_t remain = limit - pos;
        const int32_t count = remain < kWindow ? remain : kWindow;
        const int64_t base = (static_cast<int64_t>(currentHead_) * totalQ_ + qStart + row) * topK_ + pos;
        CopyIn(inputLocal_[static_cast<int64_t>(row) * kWindow], sparseIdx_, base,
            static_cast<uint32_t>(count * sizeof(int32_t)));
    }

    __aicore__ inline void Advance(int32_t row, int32_t qStart)
    {
        while (positions_[row] < limits_[row]) {
            const int32_t pos = positions_[row];
            if ((pos & (kWindow - 1)) == 0) {
                LoadRow(row, qStart, pos, limits_[row]);
            }
            const int32_t slot = pos & (kWindow - 1);
            positions_[row] = pos + 1;
            const int32_t value = inputLocal_.GetValue(static_cast<int64_t>(row) * kWindow + slot);
            if (value >= 0 && value < validBlocks_) {
                values_[row] = value;
                live_[row] = true;
                return;
            }
        }
        values_[row] = -1;
        live_[row] = false;
    }

    __aicore__ inline int32_t Winner(int32_t a, int32_t b)
    {
        if (a < 0) return b;
        if (b < 0) return a;
        return values_[a] <= values_[b] ? a : b;
    }

    __aicore__ inline void UpdateTree(int32_t row)
    {
        int32_t node = kMaxRows + row;
        tree_[node] = live_[row] ? row : -1;
        node >>= 1;
        while (node > 0) {
            tree_[node] = Winner(tree_[node << 1], tree_[(node << 1) | 1]);
            node >>= 1;
        }
    }

    __aicore__ inline uint32_t MakeMask(int32_t id, uint32_t membership, int32_t rowCount,
        int32_t qLocalStart, int32_t kvLen, int32_t token) const
    {
        const int64_t p = static_cast<int64_t>(id) * blockY_ + token;
        const int64_t causalBase = static_cast<int64_t>(kvLen) - effectiveQ_ + qLocalStart;
        if (p >= kvLen || p >= causalBase + rowCount) return 0U;
        if (p <= causalBase) return membership;
        const int64_t shift = p - causalBase;
        if (shift <= 0) return membership;
        if (shift >= 32) return 0U;
        return membership & (0xffffffffU << static_cast<uint32_t>(shift));
    }

    __aicore__ inline void WriteMask(int32_t rank, int32_t id, uint32_t membership,
        int32_t rows, int32_t qLocalStart, int32_t kvLen, int64_t maskBase)
    {
        for (int32_t token = 0; token < blockY_; ++token) {
            maskLocal_.SetValue(token, MakeMask(id, membership, rows, qLocalStart, kvLen, token));
        }
        CopyOutMask(maskBase + static_cast<int64_t>(rank) * blockY_,
            static_cast<uint32_t>(blockY_ * sizeof(uint32_t)));
    }

    __aicore__ inline void ProcessGroup(int64_t head, int64_t group, int64_t flat)
    {
        currentHead_ = head;
        int32_t qStart = 0;
        int32_t rows = 0;
        int32_t qLocalStart = 0;
        int32_t kvLen = 0;
        if (!FindGroup(group, qStart, rows, qLocalStart, kvLen)) return;
        CopyIn(countLocal_, sparseCount_, head * totalQ_ + qStart,
            static_cast<uint32_t>(rows * sizeof(int32_t)));
        for (int32_t row = 0; row < rows; ++row) {
            positions_[row] = 0;
            limits_[row] = countLocal_.GetValue(row);
            if (limits_[row] < 0) limits_[row] = 0;
            if (limits_[row] > topK_) limits_[row] = topK_;
            Advance(row, qStart);
        }
        for (int32_t row = rows; row < kMaxRows; ++row) {
            values_[row] = -1;
            live_[row] = false;
        }
        for (int32_t node = 0; node < 2 * kMaxRows; ++node) tree_[node] = -1;
        for (int32_t row = 0; row < kMaxRows; ++row) tree_[kMaxRows + row] = live_[row] ? row : -1;
        for (int32_t node = kMaxRows - 1; node > 0; --node) {
            tree_[node] = Winner(tree_[node << 1], tree_[(node << 1) | 1]);
        }
        const int64_t groupBase = (head * groups_ + group) * capacity_;
        const int64_t maskBase = groupBase * blockY_;
        int32_t rank = 0;
        int32_t tileStart = 0;
        uint32_t membership = 0U;
        while (tree_[1] >= 0 && rank < capacity_) {
            const int32_t id = values_[tree_[1]];
            membership = 0U;
            while (tree_[1] >= 0 && values_[tree_[1]] == id) {
                const int32_t row = tree_[1];
                membership |= (1U << static_cast<uint32_t>(row));
                do {
                    Advance(row, qStart);
                    UpdateTree(row);
                } while (live_[row] && values_[row] == id);
            }
            idxLocal_.SetValue(rank - tileStart, id);
            WriteMask(rank, id, membership, rows, qLocalStart, kvLen, maskBase);
            ++rank;
            if (rank - tileStart == kOutputTile) {
                CopyOut(unionIdx_, groupBase + tileStart, idxLocal_,
                    static_cast<uint32_t>(kOutputTile * sizeof(int32_t)));
                tileStart = rank;
            }
        }
        const int32_t count = rank;
        if (rank > tileStart) {
            CopyOut(unionIdx_, groupBase + tileStart, idxLocal_,
                static_cast<uint32_t>((rank - tileStart) * sizeof(int32_t)));
        }
        idxLocal_.SetValue(0, -1);
        for (int32_t pos = rank; pos < capacity_;) {
            const int32_t n = (capacity_ - pos < kOutputTile) ? capacity_ - pos : kOutputTile;
            for (int32_t i = 0; i < n; ++i) idxLocal_.SetValue(i, -1);
            CopyOut(unionIdx_, groupBase + pos, idxLocal_, static_cast<uint32_t>(n * sizeof(int32_t)));
            pos += n;
        }
        for (int32_t token = 0; token < blockY_; ++token) maskLocal_.SetValue(token, 0U);
        for (int32_t r = count; r < capacity_; ++r) {
            CopyOutMask(maskBase + static_cast<int64_t>(r) * blockY_,
                static_cast<uint32_t>(blockY_ * sizeof(uint32_t)));
        }
        countLocal_.SetValue(0, count);
        CopyOut(unionCount_, head * groups_ + group, countLocal_, sizeof(int32_t));
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> metaBuf_, inputBuf_, countBuf_, idxBuf_, maskBuf_;
    LocalTensor<int32_t> metaLocal_, metaQ_, metaKv_, usedQLocal_, usedKvLocal_;
    LocalTensor<int32_t> inputLocal_, countLocal_, idxLocal_;
    LocalTensor<uint32_t> maskLocal_;
    GlobalTensor<int32_t> sparseIdx_, sparseCount_, cuQ_, cuKv_, usedQ_, usedKv_;
    GlobalTensor<int32_t> unionIdx_, unionCount_, exactMask_;
    int64_t batch_ = 0, heads_ = 0, totalQ_ = 0, topK_ = 0, groups_ = 0;
    int64_t maxBlocks_ = 0, capacity_ = 0, unionSize_ = 0, blockY_ = 0;
    int64_t usedCore_ = 0, workPerCore_ = 0, workTail_ = 0, currentHead_ = 0;
    int64_t effectiveQ_ = 0, validBlocks_ = 0;
    int32_t metaStart_ = -1;
    bool hasUsedQ_ = false, hasUsedKv_ = false;
    int32_t positions_[kMaxRows] = {};
    int32_t limits_[kMaxRows] = {};
    int32_t values_[kMaxRows] = {};
    bool live_[kMaxRows] = {};
    int32_t tree_[2 * kMaxRows] = {};
};
} // namespace UnionSparseMetaArch22

#endif
