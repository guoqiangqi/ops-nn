/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Included in the SIMD class. Two budgeted UB buffers carry exact encoded IDs
// and membership payloads. No top-k truncation or GM intermediate is used.
__aicore__ inline void MergeUnsortedBatch(int32_t stride)
{
    rank_ = 0;
    buffered_ = 0;
    slot_ = 0;
    BeginTile();
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    CopyInput(cnt_, counts_[head_ * totalQ_ + qStart_], rows_);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const int32_t allocated = int32_t(Width()) * stride;
    bool resident = rows_ > 0 && topK_ % 8 == 0 && topK_ <= InputRows() * window_ / rows_;
    for (int32_t row = 0; row < rows_ && resident; ++row) {
        resident = cnt_.GetValue(row) >= topK_;
    }
    if (resident) {
        // Only complete count prefixes are contiguous here. Reuse input UB;
        // algorithm/sort scratch and their budget remain unchanged.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        CopyInput(rowData_, input_[(head_ * totalQ_ + qStart_) * topK_], uint32_t(rows_ * topK_));
        // This event stays outstanding while independent sort scratch is initialized.
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
    }
    auto words = algorithmBuf_.Get<uint32_t>();
    auto temporary = words[allocated * 2];
    auto scratch = words[allocated * 4];
    const bool initialize = !vectorOffsetsReady_ || vectorScratchOffset_ != int64_t(allocated) * 4;
    InitVectorOffsets(scratch, int64_t(allocated) * 4);
    if (initialize) {
        auto shifts = scratch[6 * kVectorStride + 2 * kVectorLanes];
        for (int32_t stage = 6; stage < 9; ++stage) {
            for (int32_t i = 0; i < kVectorLanes; ++i) {
                shifts.SetValue((stage + 2) * kVectorLanes + i,
                                uint32_t((i >= (1 << stage) ? i - (1 << stage) : kVectorLanes) * 4));
            }
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(words, uint32_t(0), uint32_t(allocated * 2));
    PipeBarrier<PIPE_V>();
    if (resident) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    }
    for (int32_t row = 0; row < rows_; ++row) {
        const int64_t visible = kvLen_ - qLen_ + q0_ + row + 1;
        const int64_t upper = residual_ ? (visible > 0 ? visible / by_ : 0) : logicalBlocks_;
        const int64_t count = cnt_.GetValue(row);
        const int32_t limit = int32_t(count < 0 ? 0 : (count > topK_ ? topK_ : count));
        uint32_t previous = 0;
        if (upper > 0) {
            for (int32_t at = 0; at < limit; at += kVectorLanes) {
                const int32_t n = limit - at < kVectorLanes ? limit - at : kVectorLanes;
                const int32_t capacity = (n + 7) / 8 * 8;
                PackVectorWindow<true>(temporary, scratch, (head_ * totalQ_ + qStart_ + row) * topK_ + at, n, capacity,
                                       1U << uint32_t(row), previous, -1, upper,
                                       resident ? int32_t(row * topK_ + at) : -1);
                uint64_t extracted = 0;
                GatherMask(words[row * stride + at], temporary, uint8_t(1), true, uint32_t(capacity * 2),
                           GatherMaskParams{1, 1, 8, 8}, extracted);
                GatherMask(words[allocated + row * stride + at], temporary, uint8_t(2), true, uint32_t(capacity * 2),
                           GatherMaskParams{1, 1, 8, 8}, extracted);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }
        }
        if (residual_ && visible > 0 && visible % by_ != 0) {
            words.SetValue(row * stride + int32_t(topK_), kVectorKey - uint32_t(visible / by_));
            words.SetValue(allocated + row * stride + int32_t(topK_), 1U << uint32_t(row));
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Sort32(temporary.ReinterpretCast<float>(), words.ReinterpretCast<float>(), words[allocated],
           uint8_t(allocated / 32));
    PipeBarrier<PIPE_V>();
    auto src = temporary.ReinterpretCast<float>(), dst = words.ReinterpretCast<float>();
    int32_t runs = allocated / 32, run = 32;
    while (runs > 1) {
        // Batch all complete four-way groups in one vector instruction.
        const int32_t complete = (runs - 1) / 4;
        if (complete) {
            uint16_t lens[4] = {uint16_t(run), uint16_t(run), uint16_t(run), uint16_t(run)};
            MrgSort(dst, MrgSortSrcList<float>(src, src[run * 2], src[run * 4], src[run * 6]),
                    MrgSort4Info(lens, false, 15, uint8_t(complete)));
        }
        const int32_t first = complete * 4, count = runs - first;
        uint16_t lens[4] = {};
        for (int32_t i = 0; i < count; ++i) {
            lens[i] = uint16_t(allocated - (first + i) * run < run ? allocated - (first + i) * run : run);
        }
        const int32_t offset = first * run * 2;
        if (count == 1) {
            // A pure V copy is bit-exact and requires no MTE->V fence.
            Adds(dst[offset].ReinterpretCast<int32_t>(), src[offset].ReinterpretCast<int32_t>(), int32_t(0),
                 uint32_t(lens[0] * 2));
        } else {
            auto a = src[offset], b = src[(first + 1) * run * 2];
            auto c = src[(first + (count > 2 ? 2 : 0)) * run * 2], d = src[(first + (count > 3 ? 3 : 0)) * run * 2];
            MrgSort(dst[offset], MrgSortSrcList<float>(a, b, c, d),
                    MrgSort4Info(lens, false, uint16_t((1U << count) - 1), 1));
        }
        PipeBarrier<PIPE_V>();
        auto swap = src;
        src = dst;
        dst = swap;
        runs = (runs + 3) / 4;
        run *= 4;
    }
    uint32_t pendingKey = 0, pendingBits = 0;
    const int32_t outputChunk = tile_ < kVectorLanes ? tile_ : kVectorLanes;
    auto sorted = src.ReinterpretCast<uint32_t>();
    for (int32_t at = 0; at < allocated; at += outputChunk) {
        if (!ReduceVectorPart<true>(sorted[at * 2], allocated - at < outputChunk ? allocated - at : outputChunk,
                                    scratch, pendingKey, pendingBits)) {
            break;
        }
    }
    if (pendingKey) {
        Emit(int32_t(kVectorKey - pendingKey), pendingBits);
    }
    if (buffered_) {
        Flush(buffered_);
    }
    const int64_t result = rank_;
    while (rank_ < capacity_) {
        Flush(int32_t(capacity_ - rank_ < tile_ ? capacity_ - rank_ : tile_), true);
    }
    WaitSlot(0);
    WaitSlot(1);
    cnt_.SetValue(0, int32_t(result));
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    Write(outCounts_[outputBase_ / capacity_], cnt_, 1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}
