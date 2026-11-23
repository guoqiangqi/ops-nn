/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Included inside UnionSparseGen. The four sort planes are reused for compaction.
__aicore__ inline void BatchVectorToScalar()
{
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void BatchScalarToVector()
{
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void BatchPredecessorOffsets(LocalTensor<uint32_t> offsets, uint32_t count, uint32_t shift)
{
    auto values = offsets.ReinterpretCast<int32_t>();
    ArithProgression(values, -int32_t(shift), 1, count);
    PipeBarrier<PIPE_V>();
    Maxs(values, values, 0, count);
    PipeBarrier<PIPE_V>();
    Muls(values, values, int32_t(Plan::kWordBytes), count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline uint32_t CompactBatchMembership(LocalTensor<uint32_t> unique, LocalTensor<uint32_t> blocks,
                                                  LocalTensor<uint32_t> offsets, LocalTensor<uint32_t> other,
                                                  uint32_t n)
{
    const int64_t maskOffset = plan_->radixCapacity * Plan::kRadixRecordBytes + plan_->radixTmpBytes;
    auto mask = extendedScratchBuffer_.Get<uint8_t>()[maskOffset];
    const int64_t maskBytes = (plan_->radixCapacity + Plan::kTableBlockAlignment - 1) / Plan::kTableBlockAlignment *
                              Plan::kDmaBlockBytes;
    auto lookup = extendedScratchBuffer_.Get<uint32_t>()[(maskOffset + maskBytes) / Plan::kWordBytes];
    const GatherMaskParams params{1, 1, 8, 8};
    // Deduplicate the exact (block, query) key first. Repeated indices within
    // one row must contribute a bit once, not increase its numeric weight.
    BatchPredecessorOffsets(offsets, n, 1);
    Gather(unique, blocks, offsets, 0U, n);
    BatchVectorToScalar();
    unique.SetValue(0, Plan::kInvalidSortKey);
    for (uint32_t row = 0; row < Plan::kMinGroupWidth; ++row) {
        lookup.SetValue(row, 1U << row);
    }
    BatchScalarToVector();
    Compare(mask, blocks.ReinterpretCast<int32_t>(), unique.ReinterpretCast<int32_t>(), CMPMODE::NE, n);
    PipeBarrier<PIPE_V>();
    uint64_t kept = 0;
    GatherMask(unique, blocks, mask.ReinterpretCast<uint32_t>(), true, n, params, kept);
    BatchVectorToScalar();
    uint32_t count = uint32_t(kept);
    if (count > 0 && unique.GetValue(count - 1) == Plan::kBatchInvalidKey) {
        --count;
    }
    if (count == 0) {
        return 0;
    }
    BatchScalarToVector();
    ShiftRight(blocks, unique, 3U, count);
    PipeBarrier<PIPE_V>();
    Muls(offsets.ReinterpretCast<int32_t>(), blocks.ReinterpretCast<int32_t>(), Plan::kMinGroupWidth, count);
    PipeBarrier<PIPE_V>();
    Sub(offsets.ReinterpretCast<int32_t>(), unique.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(),
        count);
    PipeBarrier<PIPE_V>();
    Muls(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), Plan::kWordBytes, count);
    PipeBarrier<PIPE_V>();
    Gather(unique, lookup, offsets, 0U, count);
    PipeBarrier<PIPE_V>();
    // At most eight distinct query bits remain per block. Three segmented
    // prefix stages replace contended per-candidate atomics. Disjoint bits
    // make addition equivalent to OR; the exact-key dedup above is required.
    for (uint32_t shift = 1; shift < Plan::kMinGroupWidth; shift *= 2) {
        BatchPredecessorOffsets(offsets, count, shift);
        Gather(other, blocks, offsets, 0U, count);
        BatchVectorToScalar();
        for (uint32_t i = 0; i < shift && i < count; ++i) {
            other.SetValue(i, Plan::kInvalidSortKey);
        }
        BatchScalarToVector();
        Compare(mask, blocks.ReinterpretCast<int32_t>(), other.ReinterpretCast<int32_t>(), CMPMODE::EQ, count);
        PipeBarrier<PIPE_V>();
        Gather(other, unique, offsets, 0U, count);
        PipeBarrier<PIPE_V>();
        Select(other.ReinterpretCast<int32_t>(), mask, other.ReinterpretCast<int32_t>(), 0,
               SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        PipeBarrier<PIPE_V>();
        Add(unique.ReinterpretCast<int32_t>(), unique.ReinterpretCast<int32_t>(), other.ReinterpretCast<int32_t>(),
            count);
        PipeBarrier<PIPE_V>();
    }
    ArithProgression(offsets.ReinterpretCast<int32_t>(), 1, 1, count);
    PipeBarrier<PIPE_V>();
    Mins(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), int32_t(count - 1), count);
    PipeBarrier<PIPE_V>();
    Muls(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), Plan::kWordBytes, count);
    PipeBarrier<PIPE_V>();
    Gather(other, blocks, offsets, 0U, count);
    BatchVectorToScalar();
    other.SetValue(count - 1, Plan::kInvalidSortKey);
    BatchScalarToVector();
    Compare(mask, blocks.ReinterpretCast<int32_t>(), other.ReinterpretCast<int32_t>(), CMPMODE::NE, count);
    PipeBarrier<PIPE_V>();
    GatherMask(offsets, blocks, mask.ReinterpretCast<uint32_t>(), true, count, params, kept);
    PipeBarrier<PIPE_V>();
    uint64_t bitCount = 0;
    GatherMask(other, unique, mask.ReinterpretCast<uint32_t>(), true, count, params, bitCount);
    BatchVectorToScalar();
    return uint32_t(kept);
}
