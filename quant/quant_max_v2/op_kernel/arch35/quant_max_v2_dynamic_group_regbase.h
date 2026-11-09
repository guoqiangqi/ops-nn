/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file quant_max_v2_dynamic_group_regbase.h
 * @brief QuantMaxV2 dynamic per-group kernel base (scene 3, main scene)
 *
 * Dynamic mode + groupList present: no xScale input, scale is derived from
 * per-group amax. Two fixed phases exposed as Process<false> (pass 1:
 * per-core partial max, including the BF16 bit-level fast path) and
 * Process<true> (pass 2: reverse traversal quantize-write that reuses the
 * L2-hot tail from pass 1). Selected by TilingKey hasGroup=GROUP; groupList
 * is unconditionally loaded. The per-tensor scene uses
 * quant_max_v2_dynamic_tensor_regbase.h.
 */

#ifndef QUANT_MAX_V2_DYNAMIC_GROUP_REGBASE_H
#define QUANT_MAX_V2_DYNAMIC_GROUP_REGBASE_H
#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

#include "kernel_operator.h"
#include "quant_max_v2_tiling_data.h"
#include "quant_max_v2_common.h"
#include "vf/quant_max_v2_vf.h"
#include "../inc/platform.h"

namespace NsQuantMaxV2 {
using namespace AscendC;

template <typename T, typename U, uint64_t RoundMode>
class QuantMaxV2DynamicGroupRegbase : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2DynamicGroupRegbase(const QuantMaxV2TilingData* tilingData)
        : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    template <bool Reverse>
    __aicore__ inline void Process();
    __aicore__ inline void MergeScale();
    template <int64_t ChunkTiles, bool Reverse>
    __aicore__ inline void ProcessCyclic();
    __aicore__ inline void MergeAmax();
    __aicore__ inline void EmitYScale();

private:
    template <bool WriteY, bool ComputeMax>
    __aicore__ inline void Compute(int64_t dataCount, int64_t groupIndex);
    __aicore__ inline void ComputeDynamicBf16Max(int64_t dataCount);
    __aicore__ inline void FinalizeDynamicBf16GroupMax(int64_t groupIndex);
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    // Deep MTE2 prefetch for all dtypes: bf16 has a dedicated bit-level path;
    // the generic path also uses 4/3 buffers so fp16/fp32 pass2 gets depth-3
    // reverse prefetch (the forward loop structure stays depth-1 but the
    // reverse loop automatically scales with BUFFER_NUM). Depth 4 confirmed
    // optimal by the D=2..6 sweep (perf_depth_sweep_20261103).
    constexpr static bool USE_CYCLIC_SCHEDULE = false;
    constexpr static int32_t BUFFER_NUM = 4;
    constexpr static int32_t OUTPUT_BUFFER_NUM = 3;
    constexpr static int32_t NUM_ONE_QUEUE = 1;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float); // 8

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, OUTPUT_BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> groupListBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> yScaleBuf_;
    TBuf<TPosition::VECCALC> bf16TileMaxBuf_;
    TQue<QuePosition::VECIN, NUM_ONE_QUEUE> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, NUM_ONE_QUEUE> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<int64_t> groupListGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> yScaleGm_;
    GlobalTensor<float> coreGroupMaxGm_;
    LocalTensor<float> scaleLocal_;
    LocalTensor<int64_t> groupListLocal_;
    LocalTensor<float> maxLocal_;

    const QuantMaxV2TilingData* tilingData_;
    int32_t coreIdx_ = 0;
    int64_t blockLen_ = 1;
    float scaleValue_ = 0.0f;
    int64_t numGroups_ = 0;
    int64_t groupStride_ = 0;
    int64_t dim1_ = 0;
    uint16_t vectorLength_ = 0;
    // S-3: full-tile copies reuse prebuilt descriptor params.
    DataCopyExtParams fullInParams_;
    DataCopyExtParams fullOutParams_;
    int64_t totalCoreNum_;
    int64_t ubFactor_;
    int64_t actualCoreNum_;
    int64_t blockTailCoreNum_;
    int64_t blockFactor_;
    int64_t blockTailFactor_;
    int64_t firstGroupForCore_ = 0;
    int64_t lastGroupForCore_ = 0;
    int64_t tileMaxCount_ = 0;
    int64_t cyclicTotalChunks_ = 0;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList,
                                                                            GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                                                            GM_ADDR workspace)
{
    (void)scale;
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    numGroups_ = tilingData_->numGroups;
    groupStride_ = (numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM;
    dim1_ = tilingData_->dim1;
    totalCoreNum_ = tilingData_->totalCoreNum;
    ubFactor_ = tilingData_->ubFactor;
    fullInParams_ = DataCopyExtParams{1, static_cast<uint32_t>(ubFactor_ * sizeof(T)), 0, 0, 0};
    fullOutParams_ = DataCopyExtParams{1, static_cast<uint32_t>(ubFactor_ * sizeof(U)), 0, 0, 0};
    actualCoreNum_ = tilingData_->actualCoreNum;
    blockTailCoreNum_ = tilingData_->blockTailCoreNum;
    blockFactor_ = tilingData_->blockFactor;
    blockTailFactor_ = tilingData_->blockTailFactor;
    vectorLength_ = VF_BYTES / sizeof(float);

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    // Scene 3: groupList is always present in this base.
    groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax is a mandatory output.
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    yScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                    groupStride_ * totalCoreNum_);

    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, OUTPUT_BUFFER_NUM, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, numGroups_ * sizeof(float));
    pipe_.InitBuffer(groupListBuf_, numGroups_ * sizeof(int64_t));
    pipe_.InitBuffer(maxBuf_,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(float));
    pipe_.InitBuffer(yScaleBuf_, groupStride_ * sizeof(float));
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        // The host distributes flattened elements, not rows.
        const int64_t maxCoreElements = tilingData_->blockFactor;
        const int64_t maxGroupSegments = (numGroups_ < tilingData_->blockFactor) ? numGroups_ :
                                                                                   tilingData_->blockFactor;
        const int64_t maxTileCount = QuantMaxExactDivide(maxCoreElements + ubFactor_ - 1, ubFactor_,
                                                         tilingData_->tileDivReciprocal) +
                                     maxGroupSegments;
        int64_t tileCapacity = ((maxTileCount + VF_BYTES / sizeof(uint16_t) - 1) / (VF_BYTES / sizeof(uint16_t))) *
                               (VF_BYTES / sizeof(uint16_t));
        if (tileCapacity == 0) {
            tileCapacity = VF_BYTES / sizeof(uint16_t);
        }
        pipe_.InitBuffer(bf16TileMaxBuf_, tileCapacity * sizeof(uint16_t));
    }
    pipe_.InitBuffer(inQueueGroupMax_, NUM_ONE_QUEUE, groupStride_ * totalCoreNum_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, NUM_ONE_QUEUE,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(T));

    scaleLocal_ = scaleBuf_.Get<float>();
    groupListLocal_ = groupListBuf_.Get<int64_t>();
    maxLocal_ = maxBuf_.Get<float>();

    DataCopyExtParams groupListCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(groupListLocal_, groupListGm_[0], groupListCopyParams, {false, 0, 0, 0});

    Duplicate<float>(maxLocal_, 0.0f, groupStride_);

    // groupList is consumed by scalar GetValue in Process; MTE2_V alone does
    // not order the copy against the scalar pipe (RED-7).
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    int32_t eventIDMTE2ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool Reverse>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::Process()
{
    // Both schedules remain available. Keep contiguous ownership as the
    // default until the cyclic path wins across the supported network cases.
    if constexpr (IsSameType<T, bfloat16_t>::value && USE_CYCLIC_SCHEDULE) {
        // Larger chunks amortize group changes; small-G keeps the old path
        // and its original BF16 tile-max scratch capacity.
        if (numGroups_ >= 16) {
            ProcessCyclic<16, Reverse>();
            return;
        }
    }
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    groupListLocal_ = groupListBuf_.Get<int64_t>();
    scaleLocal_ = scaleBuf_.Get<float>();

    int64_t coreStart = 0;
    if (coreIdx_ < actualCoreNum_ - blockTailCoreNum_) {
        blockLen_ = blockFactor_;
        coreStart = coreIdx_ * blockLen_;
    } else {
        blockLen_ = blockTailFactor_;
        coreStart = (actualCoreNum_ - blockTailCoreNum_) * blockFactor_ +
                    (coreIdx_ - (actualCoreNum_ - blockTailCoreNum_)) * blockLen_;
    }

    int64_t coreEnd = coreStart + blockLen_;
    // The forward pass caches its covered group range. Reuse that exact
    // range on the reverse pass instead of repeating scalar UB searches.
    int64_t firstGroup = Reverse ? firstGroupForCore_ : 0;
    int64_t lastGroup = Reverse ? lastGroupForCore_ : 0;
    if (!Reverse && numGroups_ > 1) {
        int64_t low = 0;
        int64_t high = numGroups_;
        while (low < high) {
            int64_t mid = low + (high - low) / 2;
            if (groupListLocal_.GetValue(mid) * dim1_ <= coreStart) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        firstGroup = (low == numGroups_) ? 0 : low;

        low = firstGroup;
        high = numGroups_;
        while (low < high) {
            int64_t mid = low + (high - low) / 2;
            if (groupListLocal_.GetValue(mid) * dim1_ < coreEnd) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        lastGroup = (low == numGroups_) ? -1 : low;
    }
    if constexpr (!Reverse) {
        firstGroupForCore_ = firstGroup;
        lastGroupForCore_ = lastGroup;
    }
    // T-4: cumulative boundaries — the forward walk carries each group's end
    // as the next start; the reverse walk carries each group's start as the
    // next (lower) end. Exactly one scalar GetValue per group remains.
    int64_t groupStart = (firstGroup == 0) ? 0 : groupListLocal_.GetValue(firstGroup - 1) * dim1_;
    int64_t groupEndReverse = (lastGroup >= 0) ? groupListLocal_.GetValue(lastGroup) * dim1_ : 0;
    for (int64_t groupStep = firstGroup; groupStep <= lastGroup; ++groupStep) {
        int64_t g = Reverse ? firstGroup + lastGroup - groupStep : groupStep;
        int64_t groupEnd = 0;
        if constexpr (Reverse) {
            groupEnd = groupEndReverse; // carried: this group ends where the previous (higher) one started
        } else {
            groupEnd = groupListLocal_.GetValue(g) * dim1_;
        }
        int64_t groupStartCur = 0;
        if constexpr (Reverse) {
            groupStartCur = (g == 0) ? 0 : groupListLocal_.GetValue(g - 1) * dim1_;
            groupEndReverse = groupStartCur; // next lower group ends where this one starts
        } else {
            groupStartCur = groupStart;
            groupStart = groupEnd;
        }
        int64_t segStart = (coreStart > groupStartCur) ? coreStart : groupStartCur;
        int64_t segEnd = (coreEnd < groupEnd) ? coreEnd : groupEnd;
        int64_t segLen = segEnd - segStart;

        if (segLen <= 0) {
            continue;
        }

        if constexpr (!Reverse && IsSameType<T, bfloat16_t>::value) {
            tileMaxCount_ = 0;
        }

        if constexpr (Reverse) {
            scaleValue_ = scaleLocal_.GetValue(g);
        }
        int64_t ubFactor = ubFactor_;
        int64_t loopNum = QuantMaxExactDivide(segLen, ubFactor, tilingData_->tileDivReciprocal);
        int64_t loopTail = segLen - loopNum * ubFactor;

        if constexpr (Reverse) {
            // Prefetch depth must track the input queue depth: with 2 buffers a
            // third in-flight AllocTensor blocks until a Compute that has not
            // been reached yet, deadlocking fp16/fp32 dynamic quantization
            // (P0-1). bf16 keeps depth 3 / delay 2 exactly as before.
            constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
            constexpr int64_t outputDelay = OUTPUT_BUFFER_NUM - 1;
            const int64_t tileCount = loopNum + (loopTail != 0);
            if (tileCount != 0) {
                const int64_t lastTile = tileCount - 1;
                for (int64_t revSeed = 0; revSeed < tileCount && revSeed < prefetchDepth; ++revSeed) {
                    const int64_t seed = lastTile - revSeed;
                    const int64_t seedLen = (seed == loopNum && loopTail != 0) ? loopTail : ubFactor;
                    CopyInX(seedLen, segStart + seed * ubFactor);
                }
                for (int64_t revStep = 0; revStep < tileCount; ++revStep) {
                    const int64_t i = lastTile - revStep;
                    if (i >= prefetchDepth) {
                        CopyInX(ubFactor, segStart + (i - prefetchDepth) * ubFactor);
                    }
                    const int64_t tileLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
                    Compute<true, false>(tileLen, g);
                    if (revStep >= outputDelay) {
                        const int64_t previous = i + outputDelay;
                        const int64_t previousLen = (previous == loopNum && loopTail != 0) ? loopTail : ubFactor;
                        CopyOutY(previousLen, segStart + previous * ubFactor);
                    }
                }
                const int64_t remaining = (tileCount < outputDelay) ? tileCount : outputDelay;
                for (int64_t i = remaining - 1; i >= 0; --i) {
                    const int64_t tileLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
                    CopyOutY(tileLen, segStart + i * ubFactor);
                }
            }
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
            const int64_t tileCount = loopNum + (loopTail != 0);
            for (int64_t i = 0; i < tileCount && i < prefetchDepth; ++i) {
                const int64_t tileLen = (i == loopNum) ? loopTail : ubFactor;
                CopyInX(tileLen, segStart + i * ubFactor);
            }
            for (int64_t i = 0; i < tileCount; ++i) {
                if (i + prefetchDepth < tileCount) {
                    const int64_t next = i + prefetchDepth;
                    const int64_t nextLen = (next == loopNum) ? loopTail : ubFactor;
                    CopyInX(nextLen, segStart + next * ubFactor);
                }
                ComputeDynamicBf16Max((i == loopNum) ? loopTail : ubFactor);
            }
        } else {
            // X-B: depth-3 forward prefetch — the same seed/refill structure
            // as the bf16 and reverse paths (buffers are already allocated
            // 4-deep, the old depth-1 lookahead paid for 4 slots and used 2).
            constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
            const int64_t tileCount = loopNum + (loopTail != 0);
            for (int64_t i = 0; i < tileCount && i < prefetchDepth; ++i) {
                const int64_t tileLen = (i == loopNum) ? loopTail : ubFactor;
                CopyInX(tileLen, segStart + i * ubFactor);
            }
            for (int64_t i = 0; i < tileCount; ++i) {
                if (i + prefetchDepth < tileCount) {
                    const int64_t next = i + prefetchDepth;
                    const int64_t nextLen = (next == loopNum) ? loopTail : ubFactor;
                    CopyInX(nextLen, segStart + next * ubFactor);
                }
                Compute<false, true>((i == loopNum) ? loopTail : ubFactor, g);
            }
        }

        if constexpr (!Reverse && IsSameType<T, bfloat16_t>::value) {
            FinalizeDynamicBf16GroupMax(g);
        }
    }

    if constexpr (Reverse) {
        return;
    }
    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // Drain the copy-out before SyncAll: MergeScale/MergeAmax overwrite
    // maxBuf_ on the vector (and the G<8 scalar) pipe right after the
    // barrier, and SyncAll does not flush this core's MTE3 reads (KERNEL-10
    // WAR hazard).
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <int64_t ChunkTiles, bool Reverse>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::ProcessCyclic()
{
    static_assert(ChunkTiles > 0, "A cyclic chunk must contain at least one tile");
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    // Mirror the dual-axis operator: number blocks continuously across groups
    // and distribute them round-robin. Each core retains one partial max/group.
    // Unlike MX quantization, whole-group quantization still merges these maxima.
    int64_t globalChunkBase = Reverse ? cyclicTotalChunks_ : 0;
    int64_t reverseGroupEnd = Reverse ? groupListLocal_.GetValue(numGroups_ - 1) * dim1_ : 0;
    int64_t groupStart = 0;
    firstGroupForCore_ = 0;
    lastGroupForCore_ = numGroups_ - 1;
    for (int64_t groupStep = 0; groupStep < numGroups_; ++groupStep) {
        const int64_t g = Reverse ? numGroups_ - 1 - groupStep : groupStep;
        const int64_t groupEnd = Reverse ? reverseGroupEnd : groupListLocal_.GetValue(g) * dim1_;
        if constexpr (Reverse) {
            groupStart = g == 0 ? 0 : groupListLocal_.GetValue(g - 1) * dim1_;
            reverseGroupEnd = groupStart;
        }
        const int64_t groupLen = groupEnd - groupStart;
        const int64_t tiles = QuantMaxExactDivide(groupLen + ubFactor_ - 1, ubFactor_, tilingData_->tileDivReciprocal);
        const int64_t chunks = (tiles + ChunkTiles - 1) / ChunkTiles;
        if constexpr (Reverse) {
            // Recreate the exact forward ownership, but consume globally
            // numbered chunks in reverse group order to reuse the hot tail.
            globalChunkBase -= chunks;
        }
        const int64_t baseRemainder = globalChunkBase - QuantMaxExactDivide(globalChunkBase, actualCoreNum_,
                                                                            tilingData_->coreDivReciprocal) *
                                                            actualCoreNum_;
        const int64_t firstUnwrapped = coreIdx_ - baseRemainder + actualCoreNum_;
        const int64_t first = firstUnwrapped >= actualCoreNum_ ? firstUnwrapped - actualCoreNum_ : firstUnwrapped;
        if constexpr (!Reverse) {
            globalChunkBase += chunks;
        }
        if (first >= chunks) {
            groupStart = groupEnd;
            continue;
        }
        const int64_t ownedChunks = QuantMaxExactDivide(chunks - first + actualCoreNum_ - 1, actualCoreNum_,
                                                        tilingData_->coreDivReciprocal);
        const int64_t lastChunk = first + (ownedChunks - 1) * actualCoreNum_;
        const int64_t lastCount = (tiles - lastChunk * ChunkTiles < ChunkTiles) ? tiles - lastChunk * ChunkTiles :
                                                                                  ChunkTiles;
        const int64_t ownedTiles = (ownedChunks - 1) * ChunkTiles + lastCount;
        if constexpr (Reverse) {
            scaleValue_ = scaleLocal_.GetValue(g);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            tileMaxCount_ = 0;
        }
        constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
        constexpr int64_t outputDelay = OUTPUT_BUFFER_NUM - 1;
        for (int64_t s = 0; s < ownedTiles && s < prefetchDepth; ++s) {
            const int64_t seedLogical = Reverse ? ownedTiles - 1 - s : s;
            const int64_t seedTile = (first + (seedLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                     seedLogical % ChunkTiles;
            const int64_t seedOffset = groupStart + seedTile * ubFactor_;
            const int64_t seedLen = (groupEnd - seedOffset < ubFactor_) ? groupEnd - seedOffset : ubFactor_;
            CopyInX(seedLen, seedOffset);
        }
        for (int64_t i = 0; i < ownedTiles; ++i) {
            if (i + prefetchDepth < ownedTiles) {
                const int64_t nextLogical = Reverse ? ownedTiles - 1 - (i + prefetchDepth) : i + prefetchDepth;
                const int64_t nextTile = (first + (nextLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                         nextLogical % ChunkTiles;
                const int64_t nextOffset = groupStart + nextTile * ubFactor_;
                const int64_t nextLen = (groupEnd - nextOffset < ubFactor_) ? groupEnd - nextOffset : ubFactor_;
                CopyInX(nextLen, nextOffset);
            }
            const int64_t curLogical = Reverse ? ownedTiles - 1 - i : i;
            const int64_t curTile = (first + (curLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                    curLogical % ChunkTiles;
            const int64_t curOffset = groupStart + curTile * ubFactor_;
            const int64_t curLen = (groupEnd - curOffset < ubFactor_) ? groupEnd - curOffset : ubFactor_;
            if constexpr (Reverse) {
                Compute<true, false>(curLen, g);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                ComputeDynamicBf16Max(curLen);
            } else {
                Compute<false, true>(curLen, g);
            }
            if constexpr (Reverse) {
                if (i >= outputDelay) {
                    const int64_t outLogical = Reverse ? ownedTiles - 1 - (i - outputDelay) : i - outputDelay;
                    const int64_t outTile = (first + (outLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                            outLogical % ChunkTiles;
                    const int64_t outOffset = groupStart + outTile * ubFactor_;
                    const int64_t outLen = (groupEnd - outOffset < ubFactor_) ? groupEnd - outOffset : ubFactor_;
                    CopyOutY(outLen, outOffset);
                }
            }
        }
        if constexpr (Reverse) {
            const int64_t drainFrom = ownedTiles > outputDelay ? ownedTiles - outputDelay : 0;
            for (int64_t i = drainFrom; i < ownedTiles; ++i) {
                const int64_t drainLogical = Reverse ? ownedTiles - 1 - i : i;
                const int64_t drainTile = (first + (drainLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                          drainLogical % ChunkTiles;
                const int64_t drainOffset = groupStart + drainTile * ubFactor_;
                const int64_t drainLen = (groupEnd - drainOffset < ubFactor_) ? groupEnd - drainOffset : ubFactor_;
                CopyOutY(drainLen, drainOffset);
            }
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            FinalizeDynamicBf16GroupMax(g);
        }
        groupStart = groupEnd;
    }
    if constexpr (Reverse) {
        return;
    }
    cyclicTotalChunks_ = globalChunkBase;
    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // Drain the copy-out before SyncAll: MergeScale/MergeAmax overwrite
    // maxBuf_ on the vector (and the G<8 scalar) pipe right after the
    // barrier, and SyncAll does not flush this core's MTE3 reads (KERNEL-10
    // WAR hazard).
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool WriteY, bool ComputeMax>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::Compute(int64_t dataCount, int64_t groupIndex)
{
    if constexpr (IsSameType<T, bfloat16_t>::value && !WriteY && ComputeMax) {
        ComputeDynamicBf16Max(dataCount);
        return;
    }

    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    LocalTensor<U> outLocal;
    __ubuf__ U* outAddr = nullptr;
    if constexpr (WriteY) {
        outLocal = outQueueY_.template AllocTensor<U>();
        outAddr = (__ubuf__ U*)outLocal.GetPhyAddr();
    }

    asc_vf_call<GroupedQuantComputeVf<T, U, RoundMode, WriteY, ComputeMax>>(
        (__ubuf__ T*)xLocal.GetPhyAddr(), outAddr, (__ubuf__ float*)maxLocal_.GetPhyAddr(), scaleValue_,
        static_cast<uint32_t>(dataCount), groupIndex, vectorLength_);

    inQueueX_.FreeTensor(xLocal);
    if constexpr (WriteY) {
        outQueueY_.EnQue(outLocal);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::FinalizeDynamicBf16GroupMax(int64_t groupIndex)
{
    uint32_t count = static_cast<uint32_t>(tileMaxCount_);
    const uint32_t vlB16 = VF_BYTES / sizeof(uint16_t);

    // No scalar V_S drain: cross-VF UB store->load ordering is guaranteed on
    // the vector pipe (the seed broadcast load in GroupedQuantComputeVf relies
    // on the same ordering), so the finalize VF reads the per-tile stores
    // directly.
    asc_vf_call<GroupedQuantBf16GroupMaxVf<T, U, RoundMode>>(
        (__ubuf__ uint16_t*)bf16TileMaxBuf_.Get<uint16_t>().GetPhyAddr(),
        (__ubuf__ float*)maxLocal_.GetPhyAddr() + groupIndex, count, vlB16);
    tileMaxCount_ = 0;
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::ComputeDynamicBf16Max(int64_t dataCount)
{
    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    const uint32_t vlB16 = VF_BYTES / sizeof(uint16_t);

    asc_vf_call<GroupedQuantBf16TileMaxVf>(
        (__ubuf__ uint16_t*)xLocal.GetPhyAddr(), (__ubuf__ uint16_t*)bf16TileMaxBuf_.Get<uint16_t>().GetPhyAddr(),
        static_cast<uint32_t>(dataCount), static_cast<uint32_t>(tileMaxCount_), vlB16);

    ++tileMaxCount_;
    inQueueX_.FreeTensor(xLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::CopyInX(int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    // Group segments can start at unaligned offsets, so every copy goes through
    // the pad path (the 32B-aligned DataCopy fast path lives in the per-tensor
    // base only).
    if (xLen == ubFactor_) {
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad<T>(xLocal, xGm_[xInOffset], fullInParams_, padParams);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(xLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad<T>(xLocal, xGm_[xInOffset], copyParams, padParams);
    }
    inQueueX_.EnQue(xLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
{
    LocalTensor<U> outLocal = outQueueY_.template DeQue<U>();
    if (yLen == ubFactor_) {
        DataCopyPad(yGm_[yOutOffset], outLocal, fullOutParams_);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(yLen * sizeof(U)), 0, 0, 0};
        DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    }
    outQueueY_.FreeTensor(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::MergeScale()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    if (numGroups_ == 1) {
        // Single-group rows are contiguous and 32-byte aligned.
        DataCopy<float>(groupMax, coreGroupMaxGm_, actualCoreNum_ * groupStride_);
    } else {
        DataCopyExtParams copyParams{static_cast<uint16_t>(actualCoreNum_),
                                     static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
        DataCopyPad(groupMax, coreGroupMaxGm_, copyParams, {false, 0, 0, 0});
    }
    inQueueGroupMax_.EnQue(groupMax);
    groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    LocalTensor<float> quantScale = scaleBuf_.Get<float>();
    LocalTensor<float> merged = maxBuf_.Get<float>();
    if (numGroups_ == 1) {
        // The padded lanes of every core's single-group maximum are zero.
        // Reduce the contiguous core-by-group buffer instead of reading one
        // strided value per core with scalar GetValue.
        asc_vf_call<GroupedQuantMergeSingleGroupVf>(
            (__ubuf__ float*)groupMax.GetPhyAddr(), (__ubuf__ float*)merged.GetPhyAddr(),
            static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
        int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        const float amax = merged.GetValue(0);
        quantScale.SetValue(0, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
    } else if (numGroups_ >= FLOAT_ALIGN_ELEM) {
        // D-3: on-demand VF merge — cores 2..63 only reduce their covered
        // group range instead of all groups. core0 (MergeAmax) and core1
        // (EmitYScale) still need the full range for their respective [0..G)
        // outputs. The MTE2 copy remains full-range (a simplified variant
        // that only reduces the VF cross-stride Load count).
        const bool needFullRange = (coreIdx_ == 0) || (coreIdx_ == 1 && actualCoreNum_ > 1);
        const int64_t vfStart = needFullRange ? 0 : firstGroupForCore_;
        const int64_t vfLen = needFullRange ? numGroups_ : (lastGroupForCore_ - firstGroupForCore_ + 1);
        // The VF reads from the full-stride matrix but only processes vfLen
        // groups starting at column vfStart; pass groupStride_ unchanged and
        // offset the source by vfStart columns.
        // Align vfStart down to a vectorLength boundary: the VF loads VL
        // elements per iteration from groupMaxAddr + core*stride + i*VL, so
        // an unaligned start would read past the row end into the next row.
        const int64_t alignedStart = (vfStart / vectorLength_) * vectorLength_;
        const int64_t adjustedLen = vfStart + vfLen - alignedStart;
        asc_vf_call<GroupedQuantMergeScaleVf>((__ubuf__ float*)groupMax.GetPhyAddr() + alignedStart,
                                              (__ubuf__ float*)merged.GetPhyAddr() + alignedStart, adjustedLen,
                                              static_cast<uint16_t>(actualCoreNum_), groupStride_, vectorLength_);
        int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        for (int64_t g = firstGroupForCore_; g <= lastGroupForCore_; ++g) {
            const float amax = merged.GetValue(g);
            quantScale.SetValue(g, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
        }
    } else {
        for (int64_t g = 0; g < numGroups_; ++g) {
            float amax = 0.0f;
            for (int64_t core = 0; core < actualCoreNum_; ++core) {
                const float part = groupMax.GetValue(core * groupStride_ + g);
                amax = part > amax ? part : amax;
            }
            merged.SetValue(g, amax);
            quantScale.SetValue(g, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
        }
    }
    inQueueGroupMax_.FreeTensor(groupMax);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::MergeAmax()
{
    if (coreIdx_ >= 1) {
        return;
    }
    // MergeScale already left the complete per-group maxima in maxLocal_.
    LocalTensor<float> merged = maxBuf_.Get<float>();

    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>(
        (__ubuf__ float*)merged.GetPhyAddr(), (__ubuf__ T*)amaxLocal.GetPhyAddr(), numGroups_, vectorLength_);
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, copyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicGroupRegbase<T, U, RoundMode>::EmitYScale()
{
    // MergeScale produces the complete per-group maxima on every active core.
    // Let core 1 write y_scale while core 0 converts and writes amax.
    if (coreIdx_ != (actualCoreNum_ > 1 ? 1 : 0)) {
        return;
    }
    // Scalar-to-vector ordering: for 2 <= numGroups <= 7 MergeScale writes
    // merged on the scalar pipe and this VF reads it — MergeAmax's S_V pair
    // only runs on core 0, so this path needs its own (RED-7 / KERNEL-10).
    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> yScale = yScaleBuf_.Get<float>();
    // T-2: the per-group scalar GetValue/SetValue loop became one named VF.
    // amax is a max of absolute values, so clamping at zero is the only
    // special case; dstTypeMax <= 0 means "no scaling" and yields all zeros.
    if (tilingData_->dstTypeMax > 0.0f) {
        asc_vf_call<GroupedQuantEmitYScaleVf<T, U, RoundMode>>(
            (__ubuf__ float*)merged.GetPhyAddr(), (__ubuf__ float*)yScale.GetPhyAddr(),
            static_cast<uint32_t>(numGroups_), 1.0f / tilingData_->dstTypeMax, vectorLength_);
    } else {
        Duplicate<float>(yScale, 0.0f, static_cast<int32_t>(numGroups_));
    }
    int32_t vectorToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
    DataCopyPad(yScaleGm_, yScale, copyParams);
}

} // namespace NsQuantMaxV2
#endif // QUANT_MAX_V2_DYNAMIC_GROUP_REGBASE_H
