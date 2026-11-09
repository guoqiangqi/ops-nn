/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_MAX_V2_REGBASE_H
#define QUANT_MAX_V2_REGBASE_H

#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

#include "kernel_operator.h"
#include "quant_max_v2_tilingdata.h"
#include "quant_max_v2_common.h"
#include "vf/quant_max_v2_vf.h"
#include "../inc/platform.h"

namespace NsQuantMaxV2 {
using namespace AscendC;

// QuantMode、HasGroup 在编译期选择特化，避免运行时分支和无用资源分配。
template <typename T, typename U, uint64_t RoundMode, uint64_t QuantMode, uint64_t HasGroup>
class QuantMaxV2Regbase;

// 动态分组：仅实例化该场景需要的缓冲和排程。
template <typename T, typename U, uint64_t RoundMode>
class QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>
    : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2Regbase(const QuantMaxV2TilingData* tilingData) : tilingData_(tilingData){};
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
    // 采用 4 个输入、3 个输出缓冲；BF16 使用位级求最大值，通用类型第二遍采用三块倒序预取。缓冲深度由已有消融结果选定。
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
    // 整块搬运复用预构建的描述符参数。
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale, GM_ADDR workspace)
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
    // 分组模板始终提供 groupList。
    groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax 为必选输出。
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
        // Host 按展平元素分核。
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

    // Process 通过标量 GetValue 读取 groupList，必须保证 MTE2 到标量流水的同步，仅 MTE2_V 不足。
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    int32_t eventIDMTE2ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool Reverse>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::Process()
{
    // 保留两种分核；轮转路径未在网络规格上稳定获益前，默认使用连续分核。
    if constexpr (IsSameType<T, bfloat16_t>::value && USE_CYCLIC_SCHEDULE) {
        // 连续多块摊薄组切换开销；组数较少时保留原路径及 BF16 暂存区容量。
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
    // 首遍缓存本核覆盖的组范围，第二遍直接复用，减少标量 UB 查找。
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
    // 累计边界可逐组传递：正序传递结束位置，倒序传递起始位置，每组只需一次 GetValue。
    int64_t groupStart = (firstGroup == 0) ? 0 : groupListLocal_.GetValue(firstGroup - 1) * dim1_;
    int64_t groupEndReverse = (lastGroup >= 0) ? groupListLocal_.GetValue(lastGroup) * dim1_ : 0;
    for (int64_t groupStep = firstGroup; groupStep <= lastGroup; ++groupStep) {
        int64_t g = Reverse ? firstGroup + lastGroup - groupStep : groupStep;
        int64_t groupEnd = 0;
        if constexpr (Reverse) {
            groupEnd = groupEndReverse; // 本组终点等于上一个较高编号组的起点。
        } else {
            groupEnd = groupListLocal_.GetValue(g) * dim1_;
        }
        int64_t groupStartCur = 0;
        if constexpr (Reverse) {
            groupStartCur = (g == 0) ? 0 : groupListLocal_.GetValue(g - 1) * dim1_;
            groupEndReverse = groupStartCur; // 下一较低编号组的终点等于本组起点。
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
            // 预取深度必须小于输入缓冲数，否则 AllocTensor 可能等待尚未执行的 Compute 而死锁；BF16
            // 保持三块预取、两块延迟写回。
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
            // 正序同样采用三块预取：先填充，再逐轮补充，充分利用四个输入缓冲。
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

    // SyncAll 前等局部最大值写回完成；归并随后会覆盖 maxBuf_，而 SyncAll 本身不保证本核 MTE3
    // 已读完，需避免写后读依赖冲突。
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <int64_t ChunkTiles, bool Reverse>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::ProcessCyclic()
{
    static_assert(ChunkTiles > 0, "A cyclic chunk must contain at least one tile");
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    // 参考双轴量化跨组连续编号并轮转分块；每核保留各组局部最大值。整组量化仍需跨核归并，不能直接省略。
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
            // 保持首遍分块归属，第二遍按组倒序消费，以复用末尾热数据。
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

    // SyncAll 前等待局部最大值写回完成，防止归并覆盖仍由 MTE3 读取的 maxBuf_。
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool WriteY, bool ComputeMax>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::Compute(
    int64_t dataCount, int64_t groupIndex)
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC,
                                         TPL_GROUP_MODE_GROUP>::FinalizeDynamicBf16GroupMax(int64_t groupIndex)
{
    uint32_t count = static_cast<uint32_t>(tileMaxCount_);
    const uint32_t vlB16 = VF_BYTES / sizeof(uint16_t);

    // 不同 VF 在向量流水上的 UB 存取有序，收尾 VF 可直接读取逐 tile 结果，无需增加标量 V_S 等待。
    asc_vf_call<GroupedQuantBf16GroupMaxVf<T, U, RoundMode>>(
        (__ubuf__ uint16_t*)bf16TileMaxBuf_.Get<uint16_t>().GetPhyAddr(),
        (__ubuf__ float*)maxLocal_.GetPhyAddr() + groupIndex, count, vlB16);
    tileMaxCount_ = 0;
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC,
                                         TPL_GROUP_MODE_GROUP>::ComputeDynamicBf16Max(int64_t dataCount)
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::CopyInX(
    int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    // 组段起点可能不对齐，统一使用带填充搬运；32 字节对齐的快速搬运仅用于不分组模板。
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::CopyOutY(
    int64_t yLen, int64_t yOutOffset)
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::MergeScale()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    if (numGroups_ == 1) {
        // 单组矩阵行连续且按 32 字节对齐。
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
        // 每核单组最大值的填充位置为零，直接归约连续矩阵，替代标量跨步读取。
        asc_vf_call<GroupedQuantMergeSingleGroupVf>(
            (__ubuf__ float*)groupMax.GetPhyAddr(), (__ubuf__ float*)merged.GetPhyAddr(),
            static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
        int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        const float amax = merged.GetValue(0);
        quantScale.SetValue(0, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
    } else if (numGroups_ >= FLOAT_ALIGN_ELEM) {
        // 普通计算核只归并本核覆盖的组；核 0 输出 amax、核 1 输出 y_scale，仍归并全部组。MTE2 保持搬入完整矩阵，仅减少
        // VF 的跨步加载。
        const bool needFullRange = (coreIdx_ == 0) || (coreIdx_ == 1 && actualCoreNum_ > 1);
        const int64_t vfStart = needFullRange ? 0 : firstGroupForCore_;
        const int64_t vfLen = needFullRange ? numGroups_ : (lastGroupForCore_ - firstGroupForCore_ + 1);
        // 保持原矩阵行跨度，从 vfStart 列开始处理 vfLen 组。vfStart 向下对齐到向量长度，避免整向量加载越过行尾。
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::MergeAmax()
{
    if (coreIdx_ >= 1) {
        return;
    }
    // MergeScale 已在 maxLocal_ 留下完整的逐组最大值。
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_GROUP>::EmitYScale()
{
    // 核 1 写 y_scale，与核 0 转换并写 amax 并行；所有活跃核已在 MergeScale 得到完整逐组最大值。
    if (coreIdx_ != (actualCoreNum_ > 1 ? 1 : 0)) {
        return;
    }
    // 2 至 7 组时由标量写归并结果，此 VF 读取前需要独立的 S_V 同步；核 0 的 MergeAmax 同步不能覆盖核 1。
    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> yScale = yScaleBuf_.Get<float>();
    // 用 VF 替代逐组标量读写；amax 非负，dstTypeMax <= 0 时 y_scale 为零。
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

// 动态不分组：仅实例化该场景需要的缓冲和排程。
template <typename T, typename U, uint64_t RoundMode>
class QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>
    : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2Regbase(const QuantMaxV2TilingData* tilingData) : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    template <bool Reverse>
    __aicore__ inline void Process();
    __aicore__ inline void MergeScale();
    __aicore__ inline void MergeAmax();
    __aicore__ inline void EmitYScale();

private:
    template <bool WriteY, bool ComputeMax>
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void ComputeDynamicBf16Max(int64_t dataCount);
    __aicore__ inline void FinalizeDynamicBf16GroupMax();
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    // 与动态分组模板一致，使用 4 个输入、3 个输出缓冲。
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
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> yScaleBuf_;
    TBuf<TPosition::VECCALC> bf16TileMaxBuf_;
    TQue<QuePosition::VECIN, NUM_ONE_QUEUE> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, NUM_ONE_QUEUE> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> yScaleGm_;
    GlobalTensor<float> coreGroupMaxGm_;
    LocalTensor<float> scaleLocal_;
    LocalTensor<float> maxLocal_;

    const QuantMaxV2TilingData* tilingData_;
    int32_t coreIdx_ = 0;
    float scaleValue_ = 0.0f;
    int64_t groupStride_ = 0; // 固定单组，按 8 个 float 对齐。
    uint16_t vectorLength_ = 0;
    // 整块搬运复用预构建的描述符参数。
    DataCopyExtParams fullInParams_;
    DataCopyExtParams fullOutParams_;
    int64_t totalCoreNum_;
    int64_t ubFactor_;
    int64_t actualCoreNum_;
    int64_t blockTailCoreNum_;
    int64_t blockFactor_;
    int64_t blockTailFactor_;
    int64_t coreStart_ = 0;
    int64_t loopNum_ = 0;
    int64_t loopTail_ = 0;
    int64_t tileCount_ = 0;
    int64_t tileMaxCount_ = 0;
    // 记录 MergeScale 中已预取的第二遍倒序块数。
    int64_t kIssued_ = 0;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale, GM_ADDR workspace)
{
    (void)scale;
    (void)groupList;
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    groupStride_ = FLOAT_ALIGN_ELEM; // 单组结果填充到 8 个 float。
    totalCoreNum_ = tilingData_->totalCoreNum;
    ubFactor_ = tilingData_->ubFactor;
    fullInParams_ = DataCopyExtParams{1, static_cast<uint32_t>(ubFactor_ * sizeof(T)), 0, 0, 0};
    fullOutParams_ = DataCopyExtParams{1, static_cast<uint32_t>(ubFactor_ * sizeof(U)), 0, 0, 0};
    actualCoreNum_ = tilingData_->actualCoreNum;
    blockTailCoreNum_ = tilingData_->blockTailCoreNum;
    blockFactor_ = tilingData_->blockFactor;
    blockTailFactor_ = tilingData_->blockTailFactor;
    vectorLength_ = VF_BYTES / sizeof(float);
    if (coreIdx_ < actualCoreNum_) {
        const int64_t normalCoreNum = actualCoreNum_ - blockTailCoreNum_;
        if (coreIdx_ < normalCoreNum) {
            coreStart_ = coreIdx_ * blockFactor_;
            loopNum_ = tilingData_->tensorBlockLoopNum;
            loopTail_ = tilingData_->tensorBlockLoopTail;
            tileCount_ = tilingData_->tensorBlockTileCount;
        } else {
            coreStart_ = tilingData_->tensorTailCoreStart + (coreIdx_ - normalCoreNum) * blockTailFactor_;
            loopNum_ = tilingData_->tensorTailLoopNum;
            loopTail_ = tilingData_->tensorTailLoopTail;
            tileCount_ = tilingData_->tensorTailTileCount;
        }
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax 为必选输出。
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    yScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                    groupStride_ * totalCoreNum_);

    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, OUTPUT_BUFFER_NUM, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, sizeof(float));
    pipe_.InitBuffer(maxBuf_, groupStride_ * sizeof(float));
    pipe_.InitBuffer(yScaleBuf_, groupStride_ * sizeof(float));
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        pipe_.InitBuffer(bf16TileMaxBuf_, tilingData_->tensorBf16TileMaxBufferSize);
    }
    pipe_.InitBuffer(inQueueGroupMax_, NUM_ONE_QUEUE, groupStride_ * totalCoreNum_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, NUM_ONE_QUEUE, groupStride_ * sizeof(T));

    scaleLocal_ = scaleBuf_.Get<float>();
    maxLocal_ = maxBuf_.Get<float>();

    Duplicate<float>(maxLocal_, 0.0f, groupStride_);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool Reverse>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::Process()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    scaleLocal_ = scaleBuf_.Get<float>();

    // 首遍、归并期间预取和第二遍共用 Host 排程。
    const int64_t segStart = coreStart_;
    const int64_t ubFactor = ubFactor_;
    const int64_t loopNum = loopNum_;
    const int64_t loopTail = loopTail_;
    const int64_t tileCount = tileCount_;

    if constexpr (!Reverse && IsSameType<T, bfloat16_t>::value) {
        tileMaxCount_ = 0;
    }

    if constexpr (Reverse) {
        // 整个张量仅有一个量化系数，只读一次。
        scaleValue_ = scaleLocal_.GetValue(0);
        // 输入缓冲数必须大于预取深度，避免额外 AllocTensor 阻塞导致死锁。
        constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
        constexpr int64_t outputDelay = OUTPUT_BUFFER_NUM - 1;
        if (tileCount != 0) {
            const int64_t lastTile = tileCount - 1;
            // MergeScale 已预取 kIssued_ 块，第二遍从此处补充；若未预取，则从零开始。
            for (int64_t revSeed = kIssued_; revSeed < tileCount && revSeed < prefetchDepth; ++revSeed) {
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
                Compute<true, false>(tileLen);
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
        // 正序使用三块预取，先填充再补充，充分利用四个输入缓冲。
        constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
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
            Compute<false, true>((i == loopNum) ? loopTail : ubFactor);
        }
    }

    if constexpr (!Reverse && IsSameType<T, bfloat16_t>::value) {
        FinalizeDynamicBf16GroupMax();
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

    // SyncAll 前等写回完成，防止归并提前覆盖仍由 MTE3 读取的 maxBuf_。
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool WriteY, bool ComputeMax>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::Compute(
    int64_t dataCount)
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
        static_cast<uint32_t>(dataCount), 0, vectorLength_);

    inQueueX_.FreeTensor(xLocal);
    if constexpr (WriteY) {
        outQueueY_.EnQue(outLocal);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void
QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::FinalizeDynamicBf16GroupMax()
{
    uint32_t count = static_cast<uint32_t>(tileMaxCount_);
    const uint32_t vlB16 = VF_BYTES / sizeof(uint16_t);

    // 跨 VF 的 UB 存取在向量流水有序，无需额外的标量 V_S 等待。
    asc_vf_call<GroupedQuantBf16GroupMaxVf<T, U, RoundMode>>(
        (__ubuf__ uint16_t*)bf16TileMaxBuf_.Get<uint16_t>().GetPhyAddr(), (__ubuf__ float*)maxLocal_.GetPhyAddr(),
        count, vlB16);
    tileMaxCount_ = 0;
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC,
                                         TPL_GROUP_MODE_TENSOR>::ComputeDynamicBf16Max(int64_t dataCount)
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::CopyInX(
    int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    constexpr int64_t alignElements = ALIGN_BYTES / sizeof(T);
    // 核内段的起点满足 32 字节对齐时使用快速搬运；不同类型的 blockFactor 不保证均对齐，必须运行时校验。
    if (xLen % alignElements == 0 && xInOffset % alignElements == 0) {
        DataCopy<T>(xLocal, xGm_[xInOffset], xLen);
    } else if (xLen == ubFactor_) {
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::CopyOutY(
    int64_t yLen, int64_t yOutOffset)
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::MergeScale()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    // 不分组路径的核间矩阵连续且按 32 字节对齐。
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    DataCopy<float>(groupMax, coreGroupMaxGm_, actualCoreNum_ * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    // 等待归并矩阵前先发射独立的第二遍 X 预取。MTE2_S
    // 标志先于这些搬运提交，仅等待矩阵完成；跨核同步已完成，保持四缓冲、三块预取。
    if (coreIdx_ < actualCoreNum_) {
        const int64_t coreStartN2 = coreStart_;
        const int64_t loopNumN2 = loopNum_;
        const int64_t loopTailN2 = loopTail_;
        const int64_t tileCountN2 = tileCount_;
        constexpr int64_t kPrefetchDepth = BUFFER_NUM - 1;
        kIssued_ = 0;
        for (int64_t s = 0; s < tileCountN2 && s < kPrefetchDepth; ++s) {
            const int64_t seedIdx = tileCountN2 - 1 - s;
            const int64_t seedLen = (seedIdx == loopNumN2 && loopTailN2 != 0) ? loopTailN2 : ubFactor_;
            CopyInX(seedLen, coreStartN2 + seedIdx * ubFactor_);
            ++kIssued_;
        }
    }

    groupMax = inQueueGroupMax_.DeQue<float>();
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

    LocalTensor<float> quantScale = scaleBuf_.Get<float>();
    LocalTensor<float> merged = maxBuf_.Get<float>();
    // 单组最大值的填充位置为零，用连续向量归约替代逐核标量跨步读取。
    asc_vf_call<GroupedQuantMergeSingleGroupVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                                (__ubuf__ float*)merged.GetPhyAddr(),
                                                static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
    int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
    WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
    const float amax = merged.GetValue(0);
    quantScale.SetValue(0, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
    inQueueGroupMax_.FreeTensor(groupMax);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::MergeAmax()
{
    if (coreIdx_ >= 1) {
        return;
    }
    // MergeScale 已在 maxLocal_ 留下单组最大值。
    LocalTensor<float> merged = maxBuf_.Get<float>();

    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>((__ubuf__ float*)merged.GetPhyAddr(),
                                                         (__ubuf__ T*)amaxLocal.GetPhyAddr(), 1, vectorLength_);
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, copyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_DYNAMIC, TPL_GROUP_MODE_TENSOR>::EmitYScale()
{
    // 核 1 写 y_scale，与核 0 转换和写 amax 并行。
    if (coreIdx_ != (actualCoreNum_ > 1 ? 1 : 0)) {
        return;
    }
    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> yScale = yScaleBuf_.Get<float>();
    // VF 生成 y_scale；amax 非负，dstTypeMax <= 0 时输出全零。
    if (tilingData_->dstTypeMax > 0.0f) {
        asc_vf_call<GroupedQuantEmitYScaleVf<T, U, RoundMode>>((__ubuf__ float*)merged.GetPhyAddr(),
                                                               (__ubuf__ float*)yScale.GetPhyAddr(), 1,
                                                               1.0f / tilingData_->dstTypeMax, vectorLength_);
    } else {
        Duplicate<float>(yScale, 0.0f, 1);
    }
    int32_t vectorToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(yScaleGm_, yScale, copyParams);
}

// 静态分组：仅实例化该场景需要的缓冲和排程。
template <typename T, typename U, uint64_t RoundMode>
class QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>
    : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2Regbase(const QuantMaxV2TilingData* tilingData) : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    __aicore__ inline bool UsesWholeGroupSchedule() const
    {
        return IsSameType<T, bfloat16_t>::value && numGroups_ >= 16 && numGroups_ <= actualCoreNum_;
    }
    __aicore__ inline void ProcessWholeGroup();
    __aicore__ inline void MergeOwnedGroup();
    // 静态模式量化时同步计算 amax。
    __aicore__ inline void Process();
    template <int64_t ChunkTiles>
    __aicore__ inline void ProcessCyclic();
    __aicore__ inline void MergeAmax();

private:
    // 前 8 个归并核分别归约核间矩阵的连续片段，将各组局部最大值写入 slabMaxGm_。
    __aicore__ inline void MergeAmaxSlab();

private:
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount, int64_t groupIndex);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    // 输入预取深度为 X_BUFFER_NUM - 1，使搬运与计算重叠；输出延后一块写回。
    constexpr static bool USE_CYCLIC_SCHEDULE = false;
    constexpr static int32_t X_BUFFER_NUM = 4;
    constexpr static int32_t Y_BUFFER_NUM = 2;
    constexpr static int32_t NUM_ONE_QUEUE = 1;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float); // 8
    // 分层归并使用 8 个归并核，在核间矩阵后追加 [8][groupStride] 暂存区。
    constexpr static int32_t MERGE_SLAB_COUNT = 8;
    constexpr static int64_t MERGE_SLAB_MIN_GROUPS = 64;

    TPipe pipe_;
    TQue<QuePosition::VECIN, X_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, Y_BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> groupListBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TQue<QuePosition::VECIN, NUM_ONE_QUEUE> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, NUM_ONE_QUEUE> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<int64_t> groupListGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> coreGroupMaxGm_;
    // 分层归并暂存区紧接核间矩阵，大小为 8 * groupStride 个 float。
    GlobalTensor<float> slabMaxGm_;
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
    // 整块搬运复用预构建的描述符参数。
    DataCopyExtParams fullInParams_;
    DataCopyExtParams fullOutParams_;
    int64_t totalCoreNum_;
    int64_t ubFactor_;
    int64_t actualCoreNum_;
    int64_t blockTailCoreNum_;
    int64_t blockFactor_;
    int64_t blockTailFactor_;
    int64_t ownedGroup_ = -1;
    int64_t ownedFirstCore_ = 0;
    int64_t ownedCoreCount_ = 1;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale, GM_ADDR workspace)
{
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
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    // 分组模板始终提供 groupList。
    groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax 必选，始终分配归并 workspace。
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                    groupStride_ * totalCoreNum_);
    // 分层归并暂存区位于 workspace 核间矩阵之后。
    slabMaxGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE + groupStride_ * totalCoreNum_ * sizeof(float)),
        MERGE_SLAB_COUNT * groupStride_);

    pipe_.InitBuffer(inQueueX_, X_BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, Y_BUFFER_NUM, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, numGroups_ * sizeof(float));
    pipe_.InitBuffer(groupListBuf_, numGroups_ * sizeof(int64_t));
    pipe_.InitBuffer(maxBuf_,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(float));
    // 归并核最多读 ceil(cores/8) 行，最终读 8 行；归并队列按该上限分配。Host 的 CalcUbFactor
    // 使用相同条件，保守按总核数估算。
    const bool mergeHierarchical = numGroups_ >= MERGE_SLAB_MIN_GROUPS && actualCoreNum_ > MERGE_SLAB_COUNT;
    const int64_t mergeRows = mergeHierarchical ? (actualCoreNum_ + MERGE_SLAB_COUNT - 1) / MERGE_SLAB_COUNT :
                                                  actualCoreNum_;
    pipe_.InitBuffer(inQueueGroupMax_, NUM_ONE_QUEUE, mergeRows * groupStride_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, NUM_ONE_QUEUE,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(T));

    scaleLocal_ = scaleBuf_.Get<float>();
    groupListLocal_ = groupListBuf_.Get<int64_t>();
    maxLocal_ = maxBuf_.Get<float>();

    DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleLocal_, scaleGm_[0], scaleCopyParams, {false, 0, 0, 0});

    DataCopyExtParams groupListCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(groupListLocal_, groupListGm_[0], groupListCopyParams, {false, 0, 0, 0});

    Duplicate<float>(maxLocal_, 0.0f, groupStride_);

    // Process 通过标量读取 scale/groupList，必须保证 MTE2 到标量流水的同步，仅 MTE2_V 不足。
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    int32_t eventIDMTE2ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::Process()
{
    if (UsesWholeGroupSchedule()) {
        ProcessWholeGroup();
        return;
    }
    // 默认保留原分核；轮转分块作为独立实验保留，便于后续调优。
    if constexpr (IsSameType<T, bfloat16_t>::value && USE_CYCLIC_SCHEDULE) {
        // 连续多块摊薄组切换开销；组数较少时保留原路径及 BF16 暂存区容量。
        if (numGroups_ >= 16) {
            ProcessCyclic<16>();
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
    // groupList 为累计结束行号，两端边界均单调不减。
    int64_t firstGroup = 0;
    int64_t lastGroup = 0;
    if (numGroups_ > 1) {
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
    // 将本组终点传递为下一组起点，减少一次标量 GetValue。
    int64_t groupStart = (firstGroup == 0) ? 0 : groupListLocal_.GetValue(firstGroup - 1) * dim1_;
    for (int64_t groupStep = firstGroup; groupStep <= lastGroup; ++groupStep) {
        int64_t g = groupStep;
        int64_t groupEnd = groupListLocal_.GetValue(g) * dim1_;
        int64_t segStart = (coreStart > groupStart) ? coreStart : groupStart;
        int64_t segEnd = (coreEnd < groupEnd) ? coreEnd : groupEnd;
        int64_t segLen = segEnd - segStart;
        groupStart = groupEnd;

        if (segLen <= 0) {
            continue;
        }

        scaleValue_ = scaleLocal_.GetValue(g);
        const int64_t ubFactor = ubFactor_;
        const int64_t loopNum = QuantMaxExactDivide(segLen, ubFactor, tilingData_->tileDivReciprocal);
        const int64_t loopTail = segLen - loopNum * ubFactor;

        // 先预取 PREFETCH_DEPTH 块，再每轮补充一块；显式计算块长度，避免设备代码使用 lambda。
        constexpr int64_t PREFETCH_DEPTH = X_BUFFER_NUM - 1;
        constexpr int64_t OUTPUT_DELAY = Y_BUFFER_NUM - 1;
        const int64_t tileCount = loopNum + (loopTail != 0);
        for (int64_t s = 0; s < tileCount && s < PREFETCH_DEPTH; ++s) {
            const int64_t seedLen = (s == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyInX(seedLen, segStart + s * ubFactor);
        }
        for (int64_t i = 0; i < tileCount; ++i) {
            if (i + PREFETCH_DEPTH < tileCount) {
                const int64_t next = i + PREFETCH_DEPTH;
                const int64_t nextLen = (next == loopNum && loopTail != 0) ? loopTail : ubFactor;
                CopyInX(nextLen, segStart + next * ubFactor);
            }
            const int64_t curLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
            Compute(curLen, g);
            if (i >= OUTPUT_DELAY) {
                const int64_t prev = i - OUTPUT_DELAY;
                const int64_t prevLen = (prev == loopNum && loopTail != 0) ? loopTail : ubFactor;
                CopyOutY(prevLen, segStart + prev * ubFactor);
            }
        }
        const int64_t drainFrom = tileCount > OUTPUT_DELAY ? tileCount - OUTPUT_DELAY : 0;
        for (int64_t i = drainFrom; i < tileCount; ++i) {
            const int64_t drainLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyOutY(drainLen, segStart + i * ubFactor);
        }
    }

    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // SyncAll 前等写回完成；MergeAmax 会覆盖 maxBuf_，需防止 MTE3 仍在读取，跨核屏障本身不能替代该等待。
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void
QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::ProcessWholeGroup()
{
    // 每个完整组仅有一个写者，amax不经过核间矩阵或跨核归并。
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    const int64_t totalRows = groupListLocal_.GetValue(numGroups_ - 1);
    int64_t low = (totalRows + actualCoreNum_ - 1) / actualCoreNum_;
    if (low < 1) {
        low = 1;
    }
    int64_t high = totalRows > low ? totalRows : low;
    // 寻找可放进现有核数的最小单核行数，兼顾大组拆分与小组独占。
    while (low < high) {
        const int64_t middle = (low + high) / 2;
        int64_t required = 0;
        int64_t previous = 0;
        for (int64_t k = 0; k < numGroups_; ++k) {
            const int64_t boundary = groupListLocal_.GetValue(k);
            const int64_t rows = boundary - previous;
            const int64_t cores = (rows + middle - 1) / middle;
            required += cores > 0 ? cores : 1;
            previous = boundary;
        }
        if (required <= actualCoreNum_) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    int64_t groupBegin = 0;
    int64_t begin = 0;
    int64_t end = 0;
    int64_t g = 0;
    int64_t first = 0;
    // 各组连续分配贡献核；空组保留一位写者，未用核仍参加入口屏障。
    for (; g < numGroups_; ++g) {
        const int64_t groupEnd = groupListLocal_.GetValue(g);
        const int64_t count = (groupEnd - groupBegin + low - 1) / low;
        const int64_t after = first + (count > 0 ? count : 1);
        if (coreIdx_ >= first && coreIdx_ < after) {
            ownedGroup_ = g;
            ownedFirstCore_ = first;
            ownedCoreCount_ = after - first;
            const int64_t elements = (groupEnd - groupBegin) * dim1_;
            const int64_t units = (elements + ALIGN_BYTES - 1) / ALIGN_BYTES;
            const int64_t rank = coreIdx_ - first;
            const int64_t left = units * rank / ownedCoreCount_ * ALIGN_BYTES;
            int64_t right = units * (rank + 1) / ownedCoreCount_ * ALIGN_BYTES;
            if (right > elements) {
                right = elements;
            }
            begin = groupBegin * dim1_ + (left < elements ? left : elements);
            end = groupBegin * dim1_ + right;
            break;
        }
        groupBegin = groupEnd;
        first = after;
    }
    if (ownedGroup_ < 0) {
        return;
    }
    const int64_t length = end - begin;
    scaleValue_ = scaleLocal_.GetValue(g);
    const int64_t full = length / ubFactor_;
    const int64_t tail = length - full * ubFactor_;
    const int64_t tiles = full + (tail != 0);
    constexpr int64_t depth = X_BUFFER_NUM - 1;
    for (int64_t i = 0; i < tiles && i < depth; ++i) {
        CopyInX(i == full ? tail : ubFactor_, begin + i * ubFactor_);
    }
    for (int64_t i = 0; i < tiles; ++i) {
        if (i + depth < tiles) {
            const int64_t next = i + depth;
            CopyInX(next == full ? tail : ubFactor_, begin + next * ubFactor_);
        }
        Compute(i == full ? tail : ubFactor_, g);
        if (i > 0) {
            CopyOutY(ubFactor_, begin + (i - 1) * ubFactor_);
        }
    }
    if (tiles > 0) {
        CopyOutY(tail != 0 ? tail : ubFactor_, begin + (tiles - 1) * ubFactor_);
    }
    if (ownedCoreCount_ > 1) {
        int32_t vectorToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
        SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
        WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
        DataCopyExtParams params{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
        DataCopyPad(coreGroupMaxGm_[coreIdx_ * groupStride_], maxLocal_, params);
        int32_t mte3ToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
        SetFlag<AscendC::HardEvent::MTE3_S>(mte3ToScalar);
        WaitFlag<AscendC::HardEvent::MTE3_S>(mte3ToScalar);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void
QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::MergeOwnedGroup()
{
    if (ownedGroup_ < 0 || coreIdx_ != ownedFirstCore_) {
        return;
    }
    const int64_t g = ownedGroup_;
    if (ownedCoreCount_ > 1) {
        // 仅组首核读取本组贡献核；单核组完全不写、不读局部max矩阵。
        LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
        DataCopy(groupMax, coreGroupMaxGm_[ownedFirstCore_ * groupStride_], ownedCoreCount_ * groupStride_);
        inQueueGroupMax_.EnQue(groupMax);
        groupMax = inQueueGroupMax_.DeQue<float>();
        asc_vf_call<GroupedQuantMergeAmaxVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                             (__ubuf__ float*)maxLocal_.GetPhyAddr(), numGroups_,
                                             static_cast<uint16_t>(ownedCoreCount_), groupStride_, vectorLength_);
        inQueueGroupMax_.FreeTensor(groupMax);
    }
    LocalTensor<T> result = outQueueAmax_.AllocTensor<T>();
    int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
    WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
    const uint32_t maxBits = maxLocal_.template ReinterpretCast<uint32_t>().GetValue(g);
    result.template ReinterpretCast<uint16_t>().SetValue(0, static_cast<uint16_t>(maxBits >> 16));
    int32_t scalarToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3);
    SetFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
    WaitFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
    outQueueAmax_.EnQue(result);
    result = outQueueAmax_.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_[g], result, params);
    outQueueAmax_.FreeTensor(result);
}

template <typename T, typename U, uint64_t RoundMode>
template <int64_t ChunkTiles>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::ProcessCyclic()
{
    static_assert(ChunkTiles > 0, "A cyclic chunk must contain at least one tile");
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    // 参考双轴量化跨组连续编号并轮转分块；每核保留各组局部最大值，整组量化仍需跨核归并。
    int64_t globalChunkBase = 0;
    int64_t groupStart = 0;
    for (int64_t g = 0; g < numGroups_; ++g) {
        const int64_t groupEnd = groupListLocal_.GetValue(g) * dim1_;
        const int64_t groupLen = groupEnd - groupStart;
        const int64_t tiles = QuantMaxExactDivide(groupLen + ubFactor_ - 1, ubFactor_, tilingData_->tileDivReciprocal);
        const int64_t chunks = (tiles + ChunkTiles - 1) / ChunkTiles;
        const int64_t baseRemainder = globalChunkBase - QuantMaxExactDivide(globalChunkBase, actualCoreNum_,
                                                                            tilingData_->coreDivReciprocal) *
                                                            actualCoreNum_;
        const int64_t firstUnwrapped = coreIdx_ - baseRemainder + actualCoreNum_;
        const int64_t first = firstUnwrapped >= actualCoreNum_ ? firstUnwrapped - actualCoreNum_ : firstUnwrapped;
        globalChunkBase += chunks;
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
        scaleValue_ = scaleLocal_.GetValue(g);
        constexpr int64_t prefetchDepth = X_BUFFER_NUM - 1;
        constexpr int64_t outputDelay = Y_BUFFER_NUM - 1;
        for (int64_t s = 0; s < ownedTiles && s < prefetchDepth; ++s) {
            const int64_t seedLogical = s;
            const int64_t seedTile = (first + (seedLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                     seedLogical % ChunkTiles;
            const int64_t seedOffset = groupStart + seedTile * ubFactor_;
            const int64_t seedLen = (groupEnd - seedOffset < ubFactor_) ? groupEnd - seedOffset : ubFactor_;
            CopyInX(seedLen, seedOffset);
        }
        for (int64_t i = 0; i < ownedTiles; ++i) {
            if (i + prefetchDepth < ownedTiles) {
                const int64_t nextLogical = i + prefetchDepth;
                const int64_t nextTile = (first + (nextLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                         nextLogical % ChunkTiles;
                const int64_t nextOffset = groupStart + nextTile * ubFactor_;
                const int64_t nextLen = (groupEnd - nextOffset < ubFactor_) ? groupEnd - nextOffset : ubFactor_;
                CopyInX(nextLen, nextOffset);
            }
            const int64_t curLogical = i;
            const int64_t curTile = (first + (curLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                    curLogical % ChunkTiles;
            const int64_t curOffset = groupStart + curTile * ubFactor_;
            const int64_t curLen = (groupEnd - curOffset < ubFactor_) ? groupEnd - curOffset : ubFactor_;
            Compute(curLen, g);
            if (i >= outputDelay) {
                const int64_t outLogical = i - outputDelay;
                const int64_t outTile = (first + (outLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                        outLogical % ChunkTiles;
                const int64_t outOffset = groupStart + outTile * ubFactor_;
                const int64_t outLen = (groupEnd - outOffset < ubFactor_) ? groupEnd - outOffset : ubFactor_;
                CopyOutY(outLen, outOffset);
            }
        }
        const int64_t drainFrom = ownedTiles > outputDelay ? ownedTiles - outputDelay : 0;
        for (int64_t i = drainFrom; i < ownedTiles; ++i) {
            const int64_t drainLogical = i;
            const int64_t drainTile = (first + (drainLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                      drainLogical % ChunkTiles;
            const int64_t drainOffset = groupStart + drainTile * ubFactor_;
            const int64_t drainLen = (groupEnd - drainOffset < ubFactor_) ? groupEnd - drainOffset : ubFactor_;
            CopyOutY(drainLen, drainOffset);
        }
        groupStart = groupEnd;
    }
    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // SyncAll 前等待写回完成，避免 MergeAmax 覆盖仍由 MTE3 读取的 maxBuf_。
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::CopyInX(
    int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    // 组段可能未对齐，统一使用带填充搬运；对齐快速搬运仅用于不分组模板。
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::Compute(
    int64_t dataCount, int64_t groupIndex)
{
    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.template AllocTensor<U>();

    asc_vf_call<GroupedQuantComputeVf<T, U, RoundMode, true, true>>(
        (__ubuf__ T*)xLocal.GetPhyAddr(), (__ubuf__ U*)outLocal.GetPhyAddr(), (__ubuf__ float*)maxLocal_.GetPhyAddr(),
        scaleValue_, static_cast<uint32_t>(dataCount), groupIndex, vectorLength_);

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::CopyOutY(
    int64_t yLen, int64_t yOutOffset)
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::MergeAmaxSlab()
{
    // 前 MERGE_SLAB_COUNT 个核分别归约核间矩阵连续片段，将逐组局部最大值写入 GM。
    if (coreIdx_ >= MERGE_SLAB_COUNT || coreIdx_ >= actualCoreNum_) {
        return;
    }
    const int64_t slabCores = (actualCoreNum_ + MERGE_SLAB_COUNT - 1) / MERGE_SLAB_COUNT;
    const int64_t slabStart = coreIdx_ * slabCores;
    int64_t slabEnd = slabStart + slabCores;
    if (slabEnd > actualCoreNum_) {
        slabEnd = actualCoreNum_;
    }
    const int64_t slabLen = slabEnd - slabStart;
    if (slabLen <= 0) {
        return;
    }

    LocalTensor<float> slabLocal = maxBuf_.Get<float>();
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    DataCopy<float>(groupMax, coreGroupMaxGm_[slabStart * groupStride_], slabLen * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
    groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

    if (numGroups_ >= FLOAT_ALIGN_ELEM) {
        asc_vf_call<GroupedQuantMergeAmaxVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                             (__ubuf__ float*)slabLocal.GetPhyAddr(), numGroups_,
                                             static_cast<uint16_t>(slabLen), groupStride_, vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    } else {
        for (int64_t g = 0; g < numGroups_; ++g) {
            float maximum = 0.0f;
            for (int64_t core = 0; core < slabLen; ++core) {
                const float part = groupMax.GetValue(core * groupStride_ + g);
                maximum = part > maximum ? part : maximum;
            }
            slabLocal.SetValue(g, maximum);
        }
    }
    inQueueGroupMax_.FreeTensor(groupMax);

    int32_t vectorToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    DataCopyExtParams slabCopyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(slabMaxGm_[coreIdx_ * groupStride_], slabLocal, slabCopyParams);
    // 第二次 SyncAll 前等待写回，避免 slabMaxGm_ 的读写冲突。
    int32_t mte3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_GROUP>::MergeAmax()
{
    // 组数至少 64 时启用 8 片分层归并，避免小组数引入额外开销。
    const bool useHierarchical = numGroups_ >= MERGE_SLAB_MIN_GROUPS && actualCoreNum_ > MERGE_SLAB_COUNT;

    if (useHierarchical) {
        if (coreIdx_ == 0) {
            MergeAmaxSlab(); // 核 0 同时负责第一个片段归并。
        } else {
            MergeAmaxSlab();
        }
        // 所有核均到达第二次屏障，非归并核直接通过。
        SyncAll();

        if (coreIdx_ >= 1) {
            return;
        }
        // 核 0 连续读入 8 个片段的逐组最大值，并完成最终归并。
        LocalTensor<float> merged = maxBuf_.Get<float>();
        LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
        int32_t slabCount = (actualCoreNum_ + MERGE_SLAB_COUNT - 1) / MERGE_SLAB_COUNT;
        // 有效片段数；尾部片段可能没有数据。
        int32_t effSlabs = static_cast<int32_t>((actualCoreNum_ + slabCount - 1) / slabCount);
        DataCopy<float>(groupMax, slabMaxGm_, effSlabs * groupStride_);
        inQueueGroupMax_.EnQue(groupMax);
        groupMax = inQueueGroupMax_.DeQue<float>();
        int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
        SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
        WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

        asc_vf_call<GroupedQuantMergeAmaxVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                             (__ubuf__ float*)merged.GetPhyAddr(), numGroups_,
                                             static_cast<uint16_t>(effSlabs), groupStride_, vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        inQueueGroupMax_.FreeTensor(groupMax);

        int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
        SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
        WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

        LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
        asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>(
            (__ubuf__ float*)merged.GetPhyAddr(), (__ubuf__ T*)amaxLocal.GetPhyAddr(), numGroups_, vectorLength_);
        outQueueAmax_.EnQue(amaxLocal);
        amaxLocal = outQueueAmax_.DeQue<T>();
        DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(T)), 0, 0, 0};
        DataCopyPad(amaxGm_, amaxLocal, amaxCopyParams);
        outQueueAmax_.FreeTensor(amaxLocal);
        return;
    }

    // 组数或核数较少时使用原单核归并。
    if (coreIdx_ >= 1) {
        return;
    }
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    // 核间矩阵连续，单次搬运替代逐核描述符；groupStride 按 8 个 float 对齐。
    DataCopy<float>(groupMax, coreGroupMaxGm_, actualCoreNum_ * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
    groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    if (numGroups_ == 1) {
        asc_vf_call<GroupedQuantMergeSingleGroupVf>(
            (__ubuf__ float*)groupMax.GetPhyAddr(), (__ubuf__ float*)merged.GetPhyAddr(),
            static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    } else if (numGroups_ >= FLOAT_ALIGN_ELEM) {
        asc_vf_call<GroupedQuantMergeAmaxVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                             (__ubuf__ float*)merged.GetPhyAddr(), numGroups_,
                                             static_cast<uint16_t>(actualCoreNum_), groupStride_, vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    } else {
        for (int64_t g = 0; g < numGroups_; ++g) {
            float maximum = 0.0f;
            for (int64_t core = 0; core < actualCoreNum_; ++core) {
                const float part = groupMax.GetValue(core * groupStride_ + g);
                maximum = part > maximum ? part : maximum;
            }
            merged.SetValue(g, maximum);
        }
    }
    inQueueGroupMax_.FreeTensor(groupMax);

    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>(
        (__ubuf__ float*)merged.GetPhyAddr(), (__ubuf__ T*)amaxLocal.GetPhyAddr(), numGroups_, vectorLength_);
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, amaxCopyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

// 静态不分组：仅实例化该场景需要的缓冲和排程。
template <typename T, typename U, uint64_t RoundMode>
class QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_TENSOR>
    : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2Regbase(const QuantMaxV2TilingData* tilingData) : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    // 静态模式量化时同步计算 amax。
    __aicore__ inline void Process();
    __aicore__ inline void MergeAmax();

private:
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    // 输入预取 X_BUFFER_NUM - 1 块，输出延后一块写回，与分组模板保持一致。
    constexpr static int32_t X_BUFFER_NUM = 4;
    constexpr static int32_t Y_BUFFER_NUM = 2;
    constexpr static int32_t NUM_ONE_QUEUE = 1;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float); // 8

    TPipe pipe_;
    TQue<QuePosition::VECIN, X_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, Y_BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TQue<QuePosition::VECIN, NUM_ONE_QUEUE> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, NUM_ONE_QUEUE> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> coreGroupMaxGm_;
    LocalTensor<float> scaleLocal_;
    LocalTensor<float> maxLocal_;

    const QuantMaxV2TilingData* tilingData_;
    int32_t coreIdx_ = 0;
    float scaleValue_ = 0.0f;
    int64_t groupStride_ = 0; // 固定单组，按 8 个 float 对齐。
    uint16_t vectorLength_ = 0;
    // 整块搬运复用预构建的描述符参数。
    DataCopyExtParams fullInParams_;
    DataCopyExtParams fullOutParams_;
    int64_t totalCoreNum_;
    int64_t ubFactor_;
    int64_t actualCoreNum_;
    int64_t blockTailCoreNum_;
    int64_t blockFactor_;
    int64_t blockTailFactor_;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_TENSOR>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale, GM_ADDR workspace)
{
    (void)groupList;
    (void)yScale;
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    groupStride_ = FLOAT_ALIGN_ELEM; // 单组结果填充到 8 个 float。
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
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax 必选，始终分配归并 workspace。
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                    groupStride_ * totalCoreNum_);

    pipe_.InitBuffer(inQueueX_, X_BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, Y_BUFFER_NUM, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, sizeof(float));
    pipe_.InitBuffer(maxBuf_, groupStride_ * sizeof(float));
    pipe_.InitBuffer(inQueueGroupMax_, NUM_ONE_QUEUE, groupStride_ * totalCoreNum_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, NUM_ONE_QUEUE, groupStride_ * sizeof(T));

    scaleLocal_ = scaleBuf_.Get<float>();
    maxLocal_ = maxBuf_.Get<float>();

    DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleLocal_, scaleGm_[0], scaleCopyParams, {false, 0, 0, 0});

    Duplicate<float>(maxLocal_, 0.0f, groupStride_);

    // Process 通过标量读取 scale，必须保证 MTE2 到标量流水的同步。
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    int32_t eventIDMTE2ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_TENSOR>::Process()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    scaleLocal_ = scaleBuf_.Get<float>();
    // 整个张量共用一个 scale，只读取一次，无逐组加载。
    scaleValue_ = scaleLocal_.GetValue(0);

    int64_t coreStart = 0;
    int64_t blockLen = 0;
    if (coreIdx_ < actualCoreNum_ - blockTailCoreNum_) {
        blockLen = blockFactor_;
        coreStart = coreIdx_ * blockLen;
    } else {
        blockLen = blockTailFactor_;
        coreStart = (actualCoreNum_ - blockTailCoreNum_) * blockFactor_ +
                    (coreIdx_ - (actualCoreNum_ - blockTailCoreNum_)) * blockLen;
    }

    const int64_t segLen = blockLen;
    const int64_t ubFactor = ubFactor_;
    const int64_t loopNum = QuantMaxExactDivide(segLen, ubFactor, tilingData_->tileDivReciprocal);
    const int64_t loopTail = segLen - loopNum * ubFactor;

    // 先预取 PREFETCH_DEPTH 块，再每轮补充一块；不分组仅处理单个连续段。
    constexpr int64_t PREFETCH_DEPTH = X_BUFFER_NUM - 1;
    constexpr int64_t OUTPUT_DELAY = Y_BUFFER_NUM - 1;
    const int64_t tileCount = loopNum + (loopTail != 0);
    for (int64_t s = 0; s < tileCount && s < PREFETCH_DEPTH; ++s) {
        const int64_t seedLen = (s == loopNum && loopTail != 0) ? loopTail : ubFactor;
        CopyInX(seedLen, coreStart + s * ubFactor);
    }
    for (int64_t i = 0; i < tileCount; ++i) {
        if (i + PREFETCH_DEPTH < tileCount) {
            const int64_t next = i + PREFETCH_DEPTH;
            const int64_t nextLen = (next == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyInX(nextLen, coreStart + next * ubFactor);
        }
        const int64_t curLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
        Compute(curLen);
        if (i >= OUTPUT_DELAY) {
            const int64_t prev = i - OUTPUT_DELAY;
            const int64_t prevLen = (prev == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyOutY(prevLen, coreStart + prev * ubFactor);
        }
    }
    const int64_t drainFrom = tileCount > OUTPUT_DELAY ? tileCount - OUTPUT_DELAY : 0;
    for (int64_t i = drainFrom; i < tileCount; ++i) {
        const int64_t drainLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
        CopyOutY(drainLen, coreStart + i * ubFactor);
    }

    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // SyncAll 前等待写回，避免 maxBuf_ 的读写冲突。
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_TENSOR>::CopyInX(
    int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    constexpr int64_t alignElements = ALIGN_BYTES / sizeof(T);
    // 核内段满足 32 字节对齐时使用快速搬运；不同类型的 blockFactor 不保证均对齐，必须校验。
    if (xLen % alignElements == 0 && xInOffset % alignElements == 0) {
        DataCopy<T>(xLocal, xGm_[xInOffset], xLen);
    } else if (xLen == ubFactor_) {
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_TENSOR>::Compute(
    int64_t dataCount)
{
    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.template AllocTensor<U>();

    asc_vf_call<GroupedQuantComputeVf<T, U, RoundMode, true, true>>(
        (__ubuf__ T*)xLocal.GetPhyAddr(), (__ubuf__ U*)outLocal.GetPhyAddr(), (__ubuf__ float*)maxLocal_.GetPhyAddr(),
        scaleValue_, static_cast<uint32_t>(dataCount), 0, vectorLength_);

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_TENSOR>::CopyOutY(
    int64_t yLen, int64_t yOutOffset)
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
__aicore__ inline void QuantMaxV2Regbase<T, U, RoundMode, TPL_QUANT_MODE_STATIC, TPL_GROUP_MODE_TENSOR>::MergeAmax()
{
    // 固定 G=1，归并各核的单组最大值。
    if (coreIdx_ >= 1) {
        return;
    }
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    DataCopy<float>(groupMax, coreGroupMaxGm_, actualCoreNum_ * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
    groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

    // 各核单组最大值填充位置为零，用一个 VF 归约连续矩阵。
    asc_vf_call<GroupedQuantMergeSingleGroupVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                                (__ubuf__ float*)merged.GetPhyAddr(),
                                                static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
    int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    inQueueGroupMax_.FreeTensor(groupMax);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        // BF16 绝对值的最大值可以由 BF16 精确表示，无需算术舍入。
        const uint32_t maxBits = merged.template ReinterpretCast<uint32_t>().GetValue(0);
        amaxLocal.template ReinterpretCast<uint16_t>().SetValue(0, static_cast<uint16_t>(maxBits >> 16));
        int32_t scalarToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3);
        SetFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
        WaitFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
    } else {
        int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
        SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
        WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);
        asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>((__ubuf__ float*)merged.GetPhyAddr(),
                                                             (__ubuf__ T*)amaxLocal.GetPhyAddr(), 1, vectorLength_);
    }
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, amaxCopyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

} // namespace NsQuantMaxV2
#endif // QUANT_MAX_V2_REGBASE_H
