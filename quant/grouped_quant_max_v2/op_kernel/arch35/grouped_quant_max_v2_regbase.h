/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file grouped_quant_max_v2_regbase.h
 * @brief GroupedQuantMaxV2 Kernel
 *
 */

#ifndef GROUPED_QUANT_MAX_V2_REGBASE_H
#define GROUPED_QUANT_MAX_V2_REGBASE_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "grouped_quant_max_v2_tiling_data.h"
#include "grouped_quant_max_v2_common.h"
#include "../inc/platform.h"

namespace GroupedQuantMaxV2 {
using namespace AscendC;

template <typename T, typename U, uint64_t RoundMode>
class GroupedQuantMaxV2Regbase : public GroupedQuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline GroupedQuantMaxV2Regbase(const GroupedQuantMaxV2TilingData* tilingData)
        : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    template <bool WriteY, bool ComputeMax, bool Reverse = false>
    __aicore__ inline void Process();
    __aicore__ inline void MergeScale();
    __aicore__ inline void MergeAmax();
    __aicore__ inline void EmitYScale();

private:
    template <bool WriteY, bool ComputeMax>
    __aicore__ inline void CopyXAndCompute(int64_t dataCount, int64_t offset, int64_t groupIndex);
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    template <bool WriteY, bool ComputeMax>
    __aicore__ inline void Compute(int64_t dataCount, int64_t groupIndex);
    __aicore__ inline void ComputeDynamicBf16Max(int64_t dataCount);
    __aicore__ inline void ComputeDynamicBf16QuantSubTile(LocalTensor<T>& xLocal, int64_t xOffset, int64_t dataCount);
    __aicore__ inline void FinalizeDynamicBf16GroupMax(int64_t groupIndex);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    constexpr static int32_t bufferNum_ = IsSameType<T, bfloat16_t>::value ? 4 : 2;
    constexpr static int32_t outputBufferNum_ = IsSameType<T, bfloat16_t>::value ? 3 : 2;
    constexpr static int32_t Num_1 = 1;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float); // 8
    constexpr static int64_t ALIGN_64 = 64;

    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECOUT, outputBufferNum_> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> groupListBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> yScaleBuf_;
    TBuf<TPosition::VECCALC> bf16TileMaxBuf_;
    TQue<QuePosition::VECIN, Num_1> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, Num_1> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<int64_t> groupListGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> yScaleGm_;
    GlobalTensor<float> coreGroupMaxGm_;
    LocalTensor<float> scaleLocal;
    LocalTensor<int64_t> groupListLocal;
    LocalTensor<float> maxLocal;

    const GroupedQuantMaxV2TilingData* tilingData_;
    int32_t coreIdx_ = 0;
    int64_t blockLen_ = 1;
    float scaleValue_ = 0.0f;
    int64_t numGroups_ = 0;
    int64_t groupStride_ = 0;
    int64_t dim1_ = 0;
    uint16_t VL_ = 0;
    int64_t totalCoreNum_;
    int64_t ubFactor_;
    int64_t actualCoreNum_;
    int64_t blockTailCoreNum_;
    int64_t blockFactor_;
    int64_t blockTailFactor_;
    int64_t firstGroupForCore_ = 0;
    int64_t lastGroupForCore_ = 0;
    int64_t tileMaxCount_ = 0;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList,
                                                                       GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                                                       GM_ADDR workspace)
{
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    numGroups_ = tilingData_->numGroups;
    groupStride_ = (numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM;
    dim1_ = tilingData_->dim1;
    totalCoreNum_ = tilingData_->totalCoreNum;
    ubFactor_ = tilingData_->ubFactor;
    actualCoreNum_ = tilingData_->actualCoreNum;
    blockTailCoreNum_ = tilingData_->blockTailCoreNum;
    blockFactor_ = tilingData_->blockFactor;
    blockTailFactor_ = tilingData_->blockTailFactor;
    VL_ = VF_BYTES / sizeof(float);

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    if (!tilingData_->isDynamic) {
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    }
    if (tilingData_->hasGroupList) {
        groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    }
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    if (tilingData_->outputAmax) {
        amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    }
    if (tilingData_->isDynamic) {
        yScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    }
    if (tilingData_->isDynamic || tilingData_->outputAmax) {
        coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                        groupStride_ * totalCoreNum_);
    }

    if constexpr (IsSameType<T, bfloat16_t>::value) {
        if (tilingData_->isDynamic) {
            // Pair 8K vector tiles in each DMA chunk, then quantize each tile separately.
            pipe_.InitBuffer(inQueueX_, 2, 2 * ubFactor_ * sizeof(T));
        } else {
            pipe_.InitBuffer(inQueueX_, bufferNum_, ubFactor_ * sizeof(T));
        }
    } else {
        pipe_.InitBuffer(inQueueX_, bufferNum_, ubFactor_ * sizeof(T));
    }
    const int32_t outputBufferCount = (tilingData_->isDynamic && IsSameType<T, bfloat16_t>::value) ? outputBufferNum_ :
                                                                                                     2;
    pipe_.InitBuffer(outQueueY_, outputBufferCount, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, numGroups_ * sizeof(float));
    pipe_.InitBuffer(groupListBuf_, numGroups_ * sizeof(int64_t));
    pipe_.InitBuffer(maxBuf_,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(float));
    if (tilingData_->isDynamic) {
        pipe_.InitBuffer(yScaleBuf_, groupStride_ * sizeof(float));
    }
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        if (tilingData_->isDynamic) {
            // The host distributes flattened elements, not rows.
            const int64_t maxCoreElements = tilingData_->blockFactor;
            const int64_t maxGroupSegments = (numGroups_ < tilingData_->blockFactor) ? numGroups_ :
                                                                                       tilingData_->blockFactor;
            const int64_t maxTileCount = (maxCoreElements + ubFactor_ - 1) / ubFactor_ + maxGroupSegments;
            int64_t tileCapacity = ((maxTileCount + VF_BYTES / sizeof(uint16_t) - 1) / (VF_BYTES / sizeof(uint16_t))) *
                                   (VF_BYTES / sizeof(uint16_t));
            if (tileCapacity == 0) {
                tileCapacity = VF_BYTES / sizeof(uint16_t);
            }
            pipe_.InitBuffer(bf16TileMaxBuf_, tileCapacity * sizeof(uint16_t));
        }
    }
    pipe_.InitBuffer(inQueueGroupMax_, Num_1, groupStride_ * totalCoreNum_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, Num_1,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(T));

    scaleLocal = scaleBuf_.Get<float>();
    groupListLocal = groupListBuf_.Get<int64_t>();
    maxLocal = maxBuf_.Get<float>();

    DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
    if (!tilingData_->isDynamic) {
        DataCopyPad(scaleLocal, scaleGm_[0], scaleCopyParams, {false, 0, 0, 0});
    }

    DataCopyExtParams groupListCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(int64_t)), 0, 0, 0};
    if (tilingData_->hasGroupList) {
        DataCopyPad(groupListLocal, groupListGm_[0], groupListCopyParams, {false, 0, 0, 0});
    } else {
        groupListLocal.SetValue(0, tilingData_->dim1 == 0 ? 0 :
                                                            (tilingData_->blockFactor * tilingData_->actualCoreNum -
                                                             tilingData_->blockTailCoreNum) /
                                                                tilingData_->dim1);
    }

    Duplicate<float>(maxLocal, 0.0f, groupStride_);

    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool WriteY, bool ComputeMax, bool Reverse>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::Process()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    groupListLocal = groupListBuf_.Get<int64_t>();
    scaleLocal = scaleBuf_.Get<float>();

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
    // groupList contains cumulative end rows, so both bounds are monotonic.
    int64_t firstGroup = 0;
    int64_t lastGroup = 0;
    if (numGroups_ > 1) {
        int64_t low = 0;
        int64_t high = numGroups_;
        while (low < high) {
            int64_t mid = low + (high - low) / 2;
            if (groupListLocal.GetValue(mid) * dim1_ <= coreStart) {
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
            if (groupListLocal.GetValue(mid) * dim1_ < coreEnd) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        lastGroup = (low == numGroups_) ? -1 : low;
    }
    firstGroupForCore_ = firstGroup;
    lastGroupForCore_ = lastGroup;
    for (int64_t groupStep = firstGroup; groupStep <= lastGroup; ++groupStep) {
        int64_t g = Reverse ? firstGroup + lastGroup - groupStep : groupStep;
        int64_t groupStart = (g == 0) ? 0 : groupListLocal.GetValue(g - 1) * dim1_;
        int64_t groupEnd = groupListLocal.GetValue(g) * dim1_;
        int64_t segStart = (coreStart > groupStart) ? coreStart : groupStart;
        int64_t segEnd = (coreEnd < groupEnd) ? coreEnd : groupEnd;
        int64_t segLen = segEnd - segStart;

        if (segLen <= 0) {
            continue;
        }

        if constexpr (IsSameType<T, bfloat16_t>::value && !WriteY && ComputeMax) {
            tileMaxCount_ = 0;
        }

        if constexpr (WriteY) {
            scaleValue_ = scaleLocal.GetValue(g);
        }
        int64_t ubFactor = ubFactor_;
        int64_t loopNum = segLen / ubFactor;
        int64_t loopTail = segLen % ubFactor;

        if constexpr (IsSameType<T, bfloat16_t>::value && !WriteY && ComputeMax) {
            if (tilingData_->isDynamic) {
                const int64_t chunkSize = 2 * ubFactor;
                const int64_t chunkCount = (segLen + chunkSize - 1) / chunkSize;
                CopyInX((segLen < chunkSize) ? segLen : chunkSize, segStart);
                for (int64_t i = 0; i < chunkCount; ++i) {
                    if (i + 1 < chunkCount) {
                        const int64_t nextOffset = (i + 1) * chunkSize;
                        const int64_t nextLen = ((segLen - nextOffset) < chunkSize) ? (segLen - nextOffset) : chunkSize;
                        CopyInX(nextLen, segStart + nextOffset);
                    }
                    const int64_t offset = i * chunkSize;
                    const int64_t len = ((segLen - offset) < chunkSize) ? (segLen - offset) : chunkSize;
                    ComputeDynamicBf16Max(len);
                }
            }
        } else if constexpr (Reverse && IsSameType<T, bfloat16_t>::value) {
            const int64_t chunkSize = 2 * ubFactor;
            const int64_t chunkCount = (segLen + chunkSize - 1) / chunkSize;
            const int64_t tileCount = loopNum + (loopTail != 0);
            int64_t seen = 0;
            const int64_t lastChunk = chunkCount - 1;
            const int64_t lastChunkOffset = lastChunk * chunkSize;
            CopyInX(segLen - lastChunkOffset, segStart + lastChunkOffset);
            for (int64_t step = 0; step < chunkCount; ++step) {
                const int64_t chunk = lastChunk - step;
                if (chunk > 0) {
                    CopyInX(chunkSize, segStart + (chunk - 1) * chunkSize);
                }
                LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
                const int64_t chunkOffset = chunk * chunkSize;
                const int64_t chunkLen = ((segLen - chunkOffset) < chunkSize) ? (segLen - chunkOffset) : chunkSize;
                const int64_t subCount = (chunkLen + ubFactor - 1) / ubFactor;
                for (int64_t subStep = 0; subStep < subCount; ++subStep) {
                    const int64_t sub = subCount - 1 - subStep;
                    const int64_t subOffset = sub * ubFactor;
                    const int64_t subLen = ((chunkLen - subOffset) < ubFactor) ? (chunkLen - subOffset) : ubFactor;
                    ComputeDynamicBf16QuantSubTile(xLocal, subOffset, subLen);
                    const int64_t tile = (chunkOffset + subOffset) / ubFactor;
                    if (seen >= 2) {
                        const int64_t previous = tile + 2;
                        const int64_t previousLen = (previous == loopNum && loopTail != 0) ? loopTail : ubFactor;
                        CopyOutY(previousLen, segStart + previous * ubFactor);
                    }
                    ++seen;
                }
                inQueueX_.FreeTensor(xLocal);
            }
            const int64_t remaining = (tileCount < 2) ? tileCount : 2;
            for (int64_t i = remaining - 1; i >= 0; --i) {
                const int64_t len = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
                CopyOutY(len, segStart + i * ubFactor);
            }
        } else if constexpr (Reverse) {
            static_assert(WriteY && !ComputeMax, "Reverse traversal is only used for dynamic quantization output");
            constexpr int64_t outputDelay = IsSameType<T, bfloat16_t>::value ? 2 : 1;
            const int64_t tileCount = loopNum + (loopTail != 0);
            if (tileCount != 0) {
                const int64_t lastTile = tileCount - 1;
                for (int64_t revSeed = 0; revSeed < tileCount && revSeed < 3; ++revSeed) {
                    const int64_t seed = lastTile - revSeed;
                    const int64_t seedLen = (seed == loopNum && loopTail != 0) ? loopTail : ubFactor;
                    CopyInX(seedLen, segStart + seed * ubFactor);
                }
                for (int64_t revStep = 0; revStep < tileCount; ++revStep) {
                    const int64_t i = lastTile - revStep;
                    if (i > 2) {
                        CopyInX(ubFactor, segStart + (i - 3) * ubFactor);
                    }
                    const int64_t tileLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
                    Compute<WriteY, ComputeMax>(tileLen, g);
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
        } else if constexpr (IsSameType<T, bfloat16_t>::value && !WriteY && ComputeMax) {
            const int64_t tileCount = loopNum + (loopTail != 0);
            for (int64_t i = 0; i < tileCount && i < 3; ++i) {
                const int64_t tileLen = (i == loopNum) ? loopTail : ubFactor;
                CopyInX(tileLen, segStart + i * ubFactor);
            }
            for (int64_t i = 0; i < tileCount; ++i) {
                if (i + 3 < tileCount) {
                    const int64_t next = i + 3;
                    const int64_t nextLen = (next == loopNum) ? loopTail : ubFactor;
                    CopyInX(nextLen, segStart + next * ubFactor);
                }
                Compute<WriteY, ComputeMax>((i == loopNum) ? loopTail : ubFactor, g);
            }
        } else {
            // Seed one tile ahead to overlap MTE2 copies with vector work.
            if (loopNum != 0) {
                CopyInX(ubFactor, segStart);
            }
            for (int64_t i = 0; i < loopNum; ++i) {
                if (i == 0 && (loopNum > 1 || loopTail != 0)) {
                    int64_t nextLen = (loopNum > 1) ? ubFactor : loopTail;
                    CopyInX(nextLen, segStart + ubFactor);
                } else if (i > 0 && i + 1 < loopNum) {
                    CopyInX(ubFactor, segStart + (i + 1) * ubFactor);
                } else if (i + 1 == loopNum && loopTail != 0) {
                    CopyInX(loopTail, segStart + loopNum * ubFactor);
                }
                Compute<WriteY, ComputeMax>(ubFactor, g);
                if constexpr (WriteY) {
                    if (i > 0) {
                        CopyOutY(ubFactor, segStart + (i - 1) * ubFactor);
                    }
                }
            }
            if (loopTail != 0) {
                if (loopNum == 0) {
                    CopyInX(loopTail, segStart);
                    Compute<WriteY, ComputeMax>(loopTail, g);
                } else {
                    Compute<WriteY, ComputeMax>(loopTail, g);
                }
                if constexpr (WriteY) {
                    if (loopNum == 0) {
                        CopyOutY(loopTail, segStart);
                    } else {
                        CopyOutY(ubFactor, segStart + (loopNum - 1) * ubFactor);
                        CopyOutY(loopTail, segStart + loopNum * ubFactor);
                    }
                }
            } else if constexpr (WriteY) {
                if (loopNum != 0) {
                    CopyOutY(ubFactor, segStart + (loopNum - 1) * ubFactor);
                }
            }
        }

        if constexpr (IsSameType<T, bfloat16_t>::value && !WriteY && ComputeMax) {
            FinalizeDynamicBf16GroupMax(g);
        }
    }

    if constexpr (!ComputeMax) {
        return;
    }
    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool WriteY, bool ComputeMax>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::CopyXAndCompute(int64_t dataCount, int64_t offset,
                                                                                  int64_t groupIndex)
{
    CopyInX(dataCount, offset);
    Compute<WriteY, ComputeMax>(dataCount, groupIndex);
    if constexpr (WriteY) {
        CopyOutY(dataCount, offset);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::CopyInX(int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    constexpr int64_t alignElements = ALIGN_BYTES / sizeof(T);
    if (tilingData_->isDynamic && !tilingData_->hasGroupList && xLen % alignElements == 0 &&
        xInOffset % alignElements == 0) {
        DataCopy<T>(xLocal, xGm_[xInOffset], xLen);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(xLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad<T>(xLocal, xGm_[xInOffset], copyParams, padParams);
    }
    inQueueX_.EnQue(xLocal);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool WriteY, bool ComputeMax>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::Compute(int64_t dataCount, int64_t groupIndex)
{
    if constexpr (IsSameType<T, bfloat16_t>::value && !WriteY && ComputeMax) {
        ComputeDynamicBf16Max(dataCount);
        return;
    }

    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    LocalTensor<U> outLocal;
    if constexpr (WriteY) {
        outLocal = outQueueY_.template AllocTensor<U>();
    }

    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = nullptr;
    if constexpr (WriteY) {
        outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();
    }
    __local_mem__ float* maxAddr = (__local_mem__ float*)maxLocal.GetPhyAddr();

    uint16_t vfLoopNum = (dataCount + VL_ - 1) / VL_;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vregX;
        AscendC::Reg::RegTensor<float> vregFloatAbsT;
        AscendC::Reg::RegTensor<float> vregTileMaxFp32;
        AscendC::Reg::RegTensor<float> vregFloatX;
        AscendC::Reg::RegTensor<float> vregS;
        AscendC::Reg::RegTensor<float> vregFloatY;
        AscendC::Reg::RegTensor<U> vregY;

        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
        uint32_t countOne = 1;
        AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(countOne);

        if constexpr (ComputeMax) {
            float currentGroupMax = maxLocal.GetValue(groupIndex);
            AscendC::Reg::Duplicate<float>(vregTileMaxFp32, currentGroupMax, mask);
        }
        if constexpr (WriteY) {
            AscendC::Reg::Duplicate<float>(vregS, scaleValue_, mask);
        }

        uint32_t count = dataCount;
        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::Reg::UpdateMask<float>(count);

            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xLocalAddr + i * VL_);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xLocalAddr + i * VL_);
                AscendC::Reg::Cast<float, half, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, mask);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX,
                                                                                             xLocalAddr + i * VL_);
                AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }

            if constexpr (ComputeMax) {
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, mask);
            }
            if constexpr (WriteY) {
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL_, vregY, mask);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL_, vregY, mask);
                } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                    AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outLocalAddr + i * VL_, vregY, mask);
                }
            }
        }

        if constexpr (ComputeMax) {
            AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, maskAll);
            AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__local_mem__ float*)maxAddr + groupIndex), vregTileMaxFp32, maskOne);
        }
    }

    inQueueX_.FreeTensor(xLocal);
    if constexpr (WriteY) {
        outQueueY_.EnQue(outLocal);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::FinalizeDynamicBf16GroupMax(int64_t groupIndex)
{
    LocalTensor<uint16_t> tileMaxLocal = bf16TileMaxBuf_.Get<uint16_t>();
    __local_mem__ uint16_t* tileMaxAddr = (__local_mem__ uint16_t*)tileMaxLocal.GetPhyAddr();
    __local_mem__ float* groupMaxAddr = (__local_mem__ float*)maxLocal.GetPhyAddr() + groupIndex;
    uint32_t count = static_cast<uint32_t>(tileMaxCount_);
    uint32_t one = 1;

    // The scalar wait drains all per-tile stores before the final vector reduction reads the UB scratch.
    int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
    WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> vregInput;
        AscendC::Reg::RegTensor<uint16_t> vregTileMax;
        AscendC::Reg::RegTensor<bfloat16_t> vregTileMaxBf16;
        AscendC::Reg::RegTensor<float> vregTileMaxFp32;
        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
        AscendC::Reg::MaskReg tileMask = AscendC::Reg::CreateMask<uint16_t>();
        AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
        const uint32_t vlB16 = VF_BYTES / sizeof(uint16_t);
        const uint16_t loopNum = static_cast<uint16_t>((count + vlB16 - 1) / vlB16);
        AscendC::Reg::Duplicate<uint16_t>(vregTileMax, 0, maskAll);
        for (uint16_t i = 0; i < loopNum; ++i) {
            uint32_t remaining = count - i * vlB16;
            tileMask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, tileMaxAddr + i * vlB16);
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax, vregTileMax, vregInput,
                                                                              tileMask);
        }
        AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax, vregTileMax, maskAll);
        vregTileMaxBf16 = (AscendC::Reg::RegTensor<bfloat16_t>&)vregTileMax;
        AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
            vregTileMaxFp32, vregTileMaxBf16, maskOne);
        AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(groupMaxAddr, vregTileMaxFp32, maskOne);
    }

    tileMaxCount_ = 0;
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::ComputeDynamicBf16QuantSubTile(LocalTensor<T>& xLocal,
                                                                                                 int64_t xOffset,
                                                                                                 int64_t dataCount)
{
    LocalTensor<U> outLocal = outQueueY_.template AllocTensor<U>();
    __local_mem__ T* xAddr = (__local_mem__ T*)xLocal.GetPhyAddr() + xOffset;
    __local_mem__ U* yAddr = (__local_mem__ U*)outLocal.GetPhyAddr();
    const uint16_t loopNum = (dataCount + VL_ - 1) / VL_;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> input;
        AscendC::Reg::RegTensor<float> value;
        AscendC::Reg::RegTensor<float> scale;
        AscendC::Reg::RegTensor<float> scaled;
        AscendC::Reg::RegTensor<U> packed;
        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::Duplicate<float>(scale, scaleValue_, mask);
        uint32_t count = dataCount;
        for (uint16_t i = 0; i < loopNum; ++i) {
            mask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(input, xAddr + i * VL_);
            AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                value, input, mask);
            AscendC::Reg::Mul(scaled, value, scale, mask);
            if constexpr (IsSameType<U, hifloat8_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                    packed, scaled, mask);
            } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                    packed, scaled, mask);
            } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                    packed, scaled, mask);
            }
            AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(yAddr + i * VL_, packed, mask);
        }
    }
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::ComputeDynamicBf16Max(int64_t dataCount)
{
    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    __local_mem__ uint16_t* xLocalAddr = (__local_mem__ uint16_t*)xLocal.GetPhyAddr();
    LocalTensor<uint16_t> tileMaxLocal = bf16TileMaxBuf_.Get<uint16_t>();
    __local_mem__ uint16_t* tileMaxAddr = (__local_mem__ uint16_t*)tileMaxLocal.GetPhyAddr();
    const uint16_t vlB16 = VF_BYTES / sizeof(uint16_t);
    const uint16_t loopNum = (dataCount + vlB16 - 1) / vlB16;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> vregInput;
        AscendC::Reg::RegTensor<uint16_t> vregAbs;
        AscendC::Reg::RegTensor<uint16_t> vregAbsMask;
        AscendC::Reg::RegTensor<uint16_t> vregTileMax0;
        AscendC::Reg::RegTensor<uint16_t> vregTileMax1;
        AscendC::Reg::RegTensor<uint16_t> vregTileMax2;
        AscendC::Reg::RegTensor<uint16_t> vregTileMax3;
        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<uint16_t>();
        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
        uint32_t fullCount = vlB16;
        AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<uint16_t>(fullCount);
        uint32_t one = 1;
        AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<uint16_t>(one);

        AscendC::Reg::Duplicate<uint16_t>(vregAbsMask, 0x7fff, maskAll);
        AscendC::Reg::Duplicate<uint16_t>(vregTileMax0, 0, maskAll);
        AscendC::Reg::Duplicate<uint16_t>(vregTileMax1, 0, maskAll);
        AscendC::Reg::Duplicate<uint16_t>(vregTileMax2, 0, maskAll);
        AscendC::Reg::Duplicate<uint16_t>(vregTileMax3, 0, maskAll);
        uint16_t fullLoopNum = (loopNum / 4) * 4;
        for (uint16_t block = 0; block < fullLoopNum; block += 4) {
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xLocalAddr + block * vlB16);
            AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs,
                                                                              maskFull);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                                 xLocalAddr + (block + 1) * vlB16);
            AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax1, vregTileMax1, vregAbs,
                                                                              maskFull);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                                 xLocalAddr + (block + 2) * vlB16);
            AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregAbs,
                                                                              maskFull);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                                 xLocalAddr + (block + 3) * vlB16);
            AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
            AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax3, vregTileMax3, vregAbs,
                                                                              maskFull);
        }
        uint16_t tailStart = fullLoopNum;
        for (uint16_t i = tailStart; i < loopNum; ++i) {
            uint32_t remaining = static_cast<uint32_t>(dataCount - i * vlB16);
            mask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xLocalAddr + i * vlB16);
            AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, mask);
            if ((i & 3) == 0) {
                AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs,
                                                                                  mask);
            } else if ((i & 3) == 1) {
                AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax1, vregTileMax1, vregAbs,
                                                                                  mask);
            } else if ((i & 3) == 2) {
                AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregAbs,
                                                                                  mask);
            } else {
                AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax3, vregTileMax3, vregAbs,
                                                                                  mask);
            }
        }

        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax1,
                                                                          maskAll);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregTileMax3,
                                                                          maskAll);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax2,
                                                                          maskAll);
        AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax0, vregTileMax0, maskAll);
        AscendC::Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(tileMaxAddr + tileMaxCount_,
                                                                                   vregTileMax0, maskOne);
    }

    ++tileMaxCount_;
    inQueueX_.FreeTensor(xLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
{
    LocalTensor<U> outLocal = outQueueY_.template DeQue<U>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(yLen * sizeof(U)), 0, 0, 0};
    DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    outQueueY_.FreeTensor(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::MergeScale()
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
    LocalTensor<float> q = scaleBuf_.Get<float>();
    LocalTensor<float> merged = maxBuf_.Get<float>();
    if (numGroups_ == 1) {
        // The padded lanes of every core's single-group maximum are zero.
        // Reduce the contiguous core-by-group buffer in registers instead of
        // reading one strided value per core with scalar GetValue.
        __local_mem__ float* groupMaxAddr = (__local_mem__ float*)groupMax.GetPhyAddr();
        __local_mem__ float* mergedAddr = (__local_mem__ float*)merged.GetPhyAddr();
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> vregMax;
            AscendC::Reg::RegTensor<float> vregPart;
            AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
            AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
            AscendC::Reg::Duplicate<float>(vregMax, 0.0f, maskAll);
            uint32_t count = actualCoreNum_ * groupStride_;
            uint16_t loops = (count + VL_ - 1) / VL_;
            for (uint16_t i = 0; i < loops; ++i) {
                mask = AscendC::Reg::UpdateMask<float>(count);
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregPart, groupMaxAddr + i * VL_);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregMax, vregMax, vregPart, mask);
            }
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregMax, vregMax, maskAll);
            uint32_t one = 1;
            AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mergedAddr, vregMax,
                                                                                             maskOne);
        }
        int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        const float amax = merged.GetValue(0);
        q.SetValue(0, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
    } else if (numGroups_ >= FLOAT_ALIGN_ELEM) {
        __local_mem__ float* groupMaxAddr = (__local_mem__ float*)groupMax.GetPhyAddr();
        __local_mem__ float* mergedAddr = (__local_mem__ float*)merged.GetPhyAddr();
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> vregMax;
            AscendC::Reg::RegTensor<float> vregMax1;
            AscendC::Reg::RegTensor<float> vregMax2;
            AscendC::Reg::RegTensor<float> vregMax3;
            AscendC::Reg::RegTensor<float> vregPart;
            AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
            uint32_t count = numGroups_;
            uint16_t loops = (numGroups_ + VL_ - 1) / VL_;
            for (uint16_t i = 0; i < loops; ++i) {
                mask = AscendC::Reg::UpdateMask<float>(count);
                AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
                AscendC::Reg::Duplicate<float>(vregMax1, 0.0f, mask);
                AscendC::Reg::Duplicate<float>(vregMax2, 0.0f, mask);
                AscendC::Reg::Duplicate<float>(vregMax3, 0.0f, mask);
                uint16_t fullCoreNum = (actualCoreNum_ / 4) * 4;
                for (uint16_t core = 0; core < fullCoreNum; core += 4) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                        vregPart, groupMaxAddr + core * groupStride_ + i * VL_);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                        vregPart, groupMaxAddr + (core + 1) * groupStride_ + i * VL_);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax1, vregMax1, vregPart, mask);
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                        vregPart, groupMaxAddr + (core + 2) * groupStride_ + i * VL_);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregPart, mask);
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                        vregPart, groupMaxAddr + (core + 3) * groupStride_ + i * VL_);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax3, vregMax3, vregPart, mask);
                }
                for (uint16_t core = fullCoreNum; core < actualCoreNum_; ++core) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                        vregPart, groupMaxAddr + core * groupStride_ + i * VL_);
                    if ((core & 3) == 0) {
                        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart,
                                                                                       mask);
                    } else if ((core & 3) == 1) {
                        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax1, vregMax1, vregPart,
                                                                                       mask);
                    } else if ((core & 3) == 2) {
                        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregPart,
                                                                                       mask);
                    } else {
                        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax3, vregMax3, vregPart,
                                                                                       mask);
                    }
                }
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax1, mask);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregMax3, mask);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax2, mask);
                AscendC::Reg::StoreAlign<float>(mergedAddr + i * VL_, vregMax, mask);
            }
        }
        int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
        for (int64_t g = firstGroupForCore_; g <= lastGroupForCore_; ++g) {
            const float amax = merged.GetValue(g);
            q.SetValue(g, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
        }
    } else {
        for (int64_t g = 0; g < numGroups_; ++g) {
            float amax = 0.0f;
            for (int64_t core = 0; core < actualCoreNum_; ++core) {
                const float part = groupMax.GetValue(core * groupStride_ + g);
                amax = part > amax ? part : amax;
            }
            merged.SetValue(g, amax);
            q.SetValue(g, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
        }
    }
    inQueueGroupMax_.FreeTensor(groupMax);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::MergeAmax()
{
    if (coreIdx_ >= 1) {
        return;
    }
    LocalTensor<float> merged = maxBuf_.Get<float>();
    if (!tilingData_->isDynamic) {
        LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(actualCoreNum_),
                                     static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
        DataCopyPad(groupMax, coreGroupMaxGm_, copyParams, {false, 0, 0, 0});
        inQueueGroupMax_.EnQue(groupMax);
        groupMax = inQueueGroupMax_.DeQue<float>();
        int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
        SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
        WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
        if (numGroups_ >= FLOAT_ALIGN_ELEM) {
            __local_mem__ float* groupMaxAddr = (__local_mem__ float*)groupMax.GetPhyAddr();
            __local_mem__ float* mergedAddr = (__local_mem__ float*)merged.GetPhyAddr();
            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<float> vregMax;
                AscendC::Reg::RegTensor<float> vregPart;
                AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
                uint32_t count = numGroups_;
                uint16_t loops = (numGroups_ + VL_ - 1) / VL_;
                for (uint16_t i = 0; i < loops; ++i) {
                    mask = AscendC::Reg::UpdateMask<float>(count);
                    AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
                    for (uint16_t core = 0; core < actualCoreNum_; ++core) {
                        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                            vregPart, groupMaxAddr + core * groupStride_ + i * VL_);
                        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart,
                                                                                       mask);
                    }
                    AscendC::Reg::StoreAlign<float>(mergedAddr + i * VL_, vregMax, mask);
                }
            }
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
    }

    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    __local_mem__ float* mergedAddr = (__local_mem__ float*)merged.GetPhyAddr();
    __local_mem__ T* amaxAddr = (__local_mem__ T*)amaxLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> vregFloat;
        AscendC::Reg::RegTensor<T> vregOut;
        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::MaskReg maskU8 = AscendC::Reg::CreateMask<uint8_t>();
        uint32_t count = numGroups_;
        uint16_t vfLoopNum = (numGroups_ + VL_ - 1) / VL_;
        for (uint16_t i = 0; i < vfLoopNum; ++i) {
            mask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloat, mergedAddr + i * VL_);
            if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
                AscendC::Reg::Cast<T, float, GroupedQuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_X_DETYPE>(
                    vregOut, vregFloat, maskU8);
                AscendC::Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(amaxAddr + i * VL_, vregOut, mask);
            } else {
                AscendC::Reg::StoreAlign<T>(amaxAddr + i * VL_, vregFloat, mask);
            }
        }
    }
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, copyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxV2Regbase<T, U, RoundMode>::EmitYScale()
{
    // MergeScale produces the complete per-group maxima on every active core.
    // Let core 1 write y_scale while core 0 converts and writes amax.
    if (coreIdx_ != (actualCoreNum_ > 1 ? 1 : 0)) {
        return;
    }
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> yScale = yScaleBuf_.Get<float>();
    for (int64_t g = 0; g < numGroups_; ++g) {
        const float amax = merged.GetValue(g);
        yScale.SetValue(g, amax > 0.0f && tilingData_->dstTypeMax > 0.0f ? amax / tilingData_->dstTypeMax : 0.0f);
    }
    int32_t scalarToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3);
    SetFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
    WaitFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
    DataCopyPad(yScaleGm_, yScale, copyParams);
}

} // namespace GroupedQuantMaxV2
#endif // GROUPED_QUANT_MAX_V2_REGBASE_H
