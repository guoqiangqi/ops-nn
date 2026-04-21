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
 * \file adaptive_avg_pool2d_big_kernel_multi_copy.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL2D_BIG_KERNEL_MULTI_COPY_H_
#define ADAPTIVE_AVG_POOL2D_BIG_KERNEL_MULTI_COPY_H_

#include "adaptive_avg_pool2d_big_kernel.h"

namespace AdaptiveAvgPool2dOp {
using namespace AscendC;
using namespace AdaptivePool2dOp;

template <typename T>
class AdaptiveAvgPool2dBigKernelMultiCopy {
public:
    using KernelIndexType = int32_t;
    using GatherIndexType = std::conditional_t<sizeof(T) == sizeof(float), uint32_t, uint16_t>;

    __aicore__ inline AdaptiveAvgPool2dBigKernelMultiCopy(
        const AdaptivePool2dBigKernelMultiCopyTilingData &tilingData, TPipe &pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        xGm_.SetGlobalBuffer((__gm__ T *)x);
        yGm_.SetGlobalBuffer((__gm__ T *)y);

        inHW_ = tilingData_.hInDim * tilingData_.wInDim;
        outHW_ = tilingData_.hOutDim * tilingData_.wOutDim;
        isActiveCore_ = GetBlockIdx() < tilingData_.usedCoreNum;

        ParseTilingData();
        InitStage1Buffers();

        if constexpr (IsSameType<T, half>::value) {
            SetCtrlSpr<HALF_OVERFLOW_MODE_CTRL, HALF_OVERFLOW_MODE_CTRL>(1);
        }
    }

    __aicore__ inline void Process()
    {
        if (!isActiveCore_) {
            return;
        }

        PrepareCoreLoop();
        ResetOutputCacheState();
        for (int64_t tileLoopIdx = 0; tileLoopIdx < coreTileCount_; ++tileLoopIdx) {
            PrepareTileLoop(tileLoopIdx);
            CopyInputToUb();
            for (int64_t kernelBatchStart = 0; kernelBatchStart < currentKernelCount_;
                 kernelBatchStart += kernelIndexComputeCount_) {
                PrepareKernelMetadataBatch(kernelBatchStart);
                EnsureOutputCacheCapacity(currentKernelBatchCount_, kernelBatchStart);
                for (int64_t kernelIdxInBatch = 0; kernelIdxInBatch < currentKernelBatchCount_; ++kernelIdxInBatch) {
                    LoadKernelMetadata(kernelIdxInBatch);
                    ComputeKernelAverage(kernelIdxInBatch);
                }
                CommitOutputCacheBatch(currentKernelBatchCount_);
            }
        }
        FlushOutputCache();
    }

private:
    __aicore__ inline uint64_t AlignToUbBlock(uint64_t bytes) const
    {
        return ops::CeilAlign(bytes, static_cast<uint64_t>(platform::GetUbBlockSize()));
    }

    __aicore__ inline uint64_t GetInputBufferBytes() const
    {
        const uint64_t alignedUnionWBytes =
            AlignToUbBlock(static_cast<uint64_t>(tilingWInner_) * static_cast<uint64_t>(kernelMaxW_) * sizeof(T));
        const uint64_t requestedBytes = static_cast<uint64_t>(tilingNcInner_) * static_cast<uint64_t>(tilingHInner_) *
            static_cast<uint64_t>(kernelMaxH_) * alignedUnionWBytes;
        return AlignToUbBlock(requestedBytes == 0 ? sizeof(T) : requestedBytes);
    }

    __aicore__ inline uint64_t GetOutputBufferBytes() const
    {
        return AlignToUbBlock(static_cast<uint64_t>(BATCH_COPYOUT_COUNT) * sizeof(T));
    }

    __aicore__ inline uint64_t GetMetadataBufferBytes() const
    {
        const uint64_t elementCount = kernelIndexComputeCount_ > 0 ? kernelIndexComputeCount_ : 1;
        return AlignToUbBlock(elementCount * sizeof(KernelIndexType));
    }

    __aicore__ inline int64_t GetAxisLength(int64_t outerIdx, int64_t outerCount, int64_t inner, int64_t tail) const
    {
        if (outerCount <= 1) {
            return tail > 0 ? tail : inner;
        }
        return (outerIdx == outerCount - 1) ? tail : inner;
    }

    __aicore__ inline int64_t CeilDiv(int64_t dividend, int64_t divisor) const
    {
        return divisor > 0 ? (dividend + divisor - 1) / divisor : 0;
    }

    __aicore__ inline int64_t AdaptiveStartIdx(int64_t outputIdx, int64_t inputSize, int64_t outputSize) const
    {
        return (outputIdx * inputSize) / outputSize;
    }

    __aicore__ inline int64_t AdaptiveEndIdx(int64_t outputIdx, int64_t inputSize, int64_t outputSize) const
    {
        return CeilDiv((outputIdx + 1) * inputSize, outputSize);
    }

    __aicore__ inline int64_t GetKernelMaxSize(int64_t inputSize, int64_t outputSize) const
    {
        return CeilDiv(inputSize, outputSize);
    }

    __aicore__ inline int64_t GetAlignedElementCount(int64_t elementCount) const
    {
        return static_cast<int64_t>(AlignToUbBlock(static_cast<uint64_t>(elementCount) * sizeof(T)) / sizeof(T));
    }

    __aicore__ inline void RestoreTileFromLinearBaseBlock(int64_t linearBaseBlockIdx)
    {
        const int64_t safeWOuter = tilingWOuter_ > 0 ? tilingWOuter_ : 1;
        const int64_t safeHOuter = tilingHOuter_ > 0 ? tilingHOuter_ : 1;
        const int64_t hwOuter = safeHOuter * safeWOuter;

        currentTileWOuterIdx_ = linearBaseBlockIdx % safeWOuter;
        currentTileHOuterIdx_ = (linearBaseBlockIdx / safeWOuter) % safeHOuter;
        currentTileNcOuterIdx_ = hwOuter > 0 ? (linearBaseBlockIdx / hwOuter) : 0;

        currentTileNcStart_ = currentTileNcOuterIdx_ * tilingNcInner_;
        currentTileHStart_ = currentTileHOuterIdx_ * tilingHInner_;
        currentTileWStart_ = currentTileWOuterIdx_ * tilingWInner_;

        currentTileNcLen_ = GetAxisLength(currentTileNcOuterIdx_, tilingNcOuter_, tilingNcInner_, tilingNcTail_);
        currentTileHLen_ = GetAxisLength(currentTileHOuterIdx_, tilingHOuter_, tilingHInner_, tilingHTail_);
        currentTileWLen_ = GetAxisLength(currentTileWOuterIdx_, tilingWOuter_, tilingWInner_, tilingWTail_);
    }

    __aicore__ inline void ParseTilingData()
    {
        tilingNcInner_ = tilingData_.ncInner;
        tilingNcOuter_ = tilingData_.ncOuter;
        tilingNcTail_ = tilingData_.ncTail;
        tilingHInner_ = tilingData_.hInner;
        tilingHOuter_ = tilingData_.hOuter;
        tilingHTail_ = tilingData_.hTail;
        tilingWInner_ = tilingData_.wInner;
        tilingWOuter_ = tilingData_.wOuter;
        tilingWTail_ = tilingData_.wTail;
        totalBaseBlockNum_ = tilingData_.totalBaseBlockNum;
        normalCoreProcessNum_ = tilingData_.normalCoreProcessNum;
        usedCoreNum_ = tilingData_.usedCoreNum;
        tailCoreProcessNum_ = tilingData_.tailCoreProcessNum;
        kernelMaxH_ = GetKernelMaxSize(tilingData_.hInDim, tilingData_.hOutDim);
        kernelMaxW_ = GetKernelMaxSize(tilingData_.wInDim, tilingData_.wOutDim);
        kernelIndexComputeCount_ = platform::GetVRegSize() / sizeof(KernelIndexType);
        kernelIndexComputeCount_ = kernelIndexComputeCount_ > 0 ? kernelIndexComputeCount_ : 1;
    }

    __aicore__ inline void InitStage1Buffers()
    {
        pipe_.InitBuffer(inputUB_, AlignToUbBlock(GetInputBufferBytes()));
        pipe_.InitBuffer(outputUB_, AlignToUbBlock(GetOutputBufferBytes()));
        pipe_.InitBuffer(computeIndexUB_, AlignToUbBlock(GetMetadataBufferBytes()));
        pipe_.InitBuffer(scatterIndexUB_, AlignToUbBlock(GetMetadataBufferBytes()));
        pipe_.InitBuffer(metadataUbRelativeStart_, AlignToUbBlock(GetMetadataBufferBytes()));
        pipe_.InitBuffer(metadataHStart_, AlignToUbBlock(GetMetadataBufferBytes()));
        pipe_.InitBuffer(metadataHEnd_, AlignToUbBlock(GetMetadataBufferBytes()));
        pipe_.InitBuffer(metadataWStart_, AlignToUbBlock(GetMetadataBufferBytes()));
        pipe_.InitBuffer(metadataWEnd_, AlignToUbBlock(GetMetadataBufferBytes()));
    }

    __aicore__ inline void PrepareCoreLoop()
    {
        currentCoreIdx_ = GetBlockIdx();
        currentCoreStartBaseBlock_ = currentCoreIdx_ * normalCoreProcessNum_;
        coreTileCount_ = normalCoreProcessNum_;
        if (currentCoreIdx_ == usedCoreNum_ - 1) {
            coreTileCount_ = tailCoreProcessNum_;
        }
    }

    __aicore__ inline void PrepareTileLoop(int64_t tileLoopIdx)
    {
        currentTileLoopIdx_ = tileLoopIdx;
        currentTileBaseBlock_ = currentCoreStartBaseBlock_ + tileLoopIdx;
        RestoreTileFromLinearBaseBlock(currentTileBaseBlock_);
        currentKernelCount_ = currentTileNcLen_ * currentTileHLen_ * currentTileWLen_;
        currentTileOutputBaseOffset_ =
            currentTileNcStart_ * outHW_ + currentTileHStart_ * tilingData_.wOutDim + currentTileWStart_;
    }

    __aicore__ inline void ResetOutputCacheState()
    {
        currentOutputCacheCount_ = 0;
        currentOutputCacheTileBaseBlock_ = -1;
        currentOutputCacheTileOutputBaseOffset_ = 0;
        currentOutputCacheTileKernelStart_ = 0;
        currentOutputCacheTileHLen_ = 0;
        currentOutputCacheTileWLen_ = 0;
    }

    __aicore__ inline void EnsureOutputCacheCapacity(int64_t batchCount, int64_t kernelBatchStart)
    {
        if (batchCount <= 0) {
            return;
        }
        const bool sameTile = currentOutputCacheTileBaseBlock_ == currentTileBaseBlock_;
        if (currentOutputCacheCount_ > 0 && !sameTile) {
            FlushOutputCache();
        }
        if (currentOutputCacheCount_ > 0 && currentOutputCacheCount_ + batchCount > static_cast<int64_t>(BATCH_COPYOUT_COUNT)) {
            FlushOutputCache();
        }
        if (currentOutputCacheCount_ == 0) {
            currentOutputCacheTileBaseBlock_ = currentTileBaseBlock_;
            currentOutputCacheTileOutputBaseOffset_ = currentTileOutputBaseOffset_;
            currentOutputCacheTileKernelStart_ = kernelBatchStart;
            currentOutputCacheTileHLen_ = currentTileHLen_;
            currentOutputCacheTileWLen_ = currentTileWLen_;
        }
    }

    __aicore__ inline void CommitOutputCacheBatch(int64_t batchCount)
    {
        currentOutputCacheCount_ += batchCount;
        if (currentOutputCacheCount_ == static_cast<int64_t>(BATCH_COPYOUT_COUNT)) {
            FlushOutputCache();
        }
    }

    __aicore__ inline void FlushOutputCache()
    {
        if (currentOutputCacheCount_ <= 0) {
            return;
        }

        event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);

        LocalTensor<T> outputLocal = outputUB_.template Get<T>();
        int64_t remainCount = currentOutputCacheCount_;
        int64_t flushedCount = 0;
        const int64_t tileHW = currentOutputCacheTileHLen_ * currentOutputCacheTileWLen_;
        while (remainCount > 0) {
            const int64_t tileLinearIdx = currentOutputCacheTileKernelStart_ + flushedCount;
            const int64_t localNcIdx = tileHW > 0 ? (tileLinearIdx / tileHW) : 0;
            const int64_t hwLinearIdx = tileHW > 0 ? (tileLinearIdx % tileHW) : 0;
            const int64_t localHIdx = currentOutputCacheTileWLen_ > 0 ? (hwLinearIdx / currentOutputCacheTileWLen_) : 0;
            const int64_t localWIdx = currentOutputCacheTileWLen_ > 0 ? (hwLinearIdx % currentOutputCacheTileWLen_) : 0;
            const int64_t rowRemainCount = currentOutputCacheTileWLen_ - localWIdx;
            const int64_t flushCount = remainCount < rowRemainCount ? remainCount : rowRemainCount;
            DataCopyExtParams copyParams = {
                static_cast<uint16_t>(1),
                static_cast<uint32_t>(flushCount * sizeof(T)),
                0,
                0,
                0};
            const int64_t gmOffset = currentOutputCacheTileOutputBaseOffset_ + localNcIdx * outHW_ +
                localHIdx * tilingData_.wOutDim + localWIdx;
            DataCopyPad(yGm_[gmOffset], outputLocal[flushedCount], copyParams);
            flushedCount += flushCount;
            remainCount -= flushCount;
        }
        ResetOutputCacheState();
    }

    __aicore__ inline void PrepareCopyIn()
    {
        currentUnionHStart_ = AdaptiveStartIdx(currentTileHStart_, tilingData_.hInDim, tilingData_.hOutDim);
        currentUnionHEnd_ = AdaptiveEndIdx(
            currentTileHStart_ + currentTileHLen_ - 1, tilingData_.hInDim, tilingData_.hOutDim);
        currentUnionWStart_ = AdaptiveStartIdx(currentTileWStart_, tilingData_.wInDim, tilingData_.wOutDim);
        currentUnionWEnd_ = AdaptiveEndIdx(
            currentTileWStart_ + currentTileWLen_ - 1, tilingData_.wInDim, tilingData_.wOutDim);

        currentUnionH_ = currentUnionHEnd_ - currentUnionHStart_;
        currentUnionW_ = currentUnionWEnd_ - currentUnionWStart_;
        currentUnionWAligned_ = GetAlignedElementCount(currentUnionW_);
        currentInputBaseOffset_ =
            currentTileNcStart_ * inHW_ + currentUnionHStart_ * tilingData_.wInDim + currentUnionWStart_;
    }

    __aicore__ inline void CopyInputToUb()
    {
        PrepareCopyIn();
        LocalTensor<T> inputLocal = inputUB_.template Get<T>();
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

        LoopModeParams loopModeParams;
        loopModeParams.loop1Size = currentTileNcLen_;
        loopModeParams.loop2Size = 1;
        loopModeParams.loop1SrcStride = inHW_ * sizeof(T);
        loopModeParams.loop2SrcStride = 0;
        loopModeParams.loop1DstStride = currentUnionH_ * currentUnionWAligned_ * sizeof(T);
        loopModeParams.loop2DstStride = 0;

        DataCopyExtParams copyParams = {
            static_cast<uint16_t>(currentUnionH_),
            static_cast<uint32_t>(currentUnionW_ * sizeof(T)),
            static_cast<uint32_t>((tilingData_.wInDim - currentUnionW_) * sizeof(T)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0)};

        SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad(inputLocal, xGm_[currentInputBaseOffset_], copyParams, padParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }

    __aicore__ inline void PrepareKernelMetadataBatch(int64_t kernelBatchStart)
    {
        currentKernelBatchStart_ = kernelBatchStart;
        const int64_t remainKernelCount = currentKernelCount_ - kernelBatchStart;
        currentKernelBatchCount_ =
            remainKernelCount > kernelIndexComputeCount_ ? kernelIndexComputeCount_ : remainKernelCount;

        LocalTensor<KernelIndexType> metadataUbRelativeStart = metadataUbRelativeStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataHStart = metadataHStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataHEnd = metadataHEnd_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataWStart = metadataWStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataWEnd = metadataWEnd_.template Get<KernelIndexType>();

        const int64_t tileHW = currentTileHLen_ * currentTileWLen_;
        for (int64_t kernelIdxInBatch = 0; kernelIdxInBatch < currentKernelBatchCount_; ++kernelIdxInBatch) {
            const int64_t kernelLinearIdx = currentKernelBatchStart_ + kernelIdxInBatch;
            const int64_t localNcIdx = tileHW > 0 ? (kernelLinearIdx / tileHW) : 0;
            const int64_t hwLinearIdx = tileHW > 0 ? (kernelLinearIdx % tileHW) : 0;
            const int64_t localHIdx = currentTileWLen_ > 0 ? (hwLinearIdx / currentTileWLen_) : 0;
            const int64_t localWIdx = currentTileWLen_ > 0 ? (hwLinearIdx % currentTileWLen_) : 0;

            const int64_t globalHIdx = currentTileHStart_ + localHIdx;
            const int64_t globalWIdx = currentTileWStart_ + localWIdx;
            const int64_t hStart = AdaptiveStartIdx(globalHIdx, tilingData_.hInDim, tilingData_.hOutDim);
            const int64_t hEnd = AdaptiveEndIdx(globalHIdx, tilingData_.hInDim, tilingData_.hOutDim);
            const int64_t wStart = AdaptiveStartIdx(globalWIdx, tilingData_.wInDim, tilingData_.wOutDim);
            const int64_t wEnd = AdaptiveEndIdx(globalWIdx, tilingData_.wInDim, tilingData_.wOutDim);
            const int64_t ubRelativeHStart = hStart - currentUnionHStart_;
            const int64_t ubRelativeWStart = wStart - currentUnionWStart_;
            const int64_t ubRelativeStart =
                localNcIdx * currentUnionH_ * currentUnionWAligned_ + ubRelativeHStart * currentUnionWAligned_ +
                ubRelativeWStart;

            metadataUbRelativeStart.SetValue(kernelIdxInBatch, static_cast<KernelIndexType>(ubRelativeStart));
            metadataHStart.SetValue(kernelIdxInBatch, static_cast<KernelIndexType>(hStart));
            metadataHEnd.SetValue(kernelIdxInBatch, static_cast<KernelIndexType>(hEnd));
            metadataWStart.SetValue(kernelIdxInBatch, static_cast<KernelIndexType>(wStart));
            metadataWEnd.SetValue(kernelIdxInBatch, static_cast<KernelIndexType>(wEnd));
        }
    }

    __aicore__ inline void LoadKernelMetadata(int64_t kernelIdxInBatch)
    {
        LocalTensor<KernelIndexType> metadataUbRelativeStart = metadataUbRelativeStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataHStart = metadataHStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataHEnd = metadataHEnd_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataWStart = metadataWStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataWEnd = metadataWEnd_.template Get<KernelIndexType>();

        currentKernelUbRelativeStart_ = metadataUbRelativeStart.GetValue(kernelIdxInBatch);
        currentKernelHStart_ = metadataHStart.GetValue(kernelIdxInBatch);
        currentKernelHEnd_ = metadataHEnd.GetValue(kernelIdxInBatch);
        currentKernelWStart_ = metadataWStart.GetValue(kernelIdxInBatch);
        currentKernelWEnd_ = metadataWEnd.GetValue(kernelIdxInBatch);
        currentKernelHLen_ = currentKernelHEnd_ - currentKernelHStart_;
        currentKernelWLen_ = currentKernelWEnd_ - currentKernelWStart_;
    }

    __aicore__ inline int64_t GetOneRegTensorWCount() const
    {
        const int64_t count = platform::GetVRegSize() / sizeof(KernelIndexType);
        return count > 0 ? count : 1;
    }

    __aicore__ inline int64_t GetMultiWScatterScratchOffset(int64_t scratchElementCount) const
    {
        const int64_t outputElementCount = static_cast<int64_t>(BATCH_COPYOUT_COUNT);
        if (scratchElementCount <= 0 || scratchElementCount >= outputElementCount) {
            return 0;
        }
        return outputElementCount - scratchElementCount;
    }

    __aicore__ inline bool ShouldUseSingleWPath() const
    {
        return currentKernelWLen_ * static_cast<int64_t>(2) * static_cast<int64_t>(sizeof(KernelIndexType)) >
            static_cast<int64_t>(platform::GetVRegSize());
    }

    __aicore__ inline void LoadUnalignedSegmentToFloat(
        __local_mem__ T *srcAddr, uint16_t elementCount, MicroAPI::RegTensor<float> &dstReg,
        MicroAPI::MaskReg &maskReg)
    {
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T>(0, static_cast<uint16_t>(0));
            LoadXLocalToReg<T, float>(srcAddr, dstReg, maskReg, offset);
        } else {
            MicroAPI::UnalignReg unalignReg;
            __local_mem__ float *floatSrcAddr = (__local_mem__ float *)srcAddr;
            MicroAPI::DataCopyUnAlignPre(unalignReg, floatSrcAddr);
            MicroAPI::DataCopyUnAlign(dstReg, unalignReg, floatSrcAddr);
        }
    }

    __aicore__ inline void AccumulateSingleWSegments(MicroAPI::RegTensor<float> &sumReg,
        MicroAPI::MaskReg &sumMask, __local_mem__ T *inputLocalAddr, int64_t rowBaseOffset,
        uint16_t oneRegTensorWCount, uint16_t wLoopCount, uint16_t wLoopTail)
    {
        MicroAPI::RegTensor<float> segmentReg;
        MicroAPI::RegTensor<float> segmentReduceReg;
        for (uint16_t wLoopIdx = 0; wLoopIdx < wLoopCount; ++wLoopIdx) {
            const int64_t offset = rowBaseOffset + static_cast<int64_t>(wLoopIdx) * oneRegTensorWCount;
            uint32_t segmentCount = oneRegTensorWCount;
            MicroAPI::MaskReg segmentMask = MicroAPI::UpdateMask<float>(segmentCount);
            LoadUnalignedSegmentToFloat(inputLocalAddr + offset, oneRegTensorWCount, segmentReg, segmentMask);
            MicroAPI::ReduceSum(segmentReduceReg, segmentReg, segmentMask);
            MicroAPI::Add(sumReg, sumReg, segmentReduceReg, sumMask);
        }
        if (wLoopTail > 0) {
            const int64_t offset = rowBaseOffset + static_cast<int64_t>(wLoopCount) * oneRegTensorWCount;
            uint32_t tailCount = wLoopTail;
            MicroAPI::MaskReg tailMask = MicroAPI::UpdateMask<float>(tailCount);
            LoadUnalignedSegmentToFloat(inputLocalAddr + offset, wLoopTail, segmentReg, tailMask);
            MicroAPI::ReduceSum(segmentReduceReg, segmentReg, tailMask);
            MicroAPI::Add(sumReg, sumReg, segmentReduceReg, sumMask);
        }
    }

    __aicore__ inline void BuildGatherIndices(int64_t hBatchStart, int64_t activeSegmentCount)
    {
        LocalTensor<GatherIndexType> gatherIndexLocal = computeIndexUB_.template Get<GatherIndexType>();
        const uint32_t kernelW = static_cast<uint32_t>(currentKernelWLen_ > 0 ? currentKernelWLen_ : 1);
        const uint32_t maskCount = static_cast<uint32_t>(activeSegmentCount) * kernelW;
        for (uint32_t elementIdx = 0; elementIdx < maskCount; ++elementIdx) {
            const uint32_t localHIdx = static_cast<uint32_t>(hBatchStart) + (elementIdx / kernelW);
            const uint32_t localWIdx = elementIdx % kernelW;
            const int64_t gatherIdx = currentKernelUbRelativeStart_ + localHIdx * currentUnionWAligned_ + localWIdx;
            gatherIndexLocal.SetValue(elementIdx, static_cast<GatherIndexType>(gatherIdx));
        }
    }

    __aicore__ inline void BuildScatterIndices(int64_t maskCount)
    {
        LocalTensor<GatherIndexType> scatterIndexLocal = scatterIndexUB_.template Get<GatherIndexType>();
        for (uint32_t elementIdx = 0; elementIdx < static_cast<uint32_t>(maskCount); ++elementIdx) {
            scatterIndexLocal.SetValue(elementIdx, static_cast<GatherIndexType>(elementIdx));
        }
    }

    __aicore__ inline void UpdateGatherIndices(int64_t maskCount, int64_t indexIncrement)
    {
        LocalTensor<GatherIndexType> gatherIndexLocal = computeIndexUB_.template Get<GatherIndexType>();
        for (uint32_t elementIdx = 0; elementIdx < static_cast<uint32_t>(maskCount); ++elementIdx) {
            const int64_t updatedIndex = static_cast<int64_t>(gatherIndexLocal.GetValue(elementIdx)) + indexIncrement;
            gatherIndexLocal.SetValue(elementIdx, static_cast<GatherIndexType>(updatedIndex));
        }
    }

    __aicore__ inline void AccumulateMultiWSegments(MicroAPI::RegTensor<float> &sumReg, MicroAPI::MaskReg &sumMask,
        __local_mem__ T *inputLocalAddr, __local_mem__ T *scatterLocalAddr)
    {
        const uint32_t kernelH = static_cast<uint32_t>(currentKernelHLen_ > 0 ? currentKernelHLen_ : 1);
        const uint32_t kernelW = static_cast<uint32_t>(currentKernelWLen_ > 0 ? currentKernelWLen_ : 1);
        const uint32_t maxGatherElementCount = static_cast<uint32_t>(platform::GetVRegSize() / sizeof(T));
        const uint32_t parallelSegmentCount = kernelW > 0 ? (maxGatherElementCount / kernelW) : 1;
        const uint32_t safeParallelSegmentCount = parallelSegmentCount > 0 ? parallelSegmentCount : 1;
        const uint32_t hLoopCount =
            static_cast<uint32_t>((kernelH + safeParallelSegmentCount - 1) / safeParallelSegmentCount);
        const int64_t indexIncrement = static_cast<int64_t>(safeParallelSegmentCount) * currentUnionWAligned_;
        const uint32_t initialSegmentCount = kernelH > safeParallelSegmentCount ? safeParallelSegmentCount : kernelH;

        MicroAPI::RegTensor<GatherIndexType> gatherIndexReg;
        MicroAPI::RegTensor<GatherIndexType> scatterIndexReg;
        MicroAPI::RegTensor<float> gatherFloatReg;
        MicroAPI::RegTensor<float> gatherReduceReg;

        BuildGatherIndices(0, initialSegmentCount);
        BuildScatterIndices(maxGatherElementCount);

        for (uint16_t hLoopIdx = 0; hLoopIdx < static_cast<uint16_t>(hLoopCount); ++hLoopIdx) {
            const uint32_t hBatchStart = static_cast<uint32_t>(hLoopIdx) * safeParallelSegmentCount;
            const uint32_t remainH = kernelH - hBatchStart;
            const uint32_t activeSegmentCount = remainH > safeParallelSegmentCount ? safeParallelSegmentCount : remainH;
            const uint16_t maskCount = static_cast<uint16_t>(activeSegmentCount * kernelW);

            LocalTensor<GatherIndexType> gatherIndexLocal = computeIndexUB_.template Get<GatherIndexType>();
            __local_mem__ GatherIndexType *gatherIndexAddr = (__local_mem__ GatherIndexType *)gatherIndexLocal.GetPhyAddr();
            LocalTensor<GatherIndexType> scatterIndexLocal = scatterIndexUB_.template Get<GatherIndexType>();
            __local_mem__ GatherIndexType *scatterIndexAddr = (__local_mem__ GatherIndexType *)scatterIndexLocal.GetPhyAddr();
            uint32_t gatherCount = maskCount;
            MicroAPI::MaskReg gatherMask = MicroAPI::UpdateMask<float>(gatherCount);
            MicroAPI::DataCopy(gatherIndexReg, gatherIndexAddr);
            MicroAPI::DataCopy(scatterIndexReg, scatterIndexAddr);

            if constexpr (IsSameType<T, float>::value) {
                MicroAPI::DataCopyGather(gatherFloatReg, inputLocalAddr, gatherIndexReg, gatherMask);
                MicroAPI::DataCopyScatter(scatterLocalAddr, gatherFloatReg, scatterIndexReg, gatherMask);
            } else {
                MicroAPI::RegTensor<T> gatherValueReg;
                MicroAPI::DataCopyGather(gatherValueReg, inputLocalAddr, gatherIndexReg, gatherMask);
                MicroAPI::DataCopyScatter(scatterLocalAddr, gatherValueReg, scatterIndexReg, gatherMask);
                MicroAPI::Cast<float, T, CASTB2TOB4>(gatherFloatReg, gatherValueReg, gatherMask);
            }

            MicroAPI::ReduceSum(gatherReduceReg, gatherFloatReg, gatherMask);
            MicroAPI::Add(sumReg, sumReg, gatherReduceReg, sumMask);
            if (hLoopIdx + 1 < hLoopCount) {
                UpdateGatherIndices(maskCount, indexIncrement);
            }
        }
    }

    __aicore__ inline void StoreAverageToOutputCache(int64_t outputOffset, MicroAPI::RegTensor<float> &sumReg,
        MicroAPI::MaskReg &sumMask)
    {
        LocalTensor<T> outputLocal = outputUB_.template Get<T>();
        __local_mem__ T *outputLocalAddr = (__local_mem__ T *)outputLocal.GetPhyAddr();

        MicroAPI::RegTensor<float> divisorReg;
        float divisor = static_cast<float>(currentKernelHLen_ * currentKernelWLen_);
        if (divisor <= 0.0f) {
            divisor = 1.0f;
        }
        MicroAPI::Duplicate(divisorReg, divisor);
        MicroAPI::Div(sumReg, sumReg, divisorReg, sumMask);
        StoreOneValue<T, float>(outputLocalAddr, sumReg, sumMask, currentOutputCacheCount_ + outputOffset);
    }

    __aicore__ inline void ComputeKernelAverage(int64_t kernelIdxInBatch)
    {
        LocalTensor<T> inputLocal = inputUB_.template Get<T>();
        __local_mem__ T *inputLocalAddr = (__local_mem__ T *)inputLocal.GetPhyAddr();
        LocalTensor<T> outputLocal = outputUB_.template Get<T>();
        __local_mem__ T *outputLocalAddr = (__local_mem__ T *)outputLocal.GetPhyAddr();
        const int64_t multiWScatterScratchOffset =
            GetMultiWScatterScratchOffset(static_cast<int64_t>(platform::GetVRegSize() / sizeof(T)));

        const uint16_t oneRegTensorWCount = static_cast<uint16_t>(GetOneRegTensorWCount());
        const int64_t kernelW = currentKernelWLen_ > 0 ? currentKernelWLen_ : 1;
        const uint16_t wLoopCount = static_cast<uint16_t>(kernelW / oneRegTensorWCount);
        const uint16_t wLoopTail = static_cast<uint16_t>(kernelW % oneRegTensorWCount);

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg sumMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MicroAPI::Duplicate(sumReg, 0.0f);

            if (ShouldUseSingleWPath()) {
                for (uint16_t hIdx = 0; hIdx < static_cast<uint16_t>(currentKernelHLen_); ++hIdx) {
                    const int64_t rowBaseOffset = currentKernelUbRelativeStart_ + hIdx * currentUnionWAligned_;
                    AccumulateSingleWSegments(sumReg, sumMask, inputLocalAddr, rowBaseOffset,
                        oneRegTensorWCount, wLoopCount, wLoopTail);
                }
            } else {
                AccumulateMultiWSegments(
                    sumReg, sumMask, inputLocalAddr, outputLocalAddr + multiWScatterScratchOffset);
            }
            StoreAverageToOutputCache(kernelIdxInBatch, sumReg, sumMask);
        }
    }

    const AdaptivePool2dBigKernelMultiCopyTilingData tilingData_;
    TPipe &pipe_;
    GlobalTensor<T> xGm_, yGm_;
    TBuf<QuePosition::VECCALC> inputUB_;
    TBuf<QuePosition::VECCALC> outputUB_;
    TBuf<QuePosition::VECCALC> computeIndexUB_;
    TBuf<QuePosition::VECCALC> scatterIndexUB_;
    TBuf<QuePosition::VECCALC> metadataUbRelativeStart_;
    TBuf<QuePosition::VECCALC> metadataHStart_;
    TBuf<QuePosition::VECCALC> metadataHEnd_;
    TBuf<QuePosition::VECCALC> metadataWStart_;
    TBuf<QuePosition::VECCALC> metadataWEnd_;

    int64_t inHW_ = 1;
    int64_t outHW_ = 1;
    int64_t tilingNcInner_ = 1;
    int64_t tilingNcOuter_ = 1;
    int64_t tilingNcTail_ = 1;
    int64_t tilingHInner_ = 1;
    int64_t tilingHOuter_ = 1;
    int64_t tilingHTail_ = 1;
    int64_t tilingWInner_ = 1;
    int64_t tilingWOuter_ = 1;
    int64_t tilingWTail_ = 1;
    int64_t totalBaseBlockNum_ = 1;
    int64_t normalCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t kernelMaxH_ = 1;
    int64_t kernelMaxW_ = 1;
    int64_t currentCoreIdx_ = 0;
    int64_t currentCoreStartBaseBlock_ = 0;
    int64_t coreTileCount_ = 0;
    int64_t currentTileLoopIdx_ = 0;
    int64_t currentTileBaseBlock_ = 0;
    int64_t currentTileNcOuterIdx_ = 0;
    int64_t currentTileHOuterIdx_ = 0;
    int64_t currentTileWOuterIdx_ = 0;
    int64_t currentTileNcStart_ = 0;
    int64_t currentTileHStart_ = 0;
    int64_t currentTileWStart_ = 0;
    int64_t currentTileNcLen_ = 0;
    int64_t currentTileHLen_ = 0;
    int64_t currentTileWLen_ = 0;
    int64_t currentKernelCount_ = 0;
    int64_t currentTileOutputBaseOffset_ = 0;
    int64_t currentUnionHStart_ = 0;
    int64_t currentUnionHEnd_ = 0;
    int64_t currentUnionWStart_ = 0;
    int64_t currentUnionWEnd_ = 0;
    int64_t currentUnionH_ = 0;
    int64_t currentUnionW_ = 0;
    int64_t currentUnionWAligned_ = 0;
    int64_t currentInputBaseOffset_ = 0;
    int64_t kernelIndexComputeCount_ = 1;
    int64_t currentKernelBatchStart_ = 0;
    int64_t currentKernelBatchCount_ = 0;
    KernelIndexType currentKernelUbRelativeStart_ = 0;
    KernelIndexType currentKernelHStart_ = 0;
    KernelIndexType currentKernelHEnd_ = 0;
    KernelIndexType currentKernelWStart_ = 0;
    KernelIndexType currentKernelWEnd_ = 0;
    KernelIndexType currentKernelHLen_ = 0;
    KernelIndexType currentKernelWLen_ = 0;
    int64_t currentOutputCacheCount_ = 0;
    int64_t currentOutputCacheTileBaseBlock_ = -1;
    int64_t currentOutputCacheTileOutputBaseOffset_ = 0;
    int64_t currentOutputCacheTileKernelStart_ = 0;
    int64_t currentOutputCacheTileHLen_ = 0;
    int64_t currentOutputCacheTileWLen_ = 0;
    bool isActiveCore_ = false;
};
} // namespace AdaptiveAvgPool2dOp

#endif // ADAPTIVE_AVG_POOL2D_BIG_KERNEL_MULTI_COPY_H_
