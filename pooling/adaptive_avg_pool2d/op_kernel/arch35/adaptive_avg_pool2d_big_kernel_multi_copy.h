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

        currentCoreIdx_ = GetBlockIdx();
        currentCoreStartBaseBlock_ = currentCoreIdx_ * normalCoreProcessNum_;
        coreTileCount_ = normalCoreProcessNum_;
        if (currentCoreIdx_ == usedCoreNum_ - 1) {
            coreTileCount_ = tailCoreProcessNum_;
        }

        for (int64_t tileLoopIdx = 0; tileLoopIdx < coreTileCount_; ++tileLoopIdx) {
            PrepareTileLoop(tileLoopIdx);
            ProcessPerLoop();
        }
    }

private:
    __aicore__ inline uint64_t AlignToUbBlock(uint64_t bytes) const
    {
        return ops::CeilAlign(bytes, static_cast<uint64_t>(platform::GetUbBlockSize()));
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
        inputBufferBytes_ = tilingData_.inputBufferBytes;
        outputBufferBytes_ = tilingData_.outputBufferBytes;
        metadataBufferBytes_ = tilingData_.metadataBufferBytes;
        totalBaseBlockNum_ = tilingData_.totalBaseBlockNum;
        normalCoreProcessNum_ = tilingData_.normalCoreProcessNum;
        usedCoreNum_ = tilingData_.usedCoreNum;
        tailCoreProcessNum_ = tilingData_.tailCoreProcessNum;
        kernelIndexComputeCount_ = platform::GetVRegSize() / sizeof(KernelIndexType);
        kernelIndexComputeCount_ = kernelIndexComputeCount_ > 0 ? kernelIndexComputeCount_ : 1;
    }

    __aicore__ inline void InitStage1Buffers()
    {
        pipe_.InitBuffer(inputQue_, USE_BUFFER_NUM, inputBufferBytes_);
        pipe_.InitBuffer(outputQue_, USE_BUFFER_NUM, outputBufferBytes_);
        pipe_.InitBuffer(metadataUbRelativeStart_, metadataBufferBytes_);
        pipe_.InitBuffer(metadataHStart_, metadataBufferBytes_);
        pipe_.InitBuffer(metadataHEnd_, metadataBufferBytes_);
        pipe_.InitBuffer(metadataWStart_, metadataBufferBytes_);
        pipe_.InitBuffer(metadataWEnd_, metadataBufferBytes_);
    }

    __aicore__ inline void ComputeCurrentTile(LocalTensor<T> inputLocal, LocalTensor<T> outputLocal)
    {
        for (int64_t kernelBatchStart = 0; kernelBatchStart < currentKernelCount_;
             kernelBatchStart += kernelIndexComputeCount_) {
            PrepareKernelMetadataBatch(kernelBatchStart);
            for (int64_t kernelIdxInBatch = 0; kernelIdxInBatch < currentKernelBatchCount_; ++kernelIdxInBatch) {
                LoadKernelMetadata(kernelIdxInBatch);
                ComputeKernelAverage(inputLocal, outputLocal, kernelIdxInBatch);
            }
        }
    }

    __aicore__ inline void ProcessPerLoop()
    {
        CopyInputToUb();
        LocalTensor<T> inputLocal = inputQue_.template DeQue<T>();
        LocalTensor<T> outputLocal = outputQue_.template AllocTensor<T>();
        ComputeCurrentTile(inputLocal, outputLocal);
        inputQue_.template FreeTensor<T>(inputLocal);
        outputQue_.EnQue(outputLocal);
        CopyOutCurrentTile();
    }

    __aicore__ inline void PrepareTileLoop(int64_t tileLoopIdx)
    {
        const int64_t linearBaseBlockIdx = currentCoreStartBaseBlock_ + tileLoopIdx;
        const int64_t safeWOuter = tilingWOuter_ > 0 ? tilingWOuter_ : 1;
        const int64_t safeHOuter = tilingHOuter_ > 0 ? tilingHOuter_ : 1;
        const int64_t hwOuter = safeHOuter * safeWOuter;

        // Decode the linear tile id back to the NC/H/W tile position and derive the
        // actual tile shape, including the tail lengths on the boundary tile.
        const int64_t tileWOuterIdx = linearBaseBlockIdx % safeWOuter;
        const int64_t tileHOuterIdx = (linearBaseBlockIdx / safeWOuter) % safeHOuter;
        const int64_t tileNcOuterIdx = hwOuter > 0 ? (linearBaseBlockIdx / hwOuter) : 0;

        currentTileNcStart_ = tileNcOuterIdx * tilingNcInner_;
        currentTileHStart_ = tileHOuterIdx * tilingHInner_;
        currentTileWStart_ = tileWOuterIdx * tilingWInner_;
        currentTileNcLen_ = GetAxisLength(tileNcOuterIdx, tilingNcOuter_, tilingNcInner_, tilingNcTail_);
        currentTileHLen_ = GetAxisLength(tileHOuterIdx, tilingHOuter_, tilingHInner_, tilingHTail_);
        currentTileWLen_ = GetAxisLength(tileWOuterIdx, tilingWOuter_, tilingWInner_, tilingWTail_);
        currentKernelCount_ = currentTileNcLen_ * currentTileHLen_ * currentTileWLen_;
        currentTileOutputBaseOffset_ =
            currentTileNcStart_ * outHW_ + currentTileHStart_ * tilingData_.wOutDim + currentTileWStart_;

        // Expand the output tile to the union input window that must be copied from GM
        // to UB so every kernel window inside this tile can reuse the same input tile.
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

    __aicore__ inline void CopyOutCurrentTile()
    {
        if (currentKernelCount_ <= 0) {
            return;
        }

        event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);

        LocalTensor<T> outputLocal = outputQue_.template DeQue<T>();

        LoopModeParams loopModeParams;
        loopModeParams.loop1Size = currentTileNcLen_;
        loopModeParams.loop2Size = 1;
        loopModeParams.loop1SrcStride = currentTileHLen_ * currentTileWLen_ * sizeof(T);
        loopModeParams.loop2SrcStride = 0;
        loopModeParams.loop1DstStride = outHW_ * sizeof(T);
        loopModeParams.loop2DstStride = 0;

        DataCopyExtParams copyOutParams = {
            static_cast<uint16_t>(currentTileHLen_),
            static_cast<uint32_t>(currentTileWLen_ * sizeof(T)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>((tilingData_.wOutDim - currentTileWLen_) * sizeof(T)),
            static_cast<uint32_t>(0)};

        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        DataCopyPad(yGm_[currentTileOutputBaseOffset_], outputLocal, copyOutParams);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        outputQue_.template FreeTensor<T>(outputLocal);
    }

    __aicore__ inline void CopyInputToUb()
    {
        LocalTensor<T> inputLocal = inputQue_.AllocTensor<T>();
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
        inputQue_.EnQue(inputLocal);
    }

    __aicore__ inline void PrepareKernelMetadataBatch(int64_t kernelBatchStart)
    {
        currentKernelBatchStart_ = kernelBatchStart;
        const int64_t remainKernelCount = currentKernelCount_ - kernelBatchStart;
        currentKernelBatchCount_ =
            remainKernelCount > kernelIndexComputeCount_ ? kernelIndexComputeCount_ : remainKernelCount;

        if (currentKernelBatchCount_ <= 0) {
            return;
        }

        LocalTensor<KernelIndexType> metadataUbRelativeStart = metadataUbRelativeStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataHStart = metadataHStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataHEnd = metadataHEnd_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataWStart = metadataWStart_.template Get<KernelIndexType>();
        LocalTensor<KernelIndexType> metadataWEnd = metadataWEnd_.template Get<KernelIndexType>();

        __local_mem__ KernelIndexType *metadataUbRelativeStartAddr =
            (__local_mem__ KernelIndexType *)metadataUbRelativeStart.GetPhyAddr();
        __local_mem__ KernelIndexType *metadataHStartAddr =
            (__local_mem__ KernelIndexType *)metadataHStart.GetPhyAddr();
        __local_mem__ KernelIndexType *metadataHEndAddr =
            (__local_mem__ KernelIndexType *)metadataHEnd.GetPhyAddr();
        __local_mem__ KernelIndexType *metadataWStartAddr =
            (__local_mem__ KernelIndexType *)metadataWStart.GetPhyAddr();
        __local_mem__ KernelIndexType *metadataWEndAddr =
            (__local_mem__ KernelIndexType *)metadataWEnd.GetPhyAddr();

        const KernelIndexType tileHW =
            static_cast<KernelIndexType>((currentTileHLen_ * currentTileWLen_) > 0 ? (currentTileHLen_ * currentTileWLen_) : 1);
        const KernelIndexType tileWLen = static_cast<KernelIndexType>(currentTileWLen_ > 0 ? currentTileWLen_ : 1);
        uint32_t activeKernelCount = static_cast<uint32_t>(currentKernelBatchCount_);

        __VEC_SCOPE__
        {
            // 用ALL
            MicroAPI::MaskReg activeMask = MicroAPI::UpdateMask<KernelIndexType>(activeKernelCount);
            MicroAPI::RegTensor<KernelIndexType> kernelLinearIdx;
            MicroAPI::Arange(kernelLinearIdx, static_cast<KernelIndexType>(currentKernelBatchStart_));

            MicroAPI::RegTensor<KernelIndexType> localNcIdx;
            MicroAPI::RegTensor<KernelIndexType> hwLinearIdx;
            MicroAPI::RegTensor<KernelIndexType> localHIdx;
            MicroAPI::RegTensor<KernelIndexType> localWIdx;
            MicroAPI::RegTensor<KernelIndexType> globalHIdx;
            MicroAPI::RegTensor<KernelIndexType> globalWIdx;
            MicroAPI::RegTensor<KernelIndexType> hStart;
            MicroAPI::RegTensor<KernelIndexType> hEnd;
            MicroAPI::RegTensor<KernelIndexType> wStart;
            MicroAPI::RegTensor<KernelIndexType> wEnd;
            MicroAPI::RegTensor<KernelIndexType> ubRelativeStart;
            MicroAPI::RegTensor<KernelIndexType> tempReg;
            MicroAPI::RegTensor<KernelIndexType> divisorReg;

            MicroAPI::Duplicate(divisorReg, tileHW);
            MicroAPI::Div(localNcIdx, kernelLinearIdx, divisorReg, activeMask);
            MicroAPI::Mul(tempReg, localNcIdx, divisorReg, activeMask);
            MicroAPI::Sub(hwLinearIdx, kernelLinearIdx, tempReg, activeMask);

            MicroAPI::Duplicate(divisorReg, tileWLen);
            MicroAPI::Div(localHIdx, hwLinearIdx, divisorReg, activeMask);
            MicroAPI::Mul(tempReg, localHIdx, divisorReg, activeMask);
            MicroAPI::Sub(localWIdx, hwLinearIdx, tempReg, activeMask);

            MicroAPI::Adds(globalHIdx, localHIdx, static_cast<KernelIndexType>(currentTileHStart_), activeMask);
            MicroAPI::Adds(globalWIdx, localWIdx, static_cast<KernelIndexType>(currentTileWStart_), activeMask);

            MicroAPI::Duplicate(divisorReg, static_cast<KernelIndexType>(tilingData_.hInDim));
            MicroAPI::Mul(hStart, globalHIdx, divisorReg, activeMask);
            MicroAPI::Duplicate(tempReg, static_cast<KernelIndexType>(tilingData_.hOutDim));
            MicroAPI::Div(hStart, hStart, tempReg, activeMask);

            MicroAPI::Adds(hEnd, globalHIdx, static_cast<KernelIndexType>(1), activeMask);
            MicroAPI::Duplicate(divisorReg, static_cast<KernelIndexType>(tilingData_.hInDim));
            MicroAPI::Mul(hEnd, hEnd, divisorReg, activeMask);
            MicroAPI::Adds(hEnd, hEnd, static_cast<KernelIndexType>(tilingData_.hOutDim - 1), activeMask);
            MicroAPI::Duplicate(tempReg, static_cast<KernelIndexType>(tilingData_.hOutDim));
            MicroAPI::Div(hEnd, hEnd, tempReg, activeMask);

            MicroAPI::Duplicate(divisorReg, static_cast<KernelIndexType>(tilingData_.wInDim));
            MicroAPI::Mul(wStart, globalWIdx, divisorReg, activeMask);
            MicroAPI::Duplicate(tempReg, static_cast<KernelIndexType>(tilingData_.wOutDim));
            MicroAPI::Div(wStart, wStart, tempReg, activeMask);

            MicroAPI::Adds(wEnd, globalWIdx, static_cast<KernelIndexType>(1), activeMask);
            MicroAPI::Duplicate(divisorReg, static_cast<KernelIndexType>(tilingData_.wInDim));
            MicroAPI::Mul(wEnd, wEnd, divisorReg, activeMask);
            MicroAPI::Adds(wEnd, wEnd, static_cast<KernelIndexType>(tilingData_.wOutDim - 1), activeMask);
            MicroAPI::Duplicate(tempReg, static_cast<KernelIndexType>(tilingData_.wOutDim));
            MicroAPI::Div(wEnd, wEnd, tempReg, activeMask);

            MicroAPI::Duplicate(divisorReg,
                static_cast<KernelIndexType>(currentUnionH_ * currentUnionWAligned_));
            MicroAPI::Mul(ubRelativeStart, localNcIdx, divisorReg, activeMask);
            MicroAPI::Adds(tempReg, hStart, static_cast<KernelIndexType>(-currentUnionHStart_), activeMask);
            MicroAPI::Duplicate(divisorReg, static_cast<KernelIndexType>(currentUnionWAligned_));
            MicroAPI::Mul(tempReg, tempReg, divisorReg, activeMask);
            MicroAPI::Add(ubRelativeStart, ubRelativeStart, tempReg, activeMask);
            MicroAPI::Adds(tempReg, wStart, static_cast<KernelIndexType>(-currentUnionWStart_), activeMask);
            MicroAPI::Add(ubRelativeStart, ubRelativeStart, tempReg, activeMask);

            MicroAPI::DataCopy(metadataUbRelativeStartAddr, ubRelativeStart, activeMask);
            MicroAPI::DataCopy(metadataHStartAddr, hStart, activeMask);
            MicroAPI::DataCopy(metadataHEndAddr, hEnd, activeMask);
            MicroAPI::DataCopy(metadataWStartAddr, wStart, activeMask);
            MicroAPI::DataCopy(metadataWEndAddr, wEnd, activeMask);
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

    __aicore__ inline void BuildGatherIndices(MicroAPI::RegTensor<uint32_t> &gatherIndexCalcReg,
        MicroAPI::RegTensor<uint32_t> &localHIdxReg, MicroAPI::RegTensor<uint32_t> &localWIdxReg,
        MicroAPI::RegTensor<uint32_t> &tempReg, MicroAPI::RegTensor<uint32_t> &constReg,
        int64_t hBatchStart, int64_t activeSegmentCount)
    {
        uint32_t kernelW = static_cast<uint32_t>(currentKernelWLen_ > 0 ? currentKernelWLen_ : 1);
        uint32_t maskCount = static_cast<uint32_t>(activeSegmentCount) * kernelW;
        if (maskCount == 0) {
            return;
        }

        MicroAPI::MaskReg activeMask = MicroAPI::UpdateMask<uint32_t>(maskCount);
        MicroAPI::Arange((MicroAPI::RegTensor<int32_t>&)gatherIndexCalcReg, 0);
        MicroAPI::Duplicate(constReg, kernelW);
        MicroAPI::Div(localHIdxReg, gatherIndexCalcReg, constReg, activeMask);
        MicroAPI::Mul(tempReg, localHIdxReg, constReg, activeMask);
        MicroAPI::Sub(localWIdxReg, gatherIndexCalcReg, tempReg, activeMask);

        MicroAPI::Adds(localHIdxReg, localHIdxReg, static_cast<uint32_t>(hBatchStart), activeMask);
        MicroAPI::Duplicate(constReg, static_cast<uint32_t>(currentUnionWAligned_));
        MicroAPI::Mul(gatherIndexCalcReg, localHIdxReg, constReg, activeMask);
        MicroAPI::Add(gatherIndexCalcReg, gatherIndexCalcReg, localWIdxReg, activeMask);
        MicroAPI::Adds(gatherIndexCalcReg, gatherIndexCalcReg,
            static_cast<uint32_t>(currentKernelUbRelativeStart_), activeMask);
    }

    __aicore__ inline void UpdateGatherIndices(MicroAPI::RegTensor<uint32_t> &gatherIndexCalcReg,
        MicroAPI::RegTensor<uint32_t> &incrementReg, int64_t maskCount, int64_t indexIncrement)
    {
        uint32_t activeCount = static_cast<uint32_t>(maskCount);
        if (activeCount == 0) {
            return;
        }

        MicroAPI::MaskReg activeMask = MicroAPI::UpdateMask<uint32_t>(activeCount);
        MicroAPI::Duplicate(incrementReg, static_cast<uint32_t>(indexIncrement));
        MicroAPI::Add(gatherIndexCalcReg, gatherIndexCalcReg, incrementReg, activeMask);
    }

    __aicore__ inline void AccumulateMultiWSegments(MicroAPI::RegTensor<float> &sumReg, MicroAPI::MaskReg &sumMask,
        __local_mem__ T *inputLocalAddr)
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

        MicroAPI::RegTensor<uint32_t> gatherIndexCalcReg;
        MicroAPI::RegTensor<GatherIndexType> gatherIndexReg;
        MicroAPI::RegTensor<uint32_t> localHIdxReg;
        MicroAPI::RegTensor<uint32_t> localWIdxReg;
        MicroAPI::RegTensor<uint32_t> tempReg;
        MicroAPI::RegTensor<uint32_t> constReg;
        MicroAPI::RegTensor<uint32_t> incrementReg;
        MicroAPI::RegTensor<float> gatherFloatReg;
        MicroAPI::RegTensor<float> gatherReduceReg;

        BuildGatherIndices(
            gatherIndexCalcReg, localHIdxReg, localWIdxReg, tempReg, constReg, 0, initialSegmentCount);

        for (uint16_t hLoopIdx = 0; hLoopIdx < static_cast<uint16_t>(hLoopCount); ++hLoopIdx) {
            const uint32_t hBatchStart = static_cast<uint32_t>(hLoopIdx) * safeParallelSegmentCount;
            const uint32_t remainH = kernelH - hBatchStart;
            const uint32_t activeSegmentCount = remainH > safeParallelSegmentCount ? safeParallelSegmentCount : remainH;
            const uint16_t maskCount = static_cast<uint16_t>(activeSegmentCount * kernelW);

            uint32_t gatherCount = maskCount;
            MicroAPI::MaskReg gatherMask = MicroAPI::UpdateMask<float>(gatherCount);

            if constexpr (IsSameType<T, float>::value) {
                MicroAPI::DataCopyGather(
                    gatherFloatReg, inputLocalAddr, gatherIndexCalcReg, gatherMask);
            } else {
                MicroAPI::RegTensor<T> gatherValueReg;
                MicroAPI::Pack((MicroAPI::RegTensor<uint16_t>&)gatherIndexReg, gatherIndexCalcReg);
                MicroAPI::DataCopyGather(
                    gatherValueReg, inputLocalAddr, gatherIndexReg, gatherMask);
                MicroAPI::Cast<float, T, CASTB2TOB4>(gatherFloatReg, gatherValueReg, gatherMask);
            }

            MicroAPI::ReduceSum(gatherReduceReg, gatherFloatReg, gatherMask);
            MicroAPI::Add(sumReg, sumReg, gatherReduceReg, sumMask);
            if (hLoopIdx + 1 < hLoopCount) {
                UpdateGatherIndices(gatherIndexCalcReg, incrementReg, maskCount, indexIncrement);
            }
        }
    }

    __aicore__ inline void StoreAverageToOutputUb(LocalTensor<T> outputLocal, int64_t tileOutputIdx,
        MicroAPI::RegTensor<float> &sumReg,
        MicroAPI::MaskReg &sumMask)
    {
        __local_mem__ T *outputLocalAddr = (__local_mem__ T *)outputLocal.GetPhyAddr();

        MicroAPI::RegTensor<float> divisorReg;
        float divisor = static_cast<float>(currentKernelHLen_ * currentKernelWLen_);
        if (divisor <= 0.0f) {
            divisor = 1.0f;
        }
        MicroAPI::Duplicate(divisorReg, divisor);
        MicroAPI::Div(sumReg, sumReg, divisorReg, sumMask);
        StoreOneValue<T, float>(outputLocalAddr, sumReg, sumMask, tileOutputIdx);
    }

    __aicore__ inline void ComputeKernelAverage(LocalTensor<T> inputLocal, LocalTensor<T> outputLocal,
        int64_t kernelIdxInBatch)
    {
        __local_mem__ T *inputLocalAddr = (__local_mem__ T *)inputLocal.GetPhyAddr();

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
                AccumulateMultiWSegments(sumReg, sumMask, inputLocalAddr);
            }
            StoreAverageToOutputUb(outputLocal, currentKernelBatchStart_ + kernelIdxInBatch, sumReg, sumMask);
        }
    }

    const AdaptivePool2dBigKernelMultiCopyTilingData tilingData_;
    TPipe &pipe_;
    GlobalTensor<T> xGm_, yGm_;
    TQue<QuePosition::VECIN, USE_BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, USE_BUFFER_NUM> outputQue_;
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
    int64_t inputBufferBytes_ = 0;
    int64_t outputBufferBytes_ = 0;
    int64_t metadataBufferBytes_ = 0;
    int64_t currentCoreIdx_ = 0;
    int64_t currentCoreStartBaseBlock_ = 0;
    int64_t coreTileCount_ = 0;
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
    bool isActiveCore_ = false;
};
} // namespace AdaptiveAvgPool2dOp

#endif // ADAPTIVE_AVG_POOL2D_BIG_KERNEL_MULTI_COPY_H_
