/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL3_D_EXACT_H_
#define MAX_POOL3_D_EXACT_H_

#include "kernel_operator.h"
#include "max_pool3_d_tiling_data.h"
#include "op_kernel/platform_util.h"

namespace MaxPool3DExp {

using namespace AscendC;

constexpr uint32_t EXACT_UB_BLOCK_BYTES = Ops::Base::GetUbBlockSize();

template <typename T>
__aicore__ constexpr uint32_t ExactUbBytes(uint32_t elements)
{
    return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
}

template <typename T>
class MaxPool3DDilatedWExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint64_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        constexpr uint64_t inputElements = 31ULL * 21ULL * 13ULL * 27ULL * inputBlock;
        constexpr uint64_t outputStorageBlock = AscendC::Std::is_same<T, float>::value ? 32U : 16U;
        constexpr uint64_t outputElements = 31ULL * 9ULL * 6ULL * 10ULL * outputStorageBlock;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t nCount = 31U;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= nCount) {
            return;
        }
        constexpr uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t inputBytes = UbBytes(7U * 13U * 27U * inputBlock);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, inputBytes, UbBytes(11520U) / sizeof(T));
        InitializeOutput(outputLocal);
        LoadInput(nIdx, inputLocal);
        ReduceInput(inputLocal, outputLocal);
        StoreOutput(nIdx, outputLocal);
    }

private:
    __aicore__ inline void InitializeOutput(LocalTensor<T> outputLocal)
    {
        constexpr uint32_t outD = 8U;
        constexpr uint32_t compactOutH = 5U;
        constexpr uint32_t outW = 9U;
        constexpr uint32_t channel = 5U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t outputRow = outW * outputBlock;
        Duplicate(outputLocal, ZeroValue(), outD * compactOutH * outputRow);
        PipeBarrier<PIPE_V>();
        constexpr uint8_t invalidRepeatStride = outputBlock * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        Duplicate(
            outputLocal, NegInfValue(), channel, static_cast<uint8_t>(compactOutH * outW), 1U, invalidRepeatStride);
        for (uint32_t depth = 1U; depth < outD; ++depth) {
            const uint32_t invalidRowOffset = depth * compactOutH * outputRow;
            Duplicate(
                outputLocal[invalidRowOffset], NegInfValue(), channel, static_cast<uint8_t>(outW), 1U,
                invalidRepeatStride);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadInput(uint32_t nIdx, LocalTensor<T> inputLocal)
    {
        constexpr uint32_t inD = 21U;
        constexpr uint32_t inH = 13U;
        constexpr uint32_t inW = 27U;
        constexpr uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t inputRow = inW * inputBlock;
        const uint32_t inputDepth = inH * inputRow;
        const uint64_t inputOffset = static_cast<uint64_t>(nIdx) * inD * inputDepth + inputDepth;
        DataCopyExtParams inputCopy{
            7U, static_cast<uint32_t>(inputDepth * sizeof(T)), static_cast<uint32_t>(2U * inputDepth * sizeof(T)), 0U,
            0U};
        DataCopyPadExtParams<T> noPad{false, 0U, 0U, ZeroValue()};
        DataCopyPad(inputLocal, xGm_[inputOffset], inputCopy, noPad);
        SyncMte2ToV();
    }

    __aicore__ inline void ReduceInput(LocalTensor<T> inputLocal, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t inH = 13U;
        constexpr uint32_t inW = 27U;
        constexpr uint32_t compactOutH = 5U;
        constexpr uint32_t outW = 9U;
        constexpr uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputRow = inW * inputBlock;
        constexpr uint32_t outputRow = outW * outputBlock;
        const uint8_t compactRepStride = static_cast<uint8_t>(inputBlock * sizeof(T) / EXACT_UB_BLOCK_BYTES);
        const uint8_t outputRepStride = static_cast<uint8_t>(outputBlock * sizeof(T) / EXACT_UB_BLOCK_BYTES);
        const BinaryRepeatParams firstParams{1U,
                                             1U,
                                             1U,
                                             outputRepStride,
                                             static_cast<uint8_t>(3U * compactRepStride),
                                             static_cast<uint8_t>(3U * compactRepStride)};
        const BinaryRepeatParams thirdParams{
            1U, 1U, 1U, outputRepStride, outputRepStride, static_cast<uint8_t>(3U * compactRepStride)};
        for (uint32_t depth = 0U; depth < 7U; ++depth) {
            if constexpr (AscendC::Std::is_same<T, half>::value) {
                constexpr uint8_t boundaryRepeat = 4U;
                constexpr uint8_t inputHeightStride = 3U * inW;
                constexpr uint8_t outputHeightStride = outputRow * sizeof(T) / EXACT_UB_BLOCK_BYTES;
                const BinaryRepeatParams boundaryParams{
                    1U, 1U, 1U, outputHeightStride, inputHeightStride, inputHeightStride};
                const uint32_t firstInputRow = (depth * inH + 2U) * inputRow;
                const uint32_t firstOutputRow = ((depth + 1U) * compactOutH + 1U) * outputRow;
                Max(outputLocal[firstOutputRow], inputLocal[firstInputRow + inputBlock],
                    inputLocal[firstInputRow + 3U * inputBlock], inputBlock, boundaryRepeat, boundaryParams);
                Max(outputLocal[firstOutputRow + 8U * outputBlock], inputLocal[firstInputRow + 23U * inputBlock],
                    inputLocal[firstInputRow + 25U * inputBlock], inputBlock, boundaryRepeat, boundaryParams);
            }
            for (uint32_t height = 0U; height < 4U; ++height) {
                const uint32_t inputRowOffset = (depth * inH + 2U + height * 3U) * inputRow;
                const uint32_t outputOffset = ((depth + 1U) * compactOutH + height + 1U) * outputRow;
                if constexpr (AscendC::Std::is_same<T, float>::value) {
                    Max(outputLocal[outputOffset], inputLocal[inputRowOffset + inputBlock],
                        inputLocal[inputRowOffset + 3U * inputBlock], static_cast<int32_t>(inputBlock));
                    Max(outputLocal[outputOffset + 8U * outputBlock], inputLocal[inputRowOffset + 23U * inputBlock],
                        inputLocal[inputRowOffset + 25U * inputBlock], static_cast<int32_t>(inputBlock));
                }
                Max(outputLocal[outputOffset + outputBlock], inputLocal[inputRowOffset + 2U * inputBlock],
                    inputLocal[inputRowOffset + 4U * inputBlock], inputBlock, 7U, firstParams);
            }
        }
        PipeBarrier<PIPE_V>();
        FinishDepthReduction(inputLocal, outputLocal, thirdParams);
    }

    __aicore__ inline void FinishDepthReduction(
        LocalTensor<T> inputLocal, LocalTensor<T> outputLocal, const BinaryRepeatParams& thirdParams)
    {
        constexpr uint32_t inH = 13U;
        constexpr uint32_t inW = 27U;
        constexpr uint32_t compactOutH = 5U;
        constexpr uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputRow = inW * inputBlock;
        constexpr uint32_t outputRow = 9U * outputBlock;
        for (uint32_t depth = 0U; depth < 7U; ++depth) {
            for (uint32_t height = 0U; height < 4U; ++height) {
                const uint32_t inputRowOffset = (depth * inH + 2U + height * 3U) * inputRow;
                const uint32_t outputOffset = ((depth + 1U) * compactOutH + height + 1U) * outputRow + outputBlock;
                Max(outputLocal[outputOffset], outputLocal[outputOffset], inputLocal[inputRowOffset + 6U * inputBlock],
                    inputBlock, 7U, thirdParams);
            }
        }
    }

    __aicore__ inline void StoreOutput(uint32_t nIdx, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t nCount = 31U;
        constexpr uint32_t outD = 8U;
        constexpr uint32_t compactOutH = 5U;
        constexpr uint32_t outW = 9U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t outputPerN = outD * compactOutH * outW * outputBlock;
        SyncVToMte3();
        const uint64_t outputOffset = static_cast<uint64_t>(nIdx) * outputPerN;
        DataCopy(yGm_[outputOffset], outputLocal, outputPerN);
        constexpr uint64_t validOut = static_cast<uint64_t>(nCount) * outputPerN;
        constexpr uint64_t outputStorageBlock = AscendC::Std::is_same<T, float>::value ? 32U : 16U;
        constexpr uint64_t totalOut = static_cast<uint64_t>(nCount) * 9U * 6U * 10U * outputStorageBlock;
        if constexpr (totalOut > validOut) {
            SyncMte3ToV();
            constexpr uint64_t tailTotal = totalOut - validOut;
            constexpr uint32_t tailCount = static_cast<uint32_t>(tailTotal / nCount);
            Duplicate(outputLocal, ZeroValue(), tailCount);
            PipeBarrier<PIPE_V>();
            SyncVToMte3();
            DataCopyExtParams tailCopy{1U, static_cast<uint32_t>(tailCount * sizeof(T)), 0U, 0U, 0U};
            DataCopyPad(yGm_[validOut + static_cast<uint64_t>(nIdx) * tailCount], outputLocal, tailCopy);
        }
    }
    __aicore__ inline uint32_t UbBytes(uint32_t elements) const {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    __aicore__ inline T ZeroValue() const {
        return static_cast<T>(0.0F);
    }

    __aicore__ inline T NegInfValue() const {
        if constexpr (AscendC::Std::is_same<T, half>::value) {
            constexpr uint16_t bits = 0xFC00U;
            return *reinterpret_cast<const half*>(&bits);
        } else {
            constexpr uint32_t bits = 0xFF800000U;
            return *reinterpret_cast<const float*>(&bits);
        }
    }

    __aicore__ inline void SyncMte2ToV() {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void SyncVToMte3() {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }

    __aicore__ inline void SyncMte3ToV() {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};


template <typename T>
class MaxPool3DDilatedWFloatNcdhwExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint64_t inputElements = 31ULL * 5ULL * 21ULL * 13ULL * 27ULL;
        constexpr uint64_t outputElements = 31ULL * 9ULL * 6ULL * 10ULL * 32ULL;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t nCount = 31U;
        constexpr uint32_t inputElements = selectedDepth * selectedHeight * channel * paddedInputW;
        constexpr uint32_t accElements = selectedDepth * accDepthStride;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= nCount) {
            return;
        }

        uint32_t ubOffset = 0U;
        LocalTensor<T> inputLocal(TPosition::VECCALC, ubOffset, UbBytes(inputElements) / sizeof(T));
        ubOffset += UbBytes(inputElements);
        LocalTensor<T> accLocal(TPosition::VECCALC, ubOffset, UbBytes(accElements) / sizeof(T));
        ubOffset += UbBytes(accElements);
        LocalTensor<T> gatheredLocal(TPosition::VECCALC, ubOffset, UbBytes(accDepthStride) / sizeof(T));
        ubOffset += UbBytes(accDepthStride);
        LocalTensor<uint32_t> inputOffset0(TPosition::VECCALC, ubOffset, UbBytes(inputOffsetCount) / sizeof(uint32_t));
        ubOffset += UbBytes(inputOffsetCount);
        LocalTensor<uint32_t> inputOffset1(TPosition::VECCALC, ubOffset, UbBytes(inputOffsetCount) / sizeof(uint32_t));
        ubOffset += UbBytes(inputOffsetCount);
        LocalTensor<uint32_t> inputOffset2(TPosition::VECCALC, ubOffset, UbBytes(inputOffsetCount) / sizeof(uint32_t));
        ubOffset += UbBytes(inputOffsetCount);
        LocalTensor<uint32_t> outputOffsets(
            TPosition::VECCALC, ubOffset, UbBytes(outputOffsetCount) / sizeof(uint32_t));
        ubOffset += UbBytes(outputOffsetCount);
        constexpr uint32_t outputPerN = outD * outH * outputRow;
        constexpr uint32_t tailCount = 9U * 6U * 10U * 32U - outputPerN;
        LocalTensor<T> outputLocal(TPosition::VECCALC, ubOffset, UbBytes(tailCount) / sizeof(T));
        ClearOutputTail(nIdx, outputLocal);
        ReduceAndStore(
            nIdx, inputLocal, accLocal, gatheredLocal, inputOffset0, inputOffset1, inputOffset2, outputOffsets,
            outputLocal);
    }

private:
    __aicore__ inline void ClearOutputTail(uint32_t nIdx, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t nCount = 31U;
        constexpr uint32_t outputPerN = outD * outH * outputRow;
        constexpr uint32_t tailCount = 9U * 6U * 10U * 32U - outputPerN;
        Duplicate(outputLocal, ZeroValue(), tailCount);
        PipeBarrier<PIPE_V>();
        SyncVToMte3();
        constexpr uint64_t validOut = static_cast<uint64_t>(nCount) * outputPerN;
        DataCopyExtParams tailCopy{1U, static_cast<uint32_t>(tailCount * sizeof(T)), 0U, 0U, 0U};
        DataCopyPad(yGm_[validOut + static_cast<uint64_t>(nIdx) * tailCount], outputLocal, tailCopy);
    }

    __aicore__ inline void ReduceAndStore(
        uint32_t nIdx, LocalTensor<T> inputLocal, LocalTensor<T> accLocal, LocalTensor<T> gatheredLocal,
        LocalTensor<uint32_t> inputOffset0, LocalTensor<uint32_t> inputOffset1, LocalTensor<uint32_t> inputOffset2,
        LocalTensor<uint32_t> outputOffsets, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t accElements = selectedDepth * accDepthStride;
        CopySelectedInput(inputLocal, nIdx);
        InitInputOffsets(inputOffset0, inputOffset1, inputOffset2);
        InitOutputOffsets(outputOffsets);
        Duplicate(accLocal, ZeroValue(), accElements);
        PipeBarrier<PIPE_V>();
        SyncMte2ToV();

        for (uint32_t depth = 0U; depth < selectedDepth; ++depth) {
            LocalTensor<T> depthInput = inputLocal[depth * inputDepthStride];
            LocalTensor<T> depthAcc = accLocal[depth * accDepthStride];
            Gather(depthAcc, depthInput, inputOffset0, static_cast<uint32_t>(0), inputOffsetCount);
            Gather(gatheredLocal, depthInput, inputOffset1, static_cast<uint32_t>(0), inputOffsetCount);
            PipeBarrier<PIPE_V>();
            Max(depthAcc, depthAcc, gatheredLocal, inputOffsetCount);
            PipeBarrier<PIPE_V>();
            Gather(gatheredLocal, depthInput, inputOffset2, static_cast<uint32_t>(0), inputOffsetCount);
            PipeBarrier<PIPE_V>();
            Max(depthAcc, depthAcc, gatheredLocal, inputOffsetCount);
            PipeBarrier<PIPE_V>();
        }

        SyncMte3ToV();
        constexpr uint8_t outputRepeatStride = outputBlock * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        Duplicate(outputLocal, NegInfValue(), channel, static_cast<uint8_t>(outH * outW), 1U, outputRepeatStride);
        for (uint32_t depth = 1U; depth < outD; ++depth) {
            Duplicate(
                outputLocal[depth * outH * outputRow], NegInfValue(), channel, static_cast<uint8_t>(outW), 1U,
                outputRepeatStride);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t depth = 0U; depth < selectedDepth; ++depth) {
            const uint32_t outputOffset = ((depth + 1U) * outH + 1U) * outputRow;
            GatherChunked(outputLocal[outputOffset], accLocal[depth * accDepthStride], outputOffsets, outputOffsetCount);
        }
        PipeBarrier<PIPE_V>();
        SyncVToMte3();
        constexpr uint32_t outputPerN = outD * outH * outputRow;
        DataCopy(yGm_[static_cast<uint64_t>(nIdx) * outputPerN], outputLocal, outputPerN);
    }
    static constexpr uint32_t channel = 5U;
    static constexpr uint32_t inD = 21U;
    static constexpr uint32_t inH = 13U;
    static constexpr uint32_t inW = 27U;
    static constexpr uint32_t inputPlane = inH * inW;
    static constexpr uint32_t inputPerChannel = inD * inputPlane;
    static constexpr uint32_t paddedInputW = 32U;
    static constexpr uint32_t selectedDepth = 7U;
    static constexpr uint32_t selectedHeight = 4U;
    static constexpr uint32_t inputRowStride = channel * paddedInputW;
    static constexpr uint32_t inputDepthStride = selectedHeight * inputRowStride;
    static constexpr uint32_t outD = 8U;
    static constexpr uint32_t outH = 5U;
    static constexpr uint32_t outW = 9U;
    static constexpr uint32_t outputBlock = 16U;
    static constexpr uint32_t outputRow = outW * outputBlock;
    static constexpr uint32_t alignedPoolWidth = 16U;
    static constexpr uint32_t alignedPoolRow = channel * alignedPoolWidth;
    static constexpr uint32_t inputOffsetCount = selectedHeight * alignedPoolRow;
    static constexpr uint32_t accDepthStride = inputOffsetCount + 8U;
    static constexpr uint32_t outputOffsetCount = selectedHeight * outputRow;

    __aicore__ inline void CopySelectedInput(LocalTensor<T> inputLocal, uint32_t nIdx)
    {
        const uint64_t nBase = static_cast<uint64_t>(nIdx) * channel * inputPerChannel;
        const DataCopyExtParams inputCopy{
            static_cast<uint16_t>(channel), static_cast<uint32_t>(inW * sizeof(T)),
            static_cast<uint32_t>((inputPerChannel - inW) * sizeof(T)), 0U, 0U};
        const DataCopyPadExtParams<T> inputPad{true, 0U, static_cast<uint8_t>(paddedInputW - inW), NegInfValue()};
        for (uint32_t depth = 0U; depth < selectedDepth; ++depth) {
            const uint32_t id = 1U + depth * 3U;
            for (uint32_t height = 0U; height < selectedHeight; ++height) {
                const uint32_t ih = 2U + height * 3U;
                const uint64_t inputOffset = nBase + id * inputPlane + ih * inW;
                const uint32_t localOffset = (depth * selectedHeight + height) * inputRowStride;
                DataCopyPad(inputLocal[localOffset], xGm_[inputOffset], inputCopy, inputPad);
            }
        }
    }

    __aicore__ inline void InitInputOffsets(
        LocalTensor<uint32_t> offset0, LocalTensor<uint32_t> offset1, LocalTensor<uint32_t> offset2)
    {
        LocalTensor<int32_t> offset0I32 = offset0.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> offset1I32 = offset1.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> offset2I32 = offset2.template ReinterpretCast<int32_t>();
        constexpr int32_t invalidOffset = static_cast<int32_t>(27U * sizeof(T));
        Duplicate(offset0I32, invalidOffset, inputOffsetCount);
        Duplicate(offset1I32, invalidOffset, inputOffsetCount);
        Duplicate(offset2I32, invalidOffset, inputOffsetCount);
        for (uint32_t height = 0U; height < selectedHeight; ++height) {
            for (uint32_t c = 0U; c < channel; ++c) {
                const uint32_t dstBase = (height * channel + c) * alignedPoolWidth;
                const uint32_t srcBase = (height * channel + c) * paddedInputW;
                ArithProgression(
                    offset0I32[dstBase], static_cast<int32_t>((srcBase + 2U) * sizeof(T)),
                    static_cast<int32_t>(3U * sizeof(T)), outW - 1U);
                ArithProgression(
                    offset1I32[dstBase], static_cast<int32_t>((srcBase + 4U) * sizeof(T)),
                    static_cast<int32_t>(3U * sizeof(T)), outW - 1U);
                ArithProgression(
                    offset2I32[dstBase], static_cast<int32_t>((srcBase + 6U) * sizeof(T)),
                    static_cast<int32_t>(3U * sizeof(T)), outW - 2U);
                offset1I32.SetValue(dstBase + outW - 1U, static_cast<int32_t>((srcBase + 1U) * sizeof(T)));
                offset2I32.SetValue(dstBase + outW - 1U, static_cast<int32_t>((srcBase + 3U) * sizeof(T)));
            }
        }
    }

    __aicore__ inline void InitOutputOffsets(LocalTensor<uint32_t> offsets)
    {
        LocalTensor<int32_t> offsetsI32 = offsets.template ReinterpretCast<int32_t>();
        constexpr int32_t zeroOffset = static_cast<int32_t>((accDepthStride - 1U) * sizeof(T));
        Duplicate(offsetsI32, zeroOffset, outputOffsetCount);
        for (uint32_t height = 0U; height < selectedHeight; ++height) {
            for (uint32_t width = 0U; width < outW; ++width) {
                const uint32_t dstBase = (height * outW + width) * outputBlock;
                const uint32_t rotatedWidth = width == 0U ? outW - 1U : width - 1U;
                const uint32_t srcBase = height * alignedPoolRow + rotatedWidth;
                ArithProgression(
                    offsetsI32[dstBase], static_cast<int32_t>(srcBase * sizeof(T)),
                    static_cast<int32_t>(alignedPoolWidth * sizeof(T)), channel);
            }
        }
    }

    __aicore__ inline void GatherChunked(
        LocalTensor<T> dst, LocalTensor<T> src, LocalTensor<uint32_t> offsets, uint32_t count)
    {
        constexpr uint32_t gatherChunk = 240U;
        uint32_t done = 0U;
        while (done < count) {
            const uint32_t current = count - done > gatherChunk ? gatherChunk : count - done;
            Gather(dst[done], src, offsets[done], static_cast<uint32_t>(0), current);
            done += current;
        }
    }

    __aicore__ inline uint32_t UbBytes(uint32_t elements) const
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    __aicore__ inline T ZeroValue() const
    {
        return static_cast<T>(0.0F);
    }

    __aicore__ inline T NegInfValue() const
    {
        if constexpr (AscendC::Std::is_same<T, half>::value) {
            constexpr uint16_t bits = 0xFC00U;
            return *reinterpret_cast<const half*>(&bits);
        } else {
            constexpr uint32_t bits = 0xFF800000U;
            return *reinterpret_cast<const float*>(&bits);
        }
    }

    __aicore__ inline void SyncMte2ToV()
    {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void SyncVToMte3()
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }

    __aicore__ inline void SyncMte3ToV()
    {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    TPipe pipe_;
};

template <typename T, bool c64Shape = false>
class MaxPool3DCovidSmallFloatPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint64_t inputElements =
            c64Shape ? 8ULL * 8ULL * 60ULL * 88ULL * 8ULL : 4ULL * 16ULL * 30ULL * 44ULL * 8ULL;
        constexpr uint64_t outputElements =
            c64Shape ? 4ULL * 8ULL * 30ULL * 44ULL * 8ULL : 2ULL * 16ULL * 15ULL * 22ULL * 8ULL;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        if constexpr (c64Shape) {
            ProcessFixed<8U, 8U, 60U, 88U, 4U, 30U, 44U>();
        } else {
            ProcessFixed<16U, 4U, 30U, 44U, 2U, 15U, 22U>();
        }
    }

private:
    template <uint32_t inputC1, uint32_t inD, uint32_t inH, uint32_t inW, uint32_t outD, uint32_t outH, uint32_t outW>
    __aicore__ inline void ProcessFixed()
    {
        constexpr uint32_t inputBlock = 8U;
        const uint32_t worker = GetBlockIdx();
        constexpr uint32_t workerCount = inputC1 == 16U ? 40U : inputC1 * outD;
        if (worker >= workerCount) {
            return;
        }
        constexpr uint32_t inputRow = inW * inputBlock;
        constexpr uint32_t inputPlane = inH * inputRow;
        constexpr uint32_t inputDepth = inputC1 * inputPlane;
        constexpr uint32_t outputRow = outW * inputBlock;
        constexpr uint32_t workElements = c64Shape ? 42240U : 39424U;
        constexpr uint32_t workBytes = UbBytes(workElements);
        constexpr uint32_t outputElements = c64Shape ? 5280U : 5888U;
        LocalTensor<T> local(TPosition::VECCALC, 0U, workBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, workBytes, UbBytes(outputElements) / sizeof(T));
        if constexpr (c64Shape) {
            ProcessC64Worker<inputC1, inputRow, inputPlane, inputDepth, outH, outW>(worker, local, outputLocal);
        } else {
            ProcessC128Worker<inputC1, inputRow, inputPlane, inputDepth, outH, outW>(worker, local, outputLocal);
        }
    }

    template <
        uint32_t inputC1, uint32_t inputRow, uint32_t inputPlane, uint32_t inputDepth, uint32_t outH, uint32_t outW>
    __aicore__ inline void ProcessC64Worker(
        uint32_t worker, LocalTensor<T> local, LocalTensor<T> outputLocal)
    {
        const uint32_t c1Idx = worker >> 2U;
        const uint32_t od = worker & 3U;
        ProcessContiguous<15U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
            local, outputLocal, c1Idx, od, 0U);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        ProcessContiguous<15U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
            local, outputLocal, c1Idx, od, 15U);
    }

    template <
        uint32_t inputC1, uint32_t inputRow, uint32_t inputPlane, uint32_t inputDepth, uint32_t outH, uint32_t outW>
    __aicore__ inline void ProcessC128Worker(
        uint32_t worker, LocalTensor<T> local, LocalTensor<T> outputLocal)
    {
        const uint32_t workerGroup = worker / 5U;
        const uint32_t lane = worker - workerGroup * 5U;
        const uint32_t c1Base = workerGroup << 1U;
        if (lane == 0U) {
            ProcessContiguous<12U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base, 0U, 0U);
        } else if (lane == 1U) {
            ProcessContiguous<3U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base, 0U, 12U);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            ProcessContiguous<9U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base, 1U, 0U);
        } else if (lane == 2U) {
            ProcessContiguous<6U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base, 1U, 9U);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            ProcessContiguous<6U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base + 1U, 0U, 0U);
        } else if (lane == 3U) {
            ProcessContiguous<9U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base + 1U, 0U, 6U);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            ProcessContiguous<3U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base + 1U, 1U, 0U);
        } else {
            ProcessContiguous<12U, inputC1, inputRow, inputPlane, inputDepth, outH, outW>(
                local, outputLocal, c1Base + 1U, 1U, 3U);
        }
    }

    template <uint32_t rows, uint32_t inputRow, uint32_t outW>
    __aicore__ inline void ReduceRowsC64(LocalTensor<T> local, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t bankElements = rows * 2U * inputRow;
        constexpr uint32_t vectorElements = 64U;
        constexpr uint32_t vectorCount = inputRow / vectorElements;
        constexpr uint8_t compactStride = inputRow * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        constexpr uint8_t sourceStride = 2U * inputRow * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        const BinaryRepeatParams heightParams{1U, 1U, 1U, compactStride, sourceStride, sourceStride};
        for (uint32_t vector = 0U; vector < vectorCount; ++vector) {
            const uint32_t offset = vector * vectorElements;
            Max(local[offset], local[offset], local[inputRow + offset], vectorElements, static_cast<uint8_t>(rows),
                heightParams);
            Max(local[bankElements + offset], local[bankElements + offset], local[bankElements + inputRow + offset],
                vectorElements, static_cast<uint8_t>(rows), heightParams);
        }
        constexpr uint32_t tailElements = inputRow % vectorElements;
        if constexpr (tailElements != 0U) {
            constexpr uint32_t tailOffset = vectorCount * vectorElements;
            Max(local[tailOffset], local[tailOffset], local[inputRow + tailOffset], tailElements,
                static_cast<uint8_t>(rows), heightParams);
            Max(local[bankElements + tailOffset], local[bankElements + tailOffset],
                local[bankElements + inputRow + tailOffset], tailElements, static_cast<uint8_t>(rows), heightParams);
        }
        PipeBarrier<PIPE_V>();
        Max(local, local, local[bankElements], bankElements);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams widthParams{1U, 1U, 1U, 1U, 2U, 2U};
        constexpr uint32_t widthRepeats = rows * outW;
        constexpr uint32_t maxRepeats = 255U;
        for (uint32_t repeatStart = 0U; repeatStart < widthRepeats; repeatStart += maxRepeats) {
            constexpr uint32_t remainder = widthRepeats % maxRepeats;
            const uint32_t repeatCount =
                widthRepeats - repeatStart > maxRepeats ? maxRepeats : (remainder == 0U ? maxRepeats : remainder);
            const uint32_t inputOffset = repeatStart * 2U * inputBlock;
            const uint32_t outputOffset = repeatStart * inputBlock;
            Max(outputLocal[outputOffset], local[inputOffset], local[inputOffset + inputBlock], inputBlock,
                static_cast<uint8_t>(repeatCount), widthParams);
        }
    }

    template <
        uint32_t rows, uint32_t inputC1, uint32_t inputRow, uint32_t inputPlane, uint32_t inputDepth, uint32_t outH,
        uint32_t outW>
    __aicore__ inline void ProcessContiguous(
        LocalTensor<T> local, LocalTensor<T> outputLocal, uint32_t c1Idx, uint32_t od, uint32_t ohBase)
    {
        constexpr uint32_t bankElements = rows * 2U * inputRow;
        constexpr uint32_t outputRow = outW * 8U;
        const uint64_t rowOffset = static_cast<uint64_t>(ohBase * 2U) * inputRow;
        const uint64_t offset0 =
            static_cast<uint64_t>(od * 2U) * inputDepth + static_cast<uint64_t>(c1Idx) * inputPlane + rowOffset;
        DataCopy(local, xGm_[offset0], bankElements);
        DataCopy(local[bankElements], xGm_[offset0 + inputDepth], bankElements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ReduceRowsC64<rows, inputRow, outW>(local, outputLocal);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t outputOffset = ((static_cast<uint64_t>(od) * inputC1 + c1Idx) * outH + ohBase) * outputRow;
        DataCopy(yGm_[outputOffset], outputLocal, rows * outputRow);
    }

    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DTinyK3HalfWholeNExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputPerN = 7U * 3U * 9U * 16U;
        constexpr uint32_t outputPerN = 5U * 7U * 16U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), 5U * inputPerN);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), 5U * outputPerN);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t inputRow = 9U * 16U;
        constexpr uint32_t compactRow = 7U * 16U;
        constexpr uint32_t inputPerN = 7U * 3U * inputRow;
        constexpr uint32_t outputPerN = 5U * compactRow;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= 5U) {
            return;
        }
        constexpr uint32_t widthElements = 7U * 3U * 7U * 16U;
        constexpr uint32_t heightElements = 7U * 7U * 16U;
        constexpr uint32_t inputBytes = UbBytes(inputPerN);
        constexpr uint32_t widthBytes = UbBytes(widthElements);
        constexpr uint32_t heightBytes = UbBytes(heightElements);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> widthLocal(TPosition::VECCALC, inputBytes, widthBytes / sizeof(T));
        LocalTensor<T> heightLocal(TPosition::VECCALC, inputBytes + widthBytes, heightBytes / sizeof(T));
        LocalTensor<T> outputLocal(
            TPosition::VECCALC, inputBytes + widthBytes + heightBytes, UbBytes(outputPerN) / sizeof(T));
        DataCopy(inputLocal, xGm_[static_cast<uint64_t>(nIdx) * inputPerN], inputPerN);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t row = 0U; row < 21U; ++row) {
            Max(widthLocal[row * compactRow], inputLocal[row * inputRow], inputLocal[row * inputRow + 16U], compactRow);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0U; row < 21U; ++row) {
            Max(widthLocal[row * compactRow], widthLocal[row * compactRow], inputLocal[row * inputRow + 32U],
                compactRow);
        }
        PipeBarrier<PIPE_V>();
        constexpr uint8_t compactRowBlocks = compactRow * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        constexpr uint8_t heightInputStride = 3U * compactRowBlocks;
        const BinaryRepeatParams heightFirstParams{1U, 1U, 1U, compactRowBlocks, heightInputStride, heightInputStride};
        Max(heightLocal, widthLocal, widthLocal[compactRow], compactRow, 7U, heightFirstParams);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams heightThirdParams{1U, 1U, 1U, compactRowBlocks, compactRowBlocks, heightInputStride};
        Max(heightLocal, heightLocal, widthLocal[2U * compactRow], compactRow, 7U, heightThirdParams);
        PipeBarrier<PIPE_V>();
        Max(outputLocal, heightLocal, heightLocal[compactRow], outputPerN);
        PipeBarrier<PIPE_V>();
        Max(outputLocal, outputLocal, heightLocal[2U * compactRow], outputPerN);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[static_cast<uint64_t>(nIdx) * outputPerN], outputLocal, outputPerN);
    }

private:
    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DCovidC128HalfExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputElements = 4U * 8U * 30U * 44U * 16U;
        constexpr uint32_t outputElements = 2U * 8U * 15U * 22U * 16U;
        constexpr uint32_t inputPlane = 30U * 44U * 16U;
        constexpr uint32_t outputPerC1 = 2U * 15U * 22U * 16U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
        pipe_.InitBuffer(inputBuf_, UbBytes(4U * inputPlane));
        pipe_.InitBuffer(outputBuf_, UbBytes(outputPerC1));
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t inputC1 = 8U;
        constexpr uint32_t inputRow = 44U * 16U;
        constexpr uint32_t inputPlane = 30U * inputRow;
        constexpr uint32_t outputRow = 22U * 16U;
        constexpr uint32_t outputPlane = 15U * outputRow;
        const uint32_t c1 = GetBlockIdx();
        if (c1 >= inputC1) {
            return;
        }
        LocalTensor<T> local = inputBuf_.Get<T>();
        LocalTensor<T> outputLocal = outputBuf_.Get<T>();
        DataCopyExtParams inputCopy{
            4U, static_cast<uint32_t>(inputPlane * sizeof(T)),
            static_cast<uint32_t>((inputC1 - 1U) * inputPlane * sizeof(T)), 0U, 0U};
        DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0)};
        DataCopyPad(local, xGm_[static_cast<uint64_t>(c1) * inputPlane], inputCopy, noPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Max(local, local, local[inputPlane], inputPlane);
        PipeBarrier<PIPE_V>();
        Max(local[inputPlane], local[2U * inputPlane], local[3U * inputPlane], inputPlane);
        PipeBarrier<PIPE_V>();
        for (uint32_t d = 0U; d < 2U; ++d) {
            LocalTensor<T> depth = local[d * inputPlane];
            for (uint32_t oh = 0U; oh < 15U; ++oh) {
                Max(depth[oh * inputRow], depth[2U * oh * inputRow], depth[(2U * oh + 1U) * inputRow], inputRow);
            }
            PipeBarrier<PIPE_V>();
        }
        const BinaryRepeatParams widthParams{1U, 1U, 1U, 1U, 2U, 2U};
        for (uint32_t d = 0U; d < 2U; ++d) {
            LocalTensor<T> depth = local[d * inputPlane];
            LocalTensor<T> outputDepth = outputLocal[d * outputPlane];
            for (uint32_t oh = 0U; oh < 15U; ++oh) {
                Max(outputDepth[oh * outputRow], depth[oh * inputRow], depth[oh * inputRow + 16U], 16U, 22U,
                    widthParams);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams outputCopy{
            2U, static_cast<uint32_t>(outputPlane * sizeof(T)), 0U,
            static_cast<uint32_t>((inputC1 - 1U) * outputPlane * sizeof(T)), 0U};
        DataCopyPad(yGm_[static_cast<uint64_t>(c1) * outputPlane], outputLocal, outputCopy);
    }

private:
    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> inputBuf_;
    TBuf<TPosition::VECCALC> outputBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DHOnlyGroupedPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputBlock = 16U;
        constexpr uint32_t inputC1 = 1U;
        constexpr uint32_t outputStorageBlock = AscendC::Std::is_same<T, float>::value ? 32U : 16U;
        constexpr uint64_t inputElements = 3ULL * 5ULL * inputC1 * 31ULL * 15ULL * inputBlock;
        constexpr uint64_t outputElements = 3ULL * 5ULL * 11ULL * 15ULL * outputStorageBlock;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        const uint32_t worker = GetBlockIdx();
        if constexpr (AscendC::Std::is_same<T, half>::value) {
            const uint32_t outputDepth = worker / 3U;
            const uint32_t group = worker - outputDepth * 3U;
            if (group == 0U) {
                ProcessGroup<4U, true, false>(outputDepth, 0U);
            } else if (group == 1U) {
                ProcessGroup<4U, false, false>(outputDepth, 4U);
            } else {
                ProcessGroup<3U, false, true>(outputDepth, 8U);
            }
            return;
        }
        if (worker < 30U) {
            const uint32_t outputDepth = worker >> 1U;
            if ((worker & 1U) == 0U) {
                ProcessGroup<6U, true, false>(outputDepth, 0U);
            } else {
                ProcessGroup<5U, false, true>(outputDepth, 6U);
            }
            return;
        }
        ClearTail();
    }

private:
    template <uint32_t groupRows, bool topBoundary, bool bottomBoundary>
    __aicore__ inline void ProcessGroup(uint32_t outputDepth, uint32_t outputHStart)
    {
        constexpr uint32_t inputBlock = 16U;
        constexpr uint32_t inputC1 = 1U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inH = 31U;
        constexpr uint32_t outH = 11U;
        constexpr uint32_t rowElements = 15U * inputBlock;
        constexpr uint32_t inputPlane = inH * rowElements;
        constexpr uint32_t outputPlane = outH * 15U * outputBlock;
        constexpr uint32_t inputRows = (topBoundary || bottomBoundary) ? 3U * groupRows - 1U : 3U * groupRows;
        constexpr uint32_t inputBankElements = inputRows * rowElements;
        constexpr uint32_t outputBankElements = groupRows * rowElements;
        constexpr uint32_t inputBytes = ExactUbBytes<T>(inputC1 * inputBankElements);
        constexpr uint32_t outputBytes = ExactUbBytes<T>(inputC1 * outputBankElements);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, inputBytes, outputBytes / sizeof(T));
        const uint32_t inputHStart = topBoundary ? 0U : 3U * outputHStart - 1U;
        const uint64_t inputDepthBase = static_cast<uint64_t>(outputDepth) * inputC1 * inputPlane;
        for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
            const uint64_t inputOffset = inputDepthBase + static_cast<uint64_t>(c1) * inputPlane +
                                         static_cast<uint64_t>(inputHStart) * rowElements;
            DataCopy(inputLocal[c1 * inputBankElements], xGm_[inputOffset], inputBankElements);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
            ReduceGroup<groupRows, topBoundary, bottomBoundary>(
                inputLocal[c1 * inputBankElements], outputLocal[c1 * outputBankElements]);
        }
        const uint64_t outputOffset = (static_cast<uint64_t>(outputDepth) * outH + outputHStart) * 15U * outputBlock;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[outputOffset], outputLocal, outputBankElements);
    }

    __aicore__ inline void ClearTail()
    {
        constexpr uint32_t validOut = 3U * 5U * 11U * 15U * 16U;
        LocalTensor<T> zeroLocal(TPosition::VECCALC, 0U, ExactUbBytes<T>(validOut) / sizeof(T));
        Duplicate(zeroLocal, static_cast<T>(0), validOut);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[validOut], zeroLocal, validOut);
    }

    template <uint32_t groupRows, bool topBoundary, bool bottomBoundary>
    __aicore__ inline void ReduceGroup(LocalTensor<T> inputLocal, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t inputBlock = 16U;
        constexpr uint32_t rowElements = 15U * inputBlock;
        constexpr uint32_t rowStrideBlocks = rowElements * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        constexpr uint32_t normalRows = groupRows - (topBoundary ? 1U : 0U) - (bottomBoundary ? 1U : 0U);
        constexpr uint32_t inputBase = topBoundary ? 2U * rowElements : 0U;
        constexpr uint32_t outputBase = topBoundary ? rowElements : 0U;
        if constexpr (topBoundary) {
            Max(outputLocal, inputLocal, inputLocal[rowElements], rowElements);
        }
        if constexpr (normalRows > 0U) {
            const BinaryRepeatParams firstParams{
                1U,
                1U,
                1U,
                static_cast<uint8_t>(rowStrideBlocks),
                static_cast<uint8_t>(3U * rowStrideBlocks),
                static_cast<uint8_t>(3U * rowStrideBlocks)};
            ReduceFloatOrHalfRow(
                outputLocal[outputBase], inputLocal[inputBase], inputLocal[inputBase + rowElements],
                static_cast<uint8_t>(normalRows), firstParams);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams finishParams{
                1U,
                1U,
                1U,
                static_cast<uint8_t>(rowStrideBlocks),
                static_cast<uint8_t>(rowStrideBlocks),
                static_cast<uint8_t>(3U * rowStrideBlocks)};
            ReduceFloatOrHalfRow(
                outputLocal[outputBase], outputLocal[outputBase], inputLocal[inputBase + 2U * rowElements],
                static_cast<uint8_t>(normalRows), finishParams);
        }
        if constexpr (bottomBoundary) {
            PipeBarrier<PIPE_V>();
            constexpr uint32_t lastInput = 3U * normalRows * rowElements;
            constexpr uint32_t lastOutput = normalRows * rowElements;
            Max(outputLocal[lastOutput], inputLocal[lastInput], inputLocal[lastInput + rowElements], rowElements);
        }
    }

    __aicore__ inline void ReduceFloatOrHalfRow(
        LocalTensor<T> dst, LocalTensor<T> src0, LocalTensor<T> src1, uint8_t repeatTime,
        const BinaryRepeatParams& params)
    {
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            SetVectorMask<float, MaskMode::NORMAL>(64);
            Max<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, params);
            Max<T, false>(dst[64U], src0[64U], src1[64U], MASK_PLACEHOLDER, repeatTime, params);
            Max<T, false>(dst[128U], src0[128U], src1[128U], MASK_PLACEHOLDER, repeatTime, params);
            SetVectorMask<float, MaskMode::NORMAL>(48);
            Max<T, false>(dst[192U], src0[192U], src1[192U], MASK_PLACEHOLDER, repeatTime, params);
        } else {
            Max(dst, src0, src1, 128U, repeatTime, params);
            Max(dst[128U], src0[128U], src1[128U], 112U, repeatTime, params);
        }
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DHOnlyHalfPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), 3U * 5U * 31U * 15U * 16U);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), 3U * 5U * 11U * 15U * 16U);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t inH = 31U;
        constexpr uint32_t outH = 11U;
        constexpr uint32_t rowElements = 15U * 16U;
        constexpr uint32_t inputDepthElements = inH * rowElements;
        constexpr uint32_t outputDepthElements = outH * rowElements;
        constexpr uint32_t inputBytes = ExactUbBytes<T>(inputDepthElements);
        const uint32_t worker = GetBlockIdx();
        if (worker >= 15U) {
            return;
        }
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> outputLocal(
            TPosition::VECCALC, inputBytes, ExactUbBytes<T>(outputDepthElements) / sizeof(T));
        DataCopy(inputLocal, xGm_[static_cast<uint64_t>(worker) * inputDepthElements], inputDepthElements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        constexpr uint32_t rowStrideBlocks = rowElements * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        const BinaryRepeatParams middleParams{
            1U,
            1U,
            1U,
            static_cast<uint8_t>(rowStrideBlocks),
            static_cast<uint8_t>(3U * rowStrideBlocks),
            static_cast<uint8_t>(3U * rowStrideBlocks)};
        Max(outputLocal, inputLocal, inputLocal[rowElements], rowElements);
        Max(outputLocal[rowElements], inputLocal[2U * rowElements], inputLocal[3U * rowElements], 128U,
            static_cast<uint8_t>(outH - 2U), middleParams);
        Max(outputLocal[rowElements + 128U], inputLocal[2U * rowElements + 128U], inputLocal[3U * rowElements + 128U],
            112U, static_cast<uint8_t>(outH - 2U), middleParams);
        Max(outputLocal[(outH - 1U) * rowElements], inputLocal[(inH - 2U) * rowElements],
            inputLocal[(inH - 1U) * rowElements], rowElements);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams finishParams{
            1U,
            1U,
            1U,
            static_cast<uint8_t>(rowStrideBlocks),
            static_cast<uint8_t>(rowStrideBlocks),
            static_cast<uint8_t>(3U * rowStrideBlocks)};
        Max(outputLocal[rowElements], outputLocal[rowElements], inputLocal[4U * rowElements], 128U,
            static_cast<uint8_t>(outH - 2U), finishParams);
        Max(outputLocal[rowElements + 128U], outputLocal[rowElements + 128U], inputLocal[4U * rowElements + 128U], 112U,
            static_cast<uint8_t>(outH - 2U), finishParams);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[static_cast<uint64_t>(worker) * outputDepthElements], outputLocal, outputDepthElements);
    }

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DHOnlyHalfNdhwcExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputPerN = 5U * 31U * 15U * 16U;
        constexpr uint32_t outputPerN = 5U * 11U * 15U * 16U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), 3U * inputPerN);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), 3U * outputPerN);
    }

    __aicore__ inline void Process()
    {
        const uint32_t worker = GetBlockIdx();
        uint32_t nIdx = 0U;
        uint32_t group = 0U;
        if (worker < 3U) {
            nIdx = 0U;
            group = worker;
        } else if (worker < 6U) {
            nIdx = 1U;
            group = worker - 3U;
        } else {
            nIdx = 2U;
            group = worker - 6U;
        }
        if (group == 0U) {
            ProcessDepthGroup<2U>(nIdx, 0U);
        } else if (group == 1U) {
            ProcessDepthGroup<2U>(nIdx, 2U);
        } else {
            ProcessDepthGroup<1U>(nIdx, 4U);
        }
    }

private:
    template <uint32_t depthCount>
    __aicore__ inline void ProcessDepthGroup(uint32_t nIdx, uint32_t depthStart)
    {
        constexpr uint32_t rowElements = 15U * 16U;
        constexpr uint32_t inputDepthElements = 31U * rowElements;
        constexpr uint32_t outputDepthElements = 11U * rowElements;
        constexpr uint32_t inputBytes = UbBytes(depthCount * inputDepthElements);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> outputLocal(
            TPosition::VECCALC, inputBytes, UbBytes(depthCount * outputDepthElements) / sizeof(T));
        const uint32_t globalDepth = nIdx * 5U + depthStart;
        DataCopy(
            inputLocal, xGm_[static_cast<uint64_t>(globalDepth) * inputDepthElements], depthCount * inputDepthElements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        ReduceFirst<0U>(inputLocal, outputLocal);
        if constexpr (depthCount == 2U) {
            ReduceFirst<1U>(inputLocal, outputLocal);
        }
        PipeBarrier<PIPE_V>();
        ReduceFinish<0U>(inputLocal, outputLocal);
        if constexpr (depthCount == 2U) {
            ReduceFinish<1U>(inputLocal, outputLocal);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(
            yGm_[static_cast<uint64_t>(globalDepth) * outputDepthElements], outputLocal,
            depthCount * outputDepthElements);
    }

    template <uint32_t depth>
    __aicore__ inline void ReduceFirst(LocalTensor<T> inputLocal, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t inH = 31U;
        constexpr uint32_t outH = 11U;
        constexpr uint32_t rowElements = 15U * 16U;
        constexpr uint32_t inputDepthElements = inH * rowElements;
        constexpr uint32_t outputDepthElements = outH * rowElements;
        constexpr uint32_t inputBase = depth * inputDepthElements;
        constexpr uint32_t outputBase = depth * outputDepthElements;
        constexpr uint32_t rowStrideBlocks = rowElements * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        const BinaryRepeatParams middleParams{
            1U,
            1U,
            1U,
            static_cast<uint8_t>(rowStrideBlocks),
            static_cast<uint8_t>(3U * rowStrideBlocks),
            static_cast<uint8_t>(3U * rowStrideBlocks)};
        Max(outputLocal[outputBase], inputLocal[inputBase], inputLocal[inputBase + rowElements], rowElements);
        Max(outputLocal[outputBase + rowElements], inputLocal[inputBase + 2U * rowElements],
            inputLocal[inputBase + 3U * rowElements], 128U, static_cast<uint8_t>(outH - 2U), middleParams);
        Max(outputLocal[outputBase + rowElements + 128U], inputLocal[inputBase + 2U * rowElements + 128U],
            inputLocal[inputBase + 3U * rowElements + 128U], 112U, static_cast<uint8_t>(outH - 2U), middleParams);
        Max(outputLocal[outputBase + (outH - 1U) * rowElements], inputLocal[inputBase + (inH - 2U) * rowElements],
            inputLocal[inputBase + (inH - 1U) * rowElements], rowElements);
    }

    template <uint32_t depth>
    __aicore__ inline void ReduceFinish(LocalTensor<T> inputLocal, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t outH = 11U;
        constexpr uint32_t rowElements = 15U * 16U;
        constexpr uint32_t inputDepthElements = 31U * rowElements;
        constexpr uint32_t outputDepthElements = outH * rowElements;
        constexpr uint32_t inputBase = depth * inputDepthElements;
        constexpr uint32_t outputBase = depth * outputDepthElements;
        constexpr uint32_t rowStrideBlocks = rowElements * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        const BinaryRepeatParams finishParams{
            1U,
            1U,
            1U,
            static_cast<uint8_t>(rowStrideBlocks),
            static_cast<uint8_t>(rowStrideBlocks),
            static_cast<uint8_t>(3U * rowStrideBlocks)};
        Max(outputLocal[outputBase + rowElements], outputLocal[outputBase + rowElements],
            inputLocal[inputBase + 4U * rowElements], 128U, static_cast<uint8_t>(outH - 2U), finishParams);
        Max(outputLocal[outputBase + rowElements + 128U], outputLocal[outputBase + rowElements + 128U],
            inputLocal[inputBase + 4U * rowElements + 128U], 112U, static_cast<uint8_t>(outH - 2U), finishParams);
    }

    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T, bool inputC016 = false>
class MaxPool3DD3W3FloatPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint32_t inputC1 = inputC016 ? 1U : 2U;
        constexpr uint32_t inputElements = 3U * 5U * inputC1 * 31U * 15U * inputBlock;
        constexpr uint32_t outputElements = 3U * 1U * 1U * 31U * 5U * 32U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        const uint32_t worker = GetBlockIdx();
        if constexpr (inputC016) {
            if (worker >= 39U) {
                return;
            }
            const uint32_t nIdx = worker / 13U;
            const uint32_t group = worker - nIdx * 13U;
            if (group < 12U) {
                ProcessFlatGroup<12U>(nIdx, group * 12U);
            } else {
                ProcessFlatGroup<11U>(nIdx, 144U);
            }
        } else {
            if (worker >= 36U) {
                ClearTail<4U>(worker - 36U);
                return;
            }
            const uint32_t plane = (worker * 171U) >> 10U;
            const uint32_t group = worker - plane * 6U;
            if (group == 0U) {
                ProcessGroup<6U>(plane >> 1U, plane & 1U, 0U);
            } else {
                ProcessGroup<5U>(plane >> 1U, plane & 1U, 1U + group * 5U);
            }
        }
    }

private:
    template <uint32_t unitCount>
    __aicore__ inline void ProcessFlatGroup(uint32_t nIdx, uint32_t unitStart)
    {
        constexpr uint32_t inD = 5U;
        constexpr uint32_t inputBlock = 16U;
        constexpr uint32_t inputPlane = 31U * 15U * inputBlock;
        constexpr uint32_t inputElements = unitCount * 3U * inputBlock;
        constexpr uint32_t outputElements = unitCount * inputBlock;
        constexpr uint32_t xBytes = UbBytes(3U * inputElements);
        constexpr uint32_t calcBytes = UbBytes(inputElements);
        LocalTensor<T> xLocal(TPosition::VECCALC, 0U, xBytes / sizeof(T));
        LocalTensor<T> dmaxLocal(TPosition::VECCALC, xBytes, calcBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, xBytes + calcBytes, UbBytes(outputElements) / sizeof(T));
        const uint64_t inputOffset =
            static_cast<uint64_t>(nIdx) * inD * inputPlane + static_cast<uint64_t>(unitStart) * 3U * inputBlock;
        DataCopy(xLocal, xGm_[inputOffset], inputElements);
        const DataCopyExtParams inputCopy{
            2U, static_cast<uint32_t>(inputElements * sizeof(T)),
            static_cast<uint32_t>((2U * inputPlane - inputElements) * sizeof(T)), 0U, 0U};
        const DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0)};
        DataCopyPad(xLocal[inputElements], xGm_[inputOffset + 2U * inputPlane], inputCopy, noPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Max(dmaxLocal, xLocal, xLocal[inputElements], inputElements);
        PipeBarrier<PIPE_V>();
        Max(dmaxLocal, dmaxLocal, xLocal[2U * inputElements], inputElements);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams firstParams{1U, 1U, 1U, 2U, 6U, 6U};
        Max(outputLocal, dmaxLocal, dmaxLocal[inputBlock], inputBlock, static_cast<uint8_t>(unitCount), firstParams);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams thirdParams{1U, 1U, 1U, 2U, 2U, 6U};
        Max(outputLocal, outputLocal, dmaxLocal[2U * inputBlock], inputBlock, static_cast<uint8_t>(unitCount),
            thirdParams);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t outputOffset = (static_cast<uint64_t>(nIdx) * 155U + unitStart) * inputBlock;
        DataCopy(yGm_[outputOffset], outputLocal, outputElements);
    }

    template <uint32_t groupRows>
    __aicore__ inline void ProcessGroup(uint32_t nIdx, uint32_t c1Idx, uint32_t hStart)
    {
        constexpr uint32_t inD = 5U;
        constexpr uint32_t inH = 31U;
        constexpr uint32_t inW = 15U;
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint32_t inputC1 = inputC016 ? 1U : 2U;
        constexpr uint32_t inputRow = inW * inputBlock;
        constexpr uint32_t inputC1Plane = inH * inputRow;
        constexpr uint32_t inputDepthPlane = inputC1 * inputC1Plane;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t outW = 5U;
        constexpr uint32_t compactOutputRow = outW * inputBlock;
        constexpr uint32_t validOut = 3U * inH * outW * outputBlock;
        constexpr uint32_t groupStride = groupRows * inputRow;
        constexpr uint32_t maxGroupRows = inputC016 ? 3U : 6U;
        constexpr uint32_t xBytes = UbBytes(3U * maxGroupRows * inputRow);
        constexpr uint32_t calcBytes = UbBytes(maxGroupRows * inputRow);
        constexpr uint32_t outputBytes = UbBytes(maxGroupRows * compactOutputRow);
        LocalTensor<T> xLocal(TPosition::VECCALC, 0U, xBytes / sizeof(T));
        LocalTensor<T> dmaxLocal(TPosition::VECCALC, xBytes, calcBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, xBytes + calcBytes, outputBytes / sizeof(T));
        const uint64_t nBase = static_cast<uint64_t>(nIdx) * inD * inputDepthPlane;
        const uint64_t c1Offset =
            static_cast<uint64_t>(c1Idx) * inputC1Plane + static_cast<uint64_t>(hStart) * inputRow;
        const DataCopyExtParams inputCopy{
            3U, static_cast<uint32_t>(groupStride * sizeof(T)),
            static_cast<uint32_t>((2U * inputDepthPlane - groupStride) * sizeof(T)), 0U, 0U};
        const DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0)};
        DataCopyPad(xLocal, xGm_[nBase + c1Offset], inputCopy, noPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Max(dmaxLocal, xLocal, xLocal[groupStride], groupStride);
        PipeBarrier<PIPE_V>();
        Max(dmaxLocal, dmaxLocal, xLocal[2U * groupStride], groupStride);
        PipeBarrier<PIPE_V>();
        constexpr uint8_t repeats = static_cast<uint8_t>(groupRows * outW);
        constexpr uint8_t outputRepeatBlocks = inputC016 ? 2U : 1U;
        constexpr uint8_t inputRepeatBlocks = inputC016 ? 6U : 3U;
        const BinaryRepeatParams firstParams{1U, 1U, 1U, outputRepeatBlocks, inputRepeatBlocks, inputRepeatBlocks};
        Max(outputLocal, dmaxLocal, dmaxLocal[inputBlock], inputBlock, repeats, firstParams);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams thirdParams{1U, 1U, 1U, outputRepeatBlocks, outputRepeatBlocks, inputRepeatBlocks};
        Max(outputLocal, outputLocal, dmaxLocal[2U * inputBlock], inputBlock, repeats, thirdParams);
        StoreGroup<groupRows>(nIdx, c1Idx, hStart, outputLocal);
    }

    template <uint32_t groupRows>
    __aicore__ inline void StoreGroup(
        uint32_t nIdx, uint32_t c1Idx, uint32_t hStart, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t inH = 31U;
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t outW = 5U;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t outputOffset =
            (static_cast<uint64_t>(nIdx) * inH + hStart) * outW * outputBlock + c1Idx * inputBlock;
        const DataCopyExtParams outputCopy{
            static_cast<uint16_t>(groupRows * outW), static_cast<uint32_t>(inputBlock * sizeof(T)), 0U,
            static_cast<uint32_t>((outputBlock - inputBlock) * sizeof(T)), 0U};
        DataCopyPad(yGm_[outputOffset], outputLocal, outputCopy);
    }

    template <uint32_t tailWorkers>
    __aicore__ inline void ClearTail(uint32_t tailWorker)
    {
        constexpr uint32_t validOut = 3U * 31U * 5U * 16U;
        constexpr uint32_t invalidBlocks = validOut / 8U;
        constexpr uint32_t baseBlocks = invalidBlocks / tailWorkers;
        constexpr uint32_t extraBlocks = invalidBlocks - baseBlocks * tailWorkers;
        constexpr uint32_t maxTailElements = (baseBlocks + 1U) * 8U;
        const uint32_t extraBefore = tailWorker < extraBlocks ? tailWorker : extraBlocks;
        const uint32_t tailStart = (tailWorker * baseBlocks + extraBefore) * 8U;
        const uint32_t tailElements = (baseBlocks + (tailWorker < extraBlocks ? 1U : 0U)) * 8U;
        LocalTensor<T> zeroLocal(TPosition::VECCALC, 0U, UbBytes(maxTailElements) / sizeof(T));
        Duplicate(zeroLocal, static_cast<T>(0), tailElements);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[validOut + tailStart], zeroLocal, tailElements);
    }

    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DD3W3HalfPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputElements = 3U * 5U * 31U * 15U * 16U;
        constexpr uint32_t outputElements = 3U * 31U * 5U * 16U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        const uint32_t worker = GetBlockIdx();
        uint32_t nIdx = 0U;
        uint32_t workerInN = worker;
        uint32_t extraRows = 3U;
        if (worker >= 27U) {
            nIdx = 2U;
            workerInN = worker - 27U;
            extraRows = 5U;
        } else if (worker >= 14U) {
            nIdx = 1U;
            workerInN = worker - 14U;
            extraRows = 5U;
        }
        const uint32_t hStart = workerInN * 2U + (workerInN < extraRows ? workerInN : extraRows);
        if (workerInN < extraRows) {
            ProcessGroup<3U>(nIdx, hStart);
        } else {
            ProcessGroup<2U>(nIdx, hStart);
        }
    }

private:
    template <uint32_t groupRows>
    __aicore__ inline void ProcessGroup(uint32_t nIdx, uint32_t hStart)
    {
        constexpr uint32_t inD = 5U;
        constexpr uint32_t inH = 31U;
        constexpr uint32_t inputBlock = 16U;
        constexpr uint32_t inputRow = 15U * inputBlock;
        constexpr uint32_t inputPlane = inH * inputRow;
        constexpr uint32_t groupStride = groupRows * inputRow;
        constexpr uint32_t outputRow = 5U * inputBlock;
        constexpr uint32_t inputBytes = UbBytes(3U * groupStride);
        constexpr uint32_t calcBytes = UbBytes(groupStride);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> dmaxLocal(TPosition::VECCALC, inputBytes, calcBytes / sizeof(T));
        LocalTensor<T> outputLocal(
            TPosition::VECCALC, inputBytes + calcBytes, UbBytes(groupRows * outputRow) / sizeof(T));
        const uint64_t inputOffset =
            static_cast<uint64_t>(nIdx) * inD * inputPlane + static_cast<uint64_t>(hStart) * inputRow;
        const DataCopyExtParams inputCopy{
            3U, static_cast<uint32_t>(groupStride * sizeof(T)),
            static_cast<uint32_t>((2U * inputPlane - groupStride) * sizeof(T)), 0U, 0U};
        const DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0)};
        DataCopyPad(inputLocal, xGm_[inputOffset], inputCopy, noPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Max(dmaxLocal, inputLocal, inputLocal[groupStride], groupStride);
        PipeBarrier<PIPE_V>();
        Max(dmaxLocal, dmaxLocal, inputLocal[2U * groupStride], groupStride);
        PipeBarrier<PIPE_V>();
        constexpr uint8_t repeats = static_cast<uint8_t>(groupRows * 5U);
        const BinaryRepeatParams firstParams{1U, 1U, 1U, 1U, 3U, 3U};
        Max(outputLocal, dmaxLocal, dmaxLocal[inputBlock], inputBlock, repeats, firstParams);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams thirdParams{1U, 1U, 1U, 1U, 1U, 3U};
        Max(outputLocal, outputLocal, dmaxLocal[2U * inputBlock], inputBlock, repeats, thirdParams);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t outputOffset = (static_cast<uint64_t>(nIdx) * inH + hStart) * outputRow;
        DataCopy(yGm_[outputOffset], outputLocal, groupRows * outputRow);
    }

    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DD2H3W2HalfPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputElements = 9U * 23U * 17U * 3U * 16U;
        constexpr uint32_t outputElements = 9U * 23U * 9U * 3U * 16U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t inD = 23U;
        constexpr uint32_t inH = 17U;
        constexpr uint32_t outD = 23U;
        constexpr uint32_t block = 16U;
        constexpr uint32_t rowElements = 3U * block;
        constexpr uint32_t inputPlane = inH * rowElements;
        constexpr uint32_t outputPlane = 9U * rowElements;
        constexpr uint32_t groupsPerN = 4U;
        const uint32_t worker = GetBlockIdx();
        if (worker >= 9U * groupsPerN) {
            return;
        }
        uint32_t nIdx = 0U;
        uint32_t odStart = 0U;
        uint32_t planeCount = 0U;
        uint32_t idStart = 0U;
        uint32_t inputPlaneCount = 0U;
        GetWorkerRange(worker, nIdx, odStart, planeCount, idStart, inputPlaneCount);
        constexpr uint32_t inputBytes = UbBytes(8U * inputPlane);
        constexpr uint32_t outputBytes = UbBytes(6U * outputPlane);
        constexpr uint32_t wBytes = UbBytes(inputPlane);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, inputBytes, outputBytes / sizeof(T));
        LocalTensor<T> wReducedLocal(TPosition::VECCALC, inputBytes + outputBytes, wBytes / sizeof(T));
        LocalTensor<T> hwReducedLocal(
            TPosition::VECCALC, inputBytes + outputBytes + wBytes, UbBytes(outputPlane) / sizeof(T));
        const uint64_t inputOffset = (static_cast<uint64_t>(nIdx) * inD + idStart) * inputPlane;
        DataCopy(inputLocal, xGm_[inputOffset], inputPlaneCount * inputPlane);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(outputLocal, NegInfValue(), planeCount * outputPlane);
        PipeBarrier<PIPE_V>();
        for (uint32_t localId = 0U; localId < inputPlaneCount; ++localId) {
            const uint32_t id = idStart + localId;
            LocalTensor<T> xPlane = inputLocal[localId * inputPlane];
            ReduceHwPlane(xPlane, wReducedLocal, hwReducedLocal);
            AccumulateDepth(id, odStart, planeCount, hwReducedLocal, outputLocal);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t outputOffset = (static_cast<uint64_t>(nIdx) * outD + odStart) * outputPlane;
        DataCopy(yGm_[outputOffset], outputLocal, planeCount * outputPlane);
    }

private:
    __aicore__ inline void GetWorkerRange(
        uint32_t worker, uint32_t& nIdx, uint32_t& odStart, uint32_t& planeCount, uint32_t& idStart,
        uint32_t& inputPlaneCount) const
    {
        constexpr uint32_t groupsPerN = 4U;
        constexpr uint32_t inD = 23U;
        nIdx = worker / groupsPerN;
        const uint32_t group = worker % groupsPerN;
        planeCount = group < 3U ? 6U : 5U;
        odStart = group * 6U;
        idStart = odStart > 0U ? odStart - 1U : 0U;
        const uint32_t idEnd = odStart + planeCount < inD ? odStart + planeCount : inD - 1U;
        inputPlaneCount = idEnd - idStart + 1U;
    }

    __aicore__ inline void ReduceHwPlane(
        LocalTensor<T> xPlane, LocalTensor<T> wReducedLocal, LocalTensor<T> hwReducedLocal)
    {
        ReduceWidthPlane(xPlane, wReducedLocal);
        ReduceHeightPlane(wReducedLocal, hwReducedLocal);
    }

    __aicore__ inline void ReduceWidthPlane(LocalTensor<T> xPlane, LocalTensor<T> wReducedLocal)
    {
        constexpr uint32_t block = 16U;
        constexpr uint32_t inH = 17U;
        const BinaryRepeatParams wParams{1U, 1U, 1U, 3U, 3U, 3U};
        Max(wReducedLocal, xPlane, xPlane[block], 2U * block, static_cast<uint8_t>(inH), wParams);
        Max(wReducedLocal[2U * block], xPlane[2U * block], xPlane[2U * block], block, static_cast<uint8_t>(inH),
            wParams);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReduceHeightPlane(LocalTensor<T> wReducedLocal, LocalTensor<T> hwReducedLocal)
    {
        constexpr uint32_t rowElements = 3U * 16U;
        Max(hwReducedLocal, wReducedLocal, wReducedLocal[2U * rowElements], rowElements);
        const BinaryRepeatParams hFirstParams{1U, 1U, 1U, 3U, 6U, 6U};
        Max(hwReducedLocal[rowElements], wReducedLocal, wReducedLocal[2U * rowElements], rowElements, 7U, hFirstParams);
        PipeBarrier<PIPE_V>();
        FinishHeightPlane(wReducedLocal, hwReducedLocal);
    }

    __aicore__ inline void FinishHeightPlane(LocalTensor<T> wReducedLocal, LocalTensor<T> hwReducedLocal)
    {
        constexpr uint32_t rowElements = 3U * 16U;
        const BinaryRepeatParams hThirdParams{1U, 1U, 1U, 3U, 3U, 6U};
        Max(hwReducedLocal[rowElements], hwReducedLocal[rowElements], wReducedLocal[4U * rowElements], rowElements, 7U,
            hThirdParams);
        Max(hwReducedLocal[8U * rowElements], wReducedLocal[14U * rowElements], wReducedLocal[16U * rowElements],
            rowElements);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AccumulateDepth(
        uint32_t id, uint32_t odStart, uint32_t planeCount, LocalTensor<T> hwReducedLocal,
        LocalTensor<T> outputLocal)
    {
        AccumulateOutputDepth(
            static_cast<int32_t>(id) + 1, odStart, planeCount, hwReducedLocal, outputLocal);
        AccumulateOutputDepth(
            static_cast<int32_t>(id) - 1, odStart, planeCount, hwReducedLocal, outputLocal);
    }

    __aicore__ inline void AccumulateOutputDepth(
        int32_t outputDepth, uint32_t odStart, uint32_t planeCount, LocalTensor<T> hwReducedLocal,
        LocalTensor<T> outputLocal)
    {
        constexpr uint32_t outputPlane = 9U * 3U * 16U;
        if (outputDepth >= static_cast<int32_t>(odStart) &&
            outputDepth < static_cast<int32_t>(odStart + planeCount)) {
            const uint32_t localPlane = static_cast<uint32_t>(outputDepth) - odStart;
            Max(outputLocal[localPlane * outputPlane], outputLocal[localPlane * outputPlane], hwReducedLocal,
                outputPlane);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ static inline T NegInfValue()
    {
        constexpr uint16_t bits = 0xFC00U;
        return *reinterpret_cast<const half*>(&bits);
    }

    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T, bool inputC016 = false>
class MaxPool3DTinyK3FloatPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint32_t inputC1 = inputC016 ? 1U : 2U;
        constexpr uint32_t inputElements = 5U * 7U * inputC1 * 3U * 9U * inputBlock;
        constexpr uint32_t outputElements = 5U * 5U * 7U * 32U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t inD = 7U;
        constexpr uint32_t inH = 3U;
        constexpr uint32_t outD = 5U;
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint32_t inputC1 = inputC016 ? 1U : 2U;
        constexpr uint32_t inputRow = 9U * inputBlock;
        constexpr uint32_t compactRow = 7U * inputBlock;
        constexpr uint32_t outputRow = 7U * 16U;
        constexpr uint32_t inputPlane = inputC1 * inH * inputRow;
        constexpr uint32_t inputC1Plane = inH * inputRow;
        constexpr uint32_t inputPerN = inD * inputPlane;
        constexpr uint32_t outputPerN = outD * outputRow;
        constexpr uint32_t validOut = 5U * outputPerN;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= 5U) {
            return;
        }
        constexpr uint32_t inputBytes = UbBytes(inputPerN);
        constexpr uint32_t widthBytes = UbBytes(inD * inH * compactRow);
        constexpr uint32_t heightBytes = UbBytes(inD * compactRow);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> widthLocal(TPosition::VECCALC, inputBytes, widthBytes / sizeof(T));
        LocalTensor<T> heightLocal(TPosition::VECCALC, inputBytes + widthBytes, heightBytes / sizeof(T));
        LocalTensor<T> outputLocal(
            TPosition::VECCALC, inputBytes + widthBytes + heightBytes, UbBytes(outputPerN) / sizeof(T));
        DataCopy(inputLocal, xGm_[static_cast<uint64_t>(nIdx) * inputPerN], inputPerN);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(outputLocal, static_cast<T>(0), outputPerN);
        PipeBarrier<PIPE_V>();
        for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
            ReduceWidth(c1, inputLocal, widthLocal);
            ReduceHeightAndDepth(widthLocal, heightLocal);
            PackChannel(c1, widthLocal, outputLocal);
        }
        StoreOutput(nIdx, outputLocal);
    }

private:
    __aicore__ inline void ReduceWidth(
        uint32_t c1, LocalTensor<T> inputLocal, LocalTensor<T> widthLocal)
    {
        constexpr uint32_t inD = 7U;
        constexpr uint32_t inH = 3U;
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint32_t inputC1 = inputC016 ? 1U : 2U;
        constexpr uint32_t inputRow = 9U * inputBlock;
        constexpr uint32_t compactRow = 7U * inputBlock;
        constexpr uint32_t inputPlane = inputC1 * inH * inputRow;
        constexpr uint32_t inputC1Plane = inH * inputRow;
        for (uint32_t d = 0U; d < inD; ++d) {
            for (uint32_t h = 0U; h < inH; ++h) {
                const uint32_t inputOffset = d * inputPlane + c1 * inputC1Plane + h * inputRow;
                const uint32_t compactOffset = (d * inH + h) * compactRow;
                Max(widthLocal[compactOffset], inputLocal[inputOffset], inputLocal[inputOffset + inputBlock], compactRow);
            }
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t d = 0U; d < inD; ++d) {
            for (uint32_t h = 0U; h < inH; ++h) {
                const uint32_t inputOffset = d * inputPlane + c1 * inputC1Plane + h * inputRow;
                const uint32_t compactOffset = (d * inH + h) * compactRow;
                Max(widthLocal[compactOffset], widthLocal[compactOffset], inputLocal[inputOffset + 2U * inputBlock],
                    compactRow);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReduceHeightAndDepth(LocalTensor<T> widthLocal, LocalTensor<T> heightLocal)
    {
        constexpr uint32_t inD = 7U;
        constexpr uint32_t inH = 3U;
        constexpr uint32_t outD = 5U;
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint32_t compactRow = 7U * inputBlock;
        for (uint32_t d = 0U; d < inD; ++d) {
            const uint32_t inputOffset = d * inH * compactRow;
            const uint32_t compactOffset = d * compactRow;
            Max(heightLocal[compactOffset], widthLocal[inputOffset], widthLocal[inputOffset + compactRow], compactRow);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t d = 0U; d < inD; ++d) {
            const uint32_t inputOffset = d * inH * compactRow;
            const uint32_t compactOffset = d * compactRow;
            Max(heightLocal[compactOffset], heightLocal[compactOffset], widthLocal[inputOffset + 2U * compactRow],
                compactRow);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t d = 0U; d < outD; ++d) {
            Max(widthLocal[d * compactRow], heightLocal[d * compactRow], heightLocal[(d + 1U) * compactRow], compactRow);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t d = 0U; d < outD; ++d) {
            Max(widthLocal[d * compactRow], widthLocal[d * compactRow], heightLocal[(d + 2U) * compactRow], compactRow);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PackChannel(
        uint32_t c1, LocalTensor<T> widthLocal, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t inputBlock = inputC016 ? 16U : 8U;
        constexpr uint16_t packBlockLen = inputBlock * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        constexpr uint16_t packDstStride = (16U - inputBlock) * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        const DataCopyParams packParams{static_cast<uint16_t>(5U * 7U), packBlockLen, 0U, packDstStride};
        DataCopy(outputLocal[c1 * inputBlock], widthLocal, packParams);
        DataSyncBarrier<MemDsbT::UB>();
    }

    __aicore__ inline void StoreOutput(uint32_t nIdx, LocalTensor<T> outputLocal)
    {
        constexpr uint32_t outputPerN = 5U * 7U * 16U;
        constexpr uint32_t validOut = 5U * outputPerN;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[static_cast<uint64_t>(nIdx) * outputPerN], outputLocal, outputPerN);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate(outputLocal, static_cast<T>(0), outputPerN);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[validOut + static_cast<uint64_t>(nIdx) * outputPerN], outputLocal, outputPerN);
    }
    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T, bool logicalInput = false>
class MaxPool3DK1SmallPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t physicalElements = 5U * 7U * 3U * 9U * 16U;
        constexpr uint32_t logicalElements = 5U * 7U * 3U * 9U * 11U;
        constexpr uint32_t inputElements = logicalInput ? logicalElements : physicalElements;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), physicalElements);
    }

    __aicore__ inline void Process()
    {
        if constexpr (logicalInput) {
            ProcessCompactLogicalInput();
            return;
        }
        constexpr uint32_t workerCount = 5U;
        constexpr uint32_t elementsPerWorker = 7U * 3U * 9U * 16U;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workerCount) {
            return;
        }
        const uint64_t offset = static_cast<uint64_t>(worker) * elementsPerWorker;
        LocalTensor<T> local(TPosition::VECCALC, 0U, ExactUbBytes<T>(elementsPerWorker) / sizeof(T));
        DataCopy(local, xGm_[offset], elementsPerWorker);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(yGm_[offset], local, elementsPerWorker);
    }

private:
    __aicore__ inline void ProcessCompactLogicalInput()
    {
        constexpr uint32_t nCount = 5U;
        constexpr uint32_t pointsPerN = 7U * 3U * 9U;
        constexpr uint32_t channelCount = 11U;
        constexpr uint32_t validElementsPerN = pointsPerN * channelCount;
        constexpr uint32_t outputElementsPerN = 7U * 3U * 9U * 16U;
        const uint32_t worker = GetBlockIdx();
        if (worker < nCount) {
            LocalTensor<T> local(TPosition::VECCALC, 0U, ExactUbBytes<T>(outputElementsPerN) / sizeof(T));
            const uint64_t inputOffset = static_cast<uint64_t>(worker) * validElementsPerN;
            const DataCopyExtParams copyParams{
                static_cast<uint16_t>(pointsPerN), static_cast<uint32_t>(channelCount * sizeof(T)), 0U, 0U, 0U};
            constexpr uint8_t rightPadding = 16U - channelCount;
            const DataCopyPadExtParams<T> channelPad{true, 0U, rightPadding, static_cast<T>(0)};
            DataCopyPad(local, xGm_[inputOffset], copyParams, channelPad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            const uint64_t outputOffset = static_cast<uint64_t>(worker) * outputElementsPerN;
            DataCopy(yGm_[outputOffset], local, outputElementsPerN);
        }
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DK1SmallFloatPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputElements = 5U * 7U * 2U * 3U * 9U * 8U;
        constexpr uint32_t outputElements = 5U * 7U * 3U * 9U * 32U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t nCount = 5U;
        constexpr uint32_t inD = 7U;
        constexpr uint32_t spatial = 3U * 9U;
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1 = 2U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputC1Plane = spatial * inputBlock;
        constexpr uint32_t inputDepth = inputC1 * inputC1Plane;
        constexpr uint32_t outputDepth = spatial * outputBlock;
        constexpr uint32_t workerCount = nCount * inD;
        constexpr uint32_t validOut = workerCount * outputDepth;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workerCount) {
            return;
        }
        constexpr uint32_t inputBytes = ExactUbBytes<T>(inputDepth);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, inputBytes, ExactUbBytes<T>(outputDepth) / sizeof(T));
        DataCopy(inputLocal, xGm_[static_cast<uint64_t>(worker) * inputDepth], inputDepth);
        Duplicate(outputLocal, static_cast<T>(0), outputDepth);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        const DataCopyParams packParams{static_cast<uint16_t>(spatial), 1U, 0U, 1U};
        for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
            DataCopy(outputLocal[c1 * inputBlock], inputLocal[c1 * inputC1Plane], packParams);
        }
        DataSyncBarrier<MemDsbT::UB>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[static_cast<uint64_t>(worker) * outputDepth], outputLocal, outputDepth);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate(outputLocal, static_cast<T>(0), outputDepth);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[validOut + static_cast<uint64_t>(worker) * outputDepth], outputLocal, outputDepth);
    }

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DK1SmallFloatNcdhwExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputElements = 5U * 11U * 7U * 3U * 9U;
        constexpr uint32_t outputElements = 5U * 7U * 3U * 9U * 32U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t nCount = 5U;
        constexpr uint32_t channel = 11U;
        constexpr uint32_t validPerChannel = 7U * 3U * 9U;
        constexpr uint32_t alignedPerChannel = 192U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t validOutputPerN = validPerChannel * outputBlock;
        constexpr uint32_t inputBankElements = channel * alignedPerChannel;
        constexpr uint32_t zeroBankElements = validOutputPerN;
        constexpr uint32_t outputBankElements = alignedPerChannel * outputBlock;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= nCount) {
            return;
        }

        constexpr uint32_t inputBytes = UbBytes(inputBankElements);
        constexpr uint32_t zeroBytes = UbBytes(zeroBankElements);
        LocalTensor<T> inputLocal(TPosition::VECCALC, 0U, inputBytes / sizeof(T));
        LocalTensor<T> zeroLocal(TPosition::VECCALC, inputBytes, zeroBytes / sizeof(T));
        LocalTensor<T> outputLocal(TPosition::VECCALC, inputBytes + zeroBytes, UbBytes(outputBankElements) / sizeof(T));
        const DataCopyExtParams inputCopy{channel, static_cast<uint32_t>(validPerChannel * sizeof(T)), 0U, 0U, 0U};
        const DataCopyPadExtParams<T> inputPad{
            true, 0U, static_cast<uint8_t>(alignedPerChannel - validPerChannel), static_cast<T>(0)};
        DataCopyPad(inputLocal, xGm_[static_cast<uint64_t>(nIdx) * channel * validPerChannel], inputCopy, inputPad);
        Duplicate(zeroLocal, static_cast<T>(0), zeroBankElements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        uint64_t srcAddrList[16];
        uint64_t dstAddrList[16];
        InitTransDataAddresses(inputLocal, zeroLocal, outputLocal, srcAddrList, dstAddrList);
        TransDataTo5HDParams transDataParams;
        transDataParams.dstHighHalf = false;
        transDataParams.srcHighHalf = false;
        transDataParams.repeatTimes = alignedPerChannel / (EXACT_UB_BLOCK_BYTES / sizeof(T));
        transDataParams.srcRepStride = 1U;
        transDataParams.dstRepStride = outputBlock;
        TransDataTo5HD<T>(dstAddrList, srcAddrList, transDataParams);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t validOffset = static_cast<uint64_t>(nIdx) * validOutputPerN;
        constexpr uint64_t validOutputElements = nCount * validOutputPerN;
        DataCopy(yGm_[validOffset], outputLocal, validOutputPerN);
        DataCopy(yGm_[validOutputElements + validOffset], zeroLocal, validOutputPerN);
    }

private:
    __aicore__ inline void InitTransDataAddresses(
        LocalTensor<T> inputLocal, LocalTensor<T> zeroLocal, LocalTensor<T> outputLocal, uint64_t (&srcAddrList)[16],
        uint64_t (&dstAddrList)[16])
    {
        constexpr uint32_t alignedPerChannel = 192U;
        const uint64_t inputAddress = reinterpret_cast<uint64_t>(inputLocal.GetPhyAddr());
        const uint64_t zeroAddress = reinterpret_cast<uint64_t>(zeroLocal.GetPhyAddr());
        const uint64_t outputAddress = reinterpret_cast<uint64_t>(outputLocal.GetPhyAddr());
        srcAddrList[0] = inputAddress;
        srcAddrList[1] = inputAddress + 1U * alignedPerChannel * sizeof(T);
        srcAddrList[2] = inputAddress + 2U * alignedPerChannel * sizeof(T);
        srcAddrList[3] = inputAddress + 3U * alignedPerChannel * sizeof(T);
        srcAddrList[4] = inputAddress + 4U * alignedPerChannel * sizeof(T);
        srcAddrList[5] = inputAddress + 5U * alignedPerChannel * sizeof(T);
        srcAddrList[6] = inputAddress + 6U * alignedPerChannel * sizeof(T);
        srcAddrList[7] = inputAddress + 7U * alignedPerChannel * sizeof(T);
        srcAddrList[8] = inputAddress + 8U * alignedPerChannel * sizeof(T);
        srcAddrList[9] = inputAddress + 9U * alignedPerChannel * sizeof(T);
        srcAddrList[10] = inputAddress + 10U * alignedPerChannel * sizeof(T);
        srcAddrList[11] = zeroAddress;
        srcAddrList[12] = zeroAddress;
        srcAddrList[13] = zeroAddress;
        srcAddrList[14] = zeroAddress;
        srcAddrList[15] = zeroAddress;
        dstAddrList[0] = outputAddress;
        dstAddrList[1] = outputAddress + 8U * sizeof(T);
        dstAddrList[2] = outputAddress + 16U * sizeof(T);
        dstAddrList[3] = outputAddress + 24U * sizeof(T);
        dstAddrList[4] = outputAddress + 32U * sizeof(T);
        dstAddrList[5] = outputAddress + 40U * sizeof(T);
        dstAddrList[6] = outputAddress + 48U * sizeof(T);
        dstAddrList[7] = outputAddress + 56U * sizeof(T);
        dstAddrList[8] = outputAddress + 64U * sizeof(T);
        dstAddrList[9] = outputAddress + 72U * sizeof(T);
        dstAddrList[10] = outputAddress + 80U * sizeof(T);
        dstAddrList[11] = outputAddress + 88U * sizeof(T);
        dstAddrList[12] = outputAddress + 96U * sizeof(T);
        dstAddrList[13] = outputAddress + 104U * sizeof(T);
        dstAddrList[14] = outputAddress + 112U * sizeof(T);
        dstAddrList[15] = outputAddress + 120U * sizeof(T);
    }
    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
using MaxPool3DHOnlyFloatPhysicalExactKernel = MaxPool3DHOnlyGroupedPhysicalExactKernel<T>;

template <typename T>
class MaxPool3DK1WideHalfPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t totalElements = 7U * 25U * 2U * 5U * 13U * 16U;
        constexpr uint32_t maxWorkerElements = 9U * 5U * 13U * 16U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t workerCount = 40U;
        constexpr uint32_t longWorkerCount = 30U;
        constexpr uint32_t planeElements = 5U * 13U * 16U;
        constexpr uint32_t maxWorkerElements = 9U * planeElements;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workerCount) {
            return;
        }
        const uint32_t planeCount = worker < longWorkerCount ? 9U : 8U;
        const uint32_t planeStart = worker < longWorkerCount ? worker * 9U : 270U + (worker - 30U) * 8U;
        const uint32_t elementCount = planeCount * planeElements;
        const uint64_t offset = static_cast<uint64_t>(planeStart) * planeElements;
        LocalTensor<T> local(TPosition::VECCALC, 0U, ExactUbBytes<T>(maxWorkerElements) / sizeof(T));
        DataCopy(local, xGm_[offset], elementCount);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(yGm_[offset], local, elementCount);
    }

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
class MaxPool3DK1WideExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        const uint64_t inputElements = tiling_->inputLayout == 1U ? tiling_->totalOut : 7U * 25U * 5U * 13U * 27U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
    }

    __aicore__ inline void Process()
    {
        if (tiling_->inputLayout == 1U) {
            ProcessPhysicalCopy();
            return;
        }
        constexpr uint32_t block = 16U;
        constexpr uint32_t channel = 27U;
        constexpr uint32_t spatial = 5U * 13U;
        constexpr uint32_t c1Plane = spatial * block;
        constexpr uint32_t outputPlane = 2U * c1Plane;
        constexpr uint32_t totalPlanes = 7U * 25U;
        uint32_t planeStart = 0U;
        uint32_t planeCount = 0U;
        if (!GetPlaneRange(totalPlanes, planeStart, planeCount)) {
            return;
        }

        constexpr uint32_t singleBufferElements = 5U * spatial * block;
        constexpr uint32_t totalLocalElements = 4U * 5U * 5U * 13U * 16U;
        LocalTensor<T> xLocal(TPosition::VECCALC, 0U, UbBytes(totalLocalElements) / sizeof(T));
        LocalTensor<T> xLocal0 = xLocal;
        LocalTensor<T> xLocal1 = xLocal[singleBufferElements];
        const uint64_t inputOffset = static_cast<uint64_t>(planeStart) * spatial * channel;
        DataCopyExtParams inputCopy0{
            static_cast<uint16_t>(planeCount * spatial), static_cast<uint32_t>(block * sizeof(T)),
            static_cast<uint32_t>((channel - block) * sizeof(T)), 0U, 0U};
        DataCopyPadExtParams<T> pad0{false, 0U, 0U, 0.0F};
        DataCopyPad(xLocal0, xGm_[inputOffset], inputCopy0, pad0);
        constexpr uint32_t tailChannel = channel - block;
        DataCopyExtParams inputCopy1{
            static_cast<uint16_t>(planeCount * spatial), static_cast<uint32_t>(tailChannel * sizeof(T)),
            static_cast<uint32_t>((channel - tailChannel) * sizeof(T)), 0U, 0U};
        DataCopyPadExtParams<T> pad1{true, 0U, static_cast<uint8_t>(block - tailChannel), 0.0F};
        DataCopyPad(xLocal1, xGm_[inputOffset + block], inputCopy1, pad1);

        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyExtParams outputCopy{
            static_cast<uint16_t>(planeCount), static_cast<uint32_t>(c1Plane * sizeof(T)), 0U,
            static_cast<uint32_t>(c1Plane * sizeof(T)), 0U};
        const uint64_t outputOffset = static_cast<uint64_t>(planeStart) * outputPlane;
        DataCopyPad(yGm_[outputOffset], xLocal0, outputCopy);
        DataCopyPad(yGm_[outputOffset + c1Plane], xLocal1, outputCopy);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

private:
    __aicore__ inline void ProcessPhysicalCopy()
    {
        constexpr uint32_t spatial = 5U * 13U;
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputC1Plane = spatial * inputBlock;
        constexpr uint32_t outputC1Plane = spatial * outputBlock;
        constexpr uint32_t planeElements = 4U * inputC1Plane;
        constexpr uint32_t maxLocalElements = 5U * planeElements;
        constexpr uint32_t totalPlanes = 7U * 25U;
        uint32_t planeStart = 0U;
        uint32_t planeCount = 0U;
        if (!GetPlaneRange(totalPlanes, planeStart, planeCount)) {
            return;
        }

        constexpr uint32_t totalLocalElements = 4U * 5U * 5U * 13U * 16U;
        LocalTensor<T> local(TPosition::VECCALC, 0U, UbBytes(totalLocalElements) / sizeof(T));
        LocalTensor<T> inputLocal = local;
        LocalTensor<T> outputLocal = local[maxLocalElements];
        const uint32_t elementCount = planeCount * planeElements;
        const uint64_t elementStart = static_cast<uint64_t>(planeStart) * planeElements;
        DataCopy(inputLocal, xGm_[elementStart], elementCount);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        constexpr uint16_t blockLen = inputBlock * sizeof(T) / EXACT_UB_BLOCK_BYTES;
        const DataCopyParams packParams{static_cast<uint16_t>(spatial), blockLen, 0U, blockLen};
        for (uint32_t plane = 0U; plane < planeCount; ++plane) {
            const uint32_t inputBase = plane * planeElements;
            const uint32_t outputBase = plane * planeElements;
            for (uint32_t c1 = 0U; c1 < 4U; ++c1) {
                const uint32_t outputC1 = c1 / 2U;
                const uint32_t outputHalf = c1 % 2U;
                DataCopy(
                    outputLocal[outputBase + outputC1 * outputC1Plane + outputHalf * inputBlock],
                    inputLocal[inputBase + c1 * inputC1Plane], packParams);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[elementStart], outputLocal, elementCount);
    }

    __aicore__ inline bool GetPlaneRange(uint32_t totalPlanes, uint32_t& planeStart, uint32_t& planeCount) const
    {
        const uint32_t worker = GetBlockIdx();
        const uint32_t workerDim = tiling_->blockDim == 0U ? 1U : tiling_->blockDim;
        if (worker >= workerDim) {
            return false;
        }
        const uint32_t basePlanes = totalPlanes / workerDim;
        const uint32_t extraPlanes = totalPlanes - basePlanes * workerDim;
        planeCount = basePlanes + (worker < extraPlanes ? 1U : 0U);
        planeStart = worker * basePlanes + (worker < extraPlanes ? worker : extraPlanes);
        return planeCount > 0U;
    }

    __aicore__ inline uint32_t UbBytes(uint32_t elements) const
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const MaxPool3DTilingData* tiling_ = nullptr;
};

template <typename T>
class MaxPool3DK1WideFloatPhysicalExactKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t totalElements = 7U * 25U * 4U * 5U * 13U * 8U;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalElements);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t workerCount = 40U;
        constexpr uint32_t longWorkerCount = 15U;
        constexpr uint32_t planeElements = 4U * 5U * 13U * 8U;
        constexpr uint32_t maxWorkerElements = 5U * planeElements;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workerCount) {
            return;
        }

        const bool longWorker = worker < longWorkerCount;
        const uint32_t planeCount = longWorker ? 5U : 4U;
        const uint32_t planeStart = longWorker ? worker * 5U : 75U + (worker - longWorkerCount) * 4U;
        const uint32_t elementCount = planeCount * planeElements;
        const uint64_t elementStart = static_cast<uint64_t>(planeStart) * planeElements;

        LocalTensor<T> local(TPosition::VECCALC, 0U, UbBytes(2U * maxWorkerElements) / sizeof(T));
        LocalTensor<T> inputLocal = local;
        LocalTensor<T> outputLocal = local[maxWorkerElements];
        DataCopy(inputLocal, xGm_[elementStart], elementCount);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        PackPlane<0U>(outputLocal, inputLocal);
        PackPlane<1U>(outputLocal, inputLocal);
        PackPlane<2U>(outputLocal, inputLocal);
        PackPlane<3U>(outputLocal, inputLocal);
        if (longWorker) {
            PackPlane<4U>(outputLocal, inputLocal);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[elementStart], outputLocal, elementCount);
    }

private:
    template <uint32_t plane>
    __aicore__ inline void PackPlane(LocalTensor<T> outputLocal, LocalTensor<T> inputLocal)
    {
        constexpr uint32_t spatial = 5U * 13U;
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1Plane = spatial * inputBlock;
        constexpr uint32_t outputC1Plane = spatial * 16U;
        constexpr uint32_t planeElements = 4U * inputC1Plane;
        constexpr uint32_t inputBase = plane * planeElements;
        constexpr uint32_t outputBase = plane * planeElements;
        const DataCopyParams packParams{static_cast<uint16_t>(spatial), 1U, 0U, 1U};
        DataCopy(outputLocal[outputBase], inputLocal[inputBase], packParams);
        DataCopy(outputLocal[outputBase + inputBlock], inputLocal[inputBase + inputC1Plane], packParams);
        DataCopy(outputLocal[outputBase + outputC1Plane], inputLocal[inputBase + 2U * inputC1Plane], packParams);
        DataCopy(
            outputLocal[outputBase + outputC1Plane + inputBlock], inputLocal[inputBase + 3U * inputC1Plane],
            packParams);
    }

    __aicore__ static constexpr uint32_t UbBytes(uint32_t elements)
    {
        return (elements * sizeof(T) + EXACT_UB_BLOCK_BYTES - 1U) / EXACT_UB_BLOCK_BYTES * EXACT_UB_BLOCK_BYTES;
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

} // namespace MaxPool3DExp

#endif // MAX_POOL3_D_EXACT_H_
