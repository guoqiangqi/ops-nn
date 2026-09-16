/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL2D_WITH_MASK_H
#define MAX_POOL2D_WITH_MASK_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool2d_with_mask_tiling_data.h"
#include "max_pool2d_with_mask_tiling_key.h"

namespace NsMaxPool2dWithMask {

using namespace AscendC;

constexpr int32_t ALIGN_BYTES = 32;

// Always compute in float32: matches the golden (which compares in float32) and
// avoids the arch22 half-type Compare quirks.
template <typename T>
using ComputeType = float;

template <typename U>
__aicore__ inline U GetNegInf()
{
    if constexpr (std::is_same_v<U, half>) {
        constexpr uint16_t NEG_INF = 0xFC00;
        return *reinterpret_cast<const half*>(&NEG_INF);
    } else if constexpr (std::is_same_v<U, bfloat16_t>) {
        constexpr uint16_t NEG_INF = 0xFF80;
        return *reinterpret_cast<const bfloat16_t*>(&NEG_INF);
    } else {
        constexpr uint32_t NEG_INF = 0xFF800000;
        return *reinterpret_cast<const float*>(&NEG_INF);
    }
}

template <typename T>
class MaxPool2dWithMask {
public:
    __aicore__ inline MaxPool2dWithMask() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR out, GM_ADDR indices, GM_ADDR workspace,
                                const MaxPool2dWithMaskTilingData* tilingData);
    __aicore__ inline void Process();

private:
    using CT = ComputeType<T>;

    __aicore__ inline void ProcessOneSlice(int64_t sliceIdx);
    __aicore__ inline void CopyInRows(int64_t sliceIdx, int64_t hOutStart, int64_t numRows);
    __aicore__ inline void ComputeTile(int64_t hOutStart, int64_t numRows, int64_t inputRowStart);
    __aicore__ inline void CopyOut(int64_t sliceIdx, int64_t hOutStart, int64_t numRows);
    __aicore__ inline void ZeroIndicesTail();

private:
    TPipe pipe;
    TBuf<QuePosition::VECIN> inputBuf;    // padded rows of compute type CT
    TBuf<QuePosition::VECIN> rawBuf;      // raw rows of type T (only used for bf16)
    TBuf<QuePosition::VECCALC> maxValBuf; // CT, outputWidthAligned
    TBuf<QuePosition::VECCALC> valBuf;    // CT, outputWidthAligned
    TBuf<QuePosition::VECCALC> offsetBuf; // int32_t, outputWidthAligned
    TBuf<QuePosition::VECCALC> maskBuf;   // uint8_t, mask bytes
    TBuf<QuePosition::VECCALC> rampBuf;   // int32_t, outputWidthAligned (gather byte offset)
    TBuf<QuePosition::VECCALC> outBuf;    // T, outputRowsPerTile * outputWidthAligned
    TBuf<QuePosition::VECCALC> argmaxBuf; // int32_t, outputRowsPerTile * outputWidthAligned

    GlobalTensor<T> selfGM;
    GlobalTensor<T> outGM;
    GlobalTensor<int8_t> indicesGM;

    const MaxPool2dWithMaskTilingData* tiling_;
    int64_t startSlice_;
    int64_t endSlice_;
    int64_t numInputRowsPerTile_;
    int64_t dataStart_;
    int64_t paddedRowAligned_;
    int64_t paddedRowLen_;
    int64_t outputWidthAligned_;
    int64_t maskBytes_;
    int64_t maskWidth_;
    int64_t indicesSliceBytes_;
    int64_t inputWidthAligned_;
};

template <typename T>
__aicore__ inline void MaxPool2dWithMask<T>::Init(GM_ADDR self, GM_ADDR out, GM_ADDR indices, GM_ADDR workspace,
                                                  const MaxPool2dWithMaskTilingData* tilingData)
{
    tiling_ = tilingData;

    (void)workspace;

    int64_t blockIdx = GetBlockIdx();
    startSlice_ = blockIdx * tiling_->slicesPerCore;
    endSlice_ = startSlice_ + tiling_->slicesPerCore;
    if (endSlice_ > tiling_->totalSlices) {
        endSlice_ = tiling_->totalSlices;
    }

    int64_t totalInput = tiling_->totalSlices * tiling_->inputHeight * tiling_->inputWidth;
    int64_t totalOutput = tiling_->totalSlices * tiling_->outputHeight * tiling_->outputWidth;
    selfGM.SetGlobalBuffer((__gm__ T*)self, totalInput > 0 ? totalInput : 1);
    outGM.SetGlobalBuffer((__gm__ T*)out, totalOutput > 0 ? totalOutput : 1);

    int64_t hw = tiling_->outputHeight * tiling_->outputWidth;
    maskWidth_ = ((hw + 15) / 16 + 1) * 32;
    indicesSliceBytes_ = static_cast<int64_t>(tiling_->kernelH) * tiling_->kernelW * maskWidth_;
    int64_t totalIndices = tiling_->totalSlices * indicesSliceBytes_;
    indicesGM.SetGlobalBuffer((__gm__ int8_t*)indices, totalIndices > 0 ? totalIndices : 1);

    int64_t ctAlignElems = ALIGN_BYTES / static_cast<int64_t>(sizeof(CT));
    int64_t tAlignElems = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    dataStart_ = (tiling_->padW + ctAlignElems - 1) / ctAlignElems * ctAlignElems;
    paddedRowLen_ = dataStart_ + (tiling_->outputWidth - 1) * tiling_->strideW + (tiling_->kernelW - 1) -
                    tiling_->padW + 1;
    paddedRowAligned_ = (paddedRowLen_ + ctAlignElems - 1) / ctAlignElems * ctAlignElems;
    inputWidthAligned_ = (tiling_->inputWidth + tAlignElems - 1) / tAlignElems * tAlignElems;

    int64_t cmpAlignElems = 256 / static_cast<int64_t>(sizeof(CT));
    outputWidthAligned_ = (tiling_->outputWidth + cmpAlignElems - 1) / cmpAlignElems * cmpAlignElems;
    int64_t maskBitsBytes = (outputWidthAligned_ + 7) / 8;
    maskBytes_ = (maskBitsBytes + 255) / 256 * 256;
    if (maskBytes_ < 256) {
        maskBytes_ = 256;
    }

    numInputRowsPerTile_ = static_cast<int64_t>(tiling_->dilationH) * (tiling_->kernelH - 1) + 1 +
                           (tiling_->outputRowsPerTile - 1) * tiling_->strideH;

    pipe.InitBuffer(inputBuf, numInputRowsPerTile_ * paddedRowAligned_ * static_cast<int64_t>(sizeof(CT)));
    pipe.InitBuffer(maxValBuf, outputWidthAligned_ * static_cast<int64_t>(sizeof(CT)));
    pipe.InitBuffer(valBuf, outputWidthAligned_ * static_cast<int64_t>(sizeof(CT)));
    pipe.InitBuffer(offsetBuf, outputWidthAligned_ * static_cast<int64_t>(sizeof(int32_t)));
    pipe.InitBuffer(maskBuf, maskBytes_);
    pipe.InitBuffer(rampBuf, outputWidthAligned_ * static_cast<int64_t>(sizeof(int32_t)));
    pipe.InitBuffer(outBuf, tiling_->outputRowsPerTile * outputWidthAligned_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(argmaxBuf,
                    tiling_->outputRowsPerTile * outputWidthAligned_ * static_cast<int64_t>(sizeof(int32_t)));
    if constexpr (!std::is_same_v<T, float>) {
        pipe.InitBuffer(rawBuf, numInputRowsPerTile_ * inputWidthAligned_ * static_cast<int64_t>(sizeof(T)));
    }

    LocalTensor<int32_t> rampLocal = rampBuf.Get<int32_t>();
    int64_t wo = tiling_->outputWidth;
    for (int64_t i = 0; i < outputWidthAligned_; ++i) {
        int64_t widx = i < wo ? i : wo - 1;
        rampLocal.SetValue(i, static_cast<int32_t>(widx * tiling_->strideW * static_cast<int64_t>(sizeof(CT))));
    }

    LocalTensor<CT> inputLocal = inputBuf.Get<CT>();
    Duplicate(inputLocal, GetNegInf<CT>(), numInputRowsPerTile_ * paddedRowAligned_);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void MaxPool2dWithMask<T>::Process()
{
    ZeroIndicesTail();
    for (int64_t sliceIdx = startSlice_; sliceIdx < endSlice_; ++sliceIdx) {
        ProcessOneSlice(sliceIdx);
    }
}

template <typename T>
__aicore__ inline void MaxPool2dWithMask<T>::ProcessOneSlice(int64_t sliceIdx)
{
    for (int64_t hOut = 0; hOut < tiling_->outputHeight; hOut += tiling_->outputRowsPerTile) {
        int64_t numRows = tiling_->outputRowsPerTile;
        if (hOut + numRows > tiling_->outputHeight) {
            numRows = tiling_->outputHeight - hOut;
        }
        int64_t inputRowStart = hOut * tiling_->strideH - tiling_->padH;
        CopyInRows(sliceIdx, hOut, numRows);
        ComputeTile(hOut, numRows, inputRowStart);
        CopyOut(sliceIdx, hOut, numRows);
    }
}

template <typename T>
__aicore__ inline void MaxPool2dWithMask<T>::CopyInRows(int64_t sliceIdx, int64_t hOutStart, int64_t numRows)
{
    int64_t inputRowStart = hOutStart * tiling_->strideH - tiling_->padH;
    int64_t inputRowEnd = (hOutStart + numRows - 1) * tiling_->strideH - tiling_->padH +
                          static_cast<int64_t>(tiling_->dilationH) * (tiling_->kernelH - 1);
    int64_t numRowsToLoad = inputRowEnd - inputRowStart + 1;
    int64_t sliceOffset = sliceIdx * tiling_->inputHeight * tiling_->inputWidth;

    LocalTensor<CT> inputLocal = inputBuf.Get<CT>();
    int64_t ctAlignElems = ALIGN_BYTES / static_cast<int64_t>(sizeof(CT));
    int64_t alignedW = (tiling_->inputWidth + ctAlignElems - 1) / ctAlignElems * ctAlignElems;
    int64_t rightPadElems = alignedW - tiling_->inputWidth;
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(tiling_->inputWidth * static_cast<int64_t>(sizeof(CT))), 0, 0,
                                 0};
    DataCopyPadExtParams<CT> padParams{rightPadElems != 0, 0, static_cast<uint8_t>(rightPadElems), GetNegInf<CT>()};

    if constexpr (!std::is_same_v<T, float>) {
        int64_t tAlignElems = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
        int64_t rawAlignedW = (tiling_->inputWidth + tAlignElems - 1) / tAlignElems * tAlignElems;
        int64_t rawRightPad = rawAlignedW - tiling_->inputWidth;
        DataCopyExtParams rawCopyParams{1, static_cast<uint32_t>(tiling_->inputWidth * static_cast<int64_t>(sizeof(T))),
                                        0, 0, 0};
        DataCopyPadExtParams<T> rawPadParams{rawRightPad != 0, 0, static_cast<uint8_t>(rawRightPad), static_cast<T>(0)};
        LocalTensor<T> rawLocal = rawBuf.Get<T>();
        for (int64_t i = 0; i < numRowsToLoad; ++i) {
            int64_t ih = inputRowStart + i;
            if (ih >= 0 && ih < tiling_->inputHeight) {
                DataCopyPad(rawLocal[i * inputWidthAligned_], selfGM[sliceOffset + ih * tiling_->inputWidth],
                            rawCopyParams, rawPadParams);
            }
        }
        PipeBarrier<PIPE_ALL>();
        for (int64_t i = 0; i < numRowsToLoad; ++i) {
            int64_t ih = inputRowStart + i;
            if (ih >= 0 && ih < tiling_->inputHeight) {
                Cast(inputLocal[i * paddedRowAligned_ + dataStart_], rawLocal[i * inputWidthAligned_],
                     RoundMode::CAST_NONE, tiling_->inputWidth);
            }
        }
    } else {
        for (int64_t i = 0; i < numRowsToLoad; ++i) {
            int64_t ih = inputRowStart + i;
            if (ih >= 0 && ih < tiling_->inputHeight) {
                DataCopyPad(inputLocal[i * paddedRowAligned_ + dataStart_],
                            selfGM[sliceOffset + ih * tiling_->inputWidth], copyParams, padParams);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void MaxPool2dWithMask<T>::ComputeTile(int64_t hOutStart, int64_t numRows, int64_t inputRowStart)
{
    LocalTensor<CT> inputLocal = inputBuf.Get<CT>();
    LocalTensor<CT> maxValLocal = maxValBuf.Get<CT>();
    LocalTensor<CT> valLocal = valBuf.Get<CT>();
    LocalTensor<int32_t> offsetLocal = offsetBuf.Get<int32_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<int32_t> rampLocal = rampBuf.Get<int32_t>();
    LocalTensor<T> outLocal = outBuf.Get<T>();
    LocalTensor<int32_t> argmaxLocal = argmaxBuf.Get<int32_t>();

    int64_t woAligned = outputWidthAligned_;
    int64_t w = tiling_->inputWidth;
    int64_t h = tiling_->inputHeight;
    int64_t wo = tiling_->outputWidth;
    int64_t rampOffsetBase = dataStart_ - tiling_->padW;
    int64_t chunkElems = 256 / static_cast<int64_t>(sizeof(CT));

    for (int64_t r = 0; r < numRows; ++r) {
        int64_t ho = hOutStart + r;

        for (int64_t wc = 0; wc < woAligned; wc += chunkElems) {
            Duplicate(maxValLocal[wc], GetNegInf<CT>(), chunkElems);

            for (int32_t kh = 0; kh < tiling_->kernelH; ++kh) {
                int64_t ih = ho * tiling_->strideH - tiling_->padH + kh * tiling_->dilationH;
                if (ih < 0 || ih >= h) {
                    continue;
                }
                int64_t rowIdx = ih - inputRowStart;
                LocalTensor<CT> row = inputLocal[rowIdx * paddedRowAligned_];

                for (int32_t kw = 0; kw < tiling_->kernelW; ++kw) {
                    int32_t offsetScalar = static_cast<int32_t>((kw + rampOffsetBase) *
                                                                static_cast<int64_t>(sizeof(CT)));
                    Adds(offsetLocal, rampLocal[wc], offsetScalar, chunkElems);
                    Gather(valLocal, row, offsetLocal.ReinterpretCast<uint32_t>(), 0, chunkElems);
                    Compare(maskLocal, valLocal, maxValLocal[wc], CMPMODE::GT, chunkElems);
                    Select(maxValLocal[wc], maskLocal, valLocal, maxValLocal[wc], SELMODE::VSEL_TENSOR_TENSOR_MODE,
                           chunkElems);
                }
            }
        }

        for (int64_t wc = 0; wc < woAligned; wc += chunkElems) {
            if constexpr (std::is_same_v<T, float>) {
                Adds(outLocal[r * woAligned + wc], maxValLocal[wc], 0.0f, chunkElems);
            } else {
                Cast(outLocal[r * woAligned + wc], maxValLocal[wc], RoundMode::CAST_RINT, chunkElems);
            }
        }
    }

    PipeBarrier<PIPE_V>();

    for (int64_t r = 0; r < numRows; ++r) {
        int64_t ho = hOutStart + r;
        for (int64_t ow = 0; ow < wo; ++ow) {
            float best = -3.402823466e38f;
            int32_t bidx = 0;
            for (int32_t kh = 0; kh < tiling_->kernelH; ++kh) {
                int64_t ih = ho * tiling_->strideH - tiling_->padH + kh * tiling_->dilationH;
                if (ih < 0 || ih >= h) {
                    continue;
                }
                for (int32_t kw = 0; kw < tiling_->kernelW; ++kw) {
                    int64_t iw = ow * tiling_->strideW - tiling_->padW + kw * tiling_->dilationW;
                    if (iw < 0 || iw >= w) {
                        continue;
                    }
                    float v = inputLocal.GetValue((ih - inputRowStart) * paddedRowAligned_ + dataStart_ + iw);
                    if (v > best) {
                        best = v;
                        bidx = static_cast<int32_t>(ih * w + iw);
                    }
                }
            }
            argmaxLocal.SetValue(r * woAligned + ow, bidx);
        }
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void MaxPool2dWithMask<T>::CopyOut(int64_t sliceIdx, int64_t hOutStart, int64_t numRows)
{
    LocalTensor<T> outLocal = outBuf.Get<T>();
    LocalTensor<int32_t> argmaxLocal = argmaxBuf.Get<int32_t>();

    int64_t sliceOutOffset = sliceIdx * tiling_->outputHeight * tiling_->outputWidth;
    int64_t tileOffset = sliceOutOffset + hOutStart * tiling_->outputWidth;

    int64_t hw = tiling_->outputHeight * tiling_->outputWidth;
    int64_t argmaxByteOffset = sliceIdx * hw * static_cast<int64_t>(sizeof(int32_t)) +
                               hOutStart * tiling_->outputWidth * static_cast<int64_t>(sizeof(int32_t));

    int64_t woAligned = outputWidthAligned_;
    for (int64_t r = 0; r < numRows; ++r) {
        DataCopyParams outParams;
        outParams.blockCount = 1;
        outParams.blockLen = static_cast<uint32_t>(tiling_->outputWidth * sizeof(T));
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        DataCopyPad(outGM[tileOffset + r * tiling_->outputWidth], outLocal[r * woAligned], outParams);

        DataCopyParams idxParams;
        idxParams.blockCount = 1;
        idxParams.blockLen = static_cast<uint32_t>(tiling_->outputWidth * sizeof(int32_t));
        idxParams.srcStride = 0;
        idxParams.dstStride = 0;
        DataCopyPad(indicesGM[argmaxByteOffset + r * tiling_->outputWidth * sizeof(int32_t)],
                    argmaxLocal[r * woAligned].ReinterpretCast<int8_t>(), idxParams);
    }
}

template <typename T>
__aicore__ inline void MaxPool2dWithMask<T>::ZeroIndicesTail()
{
    int64_t hw = tiling_->outputHeight * tiling_->outputWidth;
    int64_t totalDataBytes = tiling_->totalSlices * hw * static_cast<int64_t>(sizeof(int32_t));
    int64_t totalContainerBytes = tiling_->totalSlices * indicesSliceBytes_;
    int64_t tailBytes = totalContainerBytes - totalDataBytes;
    if (tailBytes <= 0) {
        return;
    }

    LocalTensor<int32_t> zeroBuf = maskBuf.Get<int32_t>();
    Duplicate(zeroBuf, static_cast<int32_t>(0), maskBytes_ / static_cast<int64_t>(sizeof(int32_t)));
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int8_t> zeroLocal = zeroBuf.ReinterpretCast<int8_t>();

    int64_t coreNum = GetBlockNum();
    int64_t blockIdx = GetBlockIdx();
    int64_t chunk = (tailBytes + coreNum - 1) / coreNum;
    int64_t start = blockIdx * chunk;
    int64_t end = start + chunk;
    if (end > tailBytes) {
        end = tailBytes;
    }

    int64_t done = start;
    while (done < end) {
        int64_t cur = end - done < maskBytes_ ? end - done : maskBytes_;
        DataCopyParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(cur);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(indicesGM[totalDataBytes + done], zeroLocal, params);
        done += cur;
    }
}

} // namespace NsMaxPool2dWithMask

#endif // MAX_POOL2D_WITH_MASK_H
