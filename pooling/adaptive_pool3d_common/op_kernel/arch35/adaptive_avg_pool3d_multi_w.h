/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_multi_w.h
 * \brief Regbase implementation of adaptive_avg_pool3d multi_w template (NDHWC format)
 */

#ifndef ADAPTIVE_AVG_POOL3D_MULTI_W_REGBASE_H_
#define ADAPTIVE_AVG_POOL3D_MULTI_W_REGBASE_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3dMultiW {
using namespace AscendC;
using namespace ops;

struct MultiWPoolShape {
    int64_t d;
    int64_t h;
    int64_t w;
    int64_t nstride;
    int64_t dstride;
    int64_t hstride;

    __aicore__ inline MultiWPoolShape() {}
    __aicore__ inline MultiWPoolShape(int64_t d, int64_t h, int64_t w)
        : d(d), h(h), w(w), nstride(d * h * w), dstride(h * w), hstride(w) {}
};

struct MultiWIndex {
    int64_t dstart;
    int64_t dend;
    int64_t hstart;
    int64_t hend;
    int64_t wstart;
    int64_t wend;

    __aicore__ inline MultiWIndex() {}
};

__aicore__ inline int64_t MultiWStartIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return (idx / osize) * isize + ((idx % osize) * isize) / osize;
}

__aicore__ inline int64_t MultiWEndIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return 1 + ((idx + 1) * isize - 1) / osize;
}

__aicore__ inline void MultiWOutputOffsetToInputIndex(
    int64_t offset, const MultiWPoolShape& outputShape, const MultiWPoolShape& inputShape, MultiWIndex& index)
{
    int64_t od = offset % outputShape.nstride / outputShape.dstride;
    int64_t oh = offset % outputShape.dstride / outputShape.hstride;
    int64_t ow = offset % outputShape.hstride;

    index.dstart = MultiWStartIndex(od, outputShape.d, inputShape.d);
    index.dend = MultiWEndIndex(od, outputShape.d, inputShape.d);
    index.hstart = MultiWStartIndex(oh, outputShape.h, inputShape.h);
    index.hend = MultiWEndIndex(oh, outputShape.h, inputShape.h);
    index.wstart = MultiWStartIndex(ow, outputShape.w, inputShape.w);
    index.wend = MultiWEndIndex(ow, outputShape.w, inputShape.w);
}

constexpr MicroAPI::CastTrait multiWCastI32Fp32 = {
    MicroAPI::RegLayout::UNKNOWN,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

constexpr MicroAPI::CastTrait multiWCastFp32ToFp16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

constexpr MicroAPI::CastTrait multiWCastFp16ToFp32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

template <typename T>
class AdaptiveAvgPool3dMultiW {
public:
    __aicore__ inline AdaptiveAvgPool3dMultiW(
        const AdaptivePool3DTiling::AdaptivePool3dMultiWTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitTiling();
    __aicore__ inline void CopyIn(int64_t offset, uint16_t blockCount, uint32_t blockLen);
    __aicore__ inline void CopyOut(int64_t outputPointIdx, uint16_t blockCount, uint32_t blockLen);
    __aicore__ inline void ReduceMeanMultiWindow(int64_t outputPointIdx, int64_t windowNum);
    __aicore__ inline void ReduceSumMultiWindow(
        const MultiWIndex& index, int64_t windowNum, int64_t nOffset,
        int64_t* wStartArray, int64_t* wEndArray);
    __aicore__ inline void ComputeIndexes(int64_t outputPointIdx, int64_t len);
    __aicore__ inline void GetIndexRange(int64_t startIdx, int64_t endIdx, MultiWIndex& index);

    TPipe& pipe_;
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> castBuf_;

    GlobalTensor<T> inputGlobal_;
    GlobalTensor<T> outputGlobal_;

    int64_t cLength_;
    int64_t cLengthAligned_;
    int64_t outputPointNum_;
    int64_t outputPointOffset_;
    int64_t windowWNum_;
    int64_t maxWindowWLength_;

    MultiWPoolShape inputShape_;
    MultiWPoolShape outputShape_;

    uint32_t numPerBlock_;
    uint32_t vlNum_;

    const AdaptivePool3DTiling::AdaptivePool3dMultiWTilingData tilingData_;

    // Index storage arrays (in scalar memory)
    static constexpr int64_t MAX_INDEX_BUF_LEN = 64;
    int64_t startDIdx_[MAX_INDEX_BUF_LEN];
    int64_t endDIdx_[MAX_INDEX_BUF_LEN];
    int64_t startHIdx_[MAX_INDEX_BUF_LEN];
    int64_t endHIdx_[MAX_INDEX_BUF_LEN];
    int64_t startWIdx_[MAX_INDEX_BUF_LEN];
    int64_t endWIdx_[MAX_INDEX_BUF_LEN];
    int64_t indexBufLen_;
    int64_t indexBufOffset_;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::InitTiling()
{
    inputShape_ = MultiWPoolShape(tilingData_.inD, tilingData_.inH, tilingData_.inW);
    outputShape_ = MultiWPoolShape(tilingData_.outD, tilingData_.outH, tilingData_.outW);

    numPerBlock_ = platform::GetUbBlockSize() / sizeof(T);
    vlNum_ = platform::GetVRegSize() / sizeof(T);
    cLength_ = tilingData_.dimC;
    cLengthAligned_ = ops::CeilAlign(cLength_, static_cast<int64_t>(numPerBlock_));
    windowWNum_ = tilingData_.windowWNum;
    maxWindowWLength_ = tilingData_.maxWindowWLength;

    outputPointNum_ = GetBlockIdx() < tilingData_.formerNum ?
        tilingData_.formerLength :
        tilingData_.tailLength;
    outputPointOffset_ = GetBlockIdx() < tilingData_.formerNum ?
        GetBlockIdx() * tilingData_.formerLength :
        tilingData_.formerNum * tilingData_.formerLength +
            tilingData_.tailLength * (GetBlockIdx() - tilingData_.formerNum);

    indexBufLen_ = MAX_INDEX_BUF_LEN;
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::ComputeIndexes(int64_t outputPointIdx, int64_t len)
{
    MultiWIndex index;
    for (int64_t i = outputPointIdx, j = 0; i < outputPointIdx + len; ++i, ++j) {
        MultiWOutputOffsetToInputIndex(i, outputShape_, inputShape_, index);
        startDIdx_[j] = index.dstart;
        endDIdx_[j] = index.dend;
        startHIdx_[j] = index.hstart;
        endHIdx_[j] = index.hend;
        startWIdx_[j] = index.wstart;
        endWIdx_[j] = index.wend;
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::GetIndexRange(
    int64_t startIdx, int64_t endIdx, MultiWIndex& index)
{
    index.dstart = startDIdx_[startIdx];
    index.dend = endDIdx_[endIdx];
    index.hstart = startHIdx_[startIdx];
    index.hend = endHIdx_[endIdx];
    index.wstart = startWIdx_[startIdx];
    index.wend = endWIdx_[endIdx];
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::CopyIn(
    int64_t offset, uint16_t blockCount, uint32_t blockLen)
{
    LocalTensor<T> inputLocal = inputQueue_.template AllocTensor<T>();
    DataCopyExtParams copyParams{blockCount, static_cast<uint32_t>(blockLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(cLengthAligned_ - cLength_), 0};
    DataCopyPad(inputLocal, inputGlobal_[offset], copyParams, padParams);
    inputQueue_.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::CopyOut(
    int64_t outputPointIdx, uint16_t blockCount, uint32_t blockLen)
{
    LocalTensor<T> outputLocal = outputQueue_.template DeQue<T>();
    DataCopyExtParams copyParams{blockCount, static_cast<uint32_t>(blockLen * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGlobal_[outputPointIdx * blockLen], outputLocal, copyParams);
    outputQueue_.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::ReduceSumMultiWindow(
    const MultiWIndex& index, int64_t windowNum, int64_t nOffset,
    int64_t* wStartArray, int64_t* wEndArray)
{
    int64_t dstart = index.dstart;
    int64_t dend = index.dend;
    int64_t hstart = index.hstart;
    int64_t hend = index.hend;
    int64_t wStartOffset = index.wstart * cLength_;

    uint16_t blockCount = static_cast<uint16_t>(index.wend - index.wstart);

    for (int64_t id = dstart; id < dend; ++id) {
        int64_t dOffset = id * inputShape_.dstride * cLength_;
        for (int64_t ih = hstart; ih < hend; ++ih) {
            int64_t hOffset = ih * inputShape_.hstride * cLength_;

            CopyIn(nOffset + dOffset + hOffset + wStartOffset, blockCount, cLength_);
            LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();

            LocalTensor<float> sumBufLocal = sumBuf_.Get<float>();
            __ubuf__ T* inputAddr = (__ubuf__ T*)inputLocal.GetPhyAddr();
            __ubuf__ float* sumAddr = (__ubuf__ float*)sumBufLocal.GetPhyAddr();

            uint32_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);
            uint16_t cLoops = ops::CeilDiv(static_cast<uint32_t>(cLengthAligned_), vfLenFp32);

            for (int64_t in = 0; in < windowNum; ++in) {
                int64_t wstart = wStartArray[in];
                int64_t wend = wEndArray[in];
                int64_t sumOffset = in * cLengthAligned_;

                for (int64_t iw = wstart - index.wstart; iw < wend - index.wstart; ++iw) {
                    int64_t inputOffset = iw * cLengthAligned_;
                    __ubuf__ float* sumSrc = sumAddr + sumOffset;
                    __ubuf__ T* inputSrc = inputAddr + inputOffset;

                    __VEC_SCOPE__
                    {
                        for (uint16_t c = 0; c < cLoops; ++c) {
                            uint32_t remaining = cLengthAligned_ - c * vfLenFp32;
                            MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);

                            MicroAPI::RegTensor<float> sumReg;
                            MicroAPI::RegTensor<float> inputReg;

                            MicroAPI::DataCopy(sumReg, sumSrc + c * vfLenFp32);

                            if constexpr (IsSameType<T, float>::value) {
                                MicroAPI::DataCopy(inputReg, (__ubuf__ float*)(inputSrc + c * vfLenFp32));
                            } else {
                                MicroAPI::RegTensor<T> inputRegT;
                                MicroAPI::DataCopy(inputRegT, inputSrc + c * vfLenFp32);
                                MicroAPI::Cast<float, T, multiWCastFp16ToFp32>(inputReg, inputRegT, calMask);
                            }

                            MicroAPI::Add(sumReg, sumReg, inputReg, calMask);
                            MicroAPI::DataCopy(sumSrc + c * vfLenFp32, sumReg, calMask);
                        }
                    }
                }
            }

            inputQueue_.FreeTensor(inputLocal);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::ReduceMeanMultiWindow(
    int64_t outputPointIdx, int64_t windowNum)
{
    MultiWIndex index;
    int64_t bufIdx = (outputPointIdx - outputPointOffset_) % indexBufLen_;
    GetIndexRange(bufIdx, bufIdx + windowNum - 1, index);

    int64_t len = windowNum * cLengthAligned_;
    int64_t nOffset = outputPointIdx / outputShape_.nstride * inputShape_.nstride * cLength_;

    // Zero the sum buffer
    LocalTensor<float> sumBufLocal = sumBuf_.Get<float>();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumBufLocal.GetPhyAddr();
    uint32_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);
    uint16_t totalLoops = ops::CeilDiv(static_cast<uint32_t>(len), vfLenFp32);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::Duplicate(zeroReg, 0.0f);
        for (uint16_t i = 0; i < totalLoops; ++i) {
            uint32_t remaining = len - i * vfLenFp32;
            MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
            MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(i, vfLenFp32);
            MicroAPI::DataCopy(sumAddr, zeroReg, offsetReg, calMask);
        }
    }

    // Build wStart/wEnd arrays for this batch
    int64_t wStartArray[MAX_INDEX_BUF_LEN];
    int64_t wEndArray[MAX_INDEX_BUF_LEN];
    for (int64_t i = 0; i < windowNum; ++i) {
        wStartArray[i] = startWIdx_[bufIdx + i];
        wEndArray[i] = endWIdx_[bufIdx + i];
    }

    ReduceSumMultiWindow(index, windowNum, nOffset, wStartArray, wEndArray);

    // Compute mean: divide by window volume
    uint16_t cLoopsMean = ops::CeilDiv(static_cast<uint32_t>(cLengthAligned_), vfLenFp32);
    for (int64_t i = 0; i < windowNum; ++i) {
        int64_t wstart = wStartArray[i];
        int64_t wend = wEndArray[i];
        float factor = 1.0f / (static_cast<float>(index.dend - index.dstart) *
                               (index.hend - index.hstart) * (wend - wstart));
        __ubuf__ float* sumSrc = sumAddr + i * cLengthAligned_;

        __VEC_SCOPE__
        {
            for (uint16_t c = 0; c < cLoopsMean; ++c) {
                uint32_t remaining = cLengthAligned_ - c * vfLenFp32;
                MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
                MicroAPI::RegTensor<float> valReg;
                MicroAPI::RegTensor<float> factorReg;

                MicroAPI::DataCopy(valReg, sumSrc + c * vfLenFp32);
                MicroAPI::Duplicate(factorReg, factor);
                MicroAPI::Mul(valReg, valReg, factorReg, calMask);
                MicroAPI::DataCopy(sumSrc + c * vfLenFp32, valReg, calMask);
            }
        }
    }

    // Cast back to output dtype and copy out
    LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
    __ubuf__ T* outAddr = (__ubuf__ T*)outputLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        for (uint16_t i = 0; i < totalLoops; ++i) {
            uint32_t remaining = len - i * vfLenFp32;
            MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
            MicroAPI::RegTensor<float> valReg;
            MicroAPI::DataCopy(valReg, sumAddr + i * vfLenFp32);

            if constexpr (IsSameType<T, float>::value) {
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(i, vfLenFp32);
                MicroAPI::DataCopy((__ubuf__ float*)outAddr, valReg, offsetReg, calMask);
            } else {
                MicroAPI::RegTensor<T> outReg;
                MicroAPI::Cast<T, float, multiWCastFp32ToFp16>(outReg, valReg, calMask);
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(i, vfLenFp32);
                MicroAPI::DataCopy(outAddr, outReg, offsetReg, calMask);
            }
        }
    }

    outputQueue_.EnQue(outputLocal);
    CopyOut(outputPointIdx, static_cast<uint16_t>(windowNum), static_cast<uint32_t>(cLength_));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::Init(GM_ADDR x, GM_ADDR y)
{
    InitTiling();

    inputGlobal_.SetGlobalBuffer((__gm__ T*)x);
    outputGlobal_.SetGlobalBuffer((__gm__ T*)y);

    pipe_.InitBuffer(inputQueue_, 1, windowWNum_ * maxWindowWLength_ * cLengthAligned_ * sizeof(T));
    pipe_.InitBuffer(outputQueue_, 1, windowWNum_ * cLengthAligned_ * sizeof(T));

    if constexpr (!IsSameType<T, float>::value) {
        pipe_.InitBuffer(castBuf_, cLengthAligned_ * sizeof(float));
    }
    pipe_.InitBuffer(sumBuf_, windowWNum_ * cLengthAligned_ * sizeof(float));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::Process()
{
    if (outputPointNum_ <= 0) {
        return;
    }

    int64_t curWindowWNum = windowWNum_;
    for (int64_t outputPointIdx = outputPointOffset_, count = 0;
         outputPointIdx < outputPointOffset_ + outputPointNum_;
         outputPointIdx += curWindowWNum, count += curWindowWNum) {
        int64_t bufIdx = count % indexBufLen_;

        if (bufIdx == 0) {
            int64_t remaining = outputPointNum_ - count;
            int64_t len = remaining < indexBufLen_ ? remaining : indexBufLen_;
            ComputeIndexes(outputPointIdx, len);
        }

        curWindowWNum = (count + windowWNum_) < outputPointNum_ ?
            windowWNum_ : outputPointNum_ - count;
        curWindowWNum = (bufIdx + curWindowWNum) < indexBufLen_ ?
            curWindowWNum : indexBufLen_ - bufIdx;

        int64_t newRowWindowWNum = (outputPointIdx + curWindowWNum) % outputShape_.w;
        curWindowWNum = newRowWindowWNum != 0 && newRowWindowWNum < curWindowWNum ?
            curWindowWNum - newRowWindowWNum : curWindowWNum;

        ReduceMeanMultiWindow(outputPointIdx, curWindowWNum);
    }
}

} // namespace AdaptivePool3dMultiW

#endif // ADAPTIVE_AVG_POOL3D_MULTI_W_REGBASE_H_
