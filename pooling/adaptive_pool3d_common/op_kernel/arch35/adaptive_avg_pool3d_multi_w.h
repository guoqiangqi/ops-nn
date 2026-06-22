/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

/*!\n * \file adaptive_avg_pool3d_multi_w.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_MULTI_W_H_
#define ADAPTIVE_AVG_POOL3D_MULTI_W_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3d {
using namespace AscendC;
using namespace ops;

constexpr int32_t MULTI_W_USE_BUFFER_NUM = 2;
constexpr int32_t MULTI_W_INDEX_BUF_NUM = 6;
constexpr int32_t MULTI_W_DIGHT1 = 1;

constexpr MicroAPI::CastTrait CASTB4TOB2 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait CASTB2TOB4 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                            MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

struct PoolShape3D {
    int64_t d;
    int64_t h;
    int64_t w;
    int64_t nstride;
    int64_t dstride;
    int64_t hstride;
    int64_t wstride;

    __aicore__ inline PoolShape3D() {}

    __aicore__ inline PoolShape3D(int64_t d, int64_t h, int64_t w)
        : d(d), h(h), w(w), nstride(d * h * w), dstride(h * w), hstride(w), wstride(1) {}
};

struct Index3D {
    int64_t dstart;
    int64_t dend;
    int64_t hstart;
    int64_t hend;
    int64_t wstart;
    int64_t wend;

    __aicore__ inline Index3D() {}

    __aicore__ inline Index3D(int64_t dstart, int64_t dend, int64_t hstart, int64_t hend, int64_t wstart, int64_t wend)
        : dstart(dstart), dend(dend), hstart(hstart), hend(hend), wstart(wstart), wend(wend) {}
};

struct IndexBuffer3D {
    TBuf<TPosition::VECCALC> startDIndexBuf;
    TBuf<TPosition::VECCALC> endDIndexBuf;
    TBuf<TPosition::VECCALC> startHIndexBuf;
    TBuf<TPosition::VECCALC> endHIndexBuf;
    TBuf<TPosition::VECCALC> startWIndexBuf;
    TBuf<TPosition::VECCALC> endWIndexBuf;

    __aicore__ inline IndexBuffer3D() {}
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
    int64_t offset, const PoolShape3D& outputShape, const PoolShape3D& inputShape, Index3D& index)
{
    int64_t od = offset % outputShape.nstride / outputShape.dstride;
    int64_t oh = offset % outputShape.dstride / outputShape.hstride;
    int64_t ow = offset % outputShape.hstride / outputShape.wstride;

    index.dstart = MultiWStartIndex(od, outputShape.d, inputShape.d);
    index.dend = MultiWEndIndex(od, outputShape.d, inputShape.d);
    index.hstart = MultiWStartIndex(oh, outputShape.h, inputShape.h);
    index.hend = MultiWEndIndex(oh, outputShape.h, inputShape.h);
    index.wstart = MultiWStartIndex(ow, outputShape.w, inputShape.w);
    index.wend = MultiWEndIndex(ow, outputShape.w, inputShape.w);
}

__aicore__ inline void MultiWCalculateIndex(
    IndexBuffer3D& indexBuf, PoolShape3D& inputShape, PoolShape3D& outputShape, int64_t offset, int64_t len)
{
    LocalTensor<int64_t> startDIndexLocal = indexBuf.startDIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endDIndexLocal = indexBuf.endDIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> startHIndexLocal = indexBuf.startHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endHIndexLocal = indexBuf.endHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> startWIndexLocal = indexBuf.startWIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endWIndexLocal = indexBuf.endWIndexBuf.Get<int64_t>();

    Index3D index;
    for (int64_t i = offset, j = 0; i < offset + len; ++i, ++j) {
        MultiWOutputOffsetToInputIndex(i, outputShape, inputShape, index);
        startDIndexLocal.SetValue(j, index.dstart);
        endDIndexLocal.SetValue(j, index.dend);
        startHIndexLocal.SetValue(j, index.hstart);
        endHIndexLocal.SetValue(j, index.hend);
        startWIndexLocal.SetValue(j, index.wstart);
        endWIndexLocal.SetValue(j, index.wend);
    }
}

__aicore__ inline void MultiWGetIndexFromBuffer(IndexBuffer3D& indexBuf, int64_t start, int64_t end, Index3D& index)
{
    LocalTensor<int64_t> startDIndexLocal = indexBuf.startDIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endDIndexLocal = indexBuf.endDIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> startHIndexLocal = indexBuf.startHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endHIndexLocal = indexBuf.endHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> startWIndexLocal = indexBuf.startWIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endWIndexLocal = indexBuf.endWIndexBuf.Get<int64_t>();

    index.dstart = startDIndexLocal.GetValue(start);
    index.dend = endDIndexLocal.GetValue(end);
    index.hstart = startHIndexLocal.GetValue(start);
    index.hend = endHIndexLocal.GetValue(end);
    index.wstart = startWIndexLocal.GetValue(start);
    index.wend = endWIndexLocal.GetValue(end);
}

template <typename T>
class AdaptiveAvgPool3dMultiW {
public:
    __aicore__ inline AdaptiveAvgPool3dMultiW(
        const AdaptivePool3DTiling::AdaptivePool3dMultiWTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitTiling();
    __aicore__ inline void CopyIn(int64_t offset, uint16_t blockCount, uint32_t blockLen, uint8_t rightPadding);
    __aicore__ inline void CopyOut(int64_t outputPointIdx, uint16_t blockCount, uint32_t blockLen);
    __aicore__ inline void ReduceMeanMultiWindow(int64_t outputPointIdx, int64_t bufIdx, int64_t windowNum);
    __aicore__ inline void ReduceSumMultiWindow(
        const Index3D& index, LocalTensor<float>& sumBufLocal, int64_t bufIdx, int64_t windowNum, int64_t nOffset);

    TPipe pipe_;
    TQue<QuePosition::VECIN, MULTI_W_USE_BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, MULTI_W_USE_BUFFER_NUM> outputQueue;
    TBuf<TPosition::VECCALC> sumBuf;
    TBuf<TPosition::VECCALC> castBuf;

    GlobalTensor<T> xGm_, yGm_;
    const AdaptivePool3DTiling::AdaptivePool3dMultiWTilingData tilingData_;

    int64_t cLength_;
    int64_t cLengthAligned_;
    int64_t outputPointNum_;
    int64_t outputPointOffset_;
    int64_t lastPointOffset_;
    int64_t windowWNum_;
    int64_t maxWindowWLength_;
    int64_t indexBufLen_;

    PoolShape3D inputShape_;
    PoolShape3D outputShape_;

    IndexBuffer3D indexBuf_;

    uint32_t numPerBlock_;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::InitTiling()
{
    inputShape_ = PoolShape3D(tilingData_.dInDim, tilingData_.hInDim, tilingData_.wInDim);
    outputShape_ = PoolShape3D(tilingData_.dOutDim, tilingData_.hOutDim, tilingData_.wOutDim);

    numPerBlock_ = GetDataBlockSizeInBytes() / sizeof(T);
    cLength_ = tilingData_.dimC;
    cLengthAligned_ = CeilAlign(cLength_, static_cast<int64_t>(numPerBlock_));
    windowWNum_ = tilingData_.windowWNum;
    maxWindowWLength_ = tilingData_.maxWindowWLength;
    indexBufLen_ = tilingData_.indexBufLen;

    outputPointNum_ = GetBlockIdx() < tilingData_.blockTail ?
        tilingData_.blockFactor + 1 : tilingData_.blockFactor;
    outputPointOffset_ = GetBlockIdx() < tilingData_.blockTail ?
        GetBlockIdx() * (tilingData_.blockFactor + 1) :
        tilingData_.blockTail * (tilingData_.blockFactor + 1) +
            (GetBlockIdx() - tilingData_.blockTail) * tilingData_.blockFactor;
    lastPointOffset_ = outputPointNum_ + outputPointOffset_ - 1;
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::CopyIn(
    int64_t offset, uint16_t blockCount, uint32_t blockLen, uint8_t rightPadding)
{
    LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
    DataCopyExtParams copyParams{blockCount, static_cast<uint32_t>(blockLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, rightPadding, 0};
    DataCopyPad(inputLocal, xGm_[offset], copyParams, padParams);
    inputQueue.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::CopyOut(
    int64_t outputPointIdx, uint16_t blockCount, uint32_t blockLen)
{
    LocalTensor<T> outputLocal = outputQueue.DeQue<T>();
    DataCopyExtParams copyParams{blockCount, static_cast<uint32_t>(blockLen * sizeof(T)), 0, 0, 0};
    DataCopyPad(yGm_[outputPointIdx * blockLen], outputLocal, copyParams);
    outputQueue.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::ReduceSumMultiWindow(
    const Index3D& index, LocalTensor<float>& sumBufLocal, int64_t bufIdx, int64_t windowNum, int64_t nOffset)
{
    LocalTensor<int64_t> startWIndexLocal = indexBuf_.startWIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endWIndexLocal = indexBuf_.endWIndexBuf.Get<int64_t>();

    int64_t dstart = index.dstart;
    int64_t dend = index.dend;
    int64_t hstart = index.hstart;
    int64_t hend = index.hend;
    int64_t wStartOffset = index.wstart * cLength_;

    uint16_t blockCount = static_cast<uint16_t>(index.wend - index.wstart);
    uint8_t rightPadding = static_cast<uint8_t>(cLengthAligned_ - cLength_);

    __local_mem__ float* sumBufAddr = (__local_mem__ float*)sumBufLocal.GetPhyAddr();

    for (int64_t id = dstart; id < dend; ++id) {
        int64_t dOffset = id * inputShape_.dstride * cLength_;
        for (int64_t ih = hstart; ih < hend; ++ih) {
            int64_t hOffset = ih * inputShape_.hstride * cLength_;

            CopyIn(nOffset + dOffset + hOffset + wStartOffset, blockCount, cLength_, rightPadding);
            LocalTensor<T> inputLocal = inputQueue.DeQue<T>();
            __local_mem__ T* inputAddr = (__local_mem__ T*)inputLocal.GetPhyAddr();

            for (int64_t in = bufIdx, outOffset = 0; in < bufIdx + windowNum; ++in, outOffset += cLengthAligned_) {
                int64_t wstart = startWIndexLocal.GetValue(in);
                int64_t wend = endWIndexLocal.GetValue(in);

                uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
                uint16_t repeatTimes = CeilDiv(static_cast<uint32_t>(cLengthAligned_), vfLen);
                uint32_t dataCount = cLengthAligned_;

                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<float> sumReg;
                    MicroAPI::RegTensor<float> inputReg;
                    MicroAPI::RegTensor<float> castReg;
                    MicroAPI::MaskReg sumMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

                    for (uint16_t i = 0; i < repeatTimes; i++) {
                        MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(dataCount);
                        MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(i, vfLen);

                        // load current sum
                        MicroAPI::DataCopy(sumReg, sumBufAddr + outOffset, offsetReg);

                        for (int64_t iw = wstart - index.wstart; iw < wend - index.wstart; ++iw) {
                            if constexpr (IsSameType<T, float>::value) {
                                MicroAPI::DataCopy(inputReg, inputAddr + iw * cLengthAligned_, offsetReg);
                                MicroAPI::Add(sumReg, sumReg, inputReg, p0);
                            } else {
                                // load and cast to float
                                if constexpr (IsSameType<T, half>::value) {
                                    MicroAPI::RegTensor<half> halfReg;
                                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                                        halfReg, (__local_mem__ half*)(inputAddr + iw * cLengthAligned_), offsetReg);
                                    MicroAPI::Cast<float, half, CASTB2TOB4>(inputReg, halfReg, p0);
                                } else {
                                    MicroAPI::RegTensor<bfloat16_t> bf16Reg;
                                    MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                                        bf16Reg, (__local_mem__ bfloat16_t*)(inputAddr + iw * cLengthAligned_), offsetReg);
                                    MicroAPI::Cast<float, bfloat16_t, CASTB2TOB4>(inputReg, bf16Reg, p0);
                                }
                                MicroAPI::Add(sumReg, sumReg, inputReg, p0);
                            }
                        }
                        // store sum back
                        MicroAPI::DataCopy(sumBufAddr + outOffset, sumReg, offsetReg, p0);
                    }
                }
            }
            inputQueue.FreeTensor(inputLocal);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::ReduceMeanMultiWindow(
    int64_t outputPointIdx, int64_t bufIdx, int64_t windowNum)
{
    Index3D index;
    int64_t endBufIdx = bufIdx + windowNum;
    MultiWGetIndexFromBuffer(indexBuf_, bufIdx, endBufIdx - 1, index);

    int64_t len = windowNum * cLengthAligned_;
    int64_t nOffset = outputPointIdx / outputShape_.nstride * inputShape_.nstride * cLength_;

    // zero sumBuf
    LocalTensor<float> sumBufLocal = sumBuf.Get<float>();
    __local_mem__ float* sumBufAddr = (__local_mem__ float*)sumBufLocal.GetPhyAddr();

    uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    uint16_t repeatTimes = CeilDiv(static_cast<uint32_t>(len), vfLen);
    uint32_t dataCount = len;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::Duplicate(zeroReg, static_cast<float>(0));
        for (uint16_t i = 0; i < repeatTimes; i++) {
            MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(dataCount);
            MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(i, vfLen);
            MicroAPI::DataCopy(sumBufAddr, zeroReg, offsetReg, p0);
        }
    }

    ReduceSumMultiWindow(index, sumBufLocal, bufIdx, windowNum, nOffset);

    // divide by window size and cast to output type
    LocalTensor<int64_t> startWIndexLocal = indexBuf_.startWIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endWIndexLocal = indexBuf_.endWIndexBuf.Get<int64_t>();

    for (int64_t i = bufIdx, outOffset = 0; i < endBufIdx; ++i, outOffset += cLengthAligned_) {
        int64_t wstart = startWIndexLocal.GetValue(i);
        int64_t wend = endWIndexLocal.GetValue(i);

        float factor = 1.0f / (static_cast<float>(index.dend - index.dstart) *
                                (index.hend - index.hstart) * (wend - wstart));

        uint16_t avgRepeatTimes = CeilDiv(static_cast<uint32_t>(cLengthAligned_), vfLen);
        uint32_t avgDataCount = cLengthAligned_;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> factorReg;
            MicroAPI::Duplicate(factorReg, factor);
            for (uint16_t ri = 0; ri < avgRepeatTimes; ri++) {
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(avgDataCount);
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(ri, vfLen);
                MicroAPI::DataCopy(sumReg, sumBufAddr + outOffset, offsetReg);
                MicroAPI::Muls(sumReg, sumReg, factor, p0);
                MicroAPI::DataCopy(sumBufAddr + outOffset, sumReg, offsetReg, p0);
            }
        }
    }

    // cast sum to output type and copy out
    LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
    __local_mem__ T* outputAddr = (__local_mem__ T*)outputLocal.GetPhyAddr();

    uint16_t castRepeatTimes = CeilDiv(static_cast<uint32_t>(len), vfLen);
    uint32_t castDataCount = len;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        if constexpr (IsSameType<T, float>::value) {
            for (uint16_t i = 0; i < castRepeatTimes; i++) {
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(castDataCount);
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(i, vfLen);
                MicroAPI::DataCopy(sumReg, sumBufAddr, offsetReg);
                MicroAPI::DataCopy((__local_mem__ float*)outputAddr, sumReg, offsetReg, p0);
            }
        } else if constexpr (IsSameType<T, half>::value) {
            MicroAPI::RegTensor<half> halfReg;
            for (uint16_t i = 0; i < castRepeatTimes; i++) {
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(castDataCount);
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(i, vfLen);
                MicroAPI::DataCopy(sumReg, sumBufAddr, offsetReg);
                MicroAPI::Cast<half, float, CASTB4TOB2>(halfReg, sumReg, p0);
                MicroAPI::DataCopy((__local_mem__ half*)outputAddr, halfReg, offsetReg, p0);
            }
        } else {
            MicroAPI::RegTensor<bfloat16_t> bf16Reg;
            for (uint16_t i = 0; i < castRepeatTimes; i++) {
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(castDataCount);
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(i, vfLen);
                MicroAPI::DataCopy(sumReg, sumBufAddr, offsetReg);
                MicroAPI::Cast<bfloat16_t, float, CASTB4TOB2>(bf16Reg, sumReg, p0);
                MicroAPI::DataCopy((__local_mem__ bfloat16_t*)outputAddr, bf16Reg, offsetReg, p0);
            }
        }
    }

    outputQueue.EnQue(outputLocal);
    CopyOut(outputPointIdx, static_cast<uint16_t>(windowNum), static_cast<uint32_t>(cLength_));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::Init(GM_ADDR x, GM_ADDR y)
{
    InitTiling();

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_.InitBuffer(inputQueue, MULTI_W_USE_BUFFER_NUM,
                     windowWNum_ * maxWindowWLength_ * cLengthAligned_ * sizeof(T));
    pipe_.InitBuffer(outputQueue, MULTI_W_USE_BUFFER_NUM,
                     windowWNum_ * cLengthAligned_ * sizeof(T));
    pipe_.InitBuffer(sumBuf, windowWNum_ * cLengthAligned_ * sizeof(float));

    pipe_.InitBuffer(indexBuf_.startDIndexBuf, indexBufLen_ * sizeof(int64_t));
    pipe_.InitBuffer(indexBuf_.endDIndexBuf, indexBufLen_ * sizeof(int64_t));
    pipe_.InitBuffer(indexBuf_.startHIndexBuf, indexBufLen_ * sizeof(int64_t));
    pipe_.InitBuffer(indexBuf_.endHIndexBuf, indexBufLen_ * sizeof(int64_t));
    pipe_.InitBuffer(indexBuf_.startWIndexBuf, indexBufLen_ * sizeof(int64_t));
    pipe_.InitBuffer(indexBuf_.endWIndexBuf, indexBufLen_ * sizeof(int64_t));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dMultiW<T>::Process()
{
    int64_t curWindowWNum = windowWNum_;
    for (int64_t outputPointIdx = outputPointOffset_, count = 0;
         outputPointIdx < outputPointOffset_ + outputPointNum_;
         outputPointIdx += curWindowWNum, count += curWindowWNum) {
        int64_t bufIdx = count % indexBufLen_;

        if (bufIdx == 0) [[unlikely]] {
            int64_t len = (count + indexBufLen_) < outputPointNum_ ?
                indexBufLen_ : outputPointNum_ - count;
            MultiWCalculateIndex(indexBuf_, inputShape_, outputShape_, outputPointIdx, len);
        }

        curWindowWNum = (count + windowWNum_) < outputPointNum_ ?
            windowWNum_ : outputPointNum_ - count;
        curWindowWNum = (bufIdx + curWindowWNum) < indexBufLen_ ?
            curWindowWNum : indexBufLen_ - bufIdx;

        int64_t newRowWindowWNum = (outputPointIdx + curWindowWNum) % outputShape_.w;
        curWindowWNum = newRowWindowWNum != 0 && newRowWindowWNum < curWindowWNum ?
            curWindowWNum - newRowWindowWNum : curWindowWNum;

        ReduceMeanMultiWindow(outputPointIdx, bufIdx, curWindowWNum);
    }
}

} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_MULTI_W_H_