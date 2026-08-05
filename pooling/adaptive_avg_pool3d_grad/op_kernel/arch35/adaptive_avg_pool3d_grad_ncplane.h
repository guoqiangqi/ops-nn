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
 * \file adaptive_avg_pool3d_grad_ncplane.h
 * \brief NcPlane kernel: NCDHW batch-NC vectorized processing
 *
 * For each batch of ncBatch (n,c) pairs, reads grad values at each output
 * spatial position using strided DataCopyPad, applies Muls with the pooling
 * scale, and accumulates into the output buffer with vector Add operations.
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCPLANE_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCPLANE_H_

#include "kernel_operator.h"

namespace AdaptiveAvgPool3dGradOp {
using namespace AscendC;

__aicore__ inline uint64_t NcPlaneStartIndex(uint64_t a, uint64_t b, uint64_t c)
{
    return (a / b) * c + ((a % b) * c) / b;
}

__aicore__ inline uint64_t NcPlaneEndIndex(uint64_t a, uint64_t b, uint64_t c)
{
    return 1 + ((a + 1) * c - 1) / b;
}

static constexpr int64_t NCPLANE_BLOCK_BYTES = 32;

template <typename T>
class AdaptiveAvgPool3dGradNcPlane {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNcPlane(
        TPipe* pipe, const AdaptiveAvgPool3dGradNcPlaneTilingDataV35* tilingData)
        : pipe_(pipe), tilingData_(tilingData) {};
    __aicore__ inline void Init(GM_ADDR y_grad, GM_ADDR x_grad);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessBatch(int64_t ncOffset, int64_t ncCount);

private:
    TPipe* pipe_;
    const AdaptiveAvgPool3dGradNcPlaneTilingDataV35* tilingData_;

    GlobalTensor<T> gradGm_;
    GlobalTensor<T> xGradGm_;

    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> gradBuf_;
    TBuf<TPosition::VECCALC> outFloatBuf_;
    TBuf<TPosition::VECCALC> gradFloatBuf_;

    int64_t blockIdx_;
    int64_t dIn_, hIn_, wIn_;
    int64_t dOut_, hOut_, wOut_;
    int64_t inPlaneSize_, outPlaneSize_;
    int64_t ncBatch_, ncBatchAligned_;
    int64_t ncThisCore_, ncStart_;
    bool isFloat32_;

    event_t eventIdMte2ToV_, eventIdVToMte3_;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dGradNcPlane<T>::Init(GM_ADDR y_grad, GM_ADDR x_grad)
{
    blockIdx_ = GetBlockIdx();

    dIn_ = tilingData_->dIn;
    hIn_ = tilingData_->hIn;
    wIn_ = tilingData_->wIn;
    dOut_ = tilingData_->dOut;
    hOut_ = tilingData_->hOut;
    wOut_ = tilingData_->wOut;
    inPlaneSize_ = tilingData_->inPlaneSize;
    outPlaneSize_ = tilingData_->outPlaneSize;
    ncBatch_ = tilingData_->ncBatch;
    ncBatchAligned_ = tilingData_->ncBatchAligned;
    isFloat32_ = (sizeof(T) == sizeof(float));

    int64_t totalNC = tilingData_->nDim * tilingData_->cDim;
    ncStart_ = blockIdx_ * tilingData_->ncPerCore;
    if (blockIdx_ < tilingData_->usedCoreNum - 1) {
        ncThisCore_ = tilingData_->ncPerCore;
    } else if (blockIdx_ == tilingData_->usedCoreNum - 1) {
        ncThisCore_ = tilingData_->ncLastCore;
    } else {
        ncThisCore_ = 0;
    }

    gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y_grad), totalNC * outPlaneSize_);
    xGradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x_grad), totalNC * inPlaneSize_);

    // gradBuf: holds ncBatchAligned elements for one grad spatial position
    pipe_->InitBuffer(gradBuf_, ncBatchAligned_ * static_cast<int64_t>(sizeof(T)));
    // outBuf: holds ncBatchAligned * inPlaneSize elements for accumulated output
    pipe_->InitBuffer(outBuf_, ncBatchAligned_ * inPlaneSize_ * static_cast<int64_t>(sizeof(T)));
    if (!isFloat32_) {
        pipe_->InitBuffer(gradFloatBuf_, ncBatchAligned_ * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(outFloatBuf_, ncBatchAligned_ * inPlaneSize_ * static_cast<int64_t>(sizeof(float)));
    }

    eventIdMte2ToV_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
    eventIdVToMte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dGradNcPlane<T>::Process()
{
    if (ncThisCore_ <= 0) {
        return;
    }

    int64_t processed = 0;
    while (processed < ncThisCore_) {
        int64_t remaining = ncThisCore_ - processed;
        int64_t curBatch = remaining < ncBatch_ ? remaining : ncBatch_;
        ProcessBatch(ncStart_ + processed, curBatch);
        processed += curBatch;
    }

    pipe_->ReleaseEventID<HardEvent::MTE2_V>(eventIdMte2ToV_);
    pipe_->ReleaseEventID<HardEvent::V_MTE3>(eventIdVToMte3_);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dGradNcPlane<T>::ProcessBatch(int64_t ncOffset, int64_t ncCount)
{
    // Align ncCount up for vector operations
    int64_t alignElems = NCPLANE_BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t ncCountAligned = ((ncCount + alignElems - 1) / alignElems) * alignElems;
    int64_t floatAlignElems = NCPLANE_BLOCK_BYTES / static_cast<int64_t>(sizeof(float));
    int64_t ncCountFloatAligned = ((ncCount + floatAlignElems - 1) / floatAlignElems) * floatAlignElems;

    if (isFloat32_) {
        // === Float32 path: compute directly in T ===
        LocalTensor<T> outLocal = outBuf_.Get<T>();
        LocalTensor<T> gradLocal = gradBuf_.Get<T>();

        // Clear output buffer
        Duplicate(outLocal, static_cast<T>(0), ncCountAligned * inPlaneSize_);
        PipeBarrier<PIPE_V>();

        // For each output spatial position
        for (int64_t od = 0; od < dOut_; od++) {
            int64_t id0 = NcPlaneStartIndex(od, dOut_, dIn_);
            int64_t id1 = NcPlaneEndIndex(od, dOut_, dIn_);
            int64_t kD = id1 - id0;
            for (int64_t oh = 0; oh < hOut_; oh++) {
                int64_t ih0 = NcPlaneStartIndex(oh, hOut_, hIn_);
                int64_t ih1 = NcPlaneEndIndex(oh, hOut_, hIn_);
                int64_t kH = ih1 - ih0;
                for (int64_t ow = 0; ow < wOut_; ow++) {
                    int64_t iw0 = NcPlaneStartIndex(ow, wOut_, wIn_);
                    int64_t iw1 = NcPlaneEndIndex(ow, wOut_, wIn_);
                    int64_t kW = iw1 - iw0;

                    float scale = 1.0f / static_cast<float>(kD * kH * kW);
                    int64_t gradSpatialIdx = od * hOut_ * wOut_ + oh * wOut_ + ow;

                    // Read ncCount grad values with stride = outPlaneSize
                    int64_t gradGmOffset = ncOffset * outPlaneSize_ + gradSpatialIdx;
                    if (outPlaneSize_ == 1) {
                        // Contiguous case: all grad values are adjacent
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = 1;
                        copyParams.blockLen = static_cast<uint32_t>(ncCount * sizeof(T));
                        copyParams.srcStride = 0;
                        copyParams.dstStride = 0;
                        DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
                        DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyParams, padParams);
                    } else {
                        // Strided case: stride between (n,c) planes
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = static_cast<uint16_t>(ncCount);
                        copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
                        copyParams.srcStride = static_cast<uint32_t>((outPlaneSize_ - 1) * sizeof(T));
                        copyParams.dstStride = 0;
                        DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
                        DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyParams, padParams);
                    }
                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);

                    // Muls: gradLocal *= scale
                    Muls(gradLocal, gradLocal, static_cast<T>(scale), ncCountAligned);
                    PipeBarrier<PIPE_V>();

                    // Accumulate to each input position in the kernel window
                    for (int64_t id = id0; id < id1; id++) {
                        for (int64_t ih = ih0; ih < ih1; ih++) {
                            for (int64_t iw = iw0; iw < iw1; iw++) {
                                int64_t outSpatialIdx = id * hIn_ * wIn_ + ih * wIn_ + iw;
                                int64_t outBufOffset = outSpatialIdx * ncCountAligned;
                                Add(outLocal[outBufOffset], outLocal[outBufOffset], gradLocal, ncCountAligned);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        // Write out: for each input spatial position, write ncCount elements
        PipeBarrier<PIPE_V>();
        for (int64_t id = 0; id < dIn_; id++) {
            for (int64_t ih = 0; ih < hIn_; ih++) {
                for (int64_t iw = 0; iw < wIn_; iw++) {
                    int64_t inSpatialIdx = id * hIn_ * wIn_ + ih * wIn_ + iw;
                    int64_t outBufOffset = inSpatialIdx * ncCountAligned;
                    int64_t xGradGmOffset = ncOffset * inPlaneSize_ + inSpatialIdx;

                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
                    if (inPlaneSize_ == 1) {
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = 1;
                        copyParams.blockLen = static_cast<uint32_t>(ncCount * sizeof(T));
                        copyParams.srcStride = 0;
                        copyParams.dstStride = 0;
                        DataCopyPad(xGradGm_[xGradGmOffset], outLocal[outBufOffset], copyParams);
                    } else {
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = static_cast<uint16_t>(ncCount);
                        copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
                        copyParams.srcStride = 0;
                        copyParams.dstStride = static_cast<uint32_t>((inPlaneSize_ - 1) * sizeof(T));
                        DataCopyPad(xGradGm_[xGradGmOffset], outLocal[outBufOffset], copyParams);
                    }
                }
            }
        }
        PipeBarrier<PIPE_MTE3>();

    } else {
        // === fp16/bf16 path: accumulate in float32 ===
        LocalTensor<T> outLocal = outBuf_.Get<T>();
        LocalTensor<T> gradLocal = gradBuf_.Get<T>();
        LocalTensor<float> outFloatLocal = outFloatBuf_.Get<float>();
        LocalTensor<float> gradFloatLocal = gradFloatBuf_.Get<float>();

        // Clear float output buffer
        Duplicate(outFloatLocal, 0.0f, ncCountFloatAligned * inPlaneSize_);
        PipeBarrier<PIPE_V>();

        // For each output spatial position
        for (int64_t od = 0; od < dOut_; od++) {
            int64_t id0 = NcPlaneStartIndex(od, dOut_, dIn_);
            int64_t id1 = NcPlaneEndIndex(od, dOut_, dIn_);
            int64_t kD = id1 - id0;
            for (int64_t oh = 0; oh < hOut_; oh++) {
                int64_t ih0 = NcPlaneStartIndex(oh, hOut_, hIn_);
                int64_t ih1 = NcPlaneEndIndex(oh, hOut_, hIn_);
                int64_t kH = ih1 - ih0;
                for (int64_t ow = 0; ow < wOut_; ow++) {
                    int64_t iw0 = NcPlaneStartIndex(ow, wOut_, wIn_);
                    int64_t iw1 = NcPlaneEndIndex(ow, wOut_, wIn_);
                    int64_t kW = iw1 - iw0;

                    float scale = 1.0f / static_cast<float>(kD * kH * kW);
                    int64_t gradSpatialIdx = od * hOut_ * wOut_ + oh * wOut_ + ow;

                    // Read ncCount grad values
                    int64_t gradGmOffset = ncOffset * outPlaneSize_ + gradSpatialIdx;
                    if (outPlaneSize_ == 1) {
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = 1;
                        copyParams.blockLen = static_cast<uint32_t>(ncCount * sizeof(T));
                        copyParams.srcStride = 0;
                        copyParams.dstStride = 0;
                        DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
                        DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyParams, padParams);
                    } else {
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = static_cast<uint16_t>(ncCount);
                        copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
                        copyParams.srcStride = static_cast<uint32_t>((outPlaneSize_ - 1) * sizeof(T));
                        copyParams.dstStride = 0;
                        DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
                        DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyParams, padParams);
                    }
                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);

                    // Cast to float, then Muls
                    Cast(gradFloatLocal, gradLocal, RoundMode::CAST_NONE, ncCountAligned);
                    Muls(gradFloatLocal, gradFloatLocal, scale, ncCountFloatAligned);
                    PipeBarrier<PIPE_V>();

                    // Accumulate to float output buffer
                    for (int64_t id = id0; id < id1; id++) {
                        for (int64_t ih = ih0; ih < ih1; ih++) {
                            for (int64_t iw = iw0; iw < iw1; iw++) {
                                int64_t outSpatialIdx = id * hIn_ * wIn_ + ih * wIn_ + iw;
                                int64_t outBufOffset = outSpatialIdx * ncCountFloatAligned;
                                Add(outFloatLocal[outBufOffset], outFloatLocal[outBufOffset],
                                    gradFloatLocal, ncCountFloatAligned);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        // Cast float output back to T and write out
        for (int64_t id = 0; id < dIn_; id++) {
            for (int64_t ih = 0; ih < hIn_; ih++) {
                for (int64_t iw = 0; iw < wIn_; iw++) {
                    int64_t inSpatialIdx = id * hIn_ * wIn_ + ih * wIn_ + iw;
                    int64_t outBufFloatOffset = inSpatialIdx * ncCountFloatAligned;
                    int64_t outBufTOffset = inSpatialIdx * ncCountAligned;
                    int64_t xGradGmOffset = ncOffset * inPlaneSize_ + inSpatialIdx;

                    Cast(outLocal[outBufTOffset], outFloatLocal[outBufFloatOffset],
                         RoundMode::CAST_RINT, ncCountFloatAligned);
                    PipeBarrier<PIPE_V>();

                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
                    if (inPlaneSize_ == 1) {
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = 1;
                        copyParams.blockLen = static_cast<uint32_t>(ncCount * sizeof(T));
                        copyParams.srcStride = 0;
                        copyParams.dstStride = 0;
                        DataCopyPad(xGradGm_[xGradGmOffset], outLocal[outBufTOffset], copyParams);
                    } else {
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = static_cast<uint16_t>(ncCount);
                        copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
                        copyParams.srcStride = 0;
                        copyParams.dstStride = static_cast<uint32_t>((inPlaneSize_ - 1) * sizeof(T));
                        DataCopyPad(xGradGm_[xGradGmOffset], outLocal[outBufTOffset], copyParams);
                    }
                }
            }
        }
        PipeBarrier<PIPE_MTE3>();
    }
}

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCPLANE_H_
