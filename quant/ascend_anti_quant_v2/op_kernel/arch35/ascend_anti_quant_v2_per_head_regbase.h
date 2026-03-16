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
 * \file ascend_anti_quant_v2_per_head_regbase.h
 * \brief ascendantiquantv2 kernel
 */

#ifndef ASCEND_ANTI_QUANT_V2_PER_HEAD_REGBASE_H
#define ASCEND_ANTI_QUANT_V2_PER_HEAD_REGBASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "ascend_anti_quant_v2_common.h"

<<<<<<< HEAD
<<<<<<< HEAD

=======
>>>>>>> add AscendAntiQuantV2
=======

>>>>>>> add AscendAntiQuantV2
namespace AscendAntiQuantV2 {
using namespace AscendC;
template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
class AscendAntiQuantV2PerHeadRegbase : public AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode> {
public:
     __aicore__ inline AscendAntiQuantV2PerHeadRegbase(const AscendAntiQuantV2TilingData* tilingData)
        : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y);
    __aicore__ inline void Process();

private:
<<<<<<< HEAD
<<<<<<< HEAD
    using xCopyDtype = std::conditional_t<IsSameType<T, int4b_t>::value, uint8_t, T>;
    TPipe pipe_;
    constexpr static int32_t bufferNum = 2;
    TQue<QuePosition::VECIN, bufferNum> inQueueX_;
    TQue<QuePosition::VECIN, bufferNum> inQueueScale_;
    TQue<QuePosition::VECIN, bufferNum> inQueueOffset_;
    TQue<QuePosition::VECOUT, bufferNum> outQueueY_;
=======
    __aicore__ inline void ProcessInputLoop(
        int64_t nLoopLen, int64_t baseXOffset, LocalTensor<T1>& scaleLocal, LocalTensor<T2>& offsetLocal);
    __aicore__ inline void CopyInParam(
        TQue<QuePosition::VECIN, bufferNum_>& inQueue, GlobalTensor<dtypeCopyIn>& inGm, int64_t paramLen,
        int64_t paramOffset);
    __aicore__ inline void ParseCoreBlocks(const AscendAntiQuantV2TilingData* tilingData, int32_t blockIdx, int64_t& blockN, int64_t& blockLen);
    __aicore__ inline void ProcessParamOneLoop(int64_t nLoopLen, int64_t baseSOffset, int64_t baseXOffset)
    __aicore__ inline void CopyInX(int64_t xN, int64_t xLen, int64_t xInOffset);
    __aicore__ inline void CopyOutY(int64_t yN, int64_t yLen, int64_t yOutOffset);
    __aicore__ inline void Compute(int64_t nRow, int64_t dataCount, LocalTensor<T1>& sLocal, LocalTensor<T2>& oLocal);

private:
    constexpr static int32_t bufferNum_ = 1;
    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueScale_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueOffset_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
>>>>>>> add AscendAntiQuantV2
=======
    using xCopyDtype = std::conditional_t<IsSameType<T, int4b_t>::value, uint8_t, T>;
    TPipe pipe_;
    constexpr static int32_t bufferNum = 2;
    TQue<QuePosition::VECIN, bufferNum> inQueueX_;
    TQue<QuePosition::VECIN, bufferNum> inQueueScale_;
    TQue<QuePosition::VECIN, bufferNum> inQueueOffset_;
    TQue<QuePosition::VECOUT, bufferNum> outQueueY_;
>>>>>>> add AscendAntiQuantV2
    GlobalTensor<xCopyDtype> xGm_;
    GlobalTensor<T1> scaleGm_;
    GlobalTensor<T2> offsetGm_;
    GlobalTensor<U> yGm_;

    const AscendAntiQuantV2TilingData* tilingData_;
    int32_t blockIdx_ = 0;
    int64_t gmXOffset_ = 0;
    int64_t gmSOffset_ = 0;
    int64_t blockN_ = 1;
    int64_t blockLen_ = 1;
    int64_t blockS_ = 1;
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> AscendC::MicroAPI::整改
    int64_t nLoopLen = 0;
    int64_t nLoopNum = 0;
    int64_t nLoopTail = 0;
    int64_t loopLen = 0;
    int64_t lenLoopNum = 0;
    int64_t lenLoopTail = 0;
<<<<<<< HEAD
=======
>>>>>>> add AscendAntiQuantV2
=======
>>>>>>> AscendC::MicroAPI::整改

private:
    __aicore__ inline void ProcessInputLoop(
        int64_t nLoopLen, int64_t baseXOffset, LocalTensor<T1>& scaleLocal, LocalTensor<T2>& offsetLocal);
    template <typename dtypeCopyIn>
    __aicore__ inline void CopyInParam(
        TQue<QuePosition::VECIN, bufferNum>& inQueue, GlobalTensor<dtypeCopyIn>& inGm, int64_t paramLen, int64_t paramOffset);
    __aicore__ inline void ParseCoreBlocks(const AscendAntiQuantV2TilingData* tilingData, int32_t blockIdx, int64_t& blockN, int64_t& blockS, int64_t& blockLen);
    __aicore__ inline void ProcessParamOneLoop(int64_t nLoopLen, int64_t baseSOffset, int64_t baseXOffset);
    __aicore__ inline void GetXInCopyParams(const AscendAntiQuantV2TilingData* tilingData, int64_t xN, int64_t xLen, int64_t lastDimLen,
                                            DataCopyParams& copyParams);
    __aicore__ inline void GetOutCopyParams(const AscendAntiQuantV2TilingData* tilingData, int64_t yN, int64_t yLen, int64_t lastDimLen,
                                            DataCopyExtParams& copyParams);
    __aicore__ inline void CopyInX(int64_t xN, int64_t xLen, int64_t xInOffset);
    __aicore__ inline void CopyOutY(int64_t yN, int64_t yLen, int64_t yOutOffset);
    __aicore__ inline void Compute(int64_t nRow, int64_t dataCount, LocalTensor<T1>& sLocal, LocalTensor<T2>& oLocal);
<<<<<<< HEAD
=======
>>>>>>> add AscendAntiQuantV2
=======
>>>>>>> add AscendAntiQuantV2
};

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y)
{
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ xCopyDtype*>(x));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T1*>(scale));
    offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T2*>(offset));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));

    ParseCoreBlocks(tilingData_, blockIdx_, blockN_, blockS_, blockLen_);

    // calc n size to alloc queue
<<<<<<< HEAD
<<<<<<< HEAD
    pipe_.InitBuffer(inQueueX_, bufferNum, tilingData_->baseN * tilingData_->baseLen * sizeof(xCopyDtype));
    pipe_.InitBuffer(inQueueScale_, bufferNum, tilingData_->baseN * sizeof(T1));
    pipe_.InitBuffer(inQueueOffset_, bufferNum, tilingData_->baseN * sizeof(T2));

    pipe_.InitBuffer(outQueueY_, bufferNum, tilingData_->baseN * tilingData_->baseLen * sizeof(U));
=======
    pipe_.InitBuffer(inQueueX_, bufferNum_, tilingData_->baseN * tilingData_->baseLen * sizeof(xCopyDtype));
    pipe_.InitBuffer(inQueueScale_, bufferNum_, tilingData_->baseLen * sizeof(T1));
    pipe_.InitBuffer(inQueueOffset_, bufferNum_, tilingData_->baseLen * sizeof(T2));

    pipe_.InitBuffer(outQueueY_, bufferNum_, tilingData_->baseN * tilingData_->baseLen * sizeof(U));
>>>>>>> add AscendAntiQuantV2
=======
    pipe_.InitBuffer(inQueueX_, bufferNum, tilingData_->baseN * tilingData_->baseLen * sizeof(xCopyDtype));
    pipe_.InitBuffer(inQueueScale_, bufferNum, tilingData_->baseN * sizeof(T1));
    pipe_.InitBuffer(inQueueOffset_, bufferNum, tilingData_->baseN * sizeof(T2));

    pipe_.InitBuffer(outQueueY_, bufferNum, tilingData_->baseN * tilingData_->baseLen * sizeof(U));
>>>>>>> add AscendAntiQuantV2
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::Process()
{
    if (blockIdx_ >= tilingData_->numCore || blockN_ == 0) {
        return;
    }
<<<<<<< HEAD
<<<<<<< HEAD
    if (tilingData_->blockAxis == 0) {
        // only split axis 0
        gmXOffset_ = blockIdx_ * tilingData_->blockFactor * tilingData_->dim1 * tilingData_->dim2;
        gmSOffset_ = 0;
    } else if (tilingData_->blockAxis == 1) {
        // only split axis 1, blockUnion means factor per block on split axis
        gmXOffset_ = blockIdx_ / tilingData_->blockUnion * tilingData_->dim1 * tilingData_->dim2 +
                     blockIdx_ % tilingData_->blockUnion * tilingData_->blockFactor * tilingData_->dim2;
        gmSOffset_ = blockIdx_ % tilingData_->blockUnion * tilingData_->blockFactor;
    } else {
        gmXOffset_ =
            (blockIdx_ / tilingData_->blockUnion * tilingData_->dim2 +
                blockIdx_ % tilingData_->blockUnion * tilingData_->blockFactor);
        gmSOffset_ = blockIdx_ / tilingData_->blockUnion;
    }

    nLoopLen = tilingData_->baseN;
    nLoopNum = blockN_ / nLoopLen;
    nLoopTail = blockN_ % nLoopLen;

    loopLen = tilingData_->baseLen;
    lenLoopNum = blockLen_ / loopLen;
    lenLoopTail = blockLen_ % loopLen;

    for (int64_t i = 0; i < blockS_; ++i) {
=======
    if (tilingData_.blockAxis == 0) {
=======
    if (tilingData_->blockAxis == 0) {
>>>>>>> add AscendAntiQuantV2
        // only split axis 0
        gmXOffset_ = blockIdx_ * tilingData_->blockFactor * tilingData_->dim1 * tilingData_->dim2;
        gmSOffset_ = 0;
    } else if (tilingData_->blockAxis == 1) {
        // only split axis 1, blockUnion means factor per block on split axis
        gmXOffset_ = blockIdx_ / tilingData_->blockUnion * tilingData_->dim1 * tilingData_->dim2 +
                     blockIdx_ % tilingData_->blockUnion * tilingData_->blockFactor * tilingData_->dim2;
        gmSOffset_ = blockIdx_ % tilingData_->blockUnion * tilingData_->blockFactor;
    } else {
        gmXOffset_ =
            (blockIdx_ / tilingData_->blockUnion * tilingData_->dim2 +
                blockIdx_ % tilingData_->blockUnion * tilingData_->blockFactor);
        gmSOffset_ = blockIdx_ / tilingData_->blockUnion;
    }

    nLoopLen = tilingData_->baseN;
    nLoopNum = blockN_ / nLoopLen;
    nLoopTail = blockN_ % nLoopLen;

    loopLen = tilingData_->baseLen;
    lenLoopNum = blockLen_ / loopLen;
    lenLoopTail = blockLen_ % loopLen;

<<<<<<< HEAD
>>>>>>> add AscendAntiQuantV2
=======
    for (int64_t i = 0; i < blockS_; ++i) {
>>>>>>> AscendC::MicroAPI::整改
        // scale allows start from begin on each core
        int64_t baseSOffset = gmSOffset_;
        int64_t baseXOffset = gmXOffset_;

        for (int64_t i = 0; i < nLoopNum; ++i) {
            ProcessParamOneLoop(nLoopLen, baseSOffset, baseXOffset);
<<<<<<< HEAD
<<<<<<< HEAD
            baseXOffset += nLoopLen * tilingData_->dim2;
            baseSOffset += tilingData_->baseN;
=======
            baseXOffset += nLoopLen * tilingData_.dim2;
            baseSOffset += tilingData_.baseN;
>>>>>>> add AscendAntiQuantV2
=======
            baseXOffset += nLoopLen * tilingData_->dim2;
            baseSOffset += tilingData_->baseN;
>>>>>>> add AscendAntiQuantV2
        }
        if (nLoopTail != 0) {
            ProcessParamOneLoop(nLoopTail, baseSOffset, baseXOffset);
        }
<<<<<<< HEAD
<<<<<<< HEAD
        gmXOffset_ += tilingData_->dim1 * tilingData_->dim2;
    }
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::ProcessParamOneLoop(int64_t nLoopLen, int64_t baseSOffset, int64_t baseXOffset)
{
    // copy in scale and offset
    CopyInParam<T1>(inQueueScale_, scaleGm_, nLoopLen, baseSOffset % tilingData_->dim1);
    auto scaleLocal = inQueueScale_.DeQue<T1>();
    CopyInParam<T2>(inQueueOffset_, offsetGm_, nLoopLen, baseSOffset % tilingData_->dim1);
=======
        gmXOffset_ += tilingData_.dim1 * tilingData_.dim2;
=======
        gmXOffset_ += tilingData_->dim1 * tilingData_->dim2;
>>>>>>> add AscendAntiQuantV2
    }
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::ProcessParamOneLoop(int64_t nLoopLen, int64_t baseSOffset, int64_t baseXOffset)
{
    // copy in scale and offset
    CopyInParam<T1>(inQueueScale_, scaleGm_, nLoopLen, baseSOffset % tilingData_->dim1);
    auto scaleLocal = inQueueScale_.DeQue<T1>();
<<<<<<< HEAD
    CopyInParam<T2>(inQueueOffset_, offsetGm_, nLoopLen, baseSOffset % tilingData_.dim1);
>>>>>>> add AscendAntiQuantV2
=======
    CopyInParam<T2>(inQueueOffset_, offsetGm_, nLoopLen, baseSOffset % tilingData_->dim1);
>>>>>>> add AscendAntiQuantV2
    auto offsetLocal = inQueueOffset_.DeQue<T2>();
    ProcessInputLoop(nLoopLen, baseXOffset, scaleLocal, offsetLocal);
    inQueueOffset_.FreeTensor(offsetLocal);

    inQueueScale_.FreeTensor(scaleLocal);
}

<<<<<<< HEAD
<<<<<<< HEAD
template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
template <typename dtypeCopyIn>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::CopyInParam(
    TQue<QuePosition::VECIN, bufferNum>& inQueue, GlobalTensor<dtypeCopyIn>& inGm, int64_t paramLen,
    int64_t paramOffset)
{
    auto paramLocal = inQueue.AllocTensor<dtypeCopyIn>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = paramLen * sizeof(dtypeCopyIn);
    copyParams.dstStride = 0;
    copyParams.srcStride = 0;
    copyParams.rsv = 0;
    DataCopyPad(paramLocal, inGm[paramOffset], copyParams, {false, 0, 0, 0});
<<<<<<< HEAD
=======
template <typename T1>
=======
template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
template <typename dtypeCopyIn>
>>>>>>> add AscendAntiQuantV2
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::CopyInParam(
    TQue<QuePosition::VECIN, bufferNum>& inQueue, GlobalTensor<dtypeCopyIn>& inGm, int64_t paramLen,
    int64_t paramOffset)
{
    auto paramLocal = inQueue.AllocTensor<dtypeCopyIn>();
    static constexpr AscendC::MultiCopyConfig copyConfig = {false, 0, 0, false};
    MultiCopyLoopInfo<AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::MULTI_COPY_DIM> multiCopyParams;
    // src stride info per loop.
    multiCopyParams.loopSrcStride[0] = 0;
    multiCopyParams.loopSrcStride[1] = 1;
    // dst stride info per loop.
    multiCopyParams.loopDstStride[0] = 1;
    multiCopyParams.loopDstStride[1] = tilingData_->baseLen;
    // Loop size per loop.
    multiCopyParams.loopSize[0] = tilingData_->baseLen;
    multiCopyParams.loopSize[1] = paramLen;
    dtypeCopyIn constValue = 0;
    AscendC::MultiCopyParams<dtypeCopyIn, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::MULTI_COPY_DIM>
        paramsMain = {multiCopyParams, constValue};
    AscendC::DataCopy<
        dtypeCopyIn, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::MULTI_COPY_DIM, copyConfig>(
        paramLocal, inGm[paramOffset], paramsMain);
>>>>>>> add AscendAntiQuantV2
=======
>>>>>>> add AscendAntiQuantV2
    inQueue.EnQue(paramLocal);
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::ParseCoreBlocks(
<<<<<<< HEAD
<<<<<<< HEAD
    const AscendAntiQuantV2TilingData* tilingData, int32_t blockIdx, int64_t& blockN, int64_t& blockS, int64_t& blockLen)
{
    if (tilingData->blockAxis == 0) {
        // blockFactor is in [1, S]
        if (blockIdx == tilingData->numCore - 1) {
            blockS = tilingData->blockTailFactor;
        } else {
            blockS = tilingData->blockFactor;
        }
        blockN = tilingData->dim1;
        blockLen = tilingData->dim2;
    } else if (tilingData->blockAxis == 1) {
        // blockFactor is in [1, N], blockUnion is in [1, N/blockFactor]
        if (blockIdx % tilingData->blockUnion == tilingData->blockUnion - 1) {
            blockN = tilingData->blockTailFactor;
        } else {
            blockN = tilingData->blockFactor;
        }
        blockLen = tilingData->dim2;
    } else {
        // blockFactor is in [1, D]
        blockN = 1;
        if (blockIdx % tilingData->blockUnion == tilingData->blockUnion - 1) {
            blockLen = tilingData->blockTailFactor;
        } else {
            blockLen = tilingData->blockFactor;
        }
    }
=======
    const AscendAntiQuantV2TilingData* tilingData, int32_t blockIdx, int64_t& blockN, int64_t& blockS, int64_t& blockLen) //为什么传参
=======
    const AscendAntiQuantV2TilingData* tilingData, int32_t blockIdx, int64_t& blockN, int64_t& blockS, int64_t& blockLen)
>>>>>>> add AscendAntiQuantV2
{
    if (tilingData->blockAxis == 0) {
        // blockFactor is in [1, S]
        if (blockIdx == tilingData->numCore - 1) {
            blockS = tilingData->blockTailFactor;
        } else {
            blockS = tilingData->blockFactor;
        }
        blockN = tilingData->dim1;
        blockLen = tilingData->dim2;
    } else if (tilingData->blockAxis == 1) {
        // blockFactor is in [1, N], blockUnion is in [1, N/blockFactor]
        if (blockIdx % tilingData->blockUnion == tilingData->blockUnion - 1) {
            blockN = tilingData->blockTailFactor;
        } else {
            blockN = tilingData->blockFactor;
        }
        blockLen = tilingData->dim2;
    } else {
        // blockFactor is in [1, D]
        blockN = 1;
        if (blockIdx % tilingData->blockUnion == tilingData->blockUnion - 1) {
            blockLen = tilingData->blockTailFactor;
        } else {
            blockLen = tilingData->blockFactor;
        }
<<<<<<< HEAD
>>>>>>> add AscendAntiQuantV2
=======
    }
>>>>>>> add AscendAntiQuantV2
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::ProcessInputLoop(
        int64_t nLoopLen, int64_t baseXOffset, LocalTensor<T1>& scaleLocal, LocalTensor<T2>& offsetLocal)
{
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
=======
    auto loopLen = tilingData_.baseLen;
=======
    auto loopLen = tilingData_->baseLen;
>>>>>>> add AscendAntiQuantV2
    auto lenLoopNum = blockLen_ / loopLen;
    auto lenLoopTail = blockLen_ % loopLen;
>>>>>>> add AscendAntiQuantV2
=======
>>>>>>> AscendC::MicroAPI::整改
    for (auto i = 0; i < lenLoopNum; ++i) {
        CopyInX(nLoopLen, loopLen, baseXOffset);
        Compute(nLoopLen, loopLen, scaleLocal, offsetLocal);
        CopyOutY(nLoopLen, loopLen, baseXOffset);
<<<<<<< HEAD
<<<<<<< HEAD
        baseXOffset += tilingData_->baseLen;
=======
        baseXOffset += tilingData_.baseLen;
>>>>>>> add AscendAntiQuantV2
=======
        baseXOffset += tilingData_->baseLen;
>>>>>>> add AscendAntiQuantV2
    }
    if (lenLoopTail != 0) {
        CopyInX(nLoopLen, lenLoopTail, baseXOffset);
        Compute(nLoopLen, lenLoopTail, scaleLocal, offsetLocal);
        CopyOutY(nLoopLen, lenLoopTail, baseXOffset);
    }
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> add AscendAntiQuantV2
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::GetXInCopyParams(
    const AscendAntiQuantV2TilingData* tilingData, int64_t xN, int64_t xLen, int64_t lastDimLen,
    DataCopyParams& copyParams)
{
    int64_t xLenReal = xLen;
    if constexpr (IsSameType<T, int4b_t>::value) {
        xLenReal = xLenReal / this->INT4_NUMS_IN_INT8_SPACE;
    }

    copyParams.blockCount = xN;
    copyParams.blockLen = xLenReal * sizeof(xCopyDtype);
    if (lastDimLen > xLen) {
        if constexpr (IsSameType<T, int4b_t>::value) {
            copyParams.srcStride = (lastDimLen - xLen) * sizeof(xCopyDtype) / this->INT4_NUMS_IN_INT8_SPACE;
        } else {
            copyParams.srcStride = (lastDimLen - xLen) * sizeof(xCopyDtype);
        }
    } else {
        copyParams.srcStride = 0;
    }
    if (tilingData->baseLen > xLenReal) {
        copyParams.dstStride = (tilingData->baseLen - xLenReal) * sizeof(xCopyDtype) / this->BLOCK_SIZE;
    } else {
        copyParams.dstStride = 0;
    }
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
<<<<<<< HEAD
=======
>>>>>>> add AscendAntiQuantV2
=======
>>>>>>> add AscendAntiQuantV2
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::CopyInX(
    int64_t xN, int64_t xLen, int64_t xInOffset)
{
    if constexpr (IsSameType<T, int4b_t>::value) {
        xInOffset = xInOffset >> 1;
    }

<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> add AscendAntiQuantV2
    LocalTensor<xCopyDtype> xLocal = inQueueX_.AllocTensor<xCopyDtype>();
    DataCopyParams copyParams;
    DataCopyPadParams padParams = {false, 0, 0, 0};
    GetXInCopyParams(tilingData_, xN, xLen, tilingData_->dim2, copyParams);
<<<<<<< HEAD
=======
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    DataCopyExtParams copyParams;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    this->GetXInCopyParams(tilingData_, xN, xLen, tilingData_.dim2, copyParams);
>>>>>>> add AscendAntiQuantV2
=======
>>>>>>> add AscendAntiQuantV2
    DataCopyPad(xLocal, xGm_[xInOffset], copyParams, padParams);
    inQueueX_.EnQue(xLocal);
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::Compute(
    int64_t nRow, int64_t dataCount, LocalTensor<T1>& sLocal, LocalTensor<T2>& oLocal)
{
    LocalTensor<xCopyDtype> xLocal = inQueueX_.DeQue<xCopyDtype>();
    LocalTensor<U> outLocal = outQueueY_.AllocTensor<U>();

    __local_mem__ xCopyDtype* xLocalAddr = (__local_mem__ xCopyDtype*)xLocal.GetPhyAddr();
    __local_mem__ T1* scaleLocalAddr = (__local_mem__ T1*)sLocal.GetPhyAddr();
    __local_mem__ T2* offsetLocalAddr = (__local_mem__ T2*)oLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();

    uint16_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint16_t HalfVL = VL / 2;
    uint16_t vfLoopNum = (dataCount + VL - 1) / VL;

    uint32_t xLocalOffset = static_cast<uint32_t>(tilingData_->baseLen);

    // has offset
    __VEC_SCOPE__
    {
        // x: int4, int8, hifp8, fp8_e5m2, fp8_e4m3
<<<<<<< HEAD
<<<<<<< HEAD
        AscendC::MicroReg::RegTensor<xCopyDtype> vregX;
        AscendC::MicroReg::RegTensor<half> vregHalfX;
        AscendC::MicroReg::RegTensor<float> vregFloatX;
        // scales: fp32, bf16
        AscendC::MicroReg::RegTensor<T1> vregS;
        AscendC::MicroReg::RegTensor<float> vregFloatS;
        // offset: fp32, bf16
        AscendC::MicroReg::RegTensor<T2> vregO;
        AscendC::MicroReg::RegTensor<float> vregFloatO;
        // y: fp16, bf16
        AscendC::MicroReg::RegTensor<float> vregFloatY;
        AscendC::MicroReg::RegTensor<U> vregY;

        AscendC::MicroReg::RegTensor<float> vregTmp1;
        AscendC::MicroReg::MaskReg mask;

        mask = AscendC::MicroReg::CreateMask<float>();
        for (uint16_t j = 0; j < static_cast<uint16_t>(nRow); ++j) {
            uint32_t count = dataCount;
            for (uint16_t i = 0; i < vfLoopNum; i++) {
                mask = AscendC::MicroReg::UpdateMask<float>(count);
                // ld and cast for x
                if constexpr (IsSameType<T, hifloat8_t>::value) {
                    // hifp8
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
=======
        AscendC::MicroAPI::RegTensor<xCopyDtype> vregX;
        AscendC::MicroAPI::RegTensor<half> vregHalfX;
        AscendC::MicroAPI::RegTensor<float> vregFloatX;
=======
        AscendC::MicroReg::RegTensor<xCopyDtype> vregX;
        AscendC::MicroReg::RegTensor<half> vregHalfX;
        AscendC::MicroReg::RegTensor<float> vregFloatX;
>>>>>>> AscendC::MicroAPI::整改
        // scales: fp32, bf16
        AscendC::MicroReg::RegTensor<T1> vregS;
        AscendC::MicroReg::RegTensor<float> vregFloatS;
        // offset: fp32, bf16
        AscendC::MicroReg::RegTensor<T2> vregO;
        AscendC::MicroReg::RegTensor<float> vregFloatO;
        // y: fp16, bf16
        AscendC::MicroReg::RegTensor<float> vregFloatY;
        AscendC::MicroReg::RegTensor<U> vregY;

        AscendC::MicroReg::RegTensor<float> vregTmp1;
        AscendC::MicroReg::MaskReg mask;

        mask = AscendC::MicroReg::CreateMask<float>();
        for (uint16_t j = 0; j < static_cast<uint16_t>(nRow); ++j) {
            uint32_t count = dataCount;
            for (uint16_t i = 0; i < vfLoopNum; i++) {
                mask = AscendC::MicroReg::UpdateMask<float>(count);
                // ld and cast for x
                if constexpr (IsSameType<T, hifloat8_t>::value) {
                    // hifp8
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
<<<<<<< HEAD
                    AscendC::MicroAPI::Cast<
>>>>>>> add AscendAntiQuantV2
=======
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        float, T, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_HIFP8_TO_FP32>(
                        vregFloatX, vregX, mask);
                } else if constexpr (IsSameType<T, fp8_e5m2_t>::value) {
                    // fp8_e5m2
<<<<<<< HEAD
<<<<<<< HEAD
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
=======
                    AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroAPI::Cast<
>>>>>>> add AscendAntiQuantV2
=======
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        float, T, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_FP8E5M2_TO_FP32>(
                        vregFloatX, vregX, mask);
                } else if constexpr (IsSameType<T, fp8_e4m3fn_t>::value) {
                    // fp8_e4m3
<<<<<<< HEAD
<<<<<<< HEAD
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
=======
                    AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroAPI::Cast<
>>>>>>> add AscendAntiQuantV2
=======
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        float, T, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_FP8E4M3_TO_FP32>(
                        vregFloatX, vregX, mask);
                } else if constexpr (IsSameType<T, int8_t>::value) {
                    // int8
<<<<<<< HEAD
<<<<<<< HEAD
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
                        half, T, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_INT8_TO_HALF>(
                        vregHalfX, vregX, mask);
                    AscendC::MicroReg::Cast<
=======
                    AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK4_B8>(
=======
                    AscendC::MicroReg::DataCopy<T, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
>>>>>>> AscendC::MicroAPI::整改
                        vregX, xLocalAddr + i * VL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
                        half, T, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_INT8_TO_HALF>(
                        vregHalfX, vregX, mask);
<<<<<<< HEAD
                    AscendC::MicroAPI::Cast<
>>>>>>> add AscendAntiQuantV2
=======
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        float, half, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX, vregHalfX, mask);
                } else if constexpr (IsSameType<T, int4b_t>::value) {
                    // int4
<<<<<<< HEAD
<<<<<<< HEAD
                    AscendC::MicroReg::RegTensor<half> vregTmpX;
                    AscendC::MicroReg::RegTensor<uint16_t> vregTmpU16X;
                    AscendC::MicroReg::DataCopy<xCopyDtype, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
                        vregX, xLocalAddr + i * HalfVL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
                        half, int4x2_t, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_INT8_TO_HALF>(
                        (AscendC::MicroReg::RegTensor<half>&)vregTmpU16X,
                        (AscendC::MicroReg::RegTensor<int4x2_t>&)vregX, mask);
                    AscendC::MicroReg::UnPack((AscendC::MicroReg::RegTensor<uint32_t>&)vregTmpX, vregTmpU16X);
                    AscendC::MicroReg::Cast<
=======
                    AscendC::MicroAPI::RegTensor<half> vregTmpX;
                    AscendC::MicroAPI::RegTensor<uint16_t> vregTmpU16X;
                    AscendC::MicroAPI::DataCopy<xCopyDtype, AscendC::MicroAPI::LoadDist::DIST_UNPACK4_B8>(
=======
                    AscendC::MicroReg::RegTensor<half> vregTmpX;
                    AscendC::MicroReg::RegTensor<uint16_t> vregTmpU16X;
                    AscendC::MicroReg::DataCopy<xCopyDtype, AscendC::MicroReg::LoadDist::DIST_UNPACK4_B8>(
>>>>>>> AscendC::MicroAPI::整改
                        vregX, xLocalAddr + i * HalfVL + j * xLocalOffset);
                    AscendC::MicroReg::Cast<
                        half, int4x2_t, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_INT8_TO_HALF>(
<<<<<<< HEAD
                        (AscendC::MicroAPI::RegTensor<half>&)vregTmpU16X,
                        (AscendC::MicroAPI::RegTensor<int4x2_t>&)vregX, mask);
                    AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)vregTmpX, vregTmpU16X);
                    AscendC::MicroAPI::Cast<
>>>>>>> add AscendAntiQuantV2
=======
                        (AscendC::MicroReg::RegTensor<half>&)vregTmpU16X,
                        (AscendC::MicroReg::RegTensor<int4x2_t>&)vregX, mask);
                    AscendC::MicroReg::UnPack((AscendC::MicroReg::RegTensor<uint32_t>&)vregTmpX, vregTmpU16X);
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        float, half, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX, vregTmpX, mask);
                }

                // ld and cast for scale
                if constexpr (IsSameType<T1, float>::value) {
                    // fp32
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
                    AscendC::MicroReg::DataCopy<float, AscendC::MicroReg::LoadDist::DIST_BRC_B32>(
                        vregFloatS, scaleLocalAddr + j);
                } else if constexpr (IsSameType<T1, bfloat16_t>::value) {
                    // bf16
                    AscendC::MicroReg::DataCopy<T1, AscendC::MicroReg::LoadDist::DIST_BRC_B16>(vregS, scaleLocalAddr + j);
                    AscendC::MicroReg::Cast<
=======
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregFloatS, scaleLocalAddr + i * VL + j * xLocalOffset);
=======
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
=======
                    AscendC::MicroReg::DataCopy<float, AscendC::MicroReg::LoadDist::DIST_BRC_B32>(
>>>>>>> AscendC::MicroAPI::整改
                        vregFloatS, scaleLocalAddr + j);
>>>>>>> add AscendAntiQuantV2
                } else if constexpr (IsSameType<T1, bfloat16_t>::value) {
                    // bf16
<<<<<<< HEAD
                    AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_BRC_B16>(vregS, scaleLocalAddr + j);
                    AscendC::MicroAPI::Cast<
>>>>>>> add AscendAntiQuantV2
=======
                    AscendC::MicroReg::DataCopy<T1, AscendC::MicroReg::LoadDist::DIST_BRC_B16>(vregS, scaleLocalAddr + j);
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        float, T1, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatS, vregS, mask);
                }

                // ld and cast for offset
                if constexpr (IsSameType<T2, float>::value) {
                    // fp32
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
                    AscendC::MicroReg::DataCopy<float, AscendC::MicroReg::LoadDist::DIST_BRC_B32>(
                        vregFloatO, offsetLocalAddr + j);
                } else if constexpr (IsSameType<T2, bfloat16_t>::value) {
                    // bf16
                    AscendC::MicroReg::DataCopy<T2, AscendC::MicroReg::LoadDist::DIST_BRC_B16>(vregO, offsetLocalAddr + j);
                    AscendC::MicroReg::Cast<
=======
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        vregFloatO, offsetLocalAddr + i * VL + j * xLocalOffset);
=======
                    AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
=======
                    AscendC::MicroReg::DataCopy<float, AscendC::MicroReg::LoadDist::DIST_BRC_B32>(
>>>>>>> AscendC::MicroAPI::整改
                        vregFloatO, offsetLocalAddr + j);
>>>>>>> add AscendAntiQuantV2
                } else if constexpr (IsSameType<T2, bfloat16_t>::value) {
                    // bf16
<<<<<<< HEAD
                    AscendC::MicroAPI::DataCopy<T2, AscendC::MicroAPI::LoadDist::DIST_BRC_B16>(vregO, offsetLocalAddr + j);
                    AscendC::MicroAPI::Cast<
>>>>>>> add AscendAntiQuantV2
=======
                    AscendC::MicroReg::DataCopy<T2, AscendC::MicroReg::LoadDist::DIST_BRC_B16>(vregO, offsetLocalAddr + j);
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        float, T2, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatO, vregO, mask);
                }

                // compute
<<<<<<< HEAD
<<<<<<< HEAD
                AscendC::MicroReg::Add<float, AscendC::MicroReg::MaskMergeMode::ZEROING>(vregTmp1, vregFloatX, vregFloatO, mask);
                if constexpr (SqrtMode == TPL_SQRT_MODE) {
                    AscendC::MicroReg::Mul(vregFloatS, vregFloatS, vregFloatS, mask);
                }
                AscendC::MicroReg::Mul(vregFloatY, vregTmp1, vregFloatS, mask);
=======
                AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vregTmp1, vregFloatX, vregFloatO, mask);
=======
                AscendC::MicroReg::Add<float, AscendC::MicroReg::MaskMergeMode::ZEROING>(vregTmp1, vregFloatX, vregFloatO, mask);
>>>>>>> AscendC::MicroAPI::整改
                if constexpr (SqrtMode == TPL_SQRT_MODE) {
                    AscendC::MicroReg::Mul(vregFloatS, vregFloatS, vregFloatS, mask);
                }
<<<<<<< HEAD
                AscendC::MicroAPI::Mul(vregFloatY, vregTmp1, vregFloatS, mask);
>>>>>>> add AscendAntiQuantV2
=======
                AscendC::MicroReg::Mul(vregFloatY, vregTmp1, vregFloatS, mask);
>>>>>>> AscendC::MicroAPI::整改

                // cast and sd for y
                if constexpr (IsSameType<U, half>::value) {
                    // fp16
<<<<<<< HEAD
<<<<<<< HEAD
                    AscendC::MicroReg::Cast<
                        half, float, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_FP32_TO_HALF>(
                        vregY, vregFloatY, mask);
                    AscendC::MicroReg::DataCopy<U, AscendC::MicroReg::StoreDist::DIST_PACK_B32>(
                        outLocalAddr + i * VL + j * xLocalOffset, vregY, mask);
                } else if constexpr (IsSameType<U, bfloat16_t>::value) {
                    // bf16
                    AscendC::MicroReg::Cast<
                        U, float, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_FP32_TO_BF16>(
                        vregY, vregFloatY, mask);
                    AscendC::MicroReg::DataCopy<U, AscendC::MicroReg::StoreDist::DIST_PACK_B32>(
=======
                    AscendC::MicroAPI::Cast<
=======
                    AscendC::MicroReg::Cast<
>>>>>>> AscendC::MicroAPI::整改
                        half, float, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_FP32_TO_HALF>(
                        vregY, vregFloatY, mask);
                    AscendC::MicroReg::DataCopy<U, AscendC::MicroReg::StoreDist::DIST_PACK_B32>(
                        outLocalAddr + i * VL + j * xLocalOffset, vregY, mask);
                } else if constexpr (IsSameType<U, bfloat16_t>::value) {
                    // bf16
                    AscendC::MicroReg::Cast<
                        U, float, AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CAST_TRAIT_FP32_TO_BF16>(
                        vregY, vregFloatY, mask);
<<<<<<< HEAD
                    AscendC::MicroAPI::DataCopy<U, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
>>>>>>> add AscendAntiQuantV2
=======
                    AscendC::MicroReg::DataCopy<U, AscendC::MicroReg::StoreDist::DIST_PACK_B32>(
>>>>>>> AscendC::MicroAPI::整改
                        outLocalAddr + i * VL + j * xLocalOffset, vregY, mask);
                }
            }
        }
    }
    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> add AscendAntiQuantV2
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::GetOutCopyParams(
        const AscendAntiQuantV2TilingData* tilingData, int64_t yN, int64_t yLen, int64_t lastDimLen,
        DataCopyExtParams& copyParams)
{
    copyParams.blockCount = yN;
    copyParams.blockLen = yLen * sizeof(U);
    if (tilingData->baseLen > yLen) {
        copyParams.srcStride = (tilingData->baseLen - yLen) * sizeof(U) / this->BLOCK_SIZE;
    } else {
        copyParams.srcStride = 0;
    }
    if (lastDimLen > yLen) {
        copyParams.dstStride = (lastDimLen - yLen) * sizeof(U);
    } else {
        copyParams.dstStride = 0;
    }
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
<<<<<<< HEAD
=======
>>>>>>> add AscendAntiQuantV2
=======
>>>>>>> add AscendAntiQuantV2
__aicore__ inline void AscendAntiQuantV2PerHeadRegbase<T, T1, T2, U, SqrtMode>::CopyOutY(
    int64_t yN, int64_t yLen, int64_t yOutOffset)
{
    LocalTensor<U> outLocal = outQueueY_.DeQue<U>();
    DataCopyExtParams copyParams;
<<<<<<< HEAD
<<<<<<< HEAD
    GetOutCopyParams(tilingData_, yN, yLen, tilingData_->dim2, copyParams);
=======
    this->GetOutCopyParams(tilingData_->dim1, tilingData_->baseLen, yN, yLen, copyParams);
>>>>>>> add AscendAntiQuantV2
=======
    GetOutCopyParams(tilingData_, yN, yLen, tilingData_->dim2, copyParams);
>>>>>>> add AscendAntiQuantV2
    DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    outQueueY_.FreeTensor(outLocal);
}
} // namespace AscendAntiQuantV2
<<<<<<< HEAD
<<<<<<< HEAD
#endif //ASCEND_ANTI_QUANT_V2_PER_HEAD_REGBASE_H
=======
#endif //ASCEND_ANTI_QUANT_V2_PER_HEAD_REGBASE_H
>>>>>>> add AscendAntiQuantV2
=======
#endif //ASCEND_ANTI_QUANT_V2_PER_HEAD_REGBASE_H
>>>>>>> add AscendAntiQuantV2
