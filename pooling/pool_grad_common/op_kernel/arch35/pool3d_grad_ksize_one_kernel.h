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
 * \file pool3d_grad_ksize_one_kernel.h
 * \brief MaxPool3DGrad ksize=1 (kD=kH=kW=1) 专用 kernel (NCDHW)。
 *        - stride==1: 纯恒等拷贝 (grad -> y)。
 *        - stride>1 : 零填充 + 确定性 strided scatter (y[d*sD,h*sH,w*sW]=grad[d,h,w])。
 *        无需 orig_x / orig_y / argmax buffer, 无累加 (kernel=1 无重叠)。
 */

#ifndef POOL3D_GRAD_KSIZE_ONE_KERNEL_H_
#define POOL3D_GRAD_KSIZE_ONE_KERNEL_H_

#include "kernel_operator.h"
#include "pool3d_grad_struct_common.h"

namespace Pool3DGradKsizeOneNameSpace {
using namespace AscendC;
using namespace Pool3DGradNameSpace;

constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
class Pool3DGradKsizeOne {
public:
    __aicore__ inline Pool3DGradKsizeOne(TPipe& pipe, const MaxPool3DGradKsizeOneTilingData& tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInIdentity(int64_t gmOffset, uint32_t elems);
    __aicore__ inline void CopyIdentity(uint32_t elems);
    __aicore__ inline void CopyOutIdentity(int64_t gmOffset, uint32_t elems);

    __aicore__ inline void CopyInGradRow(int64_t gmOffset);
    __aicore__ inline void ScatterGradToYRow(int64_t yGmOffset);
    __aicore__ inline void ProcessIdentity();
    __aicore__ inline void ProcessStrided();

    TPipe& pipe_;
    const MaxPool3DGradKsizeOneTilingData& tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::Init(GM_ADDR grads, GM_ADDR y)
{
    gradGm_.SetGlobalBuffer((__gm__ T*)grads);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    if (tilingData_.isIdentity) {
        uint32_t bufSize = static_cast<uint32_t>(tilingData_.ubBufferSize * sizeof(T));
        pipe_.InitBuffer(inQue_, BUFFER_NUM, bufSize);
        pipe_.InitBuffer(outQue_, BUFFER_NUM, bufSize);
    } else {
        pipe_.InitBuffer(inQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.gradRowBufElems * sizeof(T)));
        pipe_.InitBuffer(outQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.outRowBufElems * sizeof(T)));
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::Process()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNum) {
        return;
    }
    if (tilingData_.isIdentity) {
        ProcessIdentity();
    } else {
        ProcessStrided();
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyInIdentity(int64_t gmOffset, uint32_t elems)
{
    LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = elems * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(gradLocal, gradGm_[gmOffset], extParams, padParams);
    inQue_.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyIdentity(uint32_t elems)
{
    LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
    LocalTensor<T> gradLocal = inQue_.DeQue<T>();
    AscendC::Copy(yLocal, gradLocal, elems);
    inQue_.FreeTensor(gradLocal);
    outQue_.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyOutIdentity(int64_t gmOffset, uint32_t elems)
{
    LocalTensor<T> yLocal = outQue_.DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = elems * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPad(yGm_[gmOffset], yLocal, extParams);
    outQue_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ProcessIdentity()
{
    int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    int64_t startElem = 0;
    int64_t endElem = 0;
    if (coreId < tilingData_.tailCoreElements) {
        startElem = coreId * (tilingData_.elementsPerCore + 1);
        endElem = startElem + tilingData_.elementsPerCore + 1;
    } else {
        startElem = coreId * tilingData_.elementsPerCore + tilingData_.tailCoreElements;
        endElem = startElem + tilingData_.elementsPerCore;
    }

    int64_t ubCapacity = tilingData_.ubBufferSize;
    for (int64_t offset = startElem; offset < endElem; offset += ubCapacity) {
        uint32_t elems = static_cast<uint32_t>((offset + ubCapacity > endElem) ? (endElem - offset) : ubCapacity);
        CopyInIdentity(offset, elems);
        CopyIdentity(elems);
        CopyOutIdentity(offset, elems);
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyInGradRow(int64_t gmOffset)
{
    LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = tilingData_.wOut * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(gradLocal, gradGm_[gmOffset], extParams, padParams);
    inQue_.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterGradToYRow(int64_t yGmOffset)
{
    LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
    Duplicate(yLocal, T(0), static_cast<uint32_t>(tilingData_.outRowBufElems));
    LocalTensor<T> gradLocal = inQue_.DeQue<T>();

    // 确定性 scatter: y[w*sW] = grad[w]。kernel=1 无重叠, 覆盖写安全。
    for (int64_t w = 0; w < tilingData_.wOut; ++w) {
        yLocal.SetValue(w * tilingData_.sW, gradLocal.GetValue(w));
    }
    inQue_.FreeTensor(gradLocal);
    outQue_.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ProcessStrided()
{
    int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    int64_t startTask = 0;
    int64_t endTask = 0;
    if (coreId < tilingData_.rowTaskTail) {
        startTask = coreId * (tilingData_.rowTaskPerCore + 1);
        endTask = startTask + tilingData_.rowTaskPerCore + 1;
    } else {
        startTask = coreId * tilingData_.rowTaskPerCore + tilingData_.rowTaskTail;
        endTask = startTask + tilingData_.rowTaskPerCore;
    }

    int64_t dhwOut = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    int64_t hwOut = tilingData_.hOut * tilingData_.wOut;
    int64_t hwIn = tilingData_.hIn * tilingData_.wIn;
    int64_t dhOut = tilingData_.dOut * tilingData_.hOut;

    for (int64_t task = startTask; task < endTask; ++task) {
        int64_t nc = task / dhOut;
        int64_t rem = task - nc * dhOut;
        int64_t dOutIdx = rem / tilingData_.hOut;
        int64_t hOutIdx = rem - dOutIdx * tilingData_.hOut;

        int64_t gradOff = nc * dhwOut + dOutIdx * hwOut + hOutIdx * tilingData_.wOut;
        int64_t yOff = nc * tilingData_.dIn * hwIn + (dOutIdx * tilingData_.sD) * hwIn +
                       (hOutIdx * tilingData_.sH) * tilingData_.wIn;

        CopyInGradRow(gradOff);
        ScatterGradToYRow(yOff);

        LocalTensor<T> yOut = outQue_.DeQue<T>();
        DataCopyExtParams outParams;
        outParams.blockCount = 1;
        outParams.blockLen = tilingData_.wIn * sizeof(T);
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        outParams.rsv = 0;
        DataCopyPad(yGm_[yOff], yOut, outParams);
        outQue_.FreeTensor(yOut);
    }
}

} // namespace Pool3DGradKsizeOneNameSpace

#endif // POOL3D_GRAD_KSIZE_ONE_KERNEL_H_
