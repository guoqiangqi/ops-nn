/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GLU_GRAD_SINGLE_SHAPE_H
#define GLU_GRAD_SINGLE_SHAPE_H

#include "kernel_operator.h"
#include "glu_grad_common.h"

#ifdef __CCE_AICORE__
#include "op_kernel/platform_util.h"
#endif

namespace GluGrad {
using namespace Common;
using namespace Ops::Base;
using namespace AscendC;

template <typename T>
class GluGradSingleShape {
public:
    __aicore__ inline GluGradSingleShape(){};
    __aicore__ inline void Init(
        GM_ADDR gradOut, GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const GluGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(const int64_t& index, const int64_t& blockCount);
    __aicore__ inline void ComputeGluGrad(const int64_t& count);
    __aicore__ inline void CopyOut(const int64_t& index, const int64_t& count, const int64_t& group);
    __aicore__ inline void ProcessPerCore();
    __aicore__ inline void ProcessLastCore();

private:
    GlobalTensor<T> gradOutGm;
    GlobalTensor<T> selfGm;
    GlobalTensor<T> outGm;
    int32_t blockIdx = 0;
    int64_t gmSelfOffset = 0;
    int64_t gmGradOffset = 0;
    int64_t gmOutOffset = 0;
    int64_t self_stride = 0;
    int64_t grad_stride = 0;
    int64_t group_ub_num = 0;
    int64_t nlast_tail_ub_num = 0;
    int64_t last_tail_ub_num = 0;

    int64_t splitSize = 0;
    int64_t blockSize = 0;
    int64_t group = 0;
    int64_t realCoreNum = 0;
    int64_t nLastTailGroup = 0;
    int64_t lastTailGroup = 0;
    int64_t loopNum = 0;
    int64_t tailLoopNum = 0;
    int32_t bufLenPerBuf = 0;
    int32_t selfBufLen = 0;
    int32_t offsetBufLen = 0;

    bool isLastCore;

    TPipe pipe;
    TBuf<> selfBuf;
    TBuf<> offsetBuf;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueA;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueB;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGrad;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueA;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueB;
};

template <typename T>
__aicore__ inline void GluGradSingleShape<T>::Init(
    GM_ADDR gradOut, GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const GluGradTilingData* tilingData)
{
    blockIdx = GetBlockIdx();

    splitSize = tilingData->splitSize;
    blockSize = tilingData->blockSize;
    group = tilingData->group;
    realCoreNum = tilingData->realCoreNum;
    nLastTailGroup = tilingData->nLastTailGroup;
    lastTailGroup = tilingData->lastTailGroup;
    loopNum = tilingData->loopNum;
    tailLoopNum = tilingData->tailLoopNum;

    SetGlobalBuffers(gradOutGm, selfGm, outGm, gradOut, self, out);

    gmSelfOffset = blockIdx * tilingData->numPerCore * splitSize * 2;
    gmGradOffset = blockIdx * tilingData->numPerCore * splitSize;
    gmOutOffset = blockIdx * tilingData->numPerCore * splitSize * 2;

    self_stride = group * splitSize * 2;
    grad_stride = group * splitSize;

    group_ub_num = group * splitSize;
    nlast_tail_ub_num = nLastTailGroup * splitSize;
    last_tail_ub_num = lastTailGroup * splitSize;

    int64_t maxElements = group_ub_num;
    if (nlast_tail_ub_num > maxElements) {
        maxElements = nlast_tail_ub_num;
    }
    if (last_tail_ub_num > maxElements) {
        maxElements = last_tail_ub_num;
    }

    bufLenPerBuf = static_cast<int32_t>(maxElements * sizeof(T));
    int64_t alignElements = (maxElements + blockSize - 1) / blockSize * blockSize;
    selfBufLen = static_cast<int32_t>(2 * alignElements * sizeof(T));
    offsetBufLen = static_cast<int32_t>(alignElements * sizeof(uint32_t));

    isLastCore = (this->blockIdx == realCoreNum - 1) && (tailLoopNum != 0 || lastTailGroup != 0);

    pipe.InitBuffer(selfBuf, selfBufLen);
    pipe.InitBuffer(offsetBuf, offsetBufLen);
    pipe.InitBuffer(inQueueA, BUFFER_NUM, bufLenPerBuf);
    pipe.InitBuffer(inQueueB, BUFFER_NUM, bufLenPerBuf);
    pipe.InitBuffer(inQueueGrad, BUFFER_NUM, bufLenPerBuf);
    pipe.InitBuffer(outQueueA, BUFFER_NUM, bufLenPerBuf);
    pipe.InitBuffer(outQueueB, BUFFER_NUM, bufLenPerBuf);
}

template <typename T>
__aicore__ inline void GluGradSingleShape<T>::Process()
{
    if (this->blockIdx >= this->realCoreNum) {
        return;
    }

    if (!this->isLastCore) {
        ProcessPerCore();
    } else {
        ProcessLastCore();
    }
}

template <typename T>
__aicore__ inline void GluGradSingleShape<T>::ProcessPerCore()
{
    for (int64_t i = 0; i < this->loopNum; i++) {
        CopyIn(i, this->group);
        ComputeGluGrad(this->group_ub_num);
        CopyOut(i, this->group_ub_num, this->group);
    }

    if (this->nLastTailGroup > 0) {
        CopyIn(this->loopNum, this->nLastTailGroup);
        ComputeGluGrad(this->nlast_tail_ub_num);
        CopyOut(this->loopNum, this->nlast_tail_ub_num, this->nLastTailGroup);
    }
}

template <typename T>
__aicore__ inline void GluGradSingleShape<T>::ProcessLastCore()
{
    for (int64_t i = 0; i < this->tailLoopNum; i++) {
        CopyIn(i, this->group);
        ComputeGluGrad(this->group_ub_num);
        CopyOut(i, this->group_ub_num, this->group);
    }
    if (this->lastTailGroup > 0) {
        CopyIn(this->tailLoopNum, this->lastTailGroup);
        ComputeGluGrad(this->last_tail_ub_num);
        CopyOut(this->tailLoopNum, this->last_tail_ub_num, this->lastTailGroup);
    }
}

template <typename T>
__aicore__ inline void GluGradSingleShape<T>::CopyIn(const int64_t& index, const int64_t& blockCount)
{
    LocalTensor<T> ubSelfInterleaved = selfBuf.Get<T>();
    LocalTensor<T> ubA = inQueueA.AllocTensor<T>();
    LocalTensor<T> ubB = inQueueB.AllocTensor<T>();
    LocalTensor<T> ubGrad = inQueueGrad.AllocTensor<T>();

    int64_t self_base = gmSelfOffset + index * self_stride;
    int64_t grad_base = gmGradOffset + index * grad_stride;

    DataCopyExtParams selfParams{1, static_cast<uint32_t>(2 * blockCount * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> selfPadParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(ubSelfInterleaved, selfGm[self_base], selfParams, selfPadParams);

    DataCopyExtParams gradParams{1, static_cast<uint32_t>(blockCount * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> gradPadParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(ubGrad, gradOutGm[grad_base], gradParams, gradPadParams);

    LocalTensor<int32_t> offsetLocalInt = offsetBuf.Get<int32_t>();
    CreateVecIndex(offsetLocalInt, (int32_t)0, static_cast<uint32_t>(blockCount));
    Muls(offsetLocalInt, offsetLocalInt, (int32_t)2, static_cast<uint32_t>(blockCount));

    LocalTensor<uint32_t> offsetLocal = offsetBuf.Get<uint32_t>();
    Gather(ubA, ubSelfInterleaved, offsetLocal, 0, static_cast<uint32_t>(blockCount));

    LocalTensor<int32_t> offsetLocalIntB = offsetBuf.Get<int32_t>();
    Adds(offsetLocalIntB, offsetLocalInt, (int32_t)1, static_cast<uint32_t>(blockCount));

    offsetLocal = offsetBuf.Get<uint32_t>();
    Gather(ubB, ubSelfInterleaved, offsetLocal, 0, static_cast<uint32_t>(blockCount));

    inQueueA.EnQue(ubA);
    inQueueB.EnQue(ubB);
    inQueueGrad.EnQue(ubGrad);
}

template <typename T>
__aicore__ inline void GluGradSingleShape<T>::ComputeGluGrad(const int64_t& count)
{
    LocalTensor<T> aLocal = inQueueA.DeQue<T>();
    LocalTensor<T> bLocal = inQueueB.DeQue<T>();
    LocalTensor<T> gradLocal = inQueueGrad.DeQue<T>();
    LocalTensor<T> outALocal = outQueueA.AllocTensor<T>();
    LocalTensor<T> outBLocal = outQueueB.AllocTensor<T>();

#ifdef __CCE_AICORE__
    __local_mem__ T* aLocalPtr = (__local_mem__ T*)aLocal.GetPhyAddr();
    __local_mem__ T* bLocalPtr = (__local_mem__ T*)bLocal.GetPhyAddr();
    __local_mem__ T* gradLocalPtr = (__local_mem__ T*)gradLocal.GetPhyAddr();
    __local_mem__ T* outALocalPtr = (__local_mem__ T*)outALocal.GetPhyAddr();
    __local_mem__ T* outBLocalPtr = (__local_mem__ T*)outBLocal.GetPhyAddr();

    ComputeGluGradImpl<T>(aLocalPtr, bLocalPtr, gradLocalPtr, outALocalPtr, outBLocalPtr, count);
#endif

    inQueueA.FreeTensor(aLocal);
    inQueueB.FreeTensor(bLocal);
    inQueueGrad.FreeTensor(gradLocal);
    outQueueA.EnQue(outALocal);
    outQueueB.EnQue(outBLocal);
}

template <typename T>
__aicore__ inline void GluGradSingleShape<T>::CopyOut(
    const int64_t& index, const int64_t& count, const int64_t& group)
{
    LocalTensor<T> outALocal = outQueueA.DeQue<T>();
    LocalTensor<T> outBLocal = outQueueB.DeQue<T>();

    DataCopyExtParams intriParams;
    intriParams.blockCount = static_cast<uint16_t>(count);
    intriParams.blockLen = sizeof(T);
    intriParams.srcStride = 0;
    intriParams.dstStride = sizeof(T);
    intriParams.rsv = 0;

    int64_t out_base = gmOutOffset + index * self_stride;
    DataCopyPad(outGm[out_base], outALocal, intriParams);
    DataCopyPad(outGm[out_base + 1], outBLocal, intriParams);

    outQueueA.FreeTensor(outALocal);
    outQueueB.FreeTensor(outBLocal);
}

} // namespace GluGrad
#endif // GLU_GRAD_SINGLE_SHAPE_H
