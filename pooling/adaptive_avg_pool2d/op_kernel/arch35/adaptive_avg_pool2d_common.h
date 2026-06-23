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
 * \file adaptive_avg_pool2d_common.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL2D_COMMON_H_
#define ADAPTIVE_AVG_POOL2D_COMMON_H_

#include "kernel_operator.h"
#include "adaptive_avg_pool2d_struct.h"

namespace AdaptiveAvgPool2d {
using namespace AscendC;
using namespace AdaptiveAvgPool2dOp;

using AdaptiveAvgPool2dTilingData = AdaptiveAvgPool2dNhwcTilingData;

struct PoolShape {
    int64_t h;
    int64_t w;
    int64_t nstride;
    int64_t hstride;
    int64_t wstride;

    __aicore__ inline PoolShape()
    {}

    __aicore__ inline PoolShape(int64_t h, int64_t w)
        : h(h), w(w), nstride(h * w), hstride(w), wstride(1)
    {}
};

struct Index {
    int64_t hstart;
    int64_t hend;
    int64_t wstart;
    int64_t wend;

    __aicore__ inline Index()
    {}

    __aicore__ inline Index(int64_t hstart, int64_t hend, int64_t wstart, int64_t wend)
        : hstart(hstart), hend(hend), wstart(wstart), wend(wend)
    {}
};

struct IndexBuffer {
    TBuf<TPosition::VECCALC> startHIndexBuf;
    TBuf<TPosition::VECCALC> endHIndexBuf;
    TBuf<TPosition::VECCALC> startWIndexBuf;
    TBuf<TPosition::VECCALC> endWIndexBuf;

    __aicore__ inline IndexBuffer()
    {}
};

__aicore__ inline int64_t StartIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return (idx * isize) / osize;
}

__aicore__ inline int64_t EndIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return 1 + ((idx + 1) * isize - 1) / osize;
}

__aicore__ inline void OutputOffsetToInputIndex(
    int64_t offset, const PoolShape& outputShape, const PoolShape& inputShape, Index& index)
{
    int64_t oh = offset % outputShape.nstride / outputShape.hstride;
    int64_t ow = offset % outputShape.hstride / outputShape.wstride;

    index.hstart = StartIndex(oh, outputShape.h, inputShape.h);
    index.hend = EndIndex(oh, outputShape.h, inputShape.h);
    index.wstart = StartIndex(ow, outputShape.w, inputShape.w);
    index.wend = EndIndex(ow, outputShape.w, inputShape.w);
}

__aicore__ inline void CalculateIndex(
    IndexBuffer& indexBuf, PoolShape& inputShape, PoolShape& outputShape, int64_t offset, int64_t len)
{
    LocalTensor<int64_t> startHIndexLocal = indexBuf.startHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endHIndexLocal = indexBuf.endHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> startWIndexLocal = indexBuf.startWIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endWIndexLocal = indexBuf.endWIndexBuf.Get<int64_t>();

    Index index;
    for (int64_t i = offset, j = 0; i < offset + len; ++i, ++j) {
        OutputOffsetToInputIndex(i, outputShape, inputShape, index);
        startHIndexLocal.SetValue(j, index.hstart);
        endHIndexLocal.SetValue(j, index.hend);
        startWIndexLocal.SetValue(j, index.wstart);
        endWIndexLocal.SetValue(j, index.wend);
    }
}

__aicore__ inline void GetIndexFromBuffer(IndexBuffer& indexBuf, int64_t start, int64_t end, Index& index)
{
    LocalTensor<int64_t> startHIndexLocal = indexBuf.startHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endHIndexLocal = indexBuf.endHIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> startWIndexLocal = indexBuf.startWIndexBuf.Get<int64_t>();
    LocalTensor<int64_t> endWIndexLocal = indexBuf.endWIndexBuf.Get<int64_t>();

    index.hstart = startHIndexLocal.GetValue(start);
    index.hend = endHIndexLocal.GetValue(end);
    index.wstart = startWIndexLocal.GetValue(start);
    index.wend = endWIndexLocal.GetValue(end);
}

__aicore__ inline void SToMTE2Sync()
{
    event_t eventIDSToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
    SetFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
    WaitFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
}

__aicore__ inline void MTE2ToSSync()
{
    event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
}

__aicore__ inline void SToMTE3Sync()
{
    event_t eventIDSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
    WaitFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
}

__aicore__ inline void MTE3ToSSync()
{
    event_t eventIDMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
}

__aicore__ inline void SToVSync()
{
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

__aicore__ inline void MTE3ToVSync()
{
    event_t eventIDMTE3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
}

} // namespace AdaptiveAvgPool2d

#endif // ADAPTIVE_AVG_POOL2D_COMMON_H_