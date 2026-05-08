/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file clip_by_norm_no_div_sum.h
 * \brief ClipByNormNoDivSum kernel class (arch22 / arch35).
 *
 * Implements the TensorFlow fusion op
 *   y = max( where(x > g0, sqrt(where(x > g0, x, s1)), x), m1 )
 *
 * Ported from the standalone MindStudio project (10/10 PASS, geomean speedup
 * 1.08x over the DSL reference). Sqrt is always run in fp32 to avoid the
 * ~0.1% relative error documented in the DSL pitfalls.
 *
 * UB budget (192 KB on ascend910b, 256 KB on ascend950):
 *   fp16: 5 x TQue<half>(10N) + 7 x TBuf<float>(28N) + selMask ~= 38N + eps
 *         = 152 KB at N=4096  (safe on both platforms)
 *   fp32: 5 x TQue<float>(20N) + 2 x TBuf<float>(8N)  + selMask ~= 28N + eps
 *         = 112 KB at N=4096
 *
 * Tail block: Compare / Select require element counts aligned to
 * 256 / sizeof(T). CopyIn Duplicate(0)s the padding region for every input
 * before DataCopyPad, so the padded lanes are safe for the sqrt path
 * (0 > 0 is false -> mask bit 0 -> select picks the identity branch).
 * CopyOut only writes `cnt` real elements back to GM (DataCopyPad honours
 * the exact byte length).
 */
#ifndef __CLIP_BY_NORM_NO_DIV_SUM_H__
#define __CLIP_BY_NORM_NO_DIV_SUM_H__

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_norm_no_div_sum_tiling_data.h"
#include "clip_by_norm_no_div_sum_tiling_key.h"

namespace NsClipByNormNoDivSum {
using namespace AscendC;

template <typename T>
class KernelClipByNormNoDivSum {
public:
    __aicore__ inline KernelClipByNormNoDivSum() {}

    __aicore__ inline void Init(GM_ADDR x,
                                GM_ADDR greaterZeros,
                                GM_ADDR selectOnes,
                                GM_ADDR maximumOnes,
                                GM_ADDR y,
                                const ClipByNormNoDivSumTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t cnt);
    __aicore__ inline void Compute(uint32_t idx, uint32_t cnt);
    __aicore__ inline void CopyOut(uint32_t idx, uint32_t cnt);

private:
    TPipe pipe;

    TQue<TPosition::VECIN, 1>  xQueue;
    TQue<TPosition::VECIN, 1>  g0Queue;
    TQue<TPosition::VECIN, 1>  s1Queue;
    TQue<TPosition::VECIN, 1>  m1Queue;
    TQue<TPosition::VECOUT, 1> yQueue;

    // Shared fp32 scratch (both dtype paths).
    TBuf<TPosition::VECCALC> tmp1FBuf;
    TBuf<TPosition::VECCALC> sqrtFBuf;
    // Compare / Select mask (uint8, 1 bit per element, 32B aligned).
    TBuf<TPosition::VECCALC> selMaskBuf;
    // fp16-only upcast staging (gated via `if constexpr`).
    TBuf<TPosition::VECCALC> xFBuf;
    TBuf<TPosition::VECCALC> g0FBuf;
    TBuf<TPosition::VECCALC> s1FBuf;
    TBuf<TPosition::VECCALC> m1FBuf;
    TBuf<TPosition::VECCALC> yFBuf;

    GlobalTensor<T> xGm;
    GlobalTensor<T> g0Gm;
    GlobalTensor<T> s1Gm;
    GlobalTensor<T> m1Gm;
    GlobalTensor<T> yGm;

    // Tiling parameters (explicitly initialised).
    uint32_t basePerCore = 0;
    uint32_t pivot       = 0;
    uint32_t tileSize    = 0;
    uint32_t myCount     = 0;
    uint32_t myStart     = 0;
    uint32_t numTiles    = 0;
};

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void KernelClipByNormNoDivSum<T>::Init(
    GM_ADDR x, GM_ADDR greaterZeros, GM_ADDR selectOnes, GM_ADDR maximumOnes,
    GM_ADDR y, const ClipByNormNoDivSumTilingData* tilingData)
{
    this->basePerCore = tilingData->basePerCore;
    this->pivot       = tilingData->pivot;
    this->tileSize    = tilingData->tileSize;

    uint32_t blockId = GetBlockIdx();
    this->myCount = this->basePerCore + (blockId < this->pivot ? 1U : 0U);
    this->myStart = blockId * this->basePerCore
                  + (blockId < this->pivot ? blockId : this->pivot);

    xGm.SetGlobalBuffer((__gm__ T*)x             + this->myStart, this->myCount);
    g0Gm.SetGlobalBuffer((__gm__ T*)greaterZeros + this->myStart, this->myCount);
    s1Gm.SetGlobalBuffer((__gm__ T*)selectOnes   + this->myStart, this->myCount);
    m1Gm.SetGlobalBuffer((__gm__ T*)maximumOnes  + this->myStart, this->myCount);
    yGm.SetGlobalBuffer((__gm__ T*)y             + this->myStart, this->myCount);

    this->numTiles = (this->myCount + this->tileSize - 1U) / this->tileSize;

    // I/O queues sized in T.
    uint32_t qBytes = this->tileSize * sizeof(T);
    pipe.InitBuffer(xQueue,  1, qBytes);
    pipe.InitBuffer(g0Queue, 1, qBytes);
    pipe.InitBuffer(s1Queue, 1, qBytes);
    pipe.InitBuffer(m1Queue, 1, qBytes);
    pipe.InitBuffer(yQueue,  1, qBytes);

    // Aligned byte count for fp32 scratch (32B DMA alignment).
    uint32_t castAligned = ((this->tileSize + 15U) / 16U) * 16U * sizeof(float);
    uint32_t padAligned  = ((this->tileSize * sizeof(float) + 31U) / 32U) * 32U;
    uint32_t fBytes      = (castAligned > padAligned) ? castAligned : padAligned;
    pipe.InitBuffer(tmp1FBuf, fBytes);
    pipe.InitBuffer(sqrtFBuf, fBytes);

    if constexpr (!std::is_same_v<T, float>) {
        // fp16 path: materialise 5 extra fp32 staging TBufs so
        // Compare / Select / Sqrt / Max all run in fp32. The fp32 path
        // reuses the I/O tensors directly, keeping UB under the 192 KB
        // budget on ascend910b.
        pipe.InitBuffer(xFBuf,  fBytes);
        pipe.InitBuffer(g0FBuf, fBytes);
        pipe.InitBuffer(s1FBuf, fBytes);
        pipe.InitBuffer(m1FBuf, fBytes);
        pipe.InitBuffer(yFBuf,  fBytes);
    }

    uint32_t maskBytes = (((this->tileSize / 8U) + 31U) / 32U) * 32U;
    if (maskBytes < 32U) {
        maskBytes = 32U;
    }
    pipe.InitBuffer(selMaskBuf, maskBytes);
}

// ---------------------------------------------------------------------------
// Process
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void KernelClipByNormNoDivSum<T>::Process()
{
    for (uint32_t i = 0; i < this->numTiles; ++i) {
        uint32_t tileOffset = i * this->tileSize;
        if (tileOffset >= this->myCount) {
            break;
        }
        uint32_t cnt = (tileOffset + this->tileSize <= this->myCount)
                     ? this->tileSize
                     : (this->myCount - tileOffset);
        CopyIn(i, cnt);
        Compute(i, cnt);
        CopyOut(i, cnt);
    }
}

// ---------------------------------------------------------------------------
// CopyIn -- pre-fills the 256B-aligned padding region with 0 (V pipe) so
//           Compute's Compare / Sqrt on padded lanes never reads garbage.
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void KernelClipByNormNoDivSum<T>::CopyIn(uint32_t idx, uint32_t cnt)
{
    uint32_t off = idx * this->tileSize;

    LocalTensor<T> xLocal  = xQueue.AllocTensor<T>();
    LocalTensor<T> g0Local = g0Queue.AllocTensor<T>();
    LocalTensor<T> s1Local = s1Queue.AllocTensor<T>();
    LocalTensor<T> m1Local = m1Queue.AllocTensor<T>();

    // Compare / Select require element counts aligned to 256 / sizeof(T):
    //   fp32 -> 64 elems, fp16 -> 128 elems.
    constexpr uint32_t kAlignBytes = 256U;
    constexpr uint32_t kAlignElems = kAlignBytes / sizeof(T);
    uint32_t cntAligned = ((cnt + kAlignElems - 1U) / kAlignElems) * kAlignElems;

    if (cntAligned > cnt) {
        Duplicate(xLocal,  static_cast<T>(0), cntAligned);
        Duplicate(g0Local, static_cast<T>(0), cntAligned);
        Duplicate(s1Local, static_cast<T>(0), cntAligned);
        Duplicate(m1Local, static_cast<T>(0), cntAligned);
        PipeBarrier<PIPE_V>();
        event_t evt = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(evt);
        WaitFlag<HardEvent::V_MTE2>(evt);
    }

    uint32_t blockLen = static_cast<uint32_t>(cnt) * sizeof(T);
    DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal,  xGm[off],  copyParams, padParams);
    DataCopyPad(g0Local, g0Gm[off], copyParams, padParams);
    DataCopyPad(s1Local, s1Gm[off], copyParams, padParams);
    DataCopyPad(m1Local, m1Gm[off], copyParams, padParams);

    xQueue.EnQue(xLocal);
    g0Queue.EnQue(g0Local);
    s1Queue.EnQue(s1Local);
    m1Queue.EnQue(m1Local);
}

// ---------------------------------------------------------------------------
// Compute
//   selMask = (x > g0)
//   tmp1    = where(selMask, x,    s1)
//   sqrtF   = sqrt(tmp1)
//   tmp1    = where(selMask, sqrtF, x)
//   y       = max(tmp1, m1)
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void KernelClipByNormNoDivSum<T>::Compute(uint32_t idx, uint32_t cnt)
{
    (void)idx;

    LocalTensor<T> xLocal  = xQueue.DeQue<T>();
    LocalTensor<T> g0Local = g0Queue.DeQue<T>();
    LocalTensor<T> s1Local = s1Queue.DeQue<T>();
    LocalTensor<T> m1Local = m1Queue.DeQue<T>();
    LocalTensor<T> yLocal  = yQueue.AllocTensor<T>();

    LocalTensor<float>   tmp1F   = tmp1FBuf.Get<float>();
    LocalTensor<float>   sqrtF   = sqrtFBuf.Get<float>();
    LocalTensor<uint8_t> selMask = selMaskBuf.Get<uint8_t>();

    constexpr uint32_t kAlignBytes = 256U;
    constexpr uint32_t kAlignElems = kAlignBytes / sizeof(T);
    uint32_t cntAligned = ((cnt + kAlignElems - 1U) / kAlignElems) * kAlignElems;

    if constexpr (std::is_same_v<T, half>) {
        // fp16 path: upcast -> algorithm in fp32 -> downcast.
        LocalTensor<float> xF  = xFBuf.Get<float>();
        LocalTensor<float> g0F = g0FBuf.Get<float>();
        LocalTensor<float> s1F = s1FBuf.Get<float>();
        LocalTensor<float> m1F = m1FBuf.Get<float>();
        LocalTensor<float> yF  = yFBuf.Get<float>();

        // fp16 -> fp32 widening: CAST_NONE is correct (no rounding needed).
        Cast(xF,  xLocal,  RoundMode::CAST_NONE, cntAligned);
        Cast(g0F, g0Local, RoundMode::CAST_NONE, cntAligned);
        Cast(s1F, s1Local, RoundMode::CAST_NONE, cntAligned);
        Cast(m1F, m1Local, RoundMode::CAST_NONE, cntAligned);

        Compare(selMask, xF, g0F, CMPMODE::GT, cntAligned);
        Select(tmp1F, selMask, xF, s1F, SELMODE::VSEL_TENSOR_TENSOR_MODE, cntAligned);
        Sqrt(sqrtF, tmp1F, cntAligned);
        Select(tmp1F, selMask, sqrtF, xF, SELMODE::VSEL_TENSOR_TENSOR_MODE, cntAligned);
        Max(yF, tmp1F, m1F, cntAligned);

        // fp32 -> fp16 narrowing: CAST_NONE matches vconv_f322f16 on dav_c220.
        Cast(yLocal, yF, RoundMode::CAST_NONE, cntAligned);
    } else {
        // fp32 path: operate directly on I/O tensors.
        Compare(selMask, xLocal, g0Local, CMPMODE::GT, cntAligned);
        Select(tmp1F, selMask, xLocal, s1Local,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, cntAligned);
        Sqrt(sqrtF, tmp1F, cntAligned);
        Select(tmp1F, selMask, sqrtF, xLocal,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, cntAligned);
        Max(yLocal, tmp1F, m1Local, cntAligned);
    }

    yQueue.EnQue(yLocal);
    xQueue.FreeTensor(xLocal);
    g0Queue.FreeTensor(g0Local);
    s1Queue.FreeTensor(s1Local);
    m1Queue.FreeTensor(m1Local);
}

// ---------------------------------------------------------------------------
// CopyOut -- writes only `cnt` valid elements back to GM.
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void KernelClipByNormNoDivSum<T>::CopyOut(uint32_t idx, uint32_t cnt)
{
    LocalTensor<T> yLocal = yQueue.DeQue<T>();
    uint32_t blockLen = static_cast<uint32_t>(cnt) * sizeof(T);
    DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
    DataCopyPad(yGm[idx * this->tileSize], yLocal, copyParams);
    yQueue.FreeTensor(yLocal);
}

} // namespace NsClipByNormNoDivSum
#endif // __CLIP_BY_NORM_NO_DIV_SUM_H__
