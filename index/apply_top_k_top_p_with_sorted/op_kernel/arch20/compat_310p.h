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
 * \file compat_310p.h
 * \brief 310P compat helpers for apply_top_k_top_p_with_sorted.
 *
 * Ascend 310P bans DataCopyPad; this header provides DataCopyPadCustom
 * (GM->UB, aligned copy + tail-mask contract on consumer) and DataCopyCustom
 * (UB->GM, with optional needBack read-modify-write for unaligned tails). Both
 * are drop-in replacements for the banned DataCopyPad call signature.
 *
 * CONSUMER CONTRACT for DataCopyPadCustom(): when `blockLen / sizeof(T)` is not
 * a multiple of BLOCK_BYTES/sizeof(T), the copy over-reads the remainder of the
 * last block. Consumers doing reduce / max / abs / multiply over the buffer
 * MUST mask the UB tail (Duplicate to identity or SetVectorMask) before use.
 */
#ifndef APPLY_TOPKP_COMPAT_310P_H
#define APPLY_TOPKP_COMPAT_310P_H

#include "kernel_operator.h"

// Dummy bfloat16_t only needed on 310P (dav_m200) where the compiler
// doesn't provide a native bf16 type. 310P has no bf16 hardware support;
// the model dispatches to fp16 at runtime, but the AscendC build system
// still compiles the bf16 dtype variant of the op, and that variant
// references bfloat16_t. Provide a stub so the compile succeeds; the
// generated bf16 kernel binary is never loaded on 310P.
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200) && !defined(__bfloat16_t_defined)
#define __bfloat16_t_defined
#define __COMPAT_310P_ACTIVE__
struct bfloat16_t {
    uint16_t val;
    bfloat16_t() = default;
    bfloat16_t(float v) : val(0) { (void)v; }
    operator float() const { return 0.f; }
};
#endif

// 310P has no AscendC::ToFloat — the dummy bfloat16_t already has
// operator float(), so route ToFloat through it.
#ifdef __COMPAT_310P_ACTIVE__
namespace AscendC {
inline float ToFloat(bfloat16_t v) { return (float)v; }
} // namespace AscendC
#endif

namespace ApplyTopKTopPCompat310P {

using namespace AscendC;

constexpr int64_t COMPAT_BLOCK_BYTES = 32;

template <HardEvent event>
__aicore__ inline void SetWaitFlag(HardEvent evt)
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

// GM -> UB. Replaces DataCopyPad(LocalTensor, GlobalTensor, DataCopyExtParams, DataCopyPadExtParams).
// Aligned fast path when blockLen and srcStride are 32B-aligned; otherwise
// per-row aligned reads. Ignores padParams (padValue) on the fallback path;
// consumer must mask the UB tail.
template <typename T>
__aicore__ inline void DataCopyPadCustom(LocalTensor<T> inLocal, GlobalTensor<T> srcGm,
                                         DataCopyExtParams tokenCopyParams, DataCopyPadExtParams<T> padParams)
{
    int64_t elem = tokenCopyParams.blockLen / sizeof(T);
    int64_t numPerBlock = COMPAT_BLOCK_BYTES / sizeof(T);
    int64_t alignElem = AlignUp(elem, numPerBlock);
    int64_t srcStrideElem = tokenCopyParams.srcStride / sizeof(T);
    int64_t gmStepPerRow = elem + srcStrideElem;

    if (likely(alignElem == elem && srcStrideElem == 0)) {
        DataCopyParams copyParams = {tokenCopyParams.blockCount, static_cast<uint16_t>(alignElem / numPerBlock), 0, 0};
        DataCopy(inLocal, srcGm, copyParams);
    } else {
        DataCopyParams copyParams = {1, static_cast<uint16_t>(alignElem / numPerBlock), 0, 0};
        for (uint32_t i = 0; i < tokenCopyParams.blockCount; i++) {
            DataCopy(inLocal[i * alignElem], srcGm[i * gmStepPerRow], copyParams);
        }
    }
    (void)padParams; // unused on 310P fallback
}

// Single-block unaligned UB -> GM read-modify-write that preserves the
// out-of-range tail bytes of the last 32B block. Two cases:
//   - elemAlignDown != 0: bulk-copy the aligned prefix, then shuffle the last
//                         numPerBlock elements down and write the final block.
//   - elemAlignDown == 0: whole payload fits in the first block (elem <
//                         numPerBlock). Front-align at dstGm[0]: read the block
//                         back to keep [elem..numPerBlock), patch [0..elem),
//                         write back. Back-aligning would be a negative offset.
template <typename T>
__aicore__ inline void DataCopyBackTail(GlobalTensor<T> dstGm, LocalTensor<T> inLocal, int64_t elem,
                                        int64_t numPerBlock, int64_t alignElem)
{
    int64_t elemAlignDown = numPerBlock == 0 ? 0 : elem / numPerBlock * numPerBlock;
    DataCopyParams copyParamslast = {1, 1, 0, 0};
    if (elemAlignDown != 0) {
        DataCopyParams copyParams = {1, static_cast<uint16_t>(elemAlignDown / numPerBlock), 0, 0};
        DataCopy(dstGm, inLocal, copyParams);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        for (uint32_t i = 0; i < numPerBlock; i++) {
            inLocal.SetValue(alignElem - 1 - i, inLocal.GetValue(elem - 1 - i));
        }
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopy(dstGm[elem - numPerBlock], inLocal[elemAlignDown], copyParamslast);
        return;
    }
    T tmp[COMPAT_BLOCK_BYTES];
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    for (uint32_t i = 0; i < elem; i++) {
        tmp[i] = inLocal.GetValue(i);
    }
    SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
    SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    DataCopy(inLocal, dstGm[0], copyParamslast);
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    for (uint32_t i = 0; i < elem; i++) {
        inLocal.SetValue(i, tmp[i]);
    }
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    DataCopy(dstGm[0], inLocal, copyParamslast);
}

// Single-block unaligned UB -> GM that zeroes the UB tail before over-writing
// (safe when the target GM was zeroed and we're accumulating).
template <typename T>
__aicore__ inline void DataCopyAtomicTail(GlobalTensor<T> dstGm, LocalTensor<T> inLocal, int64_t elem,
                                          int64_t alignElem, uint16_t nBlock)
{
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    for (uint32_t i = 0; i < alignElem - elem; i++) {
        inLocal.SetValue(alignElem - 1 - i, T(0));
    }
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    DataCopyParams copyParams = {1, nBlock, 0, 0};
    DataCopy(dstGm, inLocal, copyParams);
}

// UB -> GM. Replaces DataCopyPad(GlobalTensor, LocalTensor, DataCopyExtParams).
// Aligned fast path when elem is 32B-aligned; unaligned path has three variants:
//   - needBack=true:  read-modify-write to preserve out-of-range bytes.
//   - isAtomic=true:  zero the UB tail before over-write.
//   - default:        over-write with garbage in the tail (safe only if the
//                     caller guarantees `elem == alignElem`).
template <typename T, bool needBack = false, bool isAtomic = false>
__aicore__ inline void DataCopyCustom(GlobalTensor<T> dstGm, LocalTensor<T> inLocal, DataCopyExtParams copyParamsIn)
{
    int64_t elem = copyParamsIn.blockLen / sizeof(T);
    int64_t numPerBlock = sizeof(T) == 0 ? 1 : COMPAT_BLOCK_BYTES / sizeof(T);
    int64_t alignElem = AlignUp(elem, numPerBlock);
    uint16_t nBlock = static_cast<uint16_t>(alignElem / numPerBlock);

    if (likely(alignElem == elem)) {
        DataCopyParams copyParams = {static_cast<uint16_t>(copyParamsIn.blockCount), nBlock, 0, 0};
        DataCopy(dstGm, inLocal, copyParams);
        return;
    }
    if (copyParamsIn.blockCount != 1) {
        DataCopyParams copyParams = {1, nBlock, 0, 0};
        for (uint32_t i = 0; i < copyParamsIn.blockCount; i++) {
            DataCopy(dstGm[i * elem], inLocal[i * alignElem], copyParams);
            PipeBarrier<PIPE_MTE3>();
        }
        return;
    }
    if constexpr (needBack) {
        DataCopyBackTail(dstGm, inLocal, elem, numPerBlock, alignElem);
    } else if constexpr (isAtomic) {
        DataCopyAtomicTail(dstGm, inLocal, elem, alignElem, nBlock);
    } else {
        DataCopyParams copyParams = {1, nBlock, 0, 0};
        DataCopy(dstGm, inLocal, copyParams);
    }
}

} // namespace ApplyTopKTopPCompat310P

#endif // APPLY_TOPKP_COMPAT_310P_H
