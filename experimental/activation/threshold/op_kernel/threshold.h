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
 * \file threshold.h
 * \brief Threshold kernel implementation
 *
 * Algorithm:
 *   y = (x <= threshold) ? value : x
 *
 * Path A (T == float): compute directly in fp32, no Cast.
 * Path B (T == half / bfloat16_t): upcast to fp32, compute, downcast.
 *   - bf16 -> fp32: CAST_NONE
 *   - fp32 -> bf16: CAST_RINT (verified necessary on dav_c220)
 *   - fp32 -> fp16: CAST_NONE
 *
 * NaN handling: use CompareScalar(LE) + reversed Select arguments so NaN
 * (which compares False against any predicate) lands in the "keep x" branch,
 * matching torch.nn.functional.threshold's NaN-propagating semantics.
 *
 * Compare/Select alignment: AscendC::CompareScalar / Select require
 * count * sizeof(T) % ONE_REPEAT_BYTE_SIZE (256) == 0, otherwise the mask
 * layout is undefined and results are silently wrong. We round cnt up to
 * one HW repeat (256B = 64 fp32 elements) for the compute path. The tail
 * elements beyond cnt operate on uninitialised UB data; this is safe
 * because CopyOut only writes cnt bytes back to GM via DataCopyPad.
 */
#ifndef THRESHOLD_H
#define THRESHOLD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "threshold_tiling_data.h"
#include "threshold_tiling_key.h"

namespace NsThreshold {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;             // double-buffer for I/O queues
constexpr uint32_t REPEAT_FP32_ELEMS = 64;    // 256B / sizeof(float) — one HW repeat boundary

template <typename T>
class KernelThreshold {
public:
    __aicore__ inline KernelThreshold() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                 const ThresholdTilingData* tilingData, TPipe* pipePtr);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint64_t idx, uint64_t cnt);
    __aicore__ inline void Compute(uint64_t idx, uint64_t cnt);
    __aicore__ inline void CopyOut(uint64_t idx, uint64_t cnt);

private:
    TPipe* pipe = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue;

    // FP32 compute scratch (always allocated — Cast path uses xFloat/outFloat,
    // FP32 path uses xFloat/outFloat as no-op aliases via direct compute).
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> outFloatBuf;
    TBuf<TPosition::VECCALC> valFloatBuf;   // pre-filled with `value` in Init
    TBuf<TPosition::VECCALC> maskBuf;        // uint8_t selection mask

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;

    uint64_t baseElems = 0;
    uint64_t pivot = 0;
    uint64_t myElems = 0;
    uint64_t myStart = 0;
    uint64_t tileSize = 0;
    uint64_t innerLoops = 0;
    float threshold = 0.0f;
    float value = 0.0f;
};

template <typename T>
__aicore__ inline void KernelThreshold<T>::Init(GM_ADDR x, GM_ADDR y,
                                                 const ThresholdTilingData* tilingData, TPipe* pipePtr)
{
    this->pipe = pipePtr;
    this->baseElems = tilingData->baseElems;
    this->pivot = tilingData->pivot;
    this->tileSize = tilingData->tileSize;
    this->threshold = tilingData->threshold;
    this->value = tilingData->value;

    // Pivot distribution: first 'pivot' cores get one extra element.
    uint64_t blockId = AscendC::GetBlockIdx();
    this->myElems = baseElems + (blockId < pivot ? 1ULL : 0ULL);
    this->myStart = blockId * baseElems + (blockId < pivot ? blockId : pivot);

    // per-core innerLoops (red-line: kernel must compute its own loop count
    // based on this-core myElems, never rely on a global innerLoops field).
    this->innerLoops = (this->myElems + this->tileSize - 1) / this->tileSize;

    if (this->myElems == 0 || this->tileSize == 0) {
        return; // empty work for this core
    }

    xGm.SetGlobalBuffer((__gm__ T*)x + this->myStart, this->myElems);
    yGm.SetGlobalBuffer((__gm__ T*)y + this->myStart, this->myElems);

    // I/O queues sized for native dtype, 32B aligned.
    uint64_t qBytes = ((tileSize * sizeof(T) + 31U) / 32U) * 32U;
    pipe->InitBuffer(inQueue, BUFFER_NUM, qBytes);
    pipe->InitBuffer(outQueue, BUFFER_NUM, qBytes);

    // FP32 compute buffers — sized so Cast (16-elem block aligned) and
    // 32B-padded versions both fit, whichever is larger.
    uint64_t castAligned = ((tileSize + 15U) / 16U) * 16U * sizeof(float);
    uint64_t padAligned = ((tileSize * sizeof(float) + 31U) / 32U) * 32U;
    uint64_t fBytes = castAligned > padAligned ? castAligned : padAligned;
    pipe->InitBuffer(xFloatBuf, fBytes);
    pipe->InitBuffer(outFloatBuf, fBytes);
    pipe->InitBuffer(valFloatBuf, fBytes);

    // Mask buffer: 1 bit per element, rounded up to bytes; allocate generously.
    uint64_t maskBytes = ((tileSize + 31U) / 32U) * 32U;
    pipe->InitBuffer(maskBuf, maskBytes);

    // Pre-fill the value tensor ONCE in Init.  The 'value' attr is constant
    // for the entire kernel invocation and the buffer is sized for tileSize,
    // so duplicating once with tileSize covers every per-tile cnt and saves
    // one Vector op per tile.
    LocalTensor<float> valFInit = valFloatBuf.Get<float>();
    Duplicate<float>(valFInit, this->value, static_cast<int32_t>(tileSize));
}

template <typename T>
__aicore__ inline void KernelThreshold<T>::Process()
{
    if (this->myElems == 0) {
        return;
    }
    for (uint64_t i = 0; i < this->innerLoops; i++) {
        uint64_t tileOffset = i * this->tileSize;
        if (tileOffset >= this->myElems) {
            break;
        }
        uint64_t cnt = (tileOffset + this->tileSize <= this->myElems)
                            ? this->tileSize
                            : (this->myElems - tileOffset);
        CopyIn(i, cnt);
        Compute(i, cnt);
        CopyOut(i, cnt);
    }
}

template <typename T>
__aicore__ inline void KernelThreshold<T>::CopyIn(uint64_t idx, uint64_t cnt)
{
    LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
    uint32_t blockLen = static_cast<uint32_t>(cnt * sizeof(T));
    uint32_t paddedLen = ((blockLen + 31U) / 32U) * 32U;
    uint8_t rightPad = static_cast<uint8_t>((paddedLen - blockLen) / sizeof(T));
    DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, rightPad, 0};
    DataCopyPad(xLocal, xGm[idx * this->tileSize], copyParams, padParams);
    inQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void KernelThreshold<T>::Compute(uint64_t /*idx*/, uint64_t cnt)
{
    LocalTensor<T> xLocal = inQueue.DeQue<T>();
    LocalTensor<T> outLocal = outQueue.AllocTensor<T>();

    LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();
    LocalTensor<float> xF = xFloatBuf.Get<float>();
    LocalTensor<float> outF = outFloatBuf.Get<float>();
    LocalTensor<float> valF = valFloatBuf.Get<float>();

    // Round cnt up to one HW vector repeat (256B) boundary for the compute
    // path. fp32: 64-elem boundary. fp16/bf16 path also computes in fp32 so
    // same boundary applies. Tail elements beyond cnt operate on uninitialised
    // UB data; CopyOut only writes cnt bytes back, so the garbage tail is
    // discarded.
    uint32_t cntAligned = static_cast<uint32_t>(
        ((cnt + REPEAT_FP32_ELEMS - 1) / REPEAT_FP32_ELEMS) * REPEAT_FP32_ELEMS);

    if constexpr (AscendC::IsSameType<T, float>::value) {
        // FP32 direct compute path.
        // CompareScalar(LE) + Select with reversed args: NaN compares False
        // for any predicate, so it lands in the "keep x" branch (out = x),
        // matching PyTorch's NaN-propagating threshold semantics.
        CompareScalar(mask, xLocal, this->threshold, CMPMODE::LE, cntAligned);
        Select(outLocal, mask, valF, xLocal,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, cntAligned);
    } else {
        // FP16 / BF16 upcast → fp32 compute → downcast.
        // bf16->fp32: CAST_NONE (validated; bf16 representable in fp32 exactly).
        Cast(xF, xLocal, RoundMode::CAST_NONE, cntAligned);
        CompareScalar(mask, xF, this->threshold, CMPMODE::LE, cntAligned);
        Select(outF, mask, valF, xF,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, cntAligned);

        if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
            // fp32 -> bf16 must use CAST_RINT on dav_c220 (CAST_NONE silently
            // truncates the mantissa, producing wrong results).
            Cast(outLocal, outF, RoundMode::CAST_RINT, cntAligned);
        } else {
            // fp32 -> fp16: CAST_NONE (round-to-zero is acceptable; fp16 has
            // wider exponent range than the operand magnitudes here).
            Cast(outLocal, outF, RoundMode::CAST_NONE, cntAligned);
        }
    }

    outQueue.EnQue(outLocal);
    inQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void KernelThreshold<T>::CopyOut(uint64_t idx, uint64_t cnt)
{
    LocalTensor<T> outLocal = outQueue.DeQue<T>();
    uint32_t blockLen = static_cast<uint32_t>(cnt * sizeof(T));
    DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
    DataCopyPad(yGm[idx * this->tileSize], outLocal, copyParams);
    outQueue.FreeTensor(outLocal);
}

} // namespace NsThreshold

#endif // THRESHOLD_H
