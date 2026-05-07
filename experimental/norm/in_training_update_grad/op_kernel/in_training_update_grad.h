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
 * \file in_training_update_grad.h
 * \brief INTrainingUpdateGrad -- InstanceNorm backward training stage-1 reduce.
 *
 * Per (n, c) row over (H, W):
 *     inv_std    = 1 / sqrt(variance + 1e-6)
 *     x_norm     = (x - mean) * inv_std
 *     scale_mul  = dy * x_norm
 *     res_gamma  = sum_{h,w} scale_mul                  (kept-dim)
 *     res_beta   = sum_{h,w} dy                         (kept-dim)
 *
 * dy/x are fp16 or fp32; variance/mean and both outputs are always fp32. fp16
 * dy/x is widened to fp32 in UB before any compute (Cast NONE). HW reduction
 * is done in fp32 with chunked ReduceSum + per-row Kahan compensation across
 * tiles. Each row reduces independently -- no cross-core sync needed.
 */

#ifndef __IN_TRAINING_UPDATE_GRAD_H__
#define __IN_TRAINING_UPDATE_GRAD_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "in_training_update_grad_tiling_data.h"
#include "in_training_update_grad_tiling_key.h"

#include <type_traits>

namespace NsINTrainingUpdateGrad {
using namespace AscendC;

template <typename T>
class KernelINTrainingUpdateGrad {
public:
    __aicore__ inline KernelINTrainingUpdateGrad() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR variance, GM_ADDR mean,
                                GM_ADDR res_gamma, GM_ADDR res_beta,
                                const INTrainingUpdateGradTilingData* tilingData,
                                TPipe* pipePtr)
    {
        this->pipe       = pipePtr;
        this->totalRows  = tilingData->totalRows;
        this->rowSize    = tilingData->rowSize;
        this->baseRows   = tilingData->baseRows;
        this->pivot      = tilingData->pivot;
        this->tileSize   = tilingData->tileSize;
        this->innerLoops = tilingData->innerLoops;
        this->nUsed      = tilingData->nUsed;

        uint32_t blockId = GetBlockIdx();
        this->myRows = this->baseRows + (blockId < this->pivot ? 1U : 0U);
        this->myRowStart = blockId * this->baseRows
                         + (blockId < this->pivot ? blockId : this->pivot);

        dyGm.SetGlobalBuffer((__gm__ T*)dy,           static_cast<uint64_t>(this->totalRows) * this->rowSize);
        xGm.SetGlobalBuffer((__gm__ T*)x,             static_cast<uint64_t>(this->totalRows) * this->rowSize);
        varGm.SetGlobalBuffer((__gm__ float*)variance, this->totalRows);
        meanGm.SetGlobalBuffer((__gm__ float*)mean,    this->totalRows);
        rgGm.SetGlobalBuffer((__gm__ float*)res_gamma, this->totalRows);
        rbGm.SetGlobalBuffer((__gm__ float*)res_beta,  this->totalRows);

        const uint32_t fBytes   = this->tileSize * sizeof(float);
        const uint32_t qInBytes = this->tileSize * sizeof(T);

        // Per-core output buffer: one fp32 per row, padded up to 8-elem boundary
        // so DataCopyPad has a comfortable allocation to read from. Actual GM
        // write uses myRows * sizeof(float) bytes and is unaffected.
        uint32_t outCount = (this->myRows == 0U) ? 8U
                            : ((this->myRows + 7U) / 8U) * 8U;
        this->outBufCount = outCount;
        uint32_t outBytes = outCount * sizeof(float);

        // DoubleBuffer on inputs (depth=2) -- inner loop runs >= 1 tile per row,
        // and large rows (e.g. 64x64=4096 elems = single tile, but 56x56=3136
        // is also a single tile) still benefit when totalRows > 1 because the
        // outer row loop also drives queue allocations.
        pipe->InitBuffer(dyQueue,    2, qInBytes);
        pipe->InitBuffer(xQueue,     2, qInBytes);
        pipe->InitBuffer(rgOutQueue, 1, outBytes);
        pipe->InitBuffer(rbOutQueue, 1, outBytes);

        pipe->InitBuffer(dyFloatBuf, fBytes);
        pipe->InitBuffer(xFloatBuf,  fBytes);
        pipe->InitBuffer(xNormBuf,   fBytes);
        pipe->InitBuffer(smBuf,      fBytes);
        pipe->InitBuffer(sharedBuf,  fBytes);
    }

    __aicore__ inline void Process()
    {
        if (this->myRows == 0U) { return; }

        constexpr uint32_t CHUNK = 256U;

        LocalTensor<float> rgLocal = rgOutQueue.AllocTensor<float>();
        LocalTensor<float> rbLocal = rbOutQueue.AllocTensor<float>();
        Duplicate(rgLocal, 0.0f, this->outBufCount);
        Duplicate(rbLocal, 0.0f, this->outBufCount);

        for (uint32_t r = 0; r < this->myRows; ++r) {
            uint32_t rowIdx = this->myRowStart + r;

            // Per-row scalars: variance, mean -> inv_std.
            // sqrt() is the CCE aicore intrinsic (declared in
            // __clang_cce_aicore_functions.h), NOT libm's sqrtf -- the bisheng
            // aicore toolchain does not provide a libm sqrtf in scalar code.
            float varVal  = varGm.GetValue(rowIdx);
            float meanVal = meanGm.GetValue(rowIdx);
            float invStd  = 1.0f / sqrt(varVal + 1e-6f);

            float rowGamma = 0.0f;
            float rowBeta  = 0.0f;
            float cGamma   = 0.0f;
            float cBeta    = 0.0f;

            for (uint32_t i = 0; i < this->innerLoops; ++i) {
                uint32_t colStart = i * this->tileSize;
                if (colStart >= this->rowSize) { break; }
                uint32_t cnt = (colStart + this->tileSize <= this->rowSize)
                             ? this->tileSize
                             : (this->rowSize - colStart);

                CopyInTile(rowIdx, colStart, cnt);
                ComputeTileKahan(cnt, CHUNK, meanVal, invStd,
                                 rowGamma, cGamma,
                                 rowBeta,  cBeta);
            }

            rgLocal.SetValue(r, rowGamma);
            rbLocal.SetValue(r, rowBeta);
        }

        rgOutQueue.EnQue(rgLocal);
        rbOutQueue.EnQue(rbLocal);
        LocalTensor<float> rgOut = rgOutQueue.DeQue<float>();
        LocalTensor<float> rbOut = rbOutQueue.DeQue<float>();

        DataCopyExtParams copyOutParams{
            1U,
            static_cast<uint32_t>(this->myRows * sizeof(float)),
            0U, 0U, 0U};
        DataCopyPad(rgGm[this->myRowStart], rgOut, copyOutParams);
        DataCopyPad(rbGm[this->myRowStart], rbOut, copyOutParams);

        rgOutQueue.FreeTensor(rgOut);
        rbOutQueue.FreeTensor(rbOut);
    }

private:
    __aicore__ inline void CopyInTile(uint32_t rowIdx, uint32_t colStart, uint32_t cnt)
    {
        LocalTensor<T> dyLocal = dyQueue.AllocTensor<T>();
        LocalTensor<T> xLocal  = xQueue.AllocTensor<T>();

        const uint32_t blockLen  = cnt * sizeof(T);
        const uint32_t paddedLen = ((blockLen + 31U) / 32U) * 32U;
        const uint8_t  rightPad  = static_cast<uint8_t>((paddedLen - blockLen) / sizeof(T));

        const uint64_t gmOffset = static_cast<uint64_t>(rowIdx) * this->rowSize + colStart;

        DataCopyExtParams copyParams{1U, blockLen, 0U, 0U, 0U};
        DataCopyPadExtParams<T> padParams{true, 0U, rightPad, 0U};
        DataCopyPad(dyLocal, dyGm[gmOffset], copyParams, padParams);
        DataCopyPad(xLocal,  xGm[gmOffset],  copyParams, padParams);

        dyQueue.EnQue(dyLocal);
        xQueue.EnQue(xLocal);
    }

    // Chunked Kahan-compensated tile reduction. Splits the dequeued tile into
    // CHUNK-sized sub-reductions, runs ReduceSum per chunk, and Kahan-accumulates
    // the chunk results into the per-row scalars. fp32 accumulation is required
    // for fp16 inputs to satisfy the rel-err <= 1e-3 spec on long HW reductions.
    __aicore__ inline void ComputeTileKahan(uint32_t cnt, uint32_t chunk,
                                            float meanVal, float invStd,
                                            float& rowGamma, float& cGamma,
                                            float& rowBeta,  float& cBeta)
    {
        LocalTensor<T>     dyLocal = dyQueue.DeQue<T>();
        LocalTensor<T>     xLocal  = xQueue.DeQue<T>();
        LocalTensor<float> xNorm   = xNormBuf.Get<float>();
        LocalTensor<float> smLoc   = smBuf.Get<float>();
        LocalTensor<float> workLoc = sharedBuf.Get<float>();

        LocalTensor<float> dyFloat = ToFloatView(dyLocal, dyFloatBuf, cnt);
        LocalTensor<float> xFloat  = ToFloatView(xLocal,  xFloatBuf,  cnt);

        // x_norm = (x - mean) * inv_std
        Adds(xNorm, xFloat, -meanVal, cnt);
        Muls(xNorm, xNorm,  invStd,   cnt);

        // scale_mul = dy * x_norm
        Mul(smLoc, dyFloat, xNorm, cnt);

        for (uint32_t off = 0; off < cnt; off += chunk) {
            uint32_t take = (off + chunk <= cnt) ? chunk : (cnt - off);

            ReduceSum(workLoc, smLoc[off], workLoc, take);
            float chunkGamma = workLoc.GetValue(0);

            ReduceSum(workLoc, dyFloat[off], workLoc, take);
            float chunkBeta = workLoc.GetValue(0);

            // Kahan-accumulate row gamma
            {
                float y = chunkGamma - cGamma;
                float t = rowGamma + y;
                cGamma   = (t - rowGamma) - y;
                rowGamma = t;
            }
            // Kahan-accumulate row beta
            {
                float y = chunkBeta - cBeta;
                float t = rowBeta + y;
                cBeta   = (t - rowBeta) - y;
                rowBeta = t;
            }
        }

        dyQueue.FreeTensor(dyLocal);
        xQueue.FreeTensor(xLocal);
    }

    // Returns a fp32 LocalTensor view of `srcLocal`.
    //   T == float : hand back the source tensor directly.
    //   T == half  : Cast(half -> float) into the provided scratch buf with
    //                CAST_NONE (fp16->fp32 widening is exact, no rounding needed).
    template <typename U>
    __aicore__ inline LocalTensor<float> ToFloatView(
        LocalTensor<U>& srcLocal,
        TBuf<TPosition::VECCALC>& scratchBuf,
        uint32_t cnt)
    {
        if constexpr (std::is_same<U, float>::value) {
            (void)scratchBuf; (void)cnt;
            return srcLocal;
        } else {
            LocalTensor<float> dst = scratchBuf.Get<float>();
            Cast(dst, srcLocal, RoundMode::CAST_NONE, cnt);
            return dst;
        }
    }

private:
    TPipe* pipe;

    TQue<TPosition::VECIN, 2> dyQueue;
    TQue<TPosition::VECIN, 2> xQueue;
    TQue<TPosition::VECOUT, 1> rgOutQueue;
    TQue<TPosition::VECOUT, 1> rbOutQueue;

    TBuf<TPosition::VECCALC> dyFloatBuf;
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> xNormBuf;
    TBuf<TPosition::VECCALC> smBuf;
    TBuf<TPosition::VECCALC> sharedBuf;

    GlobalTensor<T>     dyGm;
    GlobalTensor<T>     xGm;
    GlobalTensor<float> varGm;
    GlobalTensor<float> meanGm;
    GlobalTensor<float> rgGm;
    GlobalTensor<float> rbGm;

    uint32_t totalRows;
    uint32_t rowSize;
    uint32_t baseRows;
    uint32_t pivot;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t nUsed;

    uint32_t myRows;
    uint32_t myRowStart;
    uint32_t outBufCount;
};

} // namespace NsINTrainingUpdateGrad

#endif // __IN_TRAINING_UPDATE_GRAD_H__
