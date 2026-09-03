/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file l2_normalize_regbase_elewise.h
 * \brief L2Normalize elementwise template (partition A, MODE_ELEWISE).
 *
 * Integrated from the successful probe_elewise direct-invoke result
 * (probe/probe_elewise/op_kernel/l2n_elewise_kernel.asc, cannsim 3/3 bitwise-level
 * PASS; PROBE_SUMMARY.md "iteration-2 integration" item).
 *
 * axis == [] (incl. the default {}): no reduction, s = x*x elementwise (spec
 * math_semantics: len(axes) > 0 ? sum : square; a default axis must NOT be
 * substituted), so the whole chain degenerates to y = x / sqrt(max(x*x, eps)) on
 * the flattened 1D view. Flattened-1D tiling fields come from
 * L2NormalizeElewiseTilingData.
 *
 * Per tile (flattened 1D, DB=2 double-buffered pipeline):
 *   CopyIn  : DataCopyPad GM->UB (blockLen = valid bytes, rightPadding zero-fill)
 *   Compute : __VEC_SCOPE__ {
 *       LoadAndCast (fp16 -> fp32 in registers; FP32 intermediates never materialized)
 *       Mul(sq, x, x)          -- sq = x^2 (empty axis: s = x^2, no reduction)
 *       Maxs(floored, sq, eps) -- RED LINE: Maxs FIRST, eps floors the square sum
 *                                 INSIDE the sqrt (sibling grad does Sqrt -> Maxs)
 *       Sqrt(den, floored)     -- sqrt after the floor
 *       Div(y, x, den)
 *       StoreY (fp16: CAST_RINT shrink + DIST_PACK_B32 packed store; fp32: direct)
 *   }
 *   CopyOut : DataCopyPad UB->GM (blockLen = valid bytes)
 *
 * Multi-core: cross-core GM offset = blockFormer * GetBlockIdx() (512-element
 * aligned); first/tail block distinguished by ubLoopOfTailBlock/ubTailOfTailBlock
 * (elewise/tiling.md "isLastBlock = (blockIdx == blockNum - 1)"); tail tiles use
 * UpdateMask<T>(remaining) sliding masks (POST_UPDATE auto-decrement).
 */

#ifndef L2_NORMALIZE_REGBASE_ELEWISE_H
#define L2_NORMALIZE_REGBASE_ELEWISE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class ElewiseNorm {
public:
    __aicore__ inline ElewiseNorm() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const L2NormalizeElewiseTilingData* tilingData)
    {
        tiling_ = tilingData;
        usedCoreNum_ = tiling_->usedCoreNum;
        blockFormer_ = tiling_->blockFormer;
        blockNum_ = tiling_->blockNum;
        ubFormer_ = tiling_->ubFormer;
        eps_ = tiling_->eps;

        coreIdx_ = GetBlockIdx();
        if (coreIdx_ >= static_cast<uint32_t>(usedCoreNum_) || coreIdx_ >= static_cast<uint32_t>(blockNum_)) {
            return; // core crop: out-of-range cores touch no GM/UB data
        }
        valid_ = true;

        // First/tail block split (elewise/tiling.md: isLastBlock = (blockIdx == blockNum - 1)).
        const bool isLastBlock = (coreIdx_ == static_cast<uint32_t>(blockNum_ - 1));
        ubLoop_ = isLastBlock ? tiling_->ubLoopOfTailBlock : tiling_->ubLoopOfFormerBlock;
        ubTail_ = isLastBlock ? tiling_->ubTailOfTailBlock : tiling_->ubTailOfFormerBlock;

        // This core's block GM base (cross-core offset = blockFormer * GetBlockIdx()).
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + static_cast<int64_t>(coreIdx_) * blockFormer_);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + static_cast<int64_t>(coreIdx_) * blockFormer_);

        // Double buffers (in x2 + out x2); UB holds native dtype only (fp16 FP32
        // intermediates stay in registers - no FP32 intermediate buffer materialized).
        pipe_.InitBuffer(inQueueX_, DB_NUM, ubFormer_ * sizeof(T_X));
        pipe_.InitBuffer(outQueueY_, DB_NUM, ubFormer_ * sizeof(T_X));
    }

    __aicore__ inline void Process()
    {
        if (!valid_) {
            return;
        }
        int64_t offset = 0;
        // Full-tile loop (multi-tile pipeline; DB=2 overlaps tile N compute with N+1 copy-in).
        for (int64_t i = 0; i < ubLoop_; i++) {
            SubProcess(offset, ubFormer_);
            offset += ubFormer_;
        }
        // Tail tile (MaskReg controls the valid lanes).
        if (ubTail_ > 0) {
            SubProcess(offset, ubTail_);
        }
    }

private:
    __aicore__ inline void SubProcess(int64_t offset, int64_t tileElem)
    {
        CopyIn(offset, tileElem);
        Compute(tileElem);
        CopyOut(offset, tileElem);
    }

    // GM -> UB (blockLen uses valid bytes; rightPadding=true zero-fills to avoid VEC_ERROR).
    __aicore__ inline void CopyIn(int64_t offset, int64_t tileElem)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            1,                                             // blockCount
            static_cast<uint32_t>(tileElem * sizeof(T_X)), // blockLen (valid bytes)
            0,                                             // srcStride
            0,                                             // dstStride
            0                                              // rsv
        };
        DataCopyPad(xLocal, xGm_[offset], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    // VF chain: Mul -> Maxs -> Sqrt -> Div (RED LINE order: Maxs(sq, eps) BEFORE Sqrt).
    __aicore__ inline void Compute(int64_t tileElem)
    {
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();

        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg, flooredReg, denReg, yReg;
            // UpdateMask sliding mask: POST_UPDATE semantics, sreg auto-decrements by VL
            // per call (sibling-grad precedent).
            uint32_t sreg = static_cast<uint32_t>(tileElem);
            const uint32_t oneRepeat = V_LENGTH;
            // ccec vector-loop induction variables must be uint16_t (repeatCount cap
            // 65535 >= ubFormer / 64).
            const uint16_t repeatCount = static_cast<uint16_t>((tileElem + oneRepeat - 1) / oneRepeat);
            MaskReg maskReg;
            for (uint16_t i = 0; i < repeatCount; i++) {
                maskReg = UpdateMask<float>(sreg);
                LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                Mul(sqReg, xReg, xReg, maskReg);             // sq = x^2 (axis == []: s = x^2, no reduce)
                Maxs(flooredReg, sqReg, eps_, maskReg);      // RED LINE: Maxs(sq, eps) first - eps inside sqrt
                Sqrt(denReg, flooredReg, maskReg);           // Sqrt after the floor
                Div(yReg, xReg, denReg, maskReg);            // y = x / den
                StoreY(yAddr, i * oneRepeat, yReg, maskReg); // fp16: CAST_RINT + PACK_B32 store
            }
        }

        outQueueY_.EnQue<T_X>(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    // UB -> GM (blockLen uses valid bytes).
    __aicore__ inline void CopyOut(int64_t offset, int64_t tileElem)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            1,                                             // blockCount
            static_cast<uint32_t>(tileElem * sizeof(T_X)), // blockLen (valid bytes)
            0,                                             // srcStride
            0,                                             // dstStride
            0                                              // rsv
        };
        DataCopyPad(yGm_[offset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    const L2NormalizeElewiseTilingData* tiling_ = nullptr;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DB_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueY_;

    bool valid_ = false;
    uint32_t coreIdx_ = 0;
    int32_t usedCoreNum_ = 0;
    int64_t blockFormer_ = 0;
    int64_t blockNum_ = 0;
    int64_t ubFormer_ = 0;
    int64_t ubLoop_ = 0;
    int64_t ubTail_ = 0;
    float eps_ = 0.0f;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_ELEWISE_H
