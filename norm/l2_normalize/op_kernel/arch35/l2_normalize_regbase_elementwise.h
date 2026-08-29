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
 * \file l2_normalize_regbase_elementwise.h
 * \brief L2Normalize elementwise kernel.
 *
 * Applies when the axis attribute selects no reducible dimension - either axis is the empty list, or
 * every selected axis has length 1. The built-in TBE reduction returns its input unchanged for an
 * empty axis set, and reducing only length-1 axes is also an identity, so every element forms its own group:
 *   y = x / sqrt(max(x*x, eps))
 * The flat element range is split across cores and streamed through UB.
 */
#ifndef L2_NORMALIZE_REGBASE_ELEMENTWISE_H
#define L2_NORMALIZE_REGBASE_ELEMENTWISE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class RegbaseElementwise {
public:
    __aicore__ inline RegbaseElementwise(TPipe* pipe, const L2NormalizeTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y)
    {
        usedCoreNum_ = tiling_->usedCoreNum;
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        blockFactor_ = tiling_->blockFactor;
        blockRemainder_ = tiling_->blockRemainder;
        eps_ = tiling_->eps;
        ubFactor_ = UB_FACTOR_ELEMENTWISE;
        GetCoreRange(blockFactor_, blockRemainder_, coreIdx, coreStart_, calcNum_);

        xGm_.SetGlobalBuffer((__gm__ T_X*)x + coreStart_);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + coreStart_);

        Ppipe_->InitBuffer(inQueueX_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(outQueueY_, DB_NUM, ubFactor_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        for (int64_t offset = 0; offset < calcNum_; offset += ubFactor_) {
            int64_t cnt = Min(ubFactor_, calcNum_ - offset);
            SubProcess(offset, cnt);
        }
    }

    __aicore__ inline void SubProcess(int64_t offset, int64_t cnt)
    {
        CopyIn(offset, cnt);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(cnt, static_cast<int64_t>(oneRepeat)));
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg, nReg, yReg;
            uint32_t sreg = static_cast<uint32_t>(cnt);
            MaskReg maskReg;
            for (uint16_t i = 0; i < repeatCount; i++) {
                maskReg = UpdateMask<float>(sreg);
                LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                Mul(sqReg, xReg, xReg, maskReg);
                SumSqToNorm(nReg, sqReg, eps_, maskReg);
                Div(yReg, xReg, nReg, maskReg);
                StoreOut<T_X>(yAddr, static_cast<uint32_t>(i * oneRepeat), yReg, maskReg);
            }
        }

        inQueueX_.FreeTensor(xLocal);
        outQueueY_.EnQue(yLocal);
        CopyOut(offset, cnt);
    }

    __aicore__ inline void CopyIn(int64_t offset, int64_t cnt)
    {
        LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            1,                                        // blockCount
            static_cast<uint32_t>(cnt * sizeof(T_X)), // blockLen (bytes)
            0,                                        // srcStride
            0,                                        // dstStride
            0                                         // rsv
        };
        DataCopyPad(local, xGm_[offset], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(local);
    }

    __aicore__ inline void CopyOut(int64_t offset, int64_t cnt)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            1,                                        // blockCount
            static_cast<uint32_t>(cnt * sizeof(T_X)), // blockLen (bytes)
            0,                                        // srcStride
            0,                                        // dstStride
            0                                         // rsv
        };
        DataCopyPad(yGm_[offset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe* Ppipe_;
    const L2NormalizeTilingData* tiling_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueY_;

    uint32_t usedCoreNum_;
    int64_t blockFactor_;
    int64_t blockRemainder_;
    int64_t coreStart_;
    int64_t calcNum_;
    int64_t ubFactor_;
    float eps_;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_ELEMENTWISE_H
