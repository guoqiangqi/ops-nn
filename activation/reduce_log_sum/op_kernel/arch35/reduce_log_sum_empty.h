/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the CANN Open Software License, Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_log_sum_tiling_data.h"

using namespace AscendC;

template <typename D_T>
class ReduceLogSumEmptyKernel {
public:
    static constexpr int32_t VL_F32 = 64;
    static constexpr int32_t BLOCK_BYTES = 32;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReduceLogSumTilingData* td)
    {
        (void)x;
        td_ = td;
        usedCoreNum_ = td->usedCoreNum;
        aTotal_ = td->axisShape[0];
        aUbFactor_ = td->aUbFactor;
        aBigCoreCnt_ = td->aBigCoreCnt;
        aBigCoreLoopCnt_ = td->aBigCoreLoopCnt;
        aSmallCoreLoopCnt_ = td->aSmallCoreLoopCnt;
        postReduceUbSize_ = td->postReduceUbSize;

        yGm_ = (__gm__ D_T*)y;

        InitBuffer(outBuf_, static_cast<uint32_t>(postReduceUbSize_));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= usedCoreNum_)
            return; // EMPTY_A: usedCoreNum=0

        // ─── blockIdx → [aStart, aEnd) in element units ───
        int64_t aStart, aEnd;
        if (blockIdx < aBigCoreCnt_) {
            aStart = blockIdx * aBigCoreLoopCnt_ * aUbFactor_;
            aEnd = aStart + aBigCoreLoopCnt_ * aUbFactor_;
        } else {
            aStart = aBigCoreCnt_ * aBigCoreLoopCnt_ * aUbFactor_ +
                     (blockIdx - aBigCoreCnt_) * aSmallCoreLoopCnt_ * aUbFactor_;
            aEnd = aStart + aSmallCoreLoopCnt_ * aUbFactor_;
        }
        aEnd = min(aEnd, aTotal_);

        __ubuf__ D_T* outUb = outBuf_.GetView<D_T>().GetPhyAddr();

        for (int64_t aOff = aStart; aOff < aEnd; aOff += aUbFactor_) {
            int64_t aLen = min(aUbFactor_, aEnd - aOff);

            // EMPTY_R: Duplicate D_T(0) to outBuf (skip vlog)
            // Use native D_T register for the zero-fill to avoid cast.
            // VL in elements depends on dtype: 64 for fp32, 128 for bf16/fp16.
            constexpr int32_t VL_DT = 256 / static_cast<int32_t>(sizeof(D_T));
            uint32_t uLen = static_cast<uint32_t>(aLen);
            uint16_t repeatTime = static_cast<uint16_t>((uLen + VL_DT - 1) / VL_DT);

            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<D_T> zeroReg;
                AscendC::Reg::MaskReg mask;
                AscendC::Reg::Duplicate(zeroReg, D_T(0));
                uint32_t remaining = uLen;
                for (uint16_t i = 0; i < repeatTime; ++i) {
                    int32_t off = static_cast<int32_t>(i) * VL_DT;
                    mask = AscendC::Reg::UpdateMask<D_T>(remaining);
                    AscendC::Reg::StoreAlign(outUb + off, zeroReg, mask);
                }
            }

            // CopyOut: single burst, dense A output
            int64_t gmOff = aOff; // output strides are 1 for single A axis
            int64_t blockLen = aLen * sizeof(D_T);
            DataCopyExtParams cp{1, static_cast<uint32_t>(blockLen), 0, 0, 0};
            DataCopyPad(yGm_ + gmOff, outBuf_.GetView<D_T>(), cp);
        }
    }

private:
    const ReduceLogSumTilingData* td_;
    int32_t usedCoreNum_;
    int64_t aTotal_;
    int64_t aUbFactor_;
    int32_t aBigCoreCnt_;
    int64_t aBigCoreLoopCnt_;
    int64_t aSmallCoreLoopCnt_;
    int64_t postReduceUbSize_;

    TBuf<TPosition::VECCALC> outBuf_;
    GlobalTensor<D_T> yGm_;
};
