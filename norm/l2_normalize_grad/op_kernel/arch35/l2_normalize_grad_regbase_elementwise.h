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
 * \file l2_normalize_grad_regbase_elementwise.h
 * \brief L2NormalizeGrad DX elementwise kernel (TilingKey 7040).
 *
 * 归约轴长度为 1(D==1 且 inner==1)时 sum 即单元素, 退化为逐元素式:
 *   sq = x*x, s = y*dy, n = max(sqrt(sq), eps), dx = (dy - y*s)/n
 * 旧实现走 full_load, 每行只填 1 个 lane 却按整 VL 写归约缓冲, 计算/UB 访问放大 64 倍
 * (issue #66)。本模板按扁平一维铺满整 VL, 基本只剩 GM 带宽。
 */
#ifndef L2_NORMALIZE_GRAD_REGBASE_ELEMENTWISE_H
#define L2_NORMALIZE_GRAD_REGBASE_ELEMENTWISE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_grad_regbase_common.h"

namespace L2NormalizeGrad {
using namespace AscendC;

template <typename T_X>
class RegbaseDxElementwise {
public:
    __aicore__ inline RegbaseDxElementwise(TPipe* pipe, const L2NormalizeGradTilingData* tilingData)
        : pipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* dy, __gm__ uint8_t* dx)
    {
        total_ = tiling_->outer; // D==1 时 outer 即元素总数(totalNum)
        blockFactor_ = tiling_->blockFactor;
        usedCoreNum_ = tiling_->usedCoreNum;
        ubFactor_ = tiling_->ubFactorElems;
        eps_ = tiling_->eps;
        coreIdx_ = GetBlockIdx();
        if (coreIdx_ >= usedCoreNum_) {
            return;
        }
        start_ = static_cast<int64_t>(coreIdx_) * blockFactor_;
        end_ = Min(start_ + blockFactor_, total_);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y);
        dyGm_.SetGlobalBuffer((__gm__ T_X*)dy);
        dxGm_.SetGlobalBuffer((__gm__ T_X*)dx);
        pipe_->InitBuffer(inQueueX_, DB_NUM, tiling_->qBufBytes);
        pipe_->InitBuffer(inQueueY_, DB_NUM, tiling_->qBufBytes);
        pipe_->InitBuffer(inQueueDy_, DB_NUM, tiling_->qBufBytes);
        pipe_->InitBuffer(outQueueDx_, DB_NUM, tiling_->qBufBytes);
    }

    __aicore__ inline void Process()
    {
        if (coreIdx_ >= usedCoreNum_) {
            return;
        }
        for (int64_t base = start_; base < end_; base += ubFactor_) {
            SubProcess(base, Min(ubFactor_, end_ - base));
        }
    }

private:
    __aicore__ inline void CopyIn(TQue<QuePosition::VECIN, DB_NUM>& que, GlobalTensor<T_X>& gm, int64_t base,
                                  int64_t cnt)
    {
        LocalTensor<T_X> local = que.AllocTensor<T_X>();
        DataCopyExtParams params{1U, static_cast<uint32_t>(cnt * sizeof(T_X)), 0U, 0U, 0U};
        DataCopyPadExtParams<T_X> padParams{false, 0U, 0U, 0U};
        DataCopyPad(local, gm[base], params, padParams);
        que.EnQue(local);
    }

    __aicore__ inline void SubProcess(int64_t base, int64_t cnt)
    {
        CopyIn(inQueueX_, xGm_, base, cnt);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        CopyIn(inQueueY_, yGm_, base, cnt);
        LocalTensor<T_X> yLocal = inQueueY_.DeQue<T_X>();
        CopyIn(inQueueDy_, dyGm_, base, cnt);
        LocalTensor<T_X> dyLocal = inQueueDy_.DeQue<T_X>();
        LocalTensor<T_X> dxLocal = outQueueDx_.AllocTensor<T_X>();

        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ T_X* dyAddr = (__ubuf__ T_X*)dyLocal.GetPhyAddr();
        __local_mem__ T_X* dxAddr = (__ubuf__ T_X*)dxLocal.GetPhyAddr();
        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(cnt, static_cast<int64_t>(oneRepeat)));

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, yReg, dyReg, sReg, sLoReg, nReg, kReg, dxReg;
            MaskReg zeroMask = CreateMask<float, MaskPattern::ALL>();
            Duplicate(sLoReg, 0.0F, zeroMask); // D==1 时 s = y*dy 只有一个 fp32 值, 无 hi/lo 残差段
            uint32_t sreg = static_cast<uint32_t>(cnt);
            for (uint16_t i = 0; i < repeatCount; i++) {
                MaskReg maskReg = UpdateMask<float>(sreg);
                LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                LoadAndCast(yReg, yAddr, maskReg, i * oneRepeat);
                LoadAndCast(dyReg, dyAddr, maskReg, i * oneRepeat);
                Mul(sReg, yReg, dyReg, maskReg);
                // D==1 时 sqrt(fl(x*x)) 恒等于 |x|, 直接取 |x|: 既不受 sqrt 约 1 ULP 误差影响,
                // 又省掉 Mul+Sqrt(见 common.h 的 SQRT_PRECISE_MODE)。
                Abs(nReg, xReg, maskReg);
                Maxs(nReg, nReg, eps_, maskReg);
                // n 精确 => 不需要 k 修正; 乘积/减法/商仍走补偿算式
                ComputeDxCompensated<false>(dxReg, yReg, dyReg, sReg, sLoReg, nReg, kReg, maskReg);
                StoreDx<T_X>(dxAddr, static_cast<uint32_t>(i * oneRepeat), dxReg, maskReg);
            }
        }

        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
        inQueueDy_.FreeTensor(dyLocal);
        outQueueDx_.EnQue(dxLocal);
        CopyOut(base, cnt);
    }

    __aicore__ inline void CopyOut(int64_t base, int64_t cnt)
    {
        LocalTensor<T_X> dxLocal = outQueueDx_.DeQue<T_X>();
        DataCopyExtParams params{1U, static_cast<uint32_t>(cnt * sizeof(T_X)), 0U, 0U, 0U};
        DataCopyPad(dxGm_[base], dxLocal, params);
        outQueueDx_.FreeTensor(dxLocal);
    }

    TPipe* pipe_;
    const L2NormalizeGradTilingData* tiling_;

    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    GlobalTensor<T_X> dyGm_;
    GlobalTensor<T_X> dxGm_;

    TQue<QuePosition::VECIN, DB_NUM> inQueueX_;
    TQue<QuePosition::VECIN, DB_NUM> inQueueY_;
    TQue<QuePosition::VECIN, DB_NUM> inQueueDy_;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueDx_;

    int64_t total_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t start_ = 0;
    int64_t end_ = 0;
    uint32_t coreIdx_ = 0;
    uint32_t usedCoreNum_ = 0;
    float eps_ = 0.0f;
};
} // namespace L2NormalizeGrad
#endif // L2_NORMALIZE_GRAD_REGBASE_ELEMENTWISE_H
