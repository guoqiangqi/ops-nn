/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been technically reviewed for functional accuracy.
 */

/*!
 * \file l2_normalize_grad_regbase_dx_cross_core.h
 * \brief L2NormalizeGrad cross-core D reduction kernel (TilingKey 7040).
 */
#ifndef L2_NORMALIZE_GRAD_REGBASE_DX_CROSS_CORE_H
#define L2_NORMALIZE_GRAD_REGBASE_DX_CROSS_CORE_H

#include "l2_normalize_grad_regbase_dx_split_d_base.h"

namespace L2NormalizeGrad {

template <typename T_X>
class RegbaseDxCrossCore : public RegbaseDxSplitDBase<T_X> {
    using Base = RegbaseDxSplitDBase<T_X>;
    using Base::cols_;
    using Base::coreIdx_;
    using Base::dxGm_;
    using Base::dyGm_;
    using Base::eps_;
    using Base::FormerProcess;
    using Base::InitSplitDBuffers;
    using Base::inQueueX_;
    using Base::LatterProcess;
    using Base::outQueueDx_;
    using Base::tiling_;
    using Base::tmpSumSqBuf_;
    using Base::tmpSumSBuf_;
    using Base::totalSHi_;
    using Base::totalSLo_;
    using Base::usedCoreNum_;
    using Base::xGm_;
    using Base::yGm_;

public:
    __aicore__ inline RegbaseDxCrossCore(TPipe* pipe, const L2NormalizeGradTilingData* tilingData)
        : Base(pipe, tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR dy, GM_ADDR dx, GM_ADDR workspace)
    {
        coreIdx_ = GetBlockIdx();
        usedCoreNum_ = tiling_->usedCoreNum;
        eps_ = tiling_->eps;
        coresPerGroup_ = tiling_->coresPerGroup;
        shardId_ = coreIdx_ % coresPerGroup_;
        const int64_t group = coreIdx_ / coresPerGroup_;
        const int64_t shardOffset = static_cast<int64_t>(shardId_) * tiling_->coreDimLen;
        const int64_t offset = group * tiling_->dimLen + shardOffset;
        cols_ = Min(tiling_->coreDimLen, tiling_->dimLen - shardOffset);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + offset);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + offset);
        dyGm_.SetGlobalBuffer((__gm__ T_X*)dy + offset);
        dxGm_.SetGlobalBuffer((__gm__ T_X*)dx + offset);
        partialGm_.SetGlobalBuffer((__gm__ float*)workspace + group * coresPerGroup_ * 8);
        InitSplitDBuffers();
    }

    __aicore__ inline void Process()
    {
        FormerProcess(0);
        MergePartials();
        this->template LatterProcess<IsSameType<T_X, float>::value>(0);
    }

private:
    // Each core owns a 32B workspace slot. Publish before the global barrier, then
    // combine in a fixed core order on every core; no atomics or rounded s partials.
    __aicore__ inline void MergePartials()
    {
        constexpr uint32_t slotFloats = 8;
        LocalTensor<float> out = outQueueDx_.template AllocTensor<float>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t i = 0; i < slotFloats; ++i) {
            out.SetValue(i, 0.0f);
        }
        out.SetValue(0, tmpSumSqBuf_.template Get<float>().GetValue(0));
        out.SetValue(1, totalSHi_);
        out.SetValue(2, totalSLo_);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(partialGm_[shardId_ * slotFloats], out, slotFloats);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        outQueueDx_.FreeTensor(out);
        SyncAll();

        LocalTensor<float> partial = inQueueX_.template AllocTensor<float>();
        DataCopy(partial, partialGm_, coresPerGroup_ * slotFloats);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        float sqHi = 0.0f;
        float sqLo = 0.0f;
        float sHi = 0.0f;
        float sLo = 0.0f;
        for (uint32_t i = 0; i < coresPerGroup_; ++i) {
            const uint32_t off = i * slotFloats;
            DfAccumScalar(sqHi, sqLo, partial.GetValue(off), 0.0f);
            DfAccumScalar(sHi, sLo, partial.GetValue(off + 1), partial.GetValue(off + 2));
        }
        inQueueX_.FreeTensor(partial);
        tmpSumSqBuf_.template Get<float>().SetValue(0, sqHi + sqLo);
        tmpSumSBuf_.template Get<float>().SetValue(0, sHi + sLo);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    uint32_t coresPerGroup_ = 0;
    uint32_t shardId_ = 0;
    GlobalTensor<float> partialGm_;
};
} // namespace L2NormalizeGrad
#endif // L2_NORMALIZE_GRAD_REGBASE_DX_CROSS_CORE_H
