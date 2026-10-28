/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RMS_NORM_QUANT_V2_REDUCE_EMPTY_H_
#define RMS_NORM_QUANT_V2_REDUCE_EMPTY_H_

#include "kernel_operator.h"
#include "rms_norm_quant_v2_tiling_data.h"

namespace RmsNormQuantV2 {
class RmsNormQuantV2ReduceEmpty {
public:
    __aicore__ inline explicit RmsNormQuantV2ReduceEmpty(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR rstd, const RmsNormQuantV2RegbaseEmptyTilingData* tiling)
    {
        tiling_ = tiling;
        offset_ = AscendC::GetBlockIdx() * tiling_->perCoreElements;
        if (offset_ >= tiling_->rstdElements) {
            return;
        }
        const uint64_t remaining = tiling_->rstdElements - offset_;
        count_ = tiling_->perCoreElements < remaining ? tiling_->perCoreElements : remaining;
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd);
        pipe_->InitBuffer(outQueue_, 1, CHUNK_ELEMENTS * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (count_ == 0) {
            return;
        }
        auto nanLocal = outQueue_.AllocTensor<float>();
        AscendC::Duplicate(nanLocal, AscendC::NumericLimits<float>::QuietNaN(), CHUNK_ELEMENTS);
        outQueue_.EnQue(nanLocal);
        nanLocal = outQueue_.DeQue<float>();
        if (tiling_->nonContiguous != 0) {
            for (uint64_t index = offset_; index < offset_ + count_; ++index) {
                uint64_t remaining = index;
                uint64_t physicalIndex = 0;
                for (uint64_t axis = tiling_->rstdRank; axis > 0; --axis) {
                    physicalIndex += (remaining % tiling_->rstdShape[axis - 1]) * tiling_->rstdStrides[axis - 1];
                    remaining /= tiling_->rstdShape[axis - 1];
                }
                const AscendC::DataCopyExtParams copy{1, sizeof(float), 0, 0, 0};
                AscendC::DataCopyPad(rstdGm_[physicalIndex], nanLocal, copy);
            }
        } else {
            for (uint64_t processed = 0; processed < count_; processed += CHUNK_ELEMENTS) {
                const auto remaining = count_ - processed;
                const auto length = CHUNK_ELEMENTS < remaining ? CHUNK_ELEMENTS : remaining;
                const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(length * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(rstdGm_[offset_ + processed], nanLocal, copy);
            }
        }
        outQueue_.FreeTensor(nanLocal);
    }

private:
    static constexpr uint64_t CHUNK_ELEMENTS = 1024;
    AscendC::TPipe* pipe_;
    const RmsNormQuantV2RegbaseEmptyTilingData* tiling_;
    AscendC::GlobalTensor<float> rstdGm_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueue_;
    uint64_t offset_{0};
    uint64_t count_{0};
};
} // namespace RmsNormQuantV2
#endif
