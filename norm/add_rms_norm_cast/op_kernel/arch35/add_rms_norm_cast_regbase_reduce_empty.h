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
 * \file add_rms_norm_cast_regbase_reduce_empty.h
 * \brief When the normalized dimensions are empty and M is nonzero, fill rstd with NaN.
 */

#ifndef OPS_BUILT_IN_TBE_IMPL_ASCENDC_ADD_RMS_NORM_CAST_REGBASE_REDUCE_EMPTY_H
#define OPS_BUILT_IN_TBE_IMPL_ASCENDC_ADD_RMS_NORM_CAST_REGBASE_REDUCE_EMPTY_H

#include "add_rms_norm_cast_regbase_common.h"

namespace AddRmsNormCast {
using namespace AscendC;

class KernelAddRmsNormCastRegBaseReduceEmpty {
public:
    __aicore__ inline explicit KernelAddRmsNormCastRegBaseReduceEmpty(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR rstd, const AddRmsNormCastRegbaseTilingData* tilingData)
    {
        numM_ = tilingData->numM;
        blockIdx_ = GetBlockIdx();
        blockNum_ = GetBlockNum();
        if (numM_ == 0 || blockIdx_ >= blockNum_) {
            return;
        }

        mPerCore_ = tilingData->mPerCore;
        rowsPerLoop_ = tilingData->baseM;
        rowsThisCore_ = (blockIdx_ == blockNum_ - 1) ? tilingData->mLastCore : mPerCore_;
        if (rowsThisCore_ == 0 || rowsPerLoop_ == 0) {
            return;
        }

        rowOffset_ = blockIdx_ * mPerCore_;
        loopCount_ = CeilDiv(rowsThisCore_, rowsPerLoop_);
        tailRows_ = rowsThisCore_ - (loopCount_ - 1) * rowsPerLoop_;
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd + rowOffset_, rowsThisCore_);

        uint64_t bufferRows = CeilAlign(rowsPerLoop_, AddRmsNormCast::B32_BLOCK_NUM);
        pipe_->InitBuffer(outNanQueue_, 1, bufferRows * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (numM_ == 0 || blockIdx_ >= blockNum_ || rowsThisCore_ == 0 || rowsPerLoop_ == 0) {
            return;
        }

        LocalTensor<float> nanLocal = outNanQueue_.AllocTensor<float>();
        float nanVal = AscendC::NumericLimits<float>::QuietNaN();
        Duplicate(nanLocal, nanVal, static_cast<uint32_t>(rowsPerLoop_));
        outNanQueue_.EnQue(nanLocal);
        nanLocal = outNanQueue_.DeQue<float>();

        for (uint64_t i = 0; i < loopCount_; i++) {
            uint64_t currentRows = (i == loopCount_ - 1) ? tailRows_ : rowsPerLoop_;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(currentRows * sizeof(float));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(rstdGm_[i * rowsPerLoop_], nanLocal, copyParams);
        }

        outNanQueue_.FreeTensor(nanLocal);
    }

private:
    TPipe* pipe_ = nullptr;
    GlobalTensor<float> rstdGm_;
    TQue<QuePosition::VECOUT, 1> outNanQueue_;

    uint64_t numM_{0};
    uint64_t blockIdx_{0};
    uint64_t blockNum_{0};
    uint64_t mPerCore_{0};
    uint64_t rowsThisCore_{0};
    uint64_t rowsPerLoop_{0};
    uint64_t rowOffset_{0};
    uint64_t loopCount_{0};
    uint64_t tailRows_{0};
};
} // namespace AddRmsNormCast

#endif // OPS_BUILT_IN_TBE_IMPL_ASCENDC_ADD_RMS_NORM_CAST_REGBASE_REDUCE_EMPTY_H
