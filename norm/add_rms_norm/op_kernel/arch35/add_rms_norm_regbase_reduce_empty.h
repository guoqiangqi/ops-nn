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
 * \file add_rms_norm_regbase_reduce_empty.h
 * \brief 空张量(reduce empty)兜底 kernel: 归一化维 R==0 且外维 A>0 时 rstd=[A,1] 填 NaN,
 *        y/x=[A,0] 空不写。把 rstd 当一维 A 个 fp32, host 多核切分+定每循环元素数,
 *        kernel Duplicate NaN 一次、循环复用 buffer 搬出。
 */

#ifndef ADD_RMS_NORM_REGBASE_REDUCE_EMPTY_H
#define ADD_RMS_NORM_REGBASE_REDUCE_EMPTY_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace AddRmsNorm {
using namespace AscendC;

class KernelAddRmsNormRegBaseReduceEmpty {
public:
    __aicore__ inline KernelAddRmsNormRegBaseReduceEmpty(TPipe* pipe) { pPipe = pipe; }

    __aicore__ inline void Init(GM_ADDR rstd, const AddRMSNormRegbaseReduceEmptyTilingData* tiling)
    {
        usedCoreNum_ = tiling->usedCoreNum;
        rowsPerLoop_ = tiling->rowsPerLoop;
        rowsPerCore_ = tiling->rowsPerCore;
        rowsPerTailCore_ = tiling->rowsPerTailCore;
        tailCoreStartIndex_ = tiling->tailCoreStartIndex;
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= static_cast<int64_t>(usedCoreNum_)) {
            return;
        }
        rowsThisCore_ = (coreIdx < static_cast<int64_t>(tailCoreStartIndex_)) ? rowsPerCore_ : rowsPerTailCore_;
        rowOffset_ = coreIdx * static_cast<int64_t>(rowsPerCore_);
        loopCount_ = (rowsThisCore_ + static_cast<int64_t>(rowsPerLoop_) - 1) / static_cast<int64_t>(rowsPerLoop_);
        tailLen_ = rowsThisCore_ - (loopCount_ - 1) * static_cast<int64_t>(rowsPerLoop_);
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd + rowOffset_, rowsThisCore_);
        pPipe->InitBuffer(outNanQueue_, 1, rowsPerLoop_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= static_cast<int64_t>(usedCoreNum_) || rowsThisCore_ <= 0) {
            return;
        }

        LocalTensor<float> nanLocal = outNanQueue_.AllocTensor<float>();
        float nanVal = AscendC::NumericLimits<float>::QuietNaN();
        Duplicate(nanLocal, nanVal, static_cast<int32_t>(rowsPerLoop_));
        outNanQueue_.EnQue(nanLocal);
        nanLocal = outNanQueue_.DeQue<float>();

        for (int64_t i = 0; i < loopCount_; i++) {
            int64_t curLen = (i == loopCount_ - 1) ? tailLen_ : static_cast<int64_t>(rowsPerLoop_);
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(rstdGm_[i * static_cast<int64_t>(rowsPerLoop_)], nanLocal, copyParams);
        }

        outNanQueue_.FreeTensor(nanLocal);
    }

private:
    TPipe* pPipe = nullptr;
    TQue<QuePosition::VECOUT, 1> outNanQueue_;
    GlobalTensor<float> rstdGm_;
    int64_t usedCoreNum_{0};
    int64_t rowsPerLoop_{0};
    int64_t rowsPerCore_{0};
    int64_t rowsPerTailCore_{0};
    int64_t tailCoreStartIndex_{0};
    int64_t rowsThisCore_{0};
    int64_t rowOffset_{0};
    int64_t loopCount_{0};
    int64_t tailLen_{0};
};
} // namespace AddRmsNorm
#endif // ADD_RMS_NORM_REGBASE_REDUCE_EMPTY_H
