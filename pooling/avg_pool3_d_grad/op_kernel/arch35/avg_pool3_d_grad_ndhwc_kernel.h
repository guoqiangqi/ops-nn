/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool3_d_grad_ndhwc_kernel.h
 * \brief NDHWC kernel for 3D average pooling backward (arch35).
 */

#ifndef AVG_POOL3_D_GRAD_NDHWC_KERNEL_H_
#define AVG_POOL3_D_GRAD_NDHWC_KERNEL_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "avg_pool3_d_grad_base.h"
#include "avg_pool3_d_grad_tiling_data.h"

namespace AvgPool3DGradNDHWCNameSpace {
using namespace AscendC;
using namespace AvgPool3DGrad;
constexpr static int64_t V_REG_SIZE = platform::GetVRegSize();

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
class AvgPool3DGradNDHWC {
public:
    __aicore__ inline AvgPool3DGradNDHWC(TPipe* pipe, const AvgPool3DGradNDHWCTilingData* __restrict tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}
    ~AvgPool3DGradNDHWC() {}
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR output);
    __aicore__ inline void Process();

private:
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TBuf<QuePosition::VECCALC> helpBufT3_;
    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;
    const AvgPool3DGradNDHWCTilingData* tilingData_;

    uint32_t blockIdx_ = 0;
    int64_t curCoreProcessNum_ = 1;
    int64_t gradPlaneSize_ = 1;
    int64_t outputPlaneSize_ = 1;
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = platform::GetUbBlockSize() / sizeof(T1);
};

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Init(GM_ADDR grads,
                                                                                                   GM_ADDR output)
{
    blockIdx_ = GetBlockIdx();
    gradPlaneSize_ = tilingData_->dGrad * tilingData_->hGrad * tilingData_->wGrad;
    outputPlaneSize_ = tilingData_->dOutput * tilingData_->hOutput * tilingData_->wOutput;
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }
    curCoreProcessNum_ = (blockIdx_ + 1 == tilingData_->usedCoreNum) ? tilingData_->tailCoreProcessNum :
                                                                       tilingData_->normalCoreProcessNum;
    gradGm_.SetGlobalBuffer((__gm__ T1*)grads);
    yGm_.SetGlobalBuffer((__gm__ T1*)output);
    pipe_->InitBuffer(gradQue_, BUFFER_NUM, tilingData_->inputGradBufferSize);
    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->outputBufferSize);
    pipe_->InitBuffer(helpBuf_, HELP_BUFFER);
    pipe_->InitBuffer(helpBufT3_, HELP_BUFFER_T3);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Process()
{
    // TODO: NDHWC SIMD kernel to be implemented.
}

} // namespace AvgPool3DGradNDHWCNameSpace
#endif // AVG_POOL3_D_GRAD_NDHWC_KERNEL_H_