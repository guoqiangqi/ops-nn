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
 * \file pool_scalar_compute_common.h
 * \brief Common scalar compute logic for NHWC max_pool_with_argmax operators
 */
#ifndef POOL_SCALAR_COMPUTE_COMMON_H_
#define POOL_SCALAR_COMPUTE_COMMON_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace PoolCommon {

using namespace AscendC;

struct ScalarComputeParams {
    int64_t blockIdx;
    int64_t normalCoreProcessNum;
    int64_t loopNum;
    int64_t hOutputOuter;
    int64_t wOutputOuter;
    int64_t cOutputOuter;
    int64_t cOutputInner;
    int64_t wOutputInner;
    int64_t hOutputInner;
    int64_t nOutputInner;
    int64_t nOutputTail;
    int64_t nOutputOuter;
    int64_t hOutputTail;
    int64_t hOutputOuter;
    int64_t wOutputTail;
    int64_t cOutputTail;
    int64_t hStride;
    int64_t wStride;
    int64_t hKernel;
    int64_t wKernel;
    int64_t cInput;
    int64_t hInput;
    int64_t wInput;
    int64_t hOutput;
    int64_t wOutput;
    int64_t isSplitKernel;
    int64_t hKernelInner;
    int64_t hKernelTail;
    int64_t hKernelOuter;
    int64_t wKernelInner;
    int64_t wKernelTail;
    int64_t wKernelOuter;
    int64_t padTop;
    int64_t padLeft;
    int64_t hKernelIndex;
    int64_t wKernelIndex;
};

struct ScalarComputeResults {
    int64_t nAxisIndex;
    int64_t hAxisIndex;
    int64_t wAxisIndex;
    int64_t cAxisIndex;
    int64_t nOutputActual;
    int64_t hOutputActual;
    int64_t wOutputActual;
    int64_t cOutputActual;
    int64_t cOutputActualAlign;
    int64_t hInputActual;
    int64_t wInputActual;
    int64_t cInputAxisOffset;
    int64_t wInputAxisOffset;
    int64_t hInputAxisOffset;
    int64_t nInputAxisOffset;
    int64_t cOutputAxisOffset;
    int64_t wOutputAxisOffset;
    int64_t hOutputAxisOffset;
    int64_t nOutputAxisOffset;
    int64_t hKernelActual;
    int64_t wKernelActual;
    int64_t hInputActualPad;
    int64_t wInputActualPad;
    int64_t baseBlockLeftOffsetInOcean;
    int64_t baseBlockRightOffsetInOcean;
    int64_t baseBlockTopOffsetInOcean;
    int64_t baseBlockDownOffsetInOcean;
    int64_t xLocalUbOffset;
    int64_t indexWHplanOffset;
};

template <typename T, uint32_t IS_PAD>
__aicore__ inline void ScalarComputeCommon(const ScalarComputeParams& p, ScalarComputeResults& r)
{
    constexpr int32_t BLOCK_SIZE = platform::GetUbBlockSize();

    int64_t baseBlockIdx = p.blockIdx * p.normalCoreProcessNum + p.loopNum;
    int64_t hwc = p.hOutputOuter * p.wOutputOuter * p.cOutputOuter;
    int64_t wc = p.wOutputOuter * p.cOutputOuter;

    r.nAxisIndex = baseBlockIdx / hwc;
    baseBlockIdx = baseBlockIdx % hwc;
    r.hAxisIndex = baseBlockIdx / wc;
    baseBlockIdx = baseBlockIdx % wc;
    r.wAxisIndex = baseBlockIdx / p.cOutputOuter;
    r.cAxisIndex = baseBlockIdx % p.cOutputOuter;

    r.nOutputActual = r.nAxisIndex == (p.nOutputOuter - 1) ? p.nOutputTail : p.nOutputInner;
    r.hOutputActual = r.hAxisIndex == (p.hOutputOuter - 1) ? p.hOutputTail : p.hOutputInner;
    r.wOutputActual = r.wAxisIndex == (p.wOutputOuter - 1) ? p.wOutputTail : p.wOutputInner;
    r.cOutputActual = r.cAxisIndex == (p.cOutputOuter - 1) ? p.cOutputTail : p.cOutputInner;

    r.cOutputActualAlign = ops::Aligned(r.cOutputActual, int64_t(BLOCK_SIZE / sizeof(T)));

    r.hInputActual = (r.hOutputActual - 1) * p.hStride + p.hKernel;
    r.wInputActual = (r.wOutputActual - 1) * p.wStride + p.wKernel;

    r.cInputAxisOffset = r.cAxisIndex * p.cOutputInner;
    r.wInputAxisOffset = (r.wAxisIndex * p.wStride * p.wOutputInner + p.wKernelIndex * p.wKernelInner) * p.cInput;
    r.hInputAxisOffset = (r.hAxisIndex * p.hStride * p.hOutputInner + p.hKernelIndex * p.hKernelInner) * p.wInput *
                         p.cInput;
    r.nInputAxisOffset = r.nAxisIndex * p.nOutputInner * p.hInput * p.wInput * p.cInput;

    r.cOutputAxisOffset = r.cAxisIndex * p.cOutputInner;
    r.wOutputAxisOffset = r.wAxisIndex * p.wOutputInner * p.cInput;
    r.hOutputAxisOffset = r.hAxisIndex * p.hOutputInner * p.wOutput * p.cInput;
    r.nOutputAxisOffset = r.nAxisIndex * p.nOutputInner * p.hOutput * p.wOutput * p.cInput;

    r.hKernelActual = p.hKernel;
    r.wKernelActual = p.wKernel;

    if (p.isSplitKernel == 1) {
        r.wInputActual = p.wKernelIndex == (p.wKernelOuter - 1) ? p.wKernelTail : p.wKernelInner;
        r.hInputActual = p.hKernelIndex == (p.hKernelOuter - 1) ? p.hKernelTail : p.hKernelInner;
        r.hKernelActual = r.hInputActual;
        r.wKernelActual = r.wInputActual;
    }
    r.hInputActualPad = r.hInputActual;
    r.wInputActualPad = r.wInputActual;

    if constexpr (IS_PAD == 1) {
        int64_t topOffset = r.hAxisIndex * p.hOutputInner * p.hStride + p.hKernelIndex * p.hKernelInner - p.padTop;
        int64_t downOffset = r.hAxisIndex * p.hOutputInner * p.hStride + p.hKernelIndex * p.hKernelInner +
                             (r.hOutputActual - 1) * p.hStride + r.hKernelActual - p.hInput - p.padTop;
        int64_t leftOffset = r.wAxisIndex * p.wOutputInner * p.wStride + p.wKernelIndex * p.wKernelInner - p.padLeft;
        int64_t rightOffset = r.wAxisIndex * p.wOutputInner * p.wStride + p.wKernelIndex * p.wKernelInner +
                              (r.wOutputActual - 1) * p.wStride + r.wKernelActual - p.wInput - p.padLeft;

        r.baseBlockLeftOffsetInOcean = leftOffset >= 0 ? 0 : -leftOffset;
        r.baseBlockRightOffsetInOcean = rightOffset >= 0 ? rightOffset : 0;
        r.baseBlockTopOffsetInOcean = topOffset >= 0 ? 0 : -topOffset;
        r.baseBlockDownOffsetInOcean = downOffset >= 0 ? downOffset : 0;

        r.xLocalUbOffset = r.baseBlockTopOffsetInOcean * r.wInputActual * r.cOutputActualAlign +
                           r.baseBlockLeftOffsetInOcean * r.cOutputActualAlign;

        r.hInputActual = r.hInputActual - r.baseBlockTopOffsetInOcean - r.baseBlockDownOffsetInOcean;
        r.wInputActual = r.wInputActual - r.baseBlockLeftOffsetInOcean - r.baseBlockRightOffsetInOcean;

        r.hInputAxisOffset = r.baseBlockTopOffsetInOcean == 0 ? r.hInputAxisOffset - p.padTop * p.wInput * p.cInput : 0;
        r.wInputAxisOffset = r.baseBlockLeftOffsetInOcean == 0 ? r.wInputAxisOffset - p.padLeft * p.cInput : 0;
    }
    r.indexWHplanOffset = (r.hInputAxisOffset + r.wInputAxisOffset) / p.cInput;
}

} // namespace PoolCommon

#endif // POOL_SCALAR_COMPUTE_COMMON_H_
