/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_with_argmax_v3_gather_kernel.h
 * \brief max_pool_with_argmax_v3 gather kernel (thin wrapper over the shared arch35 gather kernel, NDIM=2)
 */
#ifndef MAX_POOL_WITH_ARGMAX_V3_GATHER_KERNEL_H_
#define MAX_POOL_WITH_ARGMAX_V3_GATHER_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_with_argmax_v3_base.h"
#include "../../../pool_with_argmax_common/arch35/max_pool_with_argmax_gather.h"

namespace MaxPoolWithArgmaxV3GatherNameSpace {
using namespace AscendC;

template <typename T1, typename T2, const uint32_t IS_PAD = 0>
class MaxPoolWithArgmaxV3GatherKernel {
public:
    __aicore__ inline MaxPoolWithArgmaxV3GatherKernel(TPipe& pipeIn,
                                                      const MaxPoolWithArgmaxV3GatherTilingData& tilingData)
        : params_(BuildParams(tilingData)), gather_(pipeIn, params_)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax) { gather_.Init(x, y, argmax); }
    __aicore__ inline void Process() { gather_.Process(); }

private:
    __aicore__ inline static MaxPoolWithArgmaxGatherNameSpace::MaxPoolWithArgmaxGatherParams BuildParams(
        const MaxPoolWithArgmaxV3GatherTilingData& tilingData)
    {
        MaxPoolWithArgmaxGatherNameSpace::MaxPoolWithArgmaxGatherParams params;
        params.dInput = 1;
        params.hInput = tilingData.hInput;
        params.wInput = tilingData.wInput;
        params.dOutput = 1;
        params.hOutput = tilingData.hOutput;
        params.wOutput = tilingData.wOutput;
        params.dKernel = 1;
        params.hKernel = tilingData.hKernel;
        params.wKernel = tilingData.wKernel;
        params.dStride = 1;
        params.hStride = tilingData.hStride;
        params.wStride = tilingData.wStride;
        params.padFront = 0;
        params.padTop = tilingData.padTop;
        params.padLeft = tilingData.padLeft;
        params.highAxisInner = tilingData.highAxisInner;
        params.highAxisTail = tilingData.highAxisTail;
        params.highAxisOuter = tilingData.highAxisOuter;
        params.dOutputInner = 1;
        params.dOutputTail = 1;
        params.dOutputOuter = 1;
        params.hOutputInner = tilingData.hOutputInner;
        params.hOutputTail = tilingData.hOutputTail;
        params.hOutputOuter = tilingData.hOutputOuter;
        params.wOutputInner = tilingData.wOutputInner;
        params.wOutputTail = tilingData.wOutputTail;
        params.wOutputOuter = tilingData.wOutputOuter;
        params.normalCoreProcessNum = tilingData.normalCoreProcessNum;
        params.tailCoreProcessNum = tilingData.tailCoreProcessNum;
        params.usedCoreNum = tilingData.usedCoreNum;
        params.inputBufferSize = tilingData.inputBufferSize;
        params.maxValueBufferSize = tilingData.maxValueBufferSize;
        params.argmaxBufferSize = tilingData.argmaxBufferSize;
        params.dDilation = 1;
        params.hDilation = tilingData.hDilation;
        params.wDilation = tilingData.wDilation;
        return params;
    }

private:
    MaxPoolWithArgmaxGatherNameSpace::MaxPoolWithArgmaxGatherParams params_;
    MaxPoolWithArgmaxGatherNameSpace::MaxPoolWithArgmaxGatherKernel<T1, T2, MAX_POOL_GATHER_NDIM_2D, IS_PAD, int32_t,
                                                                    int32_t>
        gather_;
};
} // namespace MaxPoolWithArgmaxV3GatherNameSpace
#endif // MAX_POOL_WITH_ARGMAX_V3_GATHER_KERNEL_H_
