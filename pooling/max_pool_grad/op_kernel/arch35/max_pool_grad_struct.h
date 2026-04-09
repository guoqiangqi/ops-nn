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
 * \file max_pool_grad_struct.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_STRUCT_H
#define MAX_POOL_GRAD_STRUCT_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "ascendc/host_api/tiling/template_argument.h"

namespace MaxPoolGradNHWCNameSpace {

#define TPL_INT32 1
#define TPL_INT64 2

ASCENDC_TPL_ARGS_DECL(
    MaxPoolGrad, ASCENDC_TPL_DTYPE_DECL(INDEX_DTYPE, TPL_INT32, TPL_INT64), ASCENDC_TPL_BOOL_DECL(IS_SIMT, 0, 1),
    ASCENDC_TPL_BOOL_DECL(IS_CHANNEL_LAST, 0, 1), ASCENDC_TPL_BOOL_DECL(IS_BIGGER_THAN_INT32, 0, 1),
    ASCENDC_TPL_BOOL_DECL(IS_BIG_KERNEL, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_DTYPE_SEL(INDEX_DTYPE, TPL_INT32),
        ASCENDC_TPL_BOOL_SEL(IS_SIMT, 0, 1), ASCENDC_TPL_BOOL_SEL(IS_CHANNEL_LAST, 0, 1),
        ASCENDC_TPL_BOOL_SEL(IS_BIGGER_THAN_INT32, 0, 1), ASCENDC_TPL_BOOL_SEL(IS_BIG_KERNEL, 0, 1)),

    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_DTYPE_SEL(INDEX_DTYPE, TPL_INT64),
        ASCENDC_TPL_BOOL_SEL(IS_SIMT, 0, 1), ASCENDC_TPL_BOOL_SEL(IS_CHANNEL_LAST, 0, 1),
        ASCENDC_TPL_BOOL_SEL(IS_BIGGER_THAN_INT32, 0, 1), ASCENDC_TPL_BOOL_SEL(IS_BIG_KERNEL, 0, 1)));

class MaxPoolGradNHWCTilingData {
public:
    int64_t hArgmax = 0;
    int64_t wArgmax = 0;
    int64_t cOutput = 0;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
    int64_t hKernel = 0;
    int64_t wKernel = 0;
    int64_t hStride = 0;
    int64_t wStride = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t nOutputInner = 0;
    int64_t nOutputTail = 0;
    int64_t nOutputOuter = 0;
    int64_t hOutputInner = 0;
    int64_t hOutputTail = 0;
    int64_t hOutputOuter = 0;
    int64_t wOutputInner = 0;
    int64_t wOutputTail = 0;
    int64_t wOutputOuter = 0;
    int64_t cOutputInner = 0;
    int64_t cOutputTail = 0;
    int64_t cOutputOuter = 0;
    int64_t normalCoreProcessNum = 0;
    int64_t tailCoreProcessNum = 0;
    int64_t usedCoreNum = 0;
    int64_t outputBufferSize = 0;
    int64_t gradBufferSize = 0;
    int64_t argmaxBufferSize = 0;
    int64_t hProBatchSize = 0;
    int64_t wProBatchSize = 0;
    int64_t tilingKey = 0;
};

class MaxPoolGradSimtTilingData {
public:
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t ceilMode = 0;
};

struct MaxPoolGradNHWCSmallKernelTilingData {
    MaxPoolGradNHWCTilingData common;

    int64_t hInput = 0;
    int64_t wInput = 0;
    int64_t cInput = 0;

    int64_t inputBufferSize = 0;

    int64_t isPad = 0;
};

} // namespace MaxPoolGradNHWCNameSpace
#endif // MAX_POOL_GRAD_STRUCT_H