/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /* !
 * \file adaptive_pool2d_tiling_struct.h
 * \brief adaptive_pool2d tiling data
 */

#ifndef ADAPTIVE_POOL_2D_WITH_TILING_DATA_H
#define ADAPTIVE_POOL_2D_WITH_TILING_DATA_H

#include "ascendc/host_api/tiling/template_argument.h"

namespace AdaptivePool2DTiling{

#define TPL_INT32_UINT32 0
#define TPL_INT64_UINT64 1
#define TPL_SMALL_KERNEL 0
#define TPL_BIG_KERNEL 1
#define TPL_SIMT_KERNEL 2

ASCENDC_TPL_ARGS_DECL(AdaptiveAvgPool2d,
    ASCENDC_TPL_UINT_DECL(TEMPLATE_MODE, 2, ASCENDC_TPL_UI_LIST, TPL_SMALL_KERNEL, TPL_BIG_KERNEL, TPL_SIMT_KERNEL),
    ASCENDC_TPL_UINT_DECL(DTYPE_MODE, 3, ASCENDC_TPL_UI_LIST, TPL_INT32_UINT32, TPL_INT64_UINT64),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_SIMT_KERNEL),
        ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, TPL_INT32_UINT32, TPL_INT64_UINT64)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_BIG_KERNEL),
        ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, TPL_INT32_UINT32)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_SMALL_KERNEL),
        ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, TPL_INT32_UINT32, TPL_INT64_UINT64),
        ASCENDC_TPL_TILING_STRUCT_SEL(AdaptivePool2dSmallKernelTilingData))
);

class AdaptivePool2dTilingData {
public:
    int64_t hIn = 1;
    int64_t wIn = 1;
};

class AdaptivePool2dSmallKernelTilingData {
public:
    int64_t hIn = 1;
    int64_t wIn = 1;
    int64_t hOut = 1;
    int64_t wOut = 1;
    int64_t useCoreNum = 1;
    int64_t blockFactor = 1;
    int64_t blockTail = 1;
    int64_t ncFactor = 1;
    int64_t hoFactor = 1;
    int64_t woFactor = 1;
    int64_t ncOuter = 1;
    int64_t hoOuter = 1;
    int64_t woOuter = 1;
    int64_t ncTail = 1;
    int64_t hoTail = 1;
    int64_t woTail = 1;
    int64_t inputQueSize = 1;
    int64_t resQueSize = 1;
    int64_t resTransQueSize = 1;
    int64_t maxDimOut = 1;
};

}

#endif