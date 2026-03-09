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
 * \file adaptive_avg_pool2d_struct.h
 * \brief adaptive_avg_pool2d_struct
 */
#ifndef ADAPTIVE_AVG_POOL2D_STRUCT_H_
#define ADAPTIVE_AVG_POOL2D_STRUCT_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "ascendc/host_api/tiling/template_argument.h"

namespace AdaptiveAvgPool2dOp {

#define TPL_UINT32 1
#define TPL_UINT64 2

ASCENDC_TPL_ARGS_DECL(AdaptiveAvgPool2d,
    ASCENDC_TPL_DTYPE_DECL(DIV_MODE, TPL_UINT32, TPL_UINT64),
    ASCENDC_TPL_BOOL_DECL(IS_SIMT, 0, 1),
    ASCENDC_TPL_BOOL_DECL(IS_BIG_KERNEL, 0, 1),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DTYPE_SEL(DIV_MODE, TPL_UINT32, TPL_UINT64),
        ASCENDC_TPL_BOOL_SEL(IS_SIMT, 0, 1),
        ASCENDC_TPL_BOOL_SEL(IS_BIG_KERNEL, 0),
    ),

    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DTYPE_SEL(DIV_MODE, TPL_UINT32, TPL_UINT64),
        ASCENDC_TPL_BOOL_SEL(IS_SIMT, 0),
        ASCENDC_TPL_BOOL_SEL(IS_BIG_KERNEL, 0, 1)
    )
);

struct AdaptivePool2DSimtTilingData {
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
};

class AdaptivePool2dBigKernelTilingData {
public:
    int64_t nc = 1;
    int64_t dInDim = 1;
    int64_t hInDim = 1;
    int64_t wInDim = 1;
    int64_t dOutDim = 1;
    int64_t hOutDim = 1;
    int64_t wOutDim = 1;
    int64_t blockFactor = 1;
    int64_t blockTail = 1;
    int64_t totalIdx = 1;
    int64_t coreNums = 1;
    int64_t maxCount = 1;
    int64_t batchCount = 1;
};

} // namespace AdaptiveAvgPool2dOp
#endif  // ADAPTIVE_AVG_POOL2D_STRUCT_H_