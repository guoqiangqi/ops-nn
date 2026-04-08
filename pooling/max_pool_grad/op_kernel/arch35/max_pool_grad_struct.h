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

#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_struct_common.h"
#include "../pool_grad_common/arch35/pool_grad_struct_common.h"

using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using MaxPoolGradNCHWTilingCommonData = MaxPoolGradWithArgmaxNCHWTilingCommonData;

// // BigKernel专用tiling数据（包含核级变量）
// struct MaxPoolGradNCHWBigKernelTilingData {
//     // 公共tiling数据（UB级）
//     MaxPoolGradWithArgmaxNCHWTilingCommonData common;

//     // 核级变量
//     int64_t ncPerCore; // 每个核处理的nc总数
//     int64_t ncPerUb;   // 每次搬入UB的nc数
//     int64_t ncOuter;   // nc分几次搬入
// };

struct MaxPoolGradNHWCSmallKernelTilingData {
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNHWCTilingCommonData common;

    int64_t hInput = 0;
    int64_t wInput = 0;
    int64_t cInput = 0;

    int64_t inputBufferSize = 0;

    int64_t isPad = 0;
};

#endif // MAX_POOL_GRAD_STRUCT_H
