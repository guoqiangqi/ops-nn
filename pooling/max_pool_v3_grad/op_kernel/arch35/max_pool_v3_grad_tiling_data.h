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
 * \file max_pool_v3_grad_tiling_data.h
 * \brief Tiling data for MaxPoolV3Grad.
 */

#ifndef MAX_POOL_V3_GRAD_TILING_DATA_H_
#define MAX_POOL_V3_GRAD_TILING_DATA_H_

#include <cstdint>

struct MaxPoolV3GradTilingData {
    uint64_t totalInputElements = 0;

    uint64_t n = 0;
    uint64_t c = 0;

    uint64_t hIn = 0;
    uint64_t wIn = 0;
    uint64_t hOut = 0;
    uint64_t wOut = 0;

    uint64_t inHW = 0;
    uint64_t outHW = 0;

    uint64_t kH = 0;
    uint64_t kW = 0;
    uint64_t sH = 0;
    uint64_t sW = 0;

    uint64_t padT = 0;
    uint64_t padL = 0;

    int32_t needCoreNum = 0;
    int32_t inputFormat = 0;  // 0: NCHW, 1: NHWC
};

#endif  // MAX_POOL_V3_GRAD_TILING_DATA_H_
