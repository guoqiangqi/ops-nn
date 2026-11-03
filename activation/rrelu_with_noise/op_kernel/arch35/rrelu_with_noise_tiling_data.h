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
 * \file rrelu_with_noise_tiling_data.h
 * \brief RreluWithNoise TilingData struct definition
 */
#ifndef RRELU_WITH_NOISE_TILING_DATA_H
#define RRELU_WITH_NOISE_TILING_DATA_H

#include <cstdint>

struct RreluWithNoiseTilingData {
    int64_t lower = 0;
    int64_t upper = 0;
    int64_t seed = 0;
    int64_t offset = 0;
    int64_t usedCoreNum = 0;
    int64_t perCoreNum = 0;
    int64_t tailCoreNum = 0;
};

#endif // RRELU_WITH_NOISE_TILING_DATA_H
