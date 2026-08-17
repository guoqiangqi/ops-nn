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
 * \file pool_divisor_common.h
 * \brief Common divisor parameter struct for pool operators (2D and 3D)
 */

#ifndef POOL_DIVISOR_COMMON_H_
#define POOL_DIVISOR_COMMON_H_

#include <cstdint>

namespace PoolCommon {

struct PoolDivisorParams {
    int64_t kD = 0;
    int64_t kH = 0;
    int64_t kW = 0;
    int64_t sD = 0;
    int64_t sH = 0;
    int64_t sW = 0;
    int64_t frontPad = 0;
    int64_t backendPad = 0;
    int64_t topPad = 0;
    int64_t bottomPad = 0;
    int64_t leftPad = 0;
    int64_t rightPad = 0;
    int64_t outD = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    int64_t dIn = 0;
    int64_t hIn = 0;
    int64_t wIn = 0;
    int64_t dD = 0;
    int64_t dH = 0;
    int64_t dW = 0;
};

} // namespace PoolCommon

#endif // POOL_DIVISOR_COMMON_H_
