/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MACAQ_COMMON_MACAQ_HOST_UTIL_HPP
#define MACAQ_COMMON_MACAQ_HOST_UTIL_HPP

#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>

#include <c10/util/Exception.h>

#include "acl/acl.h"

#include "experimental/matmul/common/macaq/macaq_shapes.hpp"

namespace ascend_ops {
namespace MacaqCommon {

constexpr int64_t kScaleBlock = 32;
constexpr int64_t kPreferredSlab = 8192;

#if defined(MACAQ_W4A4_A5)
inline uint32_t GetCubeCoreCount(int32_t deviceIndex)
{
    int64_t cubeCores = 0;
    const aclError status = aclrtGetDeviceInfo(static_cast<uint32_t>(deviceIndex), ACL_DEV_ATTR_CUBE_CORE_NUM,
                                               &cubeCores);
    TORCH_CHECK(status == ACL_SUCCESS, "MACAQ: failed to query the Cube core count for NPU ", deviceIndex,
                " (ACL error ", status, ").");
    TORCH_CHECK(cubeCores > 0 && cubeCores <= std::numeric_limits<uint32_t>::max(),
                "MACAQ: invalid Cube core count ", cubeCores, " for NPU ", deviceIndex, ".");
    return static_cast<uint32_t>(cubeCores);
}
#endif

// Both kernel halves must traverse the same whole tiles and barrier counts.
inline int64_t PickSlabRows(int64_t m, int64_t tile)
{
    int64_t best = 0;
    for (int64_t d = 1; d * d <= m; ++d) {
        if (m % d != 0) {
            continue;
        }
        for (int64_t cand : {d, m / d}) {
            if (cand % tile != 0) {
                continue;
            }
            if (best == 0 || std::llabs(cand - kPreferredSlab) < std::llabs(best - kPreferredSlab)) {
                best = cand;
            }
        }
    }
    return best;
}

inline bool IsShapeSupported(int64_t k, int64_t n)
{
    for (const auto& shape : MACAQ_SHAPES) {
        if (shape.k == k && shape.n == n) {
            return true;
        }
    }
    return false;
}

} // namespace MacaqCommon
} // namespace ascend_ops

#endif // MACAQ_COMMON_MACAQ_HOST_UTIL_HPP
