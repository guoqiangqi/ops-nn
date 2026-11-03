/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_TILING_KEY_H
#define FUSED_MULTI_CONV2D_TILING_KEY_H

#include <cstdint>

namespace FusedMultiConv2dTilingKey {

constexpr uint64_t GENERAL = 0;
constexpr uint32_t FIRST_SEGMENTED = 1U << 0;
constexpr uint32_t SECOND_SEGMENTED = 1U << 1;
constexpr uint32_t FIRST_L0C_PP = 1U << 2;
constexpr uint32_t SECOND_L0C_PP = 1U << 3;
constexpr uint32_t PROFILE_COUNT = 16;

// 编码整宽专用路径；profileMask 的四个位分别选择两层权重分段及 L0C 双槽。
constexpr uint64_t EncodeProfile(uint32_t profileMask) { return 1U + profileMask; }

// 判断权重是否整套驻留或分段交替搬入；segments 为段数，pingPong 为 L0B 双槽开关。
constexpr bool IsProfileWeightStrategy(int segments, int pingPong)
{
    return (segments == 1 && pingPong == 0) || (segments > 1 && pingPong != 0);
}

// 选择有限的整宽执行路径；geometry 为已确定的分块，切列、环形权重及单槽分段使用通用路径。
template <typename Geometry>
inline uint64_t SelectKey(const Geometry& geometry)
{
    if (geometry.nwseg != 1 || geometry.w1Stage != 0 || geometry.w2Stage != 0 ||
        !IsProfileWeightStrategy(geometry.l0bChunks1, geometry.l0bPP1) ||
        !IsProfileWeightStrategy(geometry.l0bChunks2, geometry.l0bPP2)) {
        return GENERAL;
    }
    const uint32_t profileMask = (geometry.l0bChunks1 > 1 ? FIRST_SEGMENTED : 0U) |
                                 (geometry.l0bChunks2 > 1 ? SECOND_SEGMENTED : 0U) |
                                 (geometry.l0cStride != 0 ? FIRST_L0C_PP : 0U) |
                                 (geometry.l0cStride2 != 0 ? SECOND_L0C_PP : 0U);
    return EncodeProfile(profileMask);
}

} // namespace FusedMultiConv2dTilingKey

#endif
