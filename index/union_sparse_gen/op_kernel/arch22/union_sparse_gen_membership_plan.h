/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UNION_SPARSE_GEN_ARCH22_MEMBERSHIP_PLAN_H
#define UNION_SPARSE_GEN_ARCH22_MEMBERSHIP_PLAN_H
#include <cstdint>

namespace UnionSparseGenA2Plan {
constexpr int64_t kSmallMembershipDomainBlocks = 128;
constexpr int64_t kMaxSort32Records = 32 * 255;
constexpr int32_t kDefaultVectorLanes = 256;
constexpr int64_t VectorScratchBytes(int64_t lanes) { return lanes * 64 + 1024; }
constexpr int64_t kMembershipSortScratchBytes = VectorScratchBytes(kDefaultVectorLanes) + 3 * kDefaultVectorLanes * 4;
enum class Execution { Ordered, MembershipTable, MembershipAdaptive };

// Bound K before rounding/multiplying, including extreme legal storage strides.
#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr bool
    MembershipSortFits(int64_t topK, int64_t width, int64_t residual, int64_t algorithmBytes)
{
    if (topK <= 0 || width <= 0 || residual < 0 || residual > 1 || topK > kMaxSort32Records - residual) {
        return false;
    }
    const int64_t stride = (topK + residual + 31) / 32 * 32;
    return stride <= kMaxSort32Records && width <= kMaxSort32Records / stride &&
           algorithmBytes >= kMembershipSortScratchBytes &&
           stride <= (algorithmBytes - kMembershipSortScratchBytes) / width / 16;
}
#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr int64_t
    MembershipSortStride(int64_t topK, int64_t residual)
{
    return (topK + residual + 31) / 32 * 32;
}
} // namespace UnionSparseGenA2Plan
#endif
