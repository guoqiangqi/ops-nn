// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#ifndef SWIGLU_DUAL_AXIS_POLICY_H
#define SWIGLU_DUAL_AXIS_POLICY_H
#include <cstdint>

namespace SwigluDualAxisPolicy {
// Validated first step. Extend only this predicate when qualifying additional H.
constexpr bool ShareOrigin(int64_t h, bool hasWeight, bool outputOrigin)
{
    return !hasWeight && outputOrigin && h == 384;
}

// Independently qualified scheduling policy: do not derive it from ShareOrigin.
constexpr bool OwnWholeGroups(int64_t h, bool hasWeight, bool outputOrigin,
                              bool hasGroup, int64_t groups, int64_t cores)
{
    return !hasWeight && outputOrigin && h == 384 && hasGroup && groups >= cores;
}

} // namespace SwigluDualAxisPolicy
#endif
