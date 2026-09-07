/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Conv3D DX Host/Device 共用的最小安全算术。
 */
#ifndef CONV3D_DX_SAFE_MATH_H
#define CONV3D_DX_SAFE_MATH_H

#include <cstdint>

#if defined(__CCE_AICORE__)
#include "op_common/op_kernel/math_util.h"
#define CONV3D_DX_SAFE_MATH_INLINE __aicore__ inline
#else
#include <utils/extern_math_util.h>
#include <op_common/op_host/util/math_util.h>
#define CONV3D_DX_SAFE_MATH_INLINE inline
#endif

namespace Conv3DDxSafeMath {

constexpr uint64_t kUint64Max = ~static_cast<uint64_t>(0U);

CONV3D_DX_SAFE_MATH_INLINE bool TryAddU64(uint64_t left, uint64_t right, uint64_t& result)
{
#if defined(__CCE_AICORE__)
    if (left > kUint64Max - right) {
        return false;
    }
    result = left + right;
    return true;
#else
    return !ge::AddOverflow(left, right, result);
#endif
}

CONV3D_DX_SAFE_MATH_INLINE bool TrySubU64(uint64_t left, uint64_t right, uint64_t& result)
{
    if (left < right) {
        return false;
    }
    result = left - right;
    return true;
}

CONV3D_DX_SAFE_MATH_INLINE bool TryMulU64(uint64_t left, uint64_t right, uint64_t& result)
{
#if defined(__CCE_AICORE__)
    const uint32_t leftLow = static_cast<uint32_t>(left);
    const uint32_t leftHigh = static_cast<uint32_t>(left >> 32U);
    const uint32_t rightLow = static_cast<uint32_t>(right);
    const uint32_t rightHigh = static_cast<uint32_t>(right >> 32U);
    if (leftHigh != 0U && rightHigh != 0U) {
        return false;
    }

    const uint64_t lowProduct = static_cast<uint64_t>(leftLow) * rightLow;
    const uint64_t leftCross = static_cast<uint64_t>(leftHigh) * rightLow;
    const uint64_t rightCross = static_cast<uint64_t>(leftLow) * rightHigh;
    uint64_t highWord = lowProduct >> 32U;
    if (!TryAddU64(highWord, leftCross, highWord) ||
        !TryAddU64(highWord, rightCross, highWord) || highWord > (kUint64Max >> 32U)) {
        return false;
    }
    result = (highWord << 32U) | static_cast<uint64_t>(leftLow * rightLow);
    return true;
#else
    return !ge::MulOverflow(left, right, result);
#endif
}

CONV3D_DX_SAFE_MATH_INLINE bool TryCeilAlignU64(
    uint64_t value, uint64_t alignment, uint64_t& result)
{
    if (alignment == 0U) {
        return false;
    }
    result = Ops::Base::FloorAlign(value, alignment);
    return result == value || TryAddU64(result, alignment, result);
}

} // namespace Conv3DDxSafeMath

#undef CONV3D_DX_SAFE_MATH_INLINE

#endif // CONV3D_DX_SAFE_MATH_H
