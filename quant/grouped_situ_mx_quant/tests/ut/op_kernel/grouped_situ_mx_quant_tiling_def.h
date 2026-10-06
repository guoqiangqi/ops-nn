/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUPED_SITU_MX_QUANT_TILING_DEF_H_
#define GROUPED_SITU_MX_QUANT_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"
#include "../../../op_kernel/arch35/grouped_situ_mx_quant_tiling_data.h"
#include "kernel_fp16.h"
#include "kernel_bf16.h"
#include "kernel_fp8_e4m3.h"
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstring>

#define __CCE_UT_TEST__

// 本文件经 -include 强制注入 UT 各 TU（含纳入 kernel 源的 UT TU），提供：
// 1. GET_TILING_DATA_WITH_STRUCT 的宿主侧实现：从 tiling GM 内存按字节搬运到平铺
//    结构体，与设备侧语义一致；
// 2. MXFP8 量化契约的纯函数实现（指数域提取 / 组 scale 与 recip / e4m3fn RTNE+SAT
//    cast），供 VF 标量等价实现与 golden 比对共用。

template <typename T>
inline void InitTilingDataMock(uint8_t* tiling, T* const_data)
{
    memcpy(const_data, tiling, sizeof(T));
};

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingDataMock<tiling_struct>(tiling_arg, &tiling_data)

// ---------------------------------------------------------------------------
// MXFP8(e4m3fn, group=32) 量化契约（与 kernel 三遍 VF 的数值语义逐位对应）
// ---------------------------------------------------------------------------
namespace grouped_situ_mx_quant_ut {
constexpr int64_t QUANT_BLOCK = 32;               // MXFP8 group_size
constexpr uint16_t BF16_MAX_EXP = 0x7F80u;        // bf16 指数域掩码（E8M7 视图）
constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400u;    // e4m3 emax=8 的指数域值
constexpr uint16_t BF16_EXP_BIAS = 0x7F00u;       // recip 位域基准
constexpr uint16_t BF16_NAN_CUSTOM = 0x7F81u;     // NaN 组的 recip 位域
constexpr uint16_t FP8_DEFAULT_MAX_EXP = 0x00FFu; // NaN/Inf 组的 scale 字节
constexpr uint16_t BF16_SPECIAL_EXP_THRESHOLD = 0x0040u;
constexpr uint16_t FP16_INVALID = 0x7C00u;

template <typename T>
inline uint16_t BitsOf(T v)
{
    uint16_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

// bf16 位域 -> float（精确）
inline float Bf16BitsToFloat(uint16_t bits)
{
    const uint32_t f32Bits = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    memcpy(&f, &f32Bits, sizeof(f));
    return f;
}

// fp32 -> e4m3fn 字节（RTNE + 饱和 448；SAT 语义下 NaN -> 0x00）
inline uint8_t CastFp8E4m3Fn(float v)
{
    if (std::isnan(v)) {
        return 0x00u;
    }
    const uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    const float a = std::fabs(v);
    if (a >= 464.0f) { // (448 + 512) / 2 以上的值饱和到最大正常值 448
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (a == 0.0f) {
        return sign;
    }
    int exp2 = 0;
    float m = std::frexp(a, &exp2); // a = m * 2^exp2, m ∈ [0.5, 1)
    int p = exp2 - 1;               // a = (1 + f) * 2^p
    if (p + 7 < 1) {                // 次正常：a = M * 2^-9, M ∈ [1, 8)
        const double scaled = static_cast<double>(a) * 512.0;
        double m3 = std::floor(scaled);
        const double frac = scaled - m3;
        if (frac > 0.5 || (frac == 0.5 && std::fmod(m3, 2.0) != 0.0)) {
            m3 += 1.0;
        }
        if (m3 >= 8.0) { // 次正常进位到最小正常值
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | static_cast<int>(m3));
    }
    const double f = static_cast<double>(2.0f * m - 1.0f) * 8.0; // 尾码 ∈ [0, 8)
    int m3 = static_cast<int>(std::floor(f));
    const double frac = f - static_cast<double>(m3);
    if (frac > 0.5 || (frac == 0.5 && (m3 % 2 != 0))) {
        m3 += 1;
    }
    if (m3 >= 8) { // 尾码进位
        m3 = 0;
        p += 1;
    }
    if (p + 7 > 15) { // 上溢（464 阈值已拦截，防御保留）
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(((p + 7) << 3) | m3));
}

// 第一遍契约：T 域单元素的 bf16 指数域（fp16 先 CAST_TRUNC 转 bf16，Inf/NaN 强制 0x7F80）
inline uint16_t ExpFieldOf(bfloat16_t v) { return static_cast<uint16_t>(BitsOf(v) & BF16_MAX_EXP); }

inline uint16_t ExpFieldOf(half v)
{
    const uint16_t bits = BitsOf(v);
    if ((bits & FP16_INVALID) == FP16_INVALID) {
        return BF16_MAX_EXP;
    }
    const float f = static_cast<float>(v);
    uint32_t f32Bits = 0;
    memcpy(&f32Bits, &f, sizeof(f32Bits));
    return static_cast<uint16_t>((f32Bits >> 16) & BF16_MAX_EXP);
}

// 第二遍契约：组指数域 -> (scale 字节, recip 位域)
inline void ScaleOfGroup(uint16_t field, uint8_t& scaleByte, uint16_t& recipBits)
{
    const bool isNan = (field == BF16_MAX_EXP);
    if (field <= FP8_E4M3_MAX_EXP) {
        field = FP8_E4M3_MAX_EXP; // clamp up（NaN 的 0x7F80 不受影响）
    }
    const uint16_t shared = static_cast<uint16_t>(field - FP8_E4M3_MAX_EXP);
    scaleByte = static_cast<uint8_t>((shared >> 7) & 0xFFu);
    if (isNan) {
        scaleByte = static_cast<uint8_t>(FP8_DEFAULT_MAX_EXP);
        recipBits = BF16_NAN_CUSTOM;
    } else {
        recipBits = static_cast<uint16_t>(BF16_EXP_BIAS - shared);
        if (shared == 0) {
            recipBits = 0;
        } else if (shared == BF16_EXP_BIAS) {
            recipBits = BF16_SPECIAL_EXP_THRESHOLD;
        }
    }
}
} // namespace grouped_situ_mx_quant_ut

// Default dtype macros — can be overridden per test via #undef/#define
#define DTYPE_X bfloat16_t
#define DTYPE_Y fp8_e4m3fn_t

#endif // GROUPED_SITU_MX_QUANT_TILING_DEF_H_
