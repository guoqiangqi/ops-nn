/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the License for the specific language governing permissions and limitations under the License.
 */

// Conv3Dv2Probe host 侧 dtype 工具(case2/3/4 --dtype 变体与 case9/10/11 共用).
// 仅 host 侧数据构造使用(无 golden/不与任何期望比对, 判据仍是基线轮 bit-exact).
// 注: 本机禁用 _Float16/__fp16 host 语义(编译坑清单), fp16/bf16 位型一律手写位级转换, 保证确定性.

#ifndef CONV3DV2_PROBE_DTYPE_UTIL_H
#define CONV3DV2_PROBE_DTYPE_UTIL_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>

#include "../op_kernel/probe_tiling.h"

/* float -> fp16 位型(IEEE754 binary16, round-to-nearest-even), 手写位级转换(确定性, 不依赖 host half) */
static uint16_t F32ToFp16Bits(float v)
{
    uint32_t f = 0;
    std::memcpy(&f, &v, sizeof(f));
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const uint32_t biasedExp = (f >> 23) & 0xFFu;
    uint32_t man = f & 0x7FFFFFu;
    if (biasedExp == 0xFFu) {  // inf/nan
        return static_cast<uint16_t>(sign | 0x7C00u | (man != 0 ? 0x200u : 0u));
    }
    const int32_t exp = static_cast<int32_t>(biasedExp) - 127 + 15;
    if (exp >= 0x1F) {  // 上溢 -> inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {  // 下溢 -> fp16 非规格数/零
        if (exp < -10) {
            return sign;
        }
        man |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint16_t half = static_cast<uint16_t>(man >> shift);
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t halfWay = 1u << (shift - 1);
        if (rem > halfWay || (rem == halfWay && (half & 1u) != 0u)) {
            half = static_cast<uint16_t>(half + 1u);
        }
        return static_cast<uint16_t>(sign | half);
    }
    uint16_t half = static_cast<uint16_t>((static_cast<uint32_t>(exp) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0u)) {
        half = static_cast<uint16_t>(half + 1u);
    }
    return static_cast<uint16_t>(sign | half);
}

/* float -> bf16 位型(高 16 位, round-to-nearest-even), 确定性 */
static uint16_t F32ToBf16Bits(float v)
{
    uint32_t f = 0;
    std::memcpy(&f, &v, sizeof(f));
    const uint32_t bias = 0x7FFFu + ((f >> 16) & 1u);  // RNE 进位
    return static_cast<uint16_t>((f + bias) >> 16);
}

/* fp 输入区填充: uniform (0,1) 或高斯(mean=0.5, sigma=0.16, 截断到 [0,1], ST GAUSS_ZERO_ONE 语义).
 * dtype 只决定位型(fp16/bf16/fp32), 数值流由 rng 确定(确定性种子由调用方掌握). */
static void FillFpHostRegion(uint8_t* dst, size_t elems, int32_t dtype, std::mt19937_64& rng, bool gauss)
{
    std::uniform_real_distribution<float> distU(0.0f, 1.0f);
    std::normal_distribution<float> distG(0.5f, 0.16f);
    for (size_t i = 0; i < elems; i++) {
        float v = gauss ? distG(rng) : distU(rng);
        if (gauss) {  // 截断到 [0,1]
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        if (dtype == PROBE_DTYPE_FP16) {
            const uint16_t bits = F32ToFp16Bits(v);
            std::memcpy(dst + i * 2, &bits, 2);
        } else if (dtype == PROBE_DTYPE_BF16) {
            const uint16_t bits = F32ToBf16Bits(v);
            std::memcpy(dst + i * 2, &bits, 2);
        } else {  // PROBE_DTYPE_FP32
            std::memcpy(dst + i * 4, &v, 4);
        }
    }
}

/* fp 整数值填充(case2/3/4 fp 变体默认口径): [-val, val] 整数, fp16/bf16/fp32 均可精确表示,
 * 乘累加和在任何累加口径(int32 定点/float)下均精确非零, 保证装载/Mmad 错误可观测(强信号). */
static void FillFpIntHostRegion(uint8_t* dst, size_t elems, int32_t dtype, std::mt19937_64& rng, int32_t val)
{
    std::uniform_int_distribution<int> dist(-val, val);
    for (size_t i = 0; i < elems; i++) {
        const float v = static_cast<float>(dist(rng));
        if (dtype == PROBE_DTYPE_FP16) {
            const uint16_t bits = F32ToFp16Bits(v);
            std::memcpy(dst + i * 2, &bits, 2);
        } else if (dtype == PROBE_DTYPE_BF16) {
            const uint16_t bits = F32ToBf16Bits(v);
            std::memcpy(dst + i * 2, &bits, 2);
        } else {  // PROBE_DTYPE_FP32
            std::memcpy(dst + i * 4, &v, 4);
        }
    }
}

#endif  // CONV3DV2_PROBE_DTYPE_UTIL_H
