/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * FP16 <-> FP32 host-side codec for GE graph harness golden computation.
 * Round-to-nearest-even, with IEEE-754 half semantics. Overflow clamps to
 * the finite max magnitude 65504 (matches Ascend fp16 hardware saturation
 * contract used by this operator's kernel).
 */
#ifndef ACTS_ULQ_INPUT_GRAD_FP16_UTIL_H_
#define ACTS_ULQ_INPUT_GRAD_FP16_UTIL_H_

#include <cstdint>
#include <cmath>

// Decode IEEE-754 half (uint16) to float.
static inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t man = (h & 0x03FFu);
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;  // +/- 0
        } else {
            // subnormal half -> normalized float
            exp = 1;
            while ((man & 0x0400u) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (man << 13);  // inf / nan
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, sizeof(out));
    return out;
}

// Encode float to IEEE-754 half (uint16), round-to-nearest-even.
// Overflow saturates to finite max (0x7BFF = 65504) rather than inf, matching
// the operator's documented fp16 hardware saturation behaviour.
static inline uint16_t FloatToHalf(float value)
{
    uint32_t x;
    __builtin_memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x007FFFFFu;

    if (((x >> 23) & 0xFF) == 0xFF) {
        // inf or nan -> saturate/propagate. For this op we saturate inf to max.
        if (man != 0) {
            return (uint16_t)(sign | 0x7E00u);  // nan
        }
        return (uint16_t)(sign | 0x7BFFu);  // inf -> finite max (saturation)
    }

    if (exp >= 0x1F) {
        // overflow -> saturate to finite max magnitude
        return (uint16_t)(sign | 0x7BFFu);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign;  // underflow to zero
        }
        // subnormal
        man |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t halfMan = man >> shift;
        // round to nearest even
        uint32_t rem = man & ((1u << shift) - 1);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (halfMan & 1u))) {
            halfMan++;
        }
        return (uint16_t)(sign | halfMan);
    }
    uint16_t halfMan = (uint16_t)(man >> 13);
    uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (halfMan & 1u))) {
        halfMan++;
        if (halfMan == 0x400u) {  // mantissa overflow -> bump exponent
            halfMan = 0;
            exp++;
            if (exp >= 0x1F) {
                return (uint16_t)(sign | 0x7BFFu);  // saturate
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | halfMan);
}

#endif  // ACTS_ULQ_INPUT_GRAD_FP16_UTIL_H_
