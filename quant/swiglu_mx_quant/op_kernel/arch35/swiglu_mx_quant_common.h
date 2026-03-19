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
 * \file swiglu_mx_quant_common.h
 * \brief Common constants and type traits for SwigluMxQuant MX quantization.
 *        Merged from dynamic_mx_quant_common.h to avoid external header dependency.
 */

#ifndef SWIGLU_MX_QUANT_COMMON_H
#define SWIGLU_MX_QUANT_COMMON_H

#include "kernel_operator.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

// ============================================================
// Type trait: IsSame (compile-time type comparison)
// ============================================================
template <typename Tp, Tp v>
struct IntegralConstant {
    static constexpr Tp value = v;
};
using TrueType = IntegralConstant<bool, true>;
using FalseType = IntegralConstant<bool, false>;

template <typename, typename>
struct IsSame : public FalseType {};
template <typename Tp>
struct IsSame<Tp, Tp> : public TrueType {};

// ============================================================
// Buffer and numeric constants
// ============================================================
constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;

// ============================================================
// BF16 format constants
// ============================================================
constexpr uint16_t BF16_EXP_MASK = 0x7f80;        // BF16 exponent field mask (also INF value)
constexpr uint16_t BF16_NAN_VAL = 0x7f81;          // BF16 custom NAN value
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;         // BF16 bias=127 in exponent field position
constexpr int16_t SHR_NUM_FOR_BF16 = 7;            // Right-shift to extract BF16 exponent
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;  // subnormal boundary for halfScale

// Aliases matching dynamic_mx_quant_common.h names
constexpr uint16_t MAX_EXP_FOR_BF16 = BF16_EXP_MASK;
constexpr uint16_t NAN_CUSTOMIZATION = BF16_NAN_VAL;

// ============================================================
// FP16 constants
// ============================================================
constexpr uint16_t INVALID_FLOAT16 = 0x7c00;       // FP16 INF value
constexpr uint16_t MAX_EXP_FOR_FP16 = 0x7c00;

// ============================================================
// FP8 E8M0 scale constants
// ============================================================
constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00FF;      // E8M0 NAN marker (exponent all-1s)

// ============================================================
// dst_type max exponent in BF16 exponent field
// ============================================================
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;   // E2M1 emax=2, biased=129
constexpr uint16_t FP4_E1M2_MAX_EXP = 0x0000;         // E1M2 emax=0 (special handling)
constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400;         // E4M3 emax=8, biased=135
constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780;         // E5M2 emax=15, biased=142

// ============================================================
// dst_type symbol constants
// ============================================================
constexpr int64_t DST_TYPE_FP8_E5M2 = 35;
constexpr int64_t DST_TYPE_FP8_E4M3FN = 36;
constexpr int64_t DST_TYPE_FP4_E2M1 = 40;
constexpr int64_t DST_TYPE_FP4_E1M2 = 41;

// ============================================================
// MX block size
// ============================================================
constexpr int64_t MX_BLOCK_SIZE = 32;

// ============================================================
// Round mode constants (matching tiling)
// ============================================================
constexpr int64_t MODE_ROUND = 0;
constexpr int64_t MODE_FLOOR = 1;
constexpr int64_t MODE_RINT = 4;

// ============================================================
// FP4 sub-precision constants (for FP16Convert)
// ============================================================
constexpr uint16_t SPECIAL_VALUE_E2M1 = 0x00ff;
constexpr uint16_t SPECIAL_VALUE_E1M2 = 0x007f;
constexpr uint16_t NEW_MANTISSA = 0x0008;

// ============================================================
// Output element count per block
// ============================================================
constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64;       // FP4: 64 elements per DIST_PACK4_B32 store
constexpr int64_t OUT_ELE_NUM_ONE_BLK_FP8 = 32;   // FP8: 32 elements per DIST_NORM_B8 store
constexpr int64_t OUT_ALL = 256;                    // VECTOR_REG_WIDTH for FP8 DIST_NORM_B8

// ============================================================
// cuBLAS mode (scale_alg=1) constants
// ============================================================
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;     // FP32 exponent bias for halfScale in cuBLAS mode
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;         // FP32 INF value / exponent mask
constexpr uint32_t NAN_CUSTOMIZATION_FP32 = 0x7f810000;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;  // E8M0 NAN in FP32 scale domain
constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007f81;    // BF16 NAN packed into 32-bit (for cuBLAS halfScale)
constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;            // FP32 mantissa mask
constexpr int16_t SHR_NUM_FOR_FP32 = 23;                   // Right-shift to extract FP32 exponent
constexpr uint32_t NUMBER_ZERO = 0x00000000;
constexpr uint32_t NUMBER_TWO_FIVE_FOUR = 0x000000fe;      // 254, FP32 exponent upper bound for rounding
constexpr uint32_t NUMBER_HALF = 0x00400000;               // FP32 mantissa threshold for rounding (0.5)
constexpr uint32_t FP8_E4M3_MAX = 0x3b124925;             // float32 bit pattern of 1/448
constexpr uint32_t FP8_E5M2_MAX = 0x37924925;             // float32 bit pattern of 1/57344

// ============================================================
// Misc constants
// ============================================================
constexpr int32_t NEG_ZERO = 0x80000000;
constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
constexpr int64_t DIM2 = 2;

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_COMMON_H
