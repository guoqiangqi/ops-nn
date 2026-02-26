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
 * \file conv_tiling_flags.h
 * \brief Bitfield structs and unions for tiling flags and register parameters
 */

#ifndef CONV_TILING_FLAGS_H
#define CONV_TILING_FLAGS_H

// Bitfield struct for tiling flags (packed into uint32_t)
// Bit layout:
//  0: biasFullLoadFlag
//  1: fixpParamsFullLoadFlag
//  2: hf32Enable
//  3: hf32TransMode
//  4: hasBias
//  5: hasScale
//  6: dualOutput
//  7-8: quantMode0
//  9-10: reluMode0
//  11-12: clipMode0
//  13-14: quantMode1
//  15-16: reluMode1
//  17-18: clipMode1
//  19-20: roundMode
//  21: iterateMNOrder
//  22-31: reserved
struct ConvTilingFlags {
    uint32_t biasFullLoadFlag      : 1;  // bit 0
    uint32_t fixpParamsFullLoadFlag: 1;  // bit 1
    uint32_t hf32Enable            : 1;  // bit 2
    uint32_t hf32TransMode         : 1;  // bit 3
    uint32_t hasBias               : 1;  // bit 4
    uint32_t hasScale              : 1;  // bit 5
    uint32_t dualOutput            : 1;  // bit 6
    uint32_t quantMode0            : 2;  // bits 7-8
    uint32_t reluMode0             : 2;  // bits 9-10
    uint32_t clipMode0             : 2;  // bits 11-12
    uint32_t quantMode1            : 2;  // bits 13-14
    uint32_t reluMode1             : 2;  // bits 15-16
    uint32_t clipMode1             : 2;  // bits 17-18
    uint32_t roundMode             : 2;  // bits 19-20
    uint32_t iterateMNOrder        : 1;  // bit 21
    uint32_t reserved              : 10; // bits 22-31
};

// Union to allow both struct field access and uint32_t value access
union ConvTilingFlagsUnion {
    ConvTilingFlags flags;
    uint32_t value;
};

#include "conv_register_bitfields.h"

// Helper macros for accessing flags from tiling struct (using union)
#define CONV_TILING_BIAS_FULL_LOAD_FLAG(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.biasFullLoadFlag)
#define CONV_TILING_FIXP_PARAMS_FULL_LOAD_FLAG(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.fixpParamsFullLoadFlag)
#define CONV_TILING_HF32_ENABLE(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.hf32Enable)
#define CONV_TILING_HF32_TRANS_MODE(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.hf32TransMode)
#define CONV_TILING_HAS_BIAS(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.hasBias)
#define CONV_TILING_HAS_SCALE(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.hasScale)
#define CONV_TILING_DUAL_OUTPUT(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.dualOutput)
#define CONV_TILING_QUANT_MODE0(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.quantMode0)
#define CONV_TILING_RELU_MODE0(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.reluMode0)
#define CONV_TILING_CLIP_MODE0(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.clipMode0)
#define CONV_TILING_QUANT_MODE1(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.quantMode1)
#define CONV_TILING_RELU_MODE1(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.reluMode1)
#define CONV_TILING_CLIP_MODE1(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.clipMode1)
#define CONV_TILING_ROUND_MODE(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.roundMode)
#define CONV_TILING_ITERATE_MN_ORDER(tiling) \
    (reinterpret_cast<const ConvTilingFlagsUnion*>(&(tiling)->flags)->flags.iterateMNOrder)

#endif // CONV_TILING_FLAGS_H
