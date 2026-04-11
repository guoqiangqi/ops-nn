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
 * \file dynamic_mx_quant_with_dual_axis_common.h
 * \brief
 */

#ifndef DYNAMIC_DUAL_LEVEL_MX_QUANT_COMMON_H
#define DYNAMIC_DUAL_LEVEL_MX_QUANT_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace DynamicDualLevelMxQuant {
using namespace AscendC;

constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_EIGHT = 8;
constexpr int64_t DIGIT_32 = 32;
constexpr int64_t DIGIT_40 = 40;
constexpr int64_t DIGIT_64 = 64;
constexpr int64_t DIGIT_128 = 128;
constexpr int64_t DIGIT_256 = 256;
constexpr int64_t DIGIT_384 = 384;
constexpr uint16_t ABS_FOR_UINT16 = 0x7fff;
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;     // 0111 1111 1000 0001
constexpr uint16_t NAN_FOR_FP8_E8M0 = 0x00ff;      // 0000 0000 1111 1111
constexpr uint16_t NAN_FOR_FP16 = 0xffff;          // 1111 1111 1111 1111
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040; // 0000 0000 0100 0000
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr uint8_t FP4_E2M1_MAX_EXP = 0x02;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;        // 0111 1111 0000 0000
constexpr uint32_t FP4_E2M1_MAX = 0x3e2aaaab;     // 1/6的float32表示 6是E2M1所能表示的最大值
constexpr uint16_t INF_FOR_BF16 = 0x7f80;         // 0111 1111 1000 0000
constexpr uint16_t INF_FOR_FP16 = 0x7c00;         // 0111 1100 0000 0000
constexpr uint32_t INVALID_FOR_FP32 = 0x00800000; // 0000 0000 1000 0000 2^(-126)
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t NEG_ONE = -1;
constexpr int32_t NEG_ZERO = 0x80000000;

} // namespace DynamicDualLevelMxQuant
#endif // DYNAMIC_DUAL_LEVEL_MX_QUANT_COMMON_H
