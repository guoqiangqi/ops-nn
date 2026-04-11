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
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81; // 0111 1111 1000 0001
constexpr uint16_t NAN_FOR_FP8_E8M0 = 0x00ff;  // 0000 0000 1111 1111
constexpr uint16_t NAN_FOR_FP16 = 0xffff;      // 1111 1111 1111 1111
constexpr uint16_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040; // 0000 0000 0100 0000
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr int16_t SHR_NUM_16 = 16;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr uint8_t FP4_E2M1_MAX_EXP = 0x02;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint8_t FP4_E1M2_MAX_EXP = 0x00;
constexpr uint16_t FP4_E1M2_BF16_MAX_EXP = 0x0000;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;           // 0111 1111 0000 0000
constexpr uint32_t FP4_E2M1_MAX_UINT32 = 0x3e2aaaab; // 1/6的float32位表示
constexpr uint32_t FP4_E1M2_MAX_UINT32 = 0x3f600000; // 1/1.75的float32位表示
constexpr float FP4_E2M1_MAX = 1.0f / 6.0f;          // 1/6，E2M1所能表示的最大值
constexpr float FP4_E1M2_MAX = 1.0f / 1.75f;         // 1/1.75的float32表示 1.75是E1M2所能表示的最大值
constexpr float FP4_E1M2_MAX_OPT = 1.0f / 7.0f;         // 1/1.75 * 4，E1M2所能表示的最大值 再乘2的幂次方，此处先用2,解决优化模板中
constexpr uint16_t INF_FOR_BF16 = 0x7f80;            // 0111 1111 1000 0000
constexpr uint16_t INF_FOR_FP16 = 0x7c00;            // 0111 1100 0000 0000
constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;        // BF16最大指数掩码
constexpr uint16_t INVALID_FLOAT16 = 0x7c00;         // FP16的INF/NAN掩码
constexpr uint32_t INVALID_FOR_FP32 = 0x00800000;    // 0000 0000 1000 0000 2^(-126)
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x7f000000; // cuBLAS路径使用的FP32偏移
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t NEG_ONE = -1;
constexpr int32_t NEG_ZERO = 0x80000000;
constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff; // 16位绝对值掩码
constexpr uint32_t MAN_MASK_FP32 = 0x007fffff;  // FP32尾数掩码
constexpr uint32_t NUMBER_ZERO = 0x00000000;
constexpr uint32_t NUMBER_TWO_FIVE_FOUR = 0x000000fe;
constexpr uint32_t NUMBER_HALF = 0x00400000;
constexpr uint16_t ONE_BIT_FOR_E2M1_MANTISSA = 0x00c1; // E2M1尾数进位值 (dstTypeMax=6.0)
constexpr uint16_t TWO_BIT_FOR_E2M1_MANTISSA = 0x00e1; // E2M1尾数进位值 (dstTypeMax=7.0)
constexpr uint16_t BIT_FOR_E1M2_MANTISSA = 0xfff1;     // E1M2尾数进位值 (dstTypeMax=1.875)
constexpr float FLOAT_SIX = 6.0f;
constexpr float FLOAT_SEVEN = 7.0f;
constexpr float FLOAT_ONE_POINT_SEVEN_FIVE = 1.75f;
constexpr float FLOAT_ONE_POINT_EIGHT_SEVEN_FIVE = 1.875f;
constexpr float FLOAT_ZERO = 0.0f;
constexpr float FOUR = 4.0f;
constexpr float ONE_FOURTH = 0.25f;
constexpr uint16_t elementAfterReduce_ = 8; // ReduceMax后元素数量
constexpr uint16_t vfLen16 = 128;           // 16位向量长度
constexpr uint16_t vfLen32 = 64;            // 32位向量长度
constexpr uint16_t vfLen16Double = 256;     // 16位双向量长度

} // namespace DynamicDualLevelMxQuant
#endif // DYNAMIC_DUAL_LEVEL_MX_QUANT_COMMON_H
