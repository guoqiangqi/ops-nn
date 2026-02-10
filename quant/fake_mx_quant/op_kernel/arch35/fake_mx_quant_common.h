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
 * \file fake_mx_quant_common.h
 * \brief
 */

#ifndef FAKE_MX_QUANT_COMMON_H
#define FAKE_MX_QUANT_COMMON_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "fake_mx_quant_tilingdata.h"

namespace FakeMxQuant {
constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_ZERO = 0;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;
constexpr float DIGIT_ZERO_FLOAT = 0.0;
constexpr float DIGIT_SIX_FLOAT = 6.0;
constexpr float DIGIT_SEVEN_FLOAT = 7.0;
constexpr int64_t DIGIT_EIGHT = 8;

constexpr uint32_t vfLen16 = platform::GetVRegSize() / sizeof(uint16_t);
constexpr uint32_t vfLen16Double = vfLen16 * 2;
constexpr uint32_t vfLen32 = platform::GetVRegSize() / sizeof(uint32_t);
constexpr int64_t UBBlockSize_ = platform::GetUbBlockSize();
constexpr uint16_t elementAfterReduce_ = platform::GetVRegSize() / UBBlockSize_;

constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr int64_t MODE_ROUND = 0;
constexpr int64_t MODE_FLOOR = 1;
constexpr int64_t MODE_RINT = 4;
constexpr float FOUR = 4.0;
constexpr float ONE_FOURTH = 0.25;
constexpr int32_t NEG_ONE = -1;
constexpr uint32_t zeroForAll = 0x00000000;
constexpr uint32_t Exp254 = 0x000000fe;
constexpr uint32_t halfForMan = 0x00400000;

constexpr uint16_t SPECIAL_VALUE_E2M1 = 0x00ff;
constexpr uint16_t SPECIAL_VALUE_E1M2 = 0x007f;
constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
constexpr uint16_t MAX_EXP_FOR_BF16_MAN1 = 0x7fc0;
constexpr uint16_t MAX_EXP_FOR_BF16_MAN2 = 0x7fe0;
constexpr uint16_t ADD_VALUE_FOR_BF16_MAN1 = 0x003f;
constexpr uint16_t ADD_VALUE_FOR_BF16_MAN2 = 0x001f;
// constexpr uint16_t SUB_VALUE_FOR_BF16_MAN1 = 0x00c1;
// constexpr uint16_t SUB_VALUE_FOR_BF16_MAN2 = 0x00e1;
constexpr uint16_t INVALID_FLOAT16 = 0x7c00;
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t FP4_E1M2_MAX_EXP = 0x0000;
constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400; // elem_emax右移7位(BF16E8M7)
constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780;
constexpr uint32_t FP8_E5M2_MAX = 0x37924925; // 1/57344的float32表示 57344是E5M2所能表示的最大值
constexpr uint32_t FP8_E4M3_MAX = 0x3b124925; // 1/448的float32表示 448是E4M3所能表示的最大值
constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
constexpr uint16_t NEW_MANTISSA = 0x0008;
constexpr int32_t NEG_ZERO = 0x80000000;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t FP32_BIAS = 127;
}
#endif // FAKE_MX_QUANT_COMMON_H