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
 * \file rms_norm_s_dynamic_mx_quant_common.h
 * \brief MX quantization utility functions for the fused RmsNorm+MxQuant kernel.
 *        Patterns adapted from dynamic_mx_quant_common.h.
 */
#ifndef RMS_NORM_S_DYNAMIC_MX_QUANT_COMMON_H
#define RMS_NORM_S_DYNAMIC_MX_QUANT_COMMON_H

#include "kernel_operator.h"

namespace RmsNormSDynMxQ {
using namespace AscendC;
using namespace AscendC::MicroAPI;

// ======================== MX Quant Constants ========================
// Aligned with dynamic_mx_quant_common.h from reference operator.
// BF16-domain constants (used in ComputeMaxExp/ComputeScale)
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400;
constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780;
constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
constexpr uint16_t INVALID_FLOAT16 = 0x7c00;

// FP32-domain constants
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;

// cuBLAS mode constants
constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
constexpr uint32_t FP8_E4M3_MAX = 0x3b124925;   // float32 of 1/448
constexpr uint32_t FP8_E5M2_MAX = 0x37924925;   // float32 of 1/57344

// CalcElement functions removed — FP8 quant now uses ComputeData
// following the dynamic_mx_quant_tail_axis_fp8.h reference pattern.

}  // namespace RmsNormSDynMxQ
#endif  // RMS_NORM_S_DYNAMIC_MX_QUANT_COMMON_H
