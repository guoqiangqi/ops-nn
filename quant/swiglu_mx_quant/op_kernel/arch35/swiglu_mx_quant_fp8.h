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
 * \file swiglu_mx_quant_fp8.h
 * \brief FP8 quantization path for VF2 (MxQuant).
 *        Handles BF16 -> FP32 -> scale -> Cast<FP8> -> Pack pipeline
 *        which differs from FP4 path (BF16 -> scale -> Cast<FP4> -> Pack).
 *
 * Note: In the current implementation, the FP8 quantization logic is
 * integrated directly into MxQuantVF (swiglu_mx_quant_mxquant_vf.h)
 * using the isFp4 constexpr branch. This file is retained as a header
 * dependency placeholder and for potential future refactoring where
 * the FP8 path may be extracted into a standalone function.
 */

#ifndef SWIGLU_MX_QUANT_FP8_H
#define SWIGLU_MX_QUANT_FP8_H

#include "kernel_operator.h"
#include "swiglu_mx_quant_common.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

// FP8 quantization is handled inline within MxQuantVF.
// This header is kept for structural completeness and future extraction.

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_FP8_H
