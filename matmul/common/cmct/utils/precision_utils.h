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
 * \file precision_utils.h
 * \brief Type traits for fp32 intermediate precision in add/mul fusion.
 *        MmadOutType_t maps half/bfloat16 -> float for MMAD computation type.
 *        IsFp32IntermediateNeeded indicates whether fp32 intermediate precision is needed.
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

namespace Cmct {
namespace Gemm {

// MmadOutType_t: maps output dtype to MMAD computation type.
// For half/bfloat16, the MMAD (matrix multiply-add) result is in float (fp32).
// For float, it stays float (no conversion needed).
template <typename OutType>
struct MmadOutType_t {
    using type = OutType; // default: identity (float -> float)
};

template <>
struct MmadOutType_t<half> {
    using type = float; // fp16 -> fp32 for MMAD computation
};

template <>
struct MmadOutType_t<bfloat16_t> {
    using type = float; // bf16 -> fp32 for MMAD computation
};

// IsFp32IntermediateNeeded: true when OutType is half/bfloat16 (fp32 intermediate needed),
// false when OutType is float (no extra conversion).
template <typename OutType>
constexpr bool IsFp32IntermediateNeeded = !AscendC::IsSameType<OutType, float>::value;

} // namespace Gemm
} // namespace Cmct