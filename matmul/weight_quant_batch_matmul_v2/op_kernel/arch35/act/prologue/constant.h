/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#ifndef PROLOGUE_CONSTANT_H
#define PROLOGUE_CONSTANT_H

#include "kernel_operator_intf.h"
#include "../utils/tensor_traits.h"

namespace WeightQuantBatchMatmulV2::Arch35::Act::Prologue {
template <typename T>
inline constexpr uint32_t VECTOR_REG_SIZE = AscendC::VECTOR_REG_WIDTH / sizeof(T);

template <>
inline constexpr uint32_t VECTOR_REG_SIZE<AscendC::int4b_t> = AscendC::VECTOR_REG_WIDTH << 1;
} // namespace WeightQuantBatchMatmulV2::Arch35::Act::Prologue

#endif