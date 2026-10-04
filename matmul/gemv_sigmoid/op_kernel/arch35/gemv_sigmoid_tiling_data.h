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
 * \file gemv_sigmoid_tiling_data.h
 * \brief
 */

#ifndef GEMV_SIGMOID_TILING_DATA_H
#define GEMV_SIGMOID_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"
#ifndef __CCE_AICORE__
#include <cstdint>
#endif

namespace GemvSigmoid {
// Keep the serialized tiling data size aligned to 8 bytes.
#pragma pack(push, 8)
struct GemvSigmoidTilingData {
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t baseN = 128;
    uint32_t baseK = 128;
    uint32_t kL1 = 256;
    uint32_t l1Stages = 4;
    uint32_t usedCoreNum = 1;
    uint32_t reserved = 0;
};
#pragma pack(pop)
static_assert(sizeof(GemvSigmoidTilingData) % sizeof(uint64_t) == 0, "Tiling data must be 8-byte aligned");
} // namespace GemvSigmoid

#endif // GEMV_SIGMOID_TILING_DATA_H
