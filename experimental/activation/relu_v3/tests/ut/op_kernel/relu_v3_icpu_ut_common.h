/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_ACTIVATION_RELU_V3_TESTS_UT_OP_KERNEL_RELU_V3_ICPU_UT_COMMON_H
#define EXPERIMENTAL_ACTIVATION_RELU_V3_TESTS_UT_OP_KERNEL_RELU_V3_ICPU_UT_COMMON_H

#include <cstddef>
#include <cstdint>

// UINT1 mask：8 元素/字节；bit0 起对应连续元素（与 CompareScalar 的 bit 序一致）。
inline bool ReluV3IcpuUint1MaskBit(const uint8_t* mask, size_t elemIndex)
{
    return (mask[elemIndex >> 3] >> (elemIndex & 7U)) & 1U;
}

#endif
