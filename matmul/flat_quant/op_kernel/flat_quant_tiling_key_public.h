/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLAT_QUANT_TILING_KEY_PUBLIC_H
#define FLAT_QUANT_TILING_KEY_PUBLIC_H

#define FLAT_QUANT_ARCH22 0
#define FLAT_QUANT_ARCH35 1

#define FLAT_QUANT_KERNEL_BASIC 0
#define FLAT_QUANT_KERNEL_HIGH_API 1
#define FLAT_QUANT_KERNEL_TENSOR_API 2

#define FLAT_QUANT_OUT_INT4 0
#define FLAT_QUANT_OUT_MXFP4 1

#define FLAT_QUANT_SHAPE_DEFAULT 0
#define FLAT_QUANT_SHAPE_DOUBLE 1
#define FLAT_QUANT_SHAPE_SPLIT 2
#define FLAT_QUANT_SHAPE_ONE 3

enum class FlatQuantVersion : std::uint8_t { ARCH22 = FLAT_QUANT_ARCH22, ARCH35 = FLAT_QUANT_ARCH35 };

enum class FlatQuantKernelType : std::uint8_t {
    BASIC = FLAT_QUANT_KERNEL_BASIC,
    HIGH_API = FLAT_QUANT_KERNEL_HIGH_API,
    TENSOR_API = FLAT_QUANT_KERNEL_TENSOR_API
};

enum class FlatQuantOutDtype : std::uint8_t { INT4 = FLAT_QUANT_OUT_INT4, MXFP4 = FLAT_QUANT_OUT_MXFP4 };

enum class FlatQuantShapeMode : std::uint8_t {
    DEFAULT = FLAT_QUANT_SHAPE_DEFAULT,
    DOUBLE = FLAT_QUANT_SHAPE_DOUBLE,
    SPLIT = FLAT_QUANT_SHAPE_SPLIT,
    ONE = FLAT_QUANT_SHAPE_ONE
};

#endif // FLAT_QUANT_TILING_KEY_PUBLIC_H
