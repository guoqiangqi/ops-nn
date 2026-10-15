/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_CONV2D_ATTRS_H_
#define FUSED_CONV2D_ATTRS_H_

#include <cstddef>
#include <cstdint>

namespace FusedConv2dAttrs {

// Static AscendC tiling receives public attributes in OpDef order, then the
// compiler-injected ascendc_op_para_size slot, then PrivateAttr registration
// order. ExtendConv2d follows the same convention: 14 public attrs, reserved
// slot 14, private fixed_shift_value at 15. The SDK slot is not public OpDef/IR.
enum AttributeIndex : size_t {
    ATTR_DTYPE,
    ATTR_BIAS_MASK,
    ATTR_STRIDES,
    ATTR_PADS,
    ATTR_DILATIONS,
    ATTR_GROUPS,
    ATTR_DATA_FORMAT,
    ATTR_OFFSET_X,
    ATTR_ROUND_MODE,
    ATTR_PAD_MODE,
    ATTR_ENABLE_HF32,
    ATTR_RELU,
    PUBLIC_ATTR_COUNT,
    ATTR_ASCENDC_OP_PARA_SIZE = PUBLIC_ATTR_COUNT,
    ATTR_FIXED_SHIFT,
    ATTR_A16W8_SHIFT,
    RUNTIME_ATTR_COUNT,
};

constexpr const char* FIXED_SHIFT_ATTR = "fixed_shift";
constexpr const char* A16W8_SHIFT_ATTR = "a16w8_shift";
constexpr int64_t DEFAULT_FIXED_SHIFT = 42;
constexpr int64_t DEFAULT_A16W8_SHIFT = 29;

} // namespace FusedConv2dAttrs

#endif // FUSED_CONV2D_ATTRS_H_
