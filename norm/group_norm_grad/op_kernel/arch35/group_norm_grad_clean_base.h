/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_clean_base.h
 * \brief group_norm_grad kernel 公共轻量基类：仅提供无状态基础常量与工具，
 *        供 mix 系列模板、独立模板（如 empty）及后续新增 kernel 直接继承
 */
#ifndef GROUP_NORM_GRAD_CLEAN_BASE_H
#define GROUP_NORM_GRAD_CLEAN_BASE_H

#pragma once

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace GroupNormGrad {
using namespace AscendC;

/**
 * Get the block size of unified buffer in bytes
 */
class GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradBase() = default;
    __aicore__ inline ~GroupNormGradBase() = default;

protected:
    __aicore__ inline static constexpr uint32_t GetUbBlockSize() { return Ops::Base::GetUbBlockSize(); }

    const uint32_t PF32_PER_BLOCK = GetUbBlockSize() / sizeof(float); // UB块对应的fp32元素数
    const uint32_t BLOCK_BYTES = GetUbBlockSize();                    // UB搬运对齐块大小
    // 矢量寄存器长度(fp32元素数)
    constexpr static uint32_t VecLen_ = Ops::Base::GetVRegSize() / sizeof(float);
};
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_CLEAN_BASE_H
