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
 * \file pool_shape_refine_utils.h
 * \brief 池化系列算子 op_host 侧的 shape 归一化公共实现。
 */

#ifndef POOL_UTILS_POOL_SHAPE_REFINE_UTILS_H_
#define POOL_UTILS_POOL_SHAPE_REFINE_UTILS_H_

#include <cstdint>

namespace optiling {
namespace PoolTilingUtils {

/*!
 * \brief 某一轴输出长度为 1 时, 将该轴归一为「单窗口覆盖整轴」的等价形式。
 *        kernel 已覆盖到 pad 之外时直接取整轴长度, 否则扣除低位 pad;
 *        两种情形均消除该轴 pad 并令 stride 等于 kernel, 便于后续切分统一处理。
 * \param kernelSize 出入参, 该轴 kernel
 * \param stride     出参, 归一后等于 kernel
 * \param inputShape 该轴输入长度
 * \param padLow     出入参, 该轴低位 pad (front/top/left), 归一后置 0
 * \param padHigh    出参, 该轴高位 pad (backend/bottom/right), 归一后置 0
 */
inline void RefineAxisWhenSingleOutput(int64_t& kernelSize, int64_t& stride, int64_t inputShape, int64_t& padLow,
                                       int64_t& padHigh)
{
    if (kernelSize >= inputShape + padLow) {
        kernelSize = inputShape;
    } else {
        kernelSize = kernelSize - padLow;
    }
    padLow = 0;
    padHigh = 0;
    stride = kernelSize;
}

} // namespace PoolTilingUtils
} // namespace optiling

#endif // POOL_UTILS_POOL_SHAPE_REFINE_UTILS_H_
