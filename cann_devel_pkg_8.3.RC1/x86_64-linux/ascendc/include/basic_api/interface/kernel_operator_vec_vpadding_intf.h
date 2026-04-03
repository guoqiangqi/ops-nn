/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_operator_vec_vpadding_intf.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_VEC_VPADDING_INTERFACE_H
#define ASCENDC_MODULE_OPERATOR_VEC_VPADDING_INTERFACE_H
#include "kernel_tensor.h"
#include "kernel_struct_unary.h"
#if ASCENDC_CPU_DEBUG
#include "kernel_check.h"
#endif

#pragma begin_pipe(V)
namespace AscendC {
template <typename T, bool isSetMask = true>
__aicore__ inline void VectorPadding(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const uint8_t padMode, const bool padSide, const uint64_t mask, const uint8_t repeatTime,
    const UnaryRepeatParams& repeatParams);

template <typename T, bool isSetMask = true>
__aicore__ inline void VectorPadding(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const uint8_t padMode, const bool padSide, const uint64_t mask[], const uint8_t repeatTime,
    const UnaryRepeatParams& repeatParams);

template <typename T>
__aicore__ inline void VectorPadding(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const uint8_t padMode, const bool padSide, const uint32_t count);
} // namespace AscendC
#pragma end_pipe

#include "impl/kernel_operator_vec_vpadding_intf_impl.h"
#endif // ASCENDC_MODULE_OPERATOR_VEC_VPADDING_INTERFACE_H