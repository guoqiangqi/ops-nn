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
 * \file kernel_operator_atomic_intf.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_ATOMIC_INTERFACE_H
#define ASCENDC_MODULE_OPERATOR_ATOMIC_INTERFACE_H
#include "kernel_tensor.h"

#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 5101)))
namespace AscendC {
template <typename T>
__aicore__ inline T AtomicAdd(__gm__ T *address, T value);

template <typename T>
__aicore__ inline T AtomicMax(__gm__ T *address, T value);

template <typename T>
__aicore__ inline T AtomicMin(__gm__ T *address, T value);

template <typename T>
__aicore__ inline T AtomicCas(__gm__ T *address, T value1, T value2);

template <typename T>
__aicore__ inline T AtomicExch(__gm__ T *address, T value);
} // namespace AscendC
#include "impl/kernel_operator_atomic_intf_impl.h"
#endif
#endif // ASCENDC_MODULE_OPERATOR_ATOMIC_INTERFACE_H
