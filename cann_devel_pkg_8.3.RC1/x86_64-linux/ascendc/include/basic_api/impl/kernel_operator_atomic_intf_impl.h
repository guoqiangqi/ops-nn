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
 * \file kernel_operator_atomic_intf_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_ATOMIC_INTERFACE_IMPL_H
#define ASCENDC_MODULE_OPERATOR_ATOMIC_INTERFACE_IMPL_H
#include "kernel_tensor.h"

#if (defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 5101))) || defined(__DAV_C310__) || defined(__DAV_310R6__)
#if (__NPU_ARCH__ == 5102)
    #include "dav_m510/kernel_operator_atomic_impl.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5101)
    #include "dav_l510/kernel_operator_atomic_impl.h"
#else 
    #include "dav_c310/kernel_operator_atomic_impl.h"
#endif

namespace AscendC {
template <typename T>
__aicore__ inline T AtomicAdd(__gm__ T *address, T value)
{
    return AtomicAddImpl(address, value);
}

template <typename T>
__aicore__ inline T AtomicMax(__gm__ T *address, T value)
{
    return AtomicMaxImpl(address, value);
}

template <typename T>
__aicore__ inline T AtomicMin(__gm__ T *address, T value)
{
    return AtomicMinImpl(address, value);
}

template <typename T>
__aicore__ inline T AtomicExch(__gm__ T *address, T value)
{
    return AtomicExchImpl(address, value);
}

template <typename T>
__aicore__ inline T AtomicCas(__gm__ T *address, T value1, T value2)
{
    return AtomicCasImpl(address, value1, value2);
}
}
#endif
#endif // ASCENDC_MODULE_OPERATOR_ATOMIC_INTERFACE_IMPL_H
