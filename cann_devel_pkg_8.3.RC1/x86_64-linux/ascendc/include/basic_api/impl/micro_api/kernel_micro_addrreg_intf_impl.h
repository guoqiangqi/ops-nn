/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file kernel_micro_addrreg_intf_impl.h
 * \brief
 */
#ifndef ASCENDC_KERNEL_MICRO_ADDRREG_INTERFACE_IMPL_H
#define ASCENDC_KERNEL_MICRO_ADDRREG_INTERFACE_IMPL_H


#if __NPU_ARCH__ == 2103
#include "micro_api/dav_l210/kernel_micro_addrreg_impl.h"
#elif __NPU_ARCH__ == 3003
#include "micro_api/dav_l300/kernel_micro_addrreg_impl.h"
#elif __NPU_ARCH__ == 3103
#include "micro_api/dav_l310/kernel_micro_addrreg_impl.h"
#elif __NPU_ARCH__ == 3113
#include "micro_api/dav_l311/kernel_micro_addrreg_impl.h"
#elif __NPU_ARCH__ == 5101
#include "micro_api/dav_l510/kernel_micro_addrreg_impl.h"
#else
#include "micro_api/dav_c310/kernel_micro_addrreg_impl.h"
#endif

namespace AscendC {
namespace MicroAPI {
template <typename T>

#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3103) || \
    (__NPU_ARCH__ == 3113) || (__NPU_ARCH__ == 5101))
template <typename T>
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint16_t stride0)
{
    return CreateAddrRegImpl<T>(index0, stride0);
}

template <typename T>
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint16_t stride0, uint16_t index1, uint16_t stride1)
{
    return CreateAddrRegImpl<T>(index0, stride0, index1, stride1);
}

template <typename T>
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint16_t stride0, uint16_t index1, uint16_t stride1, uint16_t index2, uint16_t stride2)
{
    return CreateAddrRegImpl<T>(index0, stride0, index1, stride1, index2, stride2);
}

template <typename T>
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint16_t stride0, uint16_t index1, uint16_t stride1, uint16_t index2, uint16_t stride2,
    uint16_t index3, uint16_t stride3)
{
    return CreateAddrRegImpl<T>(index0, stride0, index1, stride1, index2, stride2, index3, stride3);
}
#else
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint32_t stride0)
{
    return CreateAddrRegImpl<T>(index0, stride0);
}

template <typename T>
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint32_t stride0, uint16_t index1, uint32_t stride1)
{
    return CreateAddrRegImpl<T>(index0, stride0, index1, stride1);
}

template <typename T>
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint32_t stride0, uint16_t index1, uint32_t stride1, uint16_t index2, uint32_t stride2)
{
    return CreateAddrRegImpl<T>(index0, stride0, index1, stride1, index2, stride2);
}

template <typename T>
__aicore__ inline AddrReg CreateAddrReg(uint16_t index0, uint32_t stride0, uint16_t index1, uint32_t stride1, uint16_t index2, uint32_t stride2,
    uint16_t index3, uint32_t stride3)
{
    return CreateAddrRegImpl<T>(index0, stride0, index1, stride1, index2, stride2, index3, stride3);
}
#endif
} // namespace MicroAPI
} // namespace AscendC
#endif  // ASCENDC_KERNEL_MICRO_ADDRREG_INTERFACE_IMPL_H