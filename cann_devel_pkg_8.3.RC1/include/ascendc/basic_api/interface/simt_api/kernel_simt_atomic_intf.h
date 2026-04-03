/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCENDC_MODULE_SIMT_ATOMIC_INTERFACE_H
#define ASCENDC_MODULE_SIMT_ATOMIC_INTERFACE_H
namespace AscendC {
namespace Simt {
template <typename T>
__aicore__ inline T AtomicAdd(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicAdd(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicSub(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicSub(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicExch(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicExch(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicMax(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicMax(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicMin(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicMin(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicInc(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicInc(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicDec(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicDec(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicCas(__ubuf__ T *address, T compare, T val);

template <typename T>
__aicore__ inline T AtomicCas(__gm__ T *address, T compare, T val);

template <typename T>
__aicore__ inline T AtomicAnd(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicAnd(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicOr(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicOr(__gm__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicXor(__ubuf__ T *address, T val);

template <typename T>
__aicore__ inline T AtomicXor(__gm__ T *address, T val);
}  // namespace Simt
}  // namespace AscendC

#include "impl/simt_api/kernel_simt_atomic_intf_impl.h"
#endif  // ASCENDC_MODULE_SIMT_ATOMIC_INTERFACE_H
