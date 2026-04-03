/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCENDC_MODULE_SIMT_MATH_INTERFACE_H
#define ASCENDC_MODULE_SIMT_MATH_INTERFACE_H
namespace AscendC {
namespace Simt {
template <typename T>
__aicore__ inline T Abs(T x);

template <typename T>
__aicore__ inline T UintDiv(T dividend, T magic, T shift);

template <typename T>
__aicore__ inline T Fma(T x, T y, T z);

template <typename T>
__aicore__ inline T Max(T x, T y);

template <typename T>
__aicore__ inline T Min(T x, T y);

template <typename T>
__aicore__ inline T Fdim(T x, T y);

template <typename T, typename U>
__aicore__ inline T RemQuo(T x, T y, U *quo);

template <typename T>
__aicore__ inline T Mod(T x, T y);

template <typename T>
__aicore__ inline T Remainder(T x, T y);

template <typename T>
__aicore__ inline T CopySign(T x, T y);

template <typename T>
__aicore__ inline T NearbyInt(T x);

template <typename T>
__aicore__ inline T NextAfter(T x, T y);

template <typename T, typename U>
__aicore__ inline T ScaLbn(T x, U n);

template <typename T>
__aicore__ inline T Brev(T x);

// count the leading zero bits
template <typename T>
__aicore__ inline int32_t Clz(T x);

// count the number of set 1 bit
template <typename T>
__aicore__ inline int32_t Popc(T x);

template <typename T>
__aicore__ inline T BytePerm(T x, T y, T s);

template <typename T>
__aicore__ inline int32_t Ffs(T x);

template <typename T>
__aicore__ inline T MulHi(T x, T y);
}  // namespace Simt
}  // namespace AscendC

#include "impl/simt_api/kernel_simt_math_intf_impl.h"
#endif  // ASCENDC_MODULE_SIMT_MATH_INTERFACE_H
