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
 * \file kernel_micro_vec_fused_impl.h
 */
#ifndef ASCENDC_MODULE_MICRO_VEC_FUSED_INTERFACE_H
#define ASCENDC_MODULE_MICRO_VEC_FUSED_INTERFACE_H
#include "kernel_micro_common_intf.h"

namespace AscendC {
namespace MicroAPI {
template <typename T0 = DefaultType, typename T1 = DefaultType, typename T2, RegLayout layout = RegLayout::ZERO,
    typename T3, typename T4>
__simd_callee__ inline void FusedMulsCast(T3 &dstReg, T4 &srcReg,
                       T2 scalar, MaskReg &mask);

template <typename T = DefaultType, MaskMergeMode mode = MaskMergeMode::ZEROING, typename U>
__simd_callee__ inline void FusedAbsSub(U &dstReg, U &srcReg0,
                       U &srcReg1, MaskReg &mask);

template <typename T = DefaultType, typename U = DefaultType, RegLayout layout = RegLayout::ZERO,
    MaskMergeMode mode = MaskMergeMode::ZEROING, typename S, typename V>
__simd_callee__ inline void FusedExpSub(S &dstReg, V &srcReg0, V &srcReg1, MaskReg &mask);


template <typename T = DefaultType, MaskMergeMode mode = MaskMergeMode::ZEROING, typename U>
__simd_callee__ inline void FusedMulDstAdd(U &dstReg, U &srcReg0, U &srcReg1, MaskReg &mask);
}
} // namespace AscendC

#include "impl/micro_api/kernel_micro_vec_fused_intf_impl.h"
#endif // ASCENDC_MODULE_MICRO_VEC_FUSED_INTERFACE_H