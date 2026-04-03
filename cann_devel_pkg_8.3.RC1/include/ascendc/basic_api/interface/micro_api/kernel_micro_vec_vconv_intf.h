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
 * \file kernel_micro_vec_vconv_intf.h
 * \brief
 */
#ifndef ASCENDC_MODULE_MICRO_VEC_VCONV_INTERFACE_H
#define ASCENDC_MODULE_MICRO_VEC_VCONV_INTERFACE_H

#include "kernel_micro_common_intf.h"
namespace AscendC {
namespace MicroAPI {
template <typename T = DefaultType, typename U = DefaultType, const CastTrait &trait = castTrait, typename S,
    typename V>
__simd_callee__ inline void Cast(S &dstReg, V &srcReg, MaskReg &mask);

// truncate f162f16/f322f32/bf162bf16
template <typename T = DefaultType, RoundMode roundMode = RoundMode::CAST_NONE,
    MaskMergeMode mode = MaskMergeMode::ZEROING, typename S>
__simd_callee__ inline void Truncate(S &dstReg, S &srcReg, MaskReg &mask);
} // namespace MicroAPI
} // namespace AscendC

#include "impl/micro_api/kernel_micro_vec_vconv_intf_impl.h"
#endif // ASCENDC_MODULE_MICRO_VEC_VCONV_INTERFACE_H