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
 * \file kernel_micro_copy_intf.h
 * \brief
 */
#ifndef ASCENDC_MODULE_MICRO_COPY_INTERFACE_H
#define ASCENDC_MODULE_MICRO_COPY_INTERFACE_H

#include "kernel_micro_common_intf.h"

namespace AscendC {
namespace MicroAPI {
template <typename T = DefaultType, MaskMergeMode mode = MaskMergeMode::MERGING, typename U>
__simd_callee__ inline void Copy(U& dstReg, U& srcReg, MaskReg mask);

template <typename T = DefaultType, typename U> __simd_callee__ inline void Copy(U& dstReg, U& srcReg);
} // namespace MicroAPI
} // namespace AscendC

#include "impl/micro_api/kernel_micro_copy_intf_impl.h"
#endif // ASCENDC_MODULE_MICRO_COPY_INTERFACE_H