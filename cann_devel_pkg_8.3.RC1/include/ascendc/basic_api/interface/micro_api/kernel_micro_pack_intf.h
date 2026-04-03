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
 * \file kernel_micro_pack_intf.h
 * \brief
 */
#ifndef ASCENDC_MODULE_MICRO_PACK_INTERFACE_H
#define ASCENDC_MODULE_MICRO_PACK_INTERFACE_H

#include "kernel_micro_common_intf.h"
namespace AscendC {
namespace MicroAPI {
template <typename T = DefaultType, typename U = DefaultType, HighLowPart part = HighLowPart::LOWEST, typename S,
    typename V>
__simd_callee__ inline void Pack(S &dstReg, V &srcReg);

template <typename T = DefaultType, typename U = DefaultType, HighLowPart part = HighLowPart::LOWEST, typename S,
    typename V>
__simd_callee__ inline void UnPack(S &dstReg, V &srcReg);
} // namespace MicroAPI
} // namespace AscendC

#include "impl/micro_api/kernel_micro_pack_intf_impl.h"
#endif // ASCENDC_MODULE_MICRO_PACK_INTERFACE_H