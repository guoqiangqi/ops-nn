/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file only_bl1_fullload_common.h
 * \brief Public constants and dtype-chain derivation for OnlyBL1FullLoad kernel (tilingKey=466).
 */

#ifndef ONLY_BL1_FULLLOAD_COMMON_H
#define ONLY_BL1_FULLLOAD_COMMON_H

#include "kernel_operator.h"
#include "../../../common/arch35/conv_util.h"
#include "../../../common/arch35/conv_common.h"

namespace only_bl1_fullload {

// ===== dtype chain single source (design §8) =====
// Same formula as baseline conv2d_v2_intf.h:106-107:
//   isFixedPoint = (WeightT == half && L0cT == int32_t).
// L0cT comes from conv::GetDstType<FmapT>::Type (int32 only under __DAV_35_FAMILY__),
// so this trait automatically adapts per toolchain arch (no hard-coded dtype).
template <typename BlockCtx>
struct IsFixedPoint {
    static constexpr bool value = AscendC::IsSameType<typename BlockCtx::WeightType, half>::value &&
                                  AscendC::IsSameType<typename BlockCtx::L0cType, int32_t>::value;
};

// ===== L1 buffer topology constants (entry-condition pinned, pBufferFlag=11 semantics) =====
// AL1 ping-pong double buffer (kPreLoadAFlag, L1PingPong==AL1_OPEN); BL1 single buffer full-load.
constexpr int8_t AL1_BUF_NUM = 2;
constexpr int8_t BL1_BUF_NUM = 1;

} // namespace only_bl1_fullload

#endif // ONLY_BL1_FULLLOAD_COMMON_H
