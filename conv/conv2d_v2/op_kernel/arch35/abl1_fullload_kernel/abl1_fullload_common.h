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
 * \file abl1_fullload_common.h
 * \brief Public constants and dtype-chain derivation for Abl1FullLoad kernel (tilingKey=448).
 */

#ifndef ABL1_FULLLOAD_COMMON_H
#define ABL1_FULLLOAD_COMMON_H

#include "kernel_operator.h"
#include "../../../common/arch35/conv_util.h"
#include "../../../common/arch35/conv_common.h"
#include "../only_bl1_fullload_kernel/only_bl1_fullload_common.h"

namespace abl1_fullload {

// ===== dtype chain single source (design §8) =====
// REUSE-AS-IS alias to only_bl1_fullload::IsFixedPoint (source untouched). Same formula as baseline
// conv2d_v2_intf.h:106-107: isFixedPoint = (WeightT == half && L0cT == int32_t). L0cT comes from
// conv::GetDstType<FmapT>::Type (int32 only under __DAV_35_FAMILY__), so this trait automatically
// adapts per toolchain arch (no hard-coded dtype).
template <typename BlockCtx>
using IsFixedPoint = only_bl1_fullload::IsFixedPoint<BlockCtx>;

// ===== L1 buffer topology constants (entry-condition pinned, pBufferFlag=7 bits3/4=0 semantics) =====
// ALL_CLOSE (L1PingPong): AL1 single buffer (whole single-batch fmap resident, reloaded once per
// batch — depth-1 AllocTensor naturally serializes on the previous batch's FreeTensor) + BL1 single
// buffer full-resident. NOT the 466 topology (AL1 ping-pong 2/1): key 448 has no L1 ping-pong, so
// reusing only_bl1_fullload's constants would be a semantic error.
constexpr int8_t AL1_BUF_NUM = 1;
constexpr int8_t BL1_BUF_NUM = 1;

} // namespace abl1_fullload

#endif // ABL1_FULLLOAD_COMMON_H
