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
 * \file abl1_fullload_scheduler.h
 * \brief BlockScheduler forwarding to full_mn::BlockScheduler (REUSE-AS-IS, source untouched).
 */

#ifndef ABL1_FULLLOAD_SCHEDULER_H
#define ABL1_FULLLOAD_SCHEDULER_H

#include "abl1_fullload_common.h"
#include "abl1_fullload_block_ctx.h"
#include "../full_mn_kernel/full_mn_kernel_scheduler.h"

namespace abl1_fullload {

// Stateless block partition (batch -> N -> M(hoDim) decomposition + tail-core clipping).
// Only partition variables; per-beat M-L0/N-L0/K-L0 loop variables live in the Processor.
// isActive: blockIdx < batchDim*nDim*hoDim (=32 @ rep), carried by the reused entry template.
template <typename BlockCtx, typename TilingData>
using BlockScheduler = full_mn::BlockScheduler<BlockCtx, TilingData>;

} // namespace abl1_fullload

#endif // ABL1_FULLLOAD_SCHEDULER_H
