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
 * \file only_bl1_fullload_scheduler.h
 * \brief BlockScheduler forwarding to full_mn::BlockScheduler (REUSE-AS-IS, source untouched).
 */

#ifndef ONLY_BL1_FULLLOAD_SCHEDULER_H
#define ONLY_BL1_FULLLOAD_SCHEDULER_H

#include "only_bl1_fullload_common.h"
#include "only_bl1_fullload_block_ctx.h"
#include "../full_mn_kernel/full_mn_kernel_scheduler.h"

namespace only_bl1_fullload {

// Stateless block partition (batch -> N -> M(hoDim) decomposition + tail-core clipping).
// Only partition variables; per-M-segment loop variables live in the Processor.
template <typename BlockCtx, typename TilingData>
using BlockScheduler = full_mn::BlockScheduler<BlockCtx, TilingData>;

} // namespace only_bl1_fullload

#endif // ONLY_BL1_FULLLOAD_SCHEDULER_H
