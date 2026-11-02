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
 * \file abl1_fullload_block_ctx.h
 * \brief BlockCtx forwarding to full_mn::BlockCtx (REUSE-AS-IS, source untouched).
 */

#ifndef ABL1_FULLLOAD_BLOCK_CTX_H
#define ABL1_FULLLOAD_BLOCK_CTX_H

#include "abl1_fullload_common.h"
#include "../full_mn_kernel/full_mn_kernel_block_ctx.h"

namespace abl1_fullload {

// Block partition result carrier: batchIdx/mIdxStart/actualM/actualCo/nIdxStart/n1PerCore
// + compile-time dtype derivation (GK0 = C0_SIZE/sizeof(WeightT), L0cType = GetDstType<FmapT>).
template <typename FmapT, typename WeightT, typename OutputT, typename BiasT>
using BlockCtx = full_mn::BlockCtx<FmapT, WeightT, OutputT, BiasT>;

} // namespace abl1_fullload

#endif // ABL1_FULLLOAD_BLOCK_CTX_H
