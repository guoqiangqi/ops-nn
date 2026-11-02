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
 * \file abl1_fullload_tile_ops.h
 * \brief Tile-layer aggregation header for Abl1FullLoad kernel (tilingKey=448).
 *
 * Zero NEW / zero MOD tile tools: all 9 tools are REUSE-AS-IS (design §1.3 T1-T5),
 * consumed via include + alias from the two protected template libraries:
 *   full_mn (×3):          LoadAL1SegTool / LoadAL0Tool / MmadTool.
 *   only_bl1_fullload (×6): LoadBL1FullTool / LoadBiasL1SegTool / LoadBiasToBtSegTool /
 *                          SetupLoad3DSegTool / LoadBL0SegTool / CopyOutSegTool.
 * All scenario adaptation (per-batch GM base offsets, kAL1Iter=0 single K-L1 segment,
 * L0C current-beat half-region view selection) lives in the Processor call sites.
 */

#ifndef ABL1_FULLLOAD_TILE_OPS_H
#define ABL1_FULLLOAD_TILE_OPS_H

#include "abl1_fullload_common.h"
#include "abl1_fullload_block_ctx.h"
#include "../full_mn_kernel/full_mn_kernel_tile_ops.h"
#include "../only_bl1_fullload_kernel/only_bl1_fullload_tile_ops.h"

namespace abl1_fullload {

// ---- REUSE-AS-IS from full_mn (consumed via alias, source untouched) ----
// A: fmap K-segment NCHW -> L1 NZ (Dn2Nz); called with kAL1Iter=0 (single full-K segment).
template <typename BlockCtx, typename TilingData>
using LoadAL1SegTool = full_mn::LoadAL1SegTool<BlockCtx, TilingData>;
// A: Load3D AL1 -> AL0 (xm/xt/posK/channelSize all injected, posK in K-element units).
template <typename BlockCtx>
using LoadAL0Tool = full_mn::LoadAL0Tool<BlockCtx>;
// Mmad<L0cT, FmapT, WeightT> (types via BlockCtx; cl0 = caller-selected L0C half-region view).
template <typename BlockCtx>
using MmadTool = full_mn::MmadTool<BlockCtx>;

// ---- REUSE-AS-IS from only_bl1_fullload (consumed via alias, source untouched) ----
// B: full NCHW weight -> BL1 NZ (Dn2Nz, once per kernel, cross-batch resident).
template <typename BlockCtx, typename TilingData>
using LoadBL1FullTool = only_bl1_fullload::LoadBL1FullTool<BlockCtx, TilingData>;
// bias: GM -> L1 full load (InitConstValue + PipeBarrier + DataCopyPad).
template <typename BlockCtx>
using LoadBiasL1SegTool = only_bl1_fullload::LoadBiasL1SegTool<BlockCtx>;
// bias: L1 -> BT/C2 (DAV_35 fixed-point fixShiftVal built in).
template <typename BlockCtx>
using LoadBiasToBtSegTool = only_bl1_fullload::LoadBiasToBtSegTool<BlockCtx>;
// Load3D invariants per beat (FMatrix/xt/xm/repeat; FMatrix value per-batch, idempotent re-set).
template <typename BlockCtx, typename TilingData>
using SetupLoad3DSegTool = only_bl1_fullload::SetupLoad3DSegTool<BlockCtx, TilingData>;
// Load2D BL1 -> BL0 (MStartPosition/MStep injectable; loadKStep = CeilDiv(currentKL0, GK0) internal).
template <typename BlockCtx>
using LoadBL0SegTool = only_bl1_fullload::LoadBL0SegTool<BlockCtx>;
// Fixpipe L0C (current-beat half-region view) -> GM NCHW COLUMN_MAJOR, dtype dual-chain dispatch.
template <typename BlockCtx>
using CopyOutSegTool = only_bl1_fullload::CopyOutSegTool<BlockCtx>;

} // namespace abl1_fullload

#endif // ABL1_FULLLOAD_TILE_OPS_H
