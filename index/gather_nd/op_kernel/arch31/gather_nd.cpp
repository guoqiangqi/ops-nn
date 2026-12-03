/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gather_nd.cpp
 * \brief GatherNd 算子 kernel 入口（KirinX90 / DAV_3003 / arch31）— ops-direct-invoke 移植（adapt）
 *
 * ==== PROVENANCE ====
 * source : kernel_direct/gather_nd_custom/gather_nd_custom.cpp
 *          (DIRECT_HANDOFF.json role kernel_entry; lines 190-195)
 * sha256 : 3b9b6cb605ba7b68b76ee42c550f93ec672949840f476b18ce7a0b1883b2822a
 * mode   : adapt
 * diff summary (entry/dispatch rewritten per design/TilingContract.md §1.2/§1.3,
 *            §3.1, §5 K0 row — compute body untouched):
 *   - direct symbol gather_nd_custom(x, indices, y, tiling, zeroBuf) ->
 *     registry symbol gather_nd<D_T_X, BUFFER_MODE>(x, indices, y, workspace,
 *     tiling) (design/Interface.md「Kernel 入口契约」, param order strict).
 *   - direct reinterpret_cast tiling -> registry REGISTER_TILING_DEFAULT +
 *     GET_TILING_DATA_WITH_STRUCT (TilingData 交接点).
 *   - direct 5th param zeroBuf -> registry workspace param (D2,
 *     TilingContract.md §3.3); passed to op.Init as the zero source.
 *   - TPL wiring: template params D_T_X / BUFFER_MODE match
 *     arch30/gather_nd_tiling_key.h ASCENDC_TPL_ARGS_DECL; the single SEL row
 *     (D_T_X=0 float32 placeholder, BUFFER_MODE=1 double-buffer) pins the
 *     unique actual tilingKey K0 = 0 (TilingContract.md §1.3/§2/§6).
 *   - template defaults keep the non-template call path compilable (as in the
 *     update-opdef stub); the framework instantiates
 *     gather_nd<dtype, 1> per OpDef DataType outer enumeration (6 .o, one
 *     sub-kernel each, TilingContract.md §6).
 */

#include "gather_nd.h"

template <typename D_T_X = float, int BUFFER_MODE = 1>
__global__ __aicore__ void gather_nd(GM_ADDR x, GM_ADDR indices, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(GatherNdTilingData);
    GET_TILING_DATA_WITH_STRUCT(GatherNdTilingData, tilingData, tiling);

    NsGatherNd::GatherNd<D_T_X, BUFFER_MODE> op;
    op.Init(x, indices, y, workspace, &tilingData);
    op.Process();

    // F4 fix (KERNEL-11): no PipeBarrier<PIPE_ALL> here — Process() drains the
    // outstanding MTE3 copy-outs with per-buffer WaitFlag<MTE3_MTE2> before
    // returning (see gather_nd.h), so no coarse all-pipe barrier is needed.
}
