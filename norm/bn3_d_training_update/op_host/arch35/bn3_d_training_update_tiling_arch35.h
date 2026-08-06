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
 * \file bn3_d_training_update_tiling_arch35.h
 * \brief
 */
#ifndef BN3_D_TRAINING_UPDATE_TILING_ARCH35_H
#define BN3_D_TRAINING_UPDATE_TILING_ARCH35_H

#include "exe_graph/runtime/tiling_context.h"  // gert::TilingContext
#include "graph/types.h"                       // ge::graphStatus

namespace optiling {

/**
 * TilingFuncBN3DTrainingUpdate: the tiling callback invoked by the CANN
 * framework before kernel launch.
 *
 * Parameters:
 *   context — [in/out] tiling context providing input shapes, dtypes, formats,
 *             attrs, platform info, and accepting the computed TilingData.
 *
 * Returns:
 *   ge::GRAPH_SUCCESS on success.
 *
 * Side effects:
 *   - Reads 7 input shapes + 5 output shapes + 2 attrs (factor, epsilon).
 *   - Maps x.format → channel_axis and x.dtype → dtype_id (DESIGN §3.1.2 / §5.2).
 *   - Runs PadAndSqueezeBn3d + CheckBroadcastShapeBn3d.
 *   - Computes host budget (num_rec, bessel_scaler, factor, one_minus_factor,
 *     epsilon).
 *   - Runs FindSplitAxisBn3d + MultiCoreSplitBn3d to determine num_cores.
 *   - context->SetTilingKey(rank==4 ? RANK_4 : RANK_5).
 *   - context->SetBlockDim(num_cores).
 *   - Dispatches to DoTilingAndSet<4>/<5> (branch task fills RANK-templated arrays).
 *   - context->GetWorkspaceSizes(1); workspace[0]=0 (no host→device workspace).
 */
ge::graphStatus TilingFuncBN3DTrainingUpdate(gert::TilingContext* context);

} // namespace optiling

#endif
