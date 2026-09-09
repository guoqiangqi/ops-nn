/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * thnn_fused_gru_cell_package/op_api/thnn_fused_gru_cell.h
 * =============================================================================
 * Role: Level-0 (L0) operator interface for ThnnFusedGruCell, ops-math style.
 *        Declared in namespace l0op; implemented in thnn_fused_gru_cell.cpp
 *        by adding the operator node to the AiCore launch list via
 *        ADD_TO_LAUNCHER_LIST_AICORE.  Called only by the aclnn adapter
 *        (aclnn_thnn_fused_gru_cell.cpp).
 *
 *        Port order mirrors the OpDef / proto.md §1:
 *          inputs  : input_gates / hidden_gates / hx (required),
 *                    input_bias / hidden_bias (optional — nullptr = default,
 *                    passed straight through to the launch list);
 *          outputs : hy / storage — allocated INSIDE via
 *                    executor->AllocTensor (contiguous), returned to the
 *                    caller; the aclnn adapter copies them back into the
 *                    user's (possibly non-contiguous) outputs via
 *                    l0op::ViewCopy.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

#ifndef OP_API_INC_LEVEL0_THNN_FUSED_GRU_CELL_H_
#define OP_API_INC_LEVEL0_THNN_FUSED_GRU_CELL_H_

#include <array>

#include "opdev/common_types.h"
#include "opdev/op_errno.h"
#include "opdev/op_executor.h"

namespace l0op {

/*
 * ThnnFusedGruCellOutShape: shared output-shape helper (single source of
 * truth, mirrors op_host/thnn_fused_gru_cell_infershape.cpp §4):
 *   hy.shape = hx.shape = (B, H); storage.shape = (B, 5H).
 * Called by BOTH the L0 allocation and the L2 CheckShape.
 * Returns false when hx is null or not rank-2.
 */
inline bool ThnnFusedGruCellOutShape(const aclTensor* hx, op::Shape& hyShape, op::Shape& storageShape)
{
    if (hx == nullptr || hx->GetViewShape().GetDimNum() != 2U) {
        return false;
    }
    const int64_t batch = hx->GetViewShape().GetDim(0);
    const int64_t hidden = hx->GetViewShape().GetDim(1);
    hyShape.SetDimNum(0);
    hyShape.AppendDim(batch);
    hyShape.AppendDim(hidden);
    storageShape.SetDimNum(0);
    storageShape.AppendDim(batch);
    storageShape.AppendDim(5 * hidden);
    return true;
}

/*
 * ThnnFusedGruCell: add the operator node to the AiCore launch list.
 *
 * Parameters:
 *   inputGates / hiddenGates / hx — required inputs (must be contiguous when
 *     passed in; the aclnn adapter runs l0op::Contiguous beforehand);
 *   inputBias / hiddenBias — optional inputs; nullptr = absent (≡ all-zero
 *     bias), forwarded as-is so the optional IR slots stay un-instantiated;
 *   executor — the op executor under construction.
 *
 * Returns {hy, storage}: the two internally allocated contiguous outputs
 * (shape/dtype derived from hx). All-null array on failure; the caller
 * copies them back into the user's outputs via l0op::ViewCopy, so the
 * user's hy / storage may be non-contiguous.
 */
std::array<const aclTensor*, 2> ThnnFusedGruCell(const aclTensor* inputGates, const aclTensor* hiddenGates,
                                                 const aclTensor* hx, const aclTensor* inputBias,
                                                 const aclTensor* hiddenBias, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_THNN_FUSED_GRU_CELL_H_
