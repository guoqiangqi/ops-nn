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
 *          outputs : hy / storage (caller-allocated, used directly as the
 *                    node's output ports — no L0-side allocation).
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

#include "opdev/common_types.h"
#include "opdev/op_errno.h"
#include "opdev/op_executor.h"

namespace l0op {

/*
 * ThnnFusedGruCell: add the operator node to the AiCore launch list.
 *
 * Parameters:
 *   inputGates / hiddenGates / hx — required inputs (must be contiguous when
 *     passed in; the aclnn adapter runs l0op::Contiguous beforehand);
 *   inputBias / hiddenBias — optional inputs; nullptr = absent (≡ all-zero
 *     bias), forwarded as-is so the optional IR slots stay un-instantiated;
 *   hy / storage — caller-allocated outputs, bound directly as the node's
 *     output ports (contiguous, per the interface contract);
 *   executor — the op executor under construction.
 *
 * Returns ACLNN_SUCCESS on success; an aclnnStatus error code otherwise.
 */
aclnnStatus ThnnFusedGruCell(const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
                             const aclTensor* inputBias, const aclTensor* hiddenBias, aclTensor* hy, aclTensor* storage,
                             aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_THNN_FUSED_GRU_CELL_H_
