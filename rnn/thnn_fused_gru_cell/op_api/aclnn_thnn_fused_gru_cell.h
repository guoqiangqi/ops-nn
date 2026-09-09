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
 * thnn_fused_gru_cell_package/op_api/aclnn_thnn_fused_gru_cell.h
 * =============================================================================
 * Role: Public ACLNN API header for the ThnnFusedGruCell operator.
 *        Hand-written replacement of the op_build-generated stub header
 *        (ops-math style).  Declares the two-phase ACLNN protocol:
 *          - aclnnThnnFusedGruCellGetWorkspaceSize: parameter validation +
 *            executor construction (phase 1);
 *          - aclnnThnnFusedGruCell: kernel launch (phase 2).
 *
 *        Parameter naming follows the operator's IR port names directly —
 *        no "Optional"/"Out" suffixes:
 *          - required inputs : inputGates / hiddenGates / hx
 *          - optional inputs : inputBias / hiddenBias (null pointer = default
 *            ≡ all-zero bias, proto.md §1)
 *          - outputs         : hy / storage (proto.md §1 OpDef port order)
 *        The phase-1 framework params (workspaceSize / executor) and the
 *        phase-2 params (workspace / workspaceSize / executor / stream) keep
 *        the fixed two-phase protocol naming.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

#ifndef ACLNN_THNN_FUSED_GRU_CELL_H_
#define ACLNN_THNN_FUSED_GRU_CELL_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * function: aclnnThnnFusedGruCellGetWorkspaceSize
 * parameters :
 * inputGates : required
 * hiddenGates : required
 * hx : required
 * inputBiasOptional : optional (null pointer = all-zero bias)
 * hiddenBiasOptional : optional (null pointer = all-zero bias)
 * hyOut : required
 * storageOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default"))) aclnnStatus aclnnThnnFusedGruCellGetWorkspaceSize(
    const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
    const aclTensor* inputBiasOptional, const aclTensor* hiddenBiasOptional, aclTensor* hyOut,
    aclTensor* storageOut, uint64_t* workspaceSize, aclOpExecutor** executor);

/*
 * function: aclnnThnnFusedGruCell
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default"))) aclnnStatus aclnnThnnFusedGruCell(void* workspace, uint64_t workspaceSize,
                                                                         aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_THNN_FUSED_GRU_CELL_H_
