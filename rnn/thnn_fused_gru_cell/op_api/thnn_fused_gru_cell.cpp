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
 * thnn_fused_gru_cell_package/op_api/thnn_fused_gru_cell.cpp
 * =============================================================================
 * Role: Level-0 (L0) operator implementation for ThnnFusedGruCell, ops-math
 *        style.  OP_TYPE_REGISTER assigns the op type id used by the launch
 *        list; ADD_TO_LAUNCHER_LIST_AICORE adds the "ThnnFusedGruCell" node
 *        with the caller's tensors as its IR ports:
 *          OP_INPUT (inputGates, hiddenGates, hx, inputBias, hiddenBias)
 *          OP_OUTPUT(hy, storage)
 *        The null optional-bias slots are forwarded as-is so the optional IR
 *        inputs stay un-instantiated (kernel-side presence is expressed by
 *        TilingData.biasFlags, proto.md §3).
 *
 * Contents:
 *   - OP_TYPE_REGISTER(ThnnFusedGruCell): op type id for the launcher.
 *   - l0op::ThnnFusedGruCell(): the L0 entry (launch-list add only).
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

#include "thnn_fused_gru_cell.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ThnnFusedGruCell);

aclnnStatus ThnnFusedGruCell(const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
                             const aclTensor* inputBias, const aclTensor* hiddenBias, aclTensor* hy, aclTensor* storage,
                             aclOpExecutor* executor)
{
    L0_DFX(ThnnFusedGruCell, inputGates, hiddenGates, hx, inputBias, hiddenBias, hy, storage);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ThnnFusedGruCell, OP_INPUT(inputGates, hiddenGates, hx, inputBias, hiddenBias), OP_OUTPUT(hy, storage));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ThnnFusedGruCell ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

} // namespace l0op
