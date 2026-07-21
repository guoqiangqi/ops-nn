/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file gru_grad.cpp
 * \brief 单层单向 GRU 反向 Level0 算子实现，匹配 GruGrad OpDef 和 kernel
 */
#include "gru_grad.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(GruGrad);

const std::array<const aclTensor *, GRU_GRAD_OUT_NUM> GruGrad(
    const aclTensor *x,
    const aclTensor *wInput,
    const aclTensor *wHidden,
    const aclTensor *initH,
    const aclTensor *outputH,
    const aclTensor *resetGate,
    const aclTensor *updateGate,
    const aclTensor *newGate,
    const aclTensor *hn,
    const aclTensor *dy,
    const aclTensor *dh,
    const aclTensor *seqLength,
    const char *direction,
    aclOpExecutor *executor)
{
    L0_DFX(GruGrad, x, wInput, wHidden, initH, outputH, resetGate, updateGate,
            newGate, hn, dy, dh, seqLength, direction);

    auto xDtype = x->GetDataType();
    auto xShape = x->GetViewShape();
    auto wInputShape = wInput->GetViewShape();
    auto wHiddenShape = wHidden->GetViewShape();
    auto initHShape = initH->GetViewShape();

    // 分配 6 个输出，匹配 OpDef 和 kernel
    const aclTensor *dx = executor->AllocTensor(xShape, xDtype, op::Format::FORMAT_ND);
    const aclTensor *dhPrev = executor->AllocTensor(initHShape, xDtype, op::Format::FORMAT_ND);
    const aclTensor *dwInput = executor->AllocTensor(wInputShape, xDtype, op::Format::FORMAT_ND);
    const aclTensor *dwHidden = executor->AllocTensor(wHiddenShape, xDtype, op::Format::FORMAT_ND);
    
    int64_t hiddenSize = initHShape[initHShape.GetDimNum() - 1];
    op::Shape dbBiasShape({3 * hiddenSize});


    const aclTensor *dbInput = executor->AllocTensor(dbBiasShape, xDtype, op::Format::FORMAT_ND);
    const aclTensor *dbHidden = executor->AllocTensor(dbBiasShape, xDtype, op::Format::FORMAT_ND);

    // 处理可选输入 seqLength
    const aclTensor *seqInput = seqLength;
    if (seqInput == nullptr) {
        seqInput = executor->AllocTensor(xDtype, Format::FORMAT_ND, Format::FORMAT_ND);
    }

    // OpDef 输入顺序: x, w_input, w_hidden, init_h, output_h, reset_gate,
    //                 update_gate, new_gate, h_n, dy, dh, batch_sizes
    // OpDef 输出顺序: dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(GruGrad,
        OP_INPUT(x, wInput, wHidden, initH, outputH, resetGate,
                 updateGate, newGate, hn, dy, dh, seqInput),
        OP_OUTPUT(dx, dhPrev, dwInput, dwHidden, dbInput, dbHidden),
        OP_ATTR(direction));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "GruGrad ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }
    return {dx, dhPrev, dwInput, dwHidden, dbInput, dbHidden};
}

}  // namespace l0op
