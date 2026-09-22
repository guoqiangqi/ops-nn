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
 * \file block_lstm_infershape.cpp
 * \brief InferShape for BlockLstm (host-side registration).
 *
 * InferDataType moved to op_graph/block_lstm_graph_infer.cpp (IMPL_OP
 * registration) per the transfer-test infer layout rule.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ge {

static ge::graphStatus InferShape4BlockLstm(gert::InferShapeContext* context)
{
    const gert::Shape* x = context->GetInputShape(1);
    const gert::Shape* csPrev = context->GetInputShape(2);
    if (x == nullptr || csPrev == nullptr) {
        return GRAPH_FAILED;
    }
    const size_t xr = x->GetDimNum();
    const size_t cr = csPrev->GetDimNum();
    /* Unknown-rank inputs (dynamic -2, TF parity): the output rank is an op
     * contract ([T, B, H], always 3), so even an unknown-rank input yields a
     * rank-3 answer with unknown dims -- GE re-invokes InferShape after the
     * runtime shape binding fills the real values. An underdetermined shape
     * is NOT a graph error (mirrors TF); only a KNOWN wrong rank is. */
    const bool xUnknownRank = (xr == 0U) || (xr == 1U && x->GetDim(0) == -2);
    const bool csUnknownRank = (cr == 0U) || (cr == 1U && csPrev->GetDim(0) == -2);
    if (xUnknownRank || csUnknownRank) {
        for (size_t k = 0; k < 7; ++k) {
            gert::Shape* out = context->GetOutputShape(k);
            if (out == nullptr) {
                return GRAPH_FAILED;
            }
            out->SetDimNum(3);
            out->SetDim(0, -1);
            out->SetDim(1, -1);
            out->SetDim(2, -1);
        }
        return GRAPH_SUCCESS;
    }
    if (xr != 3 || cr != 2) {
        return GRAPH_FAILED;
    }
    for (size_t k = 0; k < 7; ++k) {
        gert::Shape* out = context->GetOutputShape(k);
        if (out == nullptr) {
            return GRAPH_FAILED;
        }
        out->SetDimNum(3);
        out->SetDim(0, x->GetDim(0));
        out->SetDim(1, x->GetDim(1));
        out->SetDim(2, csPrev->GetDim(1));
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BlockLstm).InferShape(InferShape4BlockLstm);

}   // namespace ge
