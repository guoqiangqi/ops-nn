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
 * thnn_fused_gru_cell_package/op_graph/thnn_fused_gru_cell_graph_infer.cpp
 * =============================================================================
 * Role: Graph-level inference function for the ThnnFusedGruCell operator.
 *        Registers a data-type inference callback via IMPL_OP(ThnnFusedGruCell).InferDataType.
 *        This tells the GE (Graph Engine) compiler how to deduce the output data
 *        type from the input data types during graph compilation.
 *
 *        Signature consistency with docs/thnn_fused_gru_cell/develop/proto.md:
 *          - Registered operator name: ThnnFusedGruCell.
 *          - Input/output counts: 5 inputs (input_gates / hidden_gates / hx /
 *            input_bias / hidden_bias) and 2 outputs (hy / storage), per the
 *            proto OpDef (§1); the callback serves this prototype.
 *          - InferDataType callback signature:
 *            static ge::graphStatus InferDataTypeForThnnFusedGruCell(gert::InferDataTypeContext *context)
 *
 * Contents:
 *   - InferDataTypeForThnnFusedGruCell(): all outputs follow the input dtype
 *     (callback form, proto.md §2 same-dtype combinations): the dtype dispatch
 *     anchor input_gates must be float32/float16/bfloat16 and every provided
 *     input must share that dtype; hy and storage both inherit it.  A mixed
 *     dtype combination or an unsupported dtype is rejected without touching
 *     the output descriptors, so outputs stay DT_UNDEFINED.
 *   - [REF_SAMPLE] block: the original sample dtype-inference logic (x/y→z
 *     equal-dtype propagation) preserved verbatim in comments.
 *   - IMPL_OP(ThnnFusedGruCell).InferDataType(InferDataTypeForThnnFusedGruCell): registers
 *     the inference function with the operator registry.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

// op_impl_registry.h: provides IMPL_OP macro, gert::InferDataTypeContext.
#include "register/op_impl_registry.h"

#include <cstddef>

#include "graph/types.h"

// Use GE namespace for graphStatus and GRAPH_SUCCESS.
using namespace ge;

namespace ops {

namespace {

// Input/output port indices (proto OpDef §1 order).
constexpr size_t kInputGatesIdx = 0U;  // input_gates  (dtype dispatch anchor)
constexpr size_t kHiddenGatesIdx = 1U; // hidden_gates
constexpr size_t kHxIdx = 2U;          // hx
constexpr size_t kInputBiasIdx = 3U;   // input_bias   optional
constexpr size_t kHiddenBiasIdx = 4U;  // hidden_bias  optional
constexpr size_t kHyIdx = 0U;          // hy
constexpr size_t kStorageIdx = 1U;     // storage

// dtype whitelist = the 3 same-dtype combinations of proto.md §2 / spec §2.2.
bool IsSupportedGruCellDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

} // namespace

/**
 * InferDataTypeForThnnFusedGruCell: GE data-type inference callback for ThnnFusedGruCell.
 *
 * Parameters:
 *   context — [in/out] inference context; provides input dtypes and accepts
 *             the computed output dtypes.
 *
 * Returns:
 *   ge::GRAPH_SUCCESS when the dtype dispatch anchor input_gates carries a
 *   supported dtype (float32 / float16 / bfloat16) and every provided input
 *   shares it; ge::GRAPH_FAILED for an unsupported anchor dtype or a mixed
 *   dtype combination.
 *
 * Logic (callback dtype strategy, all outputs follow the input dtype):
 *   The outputs are only set after all validation has succeeded, so a rejected
 *   graph leaves hy / storage as DT_UNDEFINED.  A DT_UNDEFINED optional bias
 *   input means the bias is absent (≡ all-zero bias, proto.md §1) and is not
 *   required to match.
 */
static ge::graphStatus InferDataTypeForThnnFusedGruCell(gert::InferDataTypeContext* context)
{
    // Dispatch anchor: input_gates dtype must be one of the 3 declared combos.
    const ge::DataType anchorDataType = context->GetInputDataType(kInputGatesIdx);
    if (!IsSupportedGruCellDtype(anchorDataType)) {
        return ge::GRAPH_FAILED;
    }

    // Every provided input must share the anchor dtype (same-dtype combos,
    // proto.md §2).  Required inputs (hidden_gates / hx) must be present;
    // optional biases may be DT_UNDEFINED (absent ≡ all-zero bias).
    for (const size_t idx : {kHiddenGatesIdx, kHxIdx}) {
        if (context->GetInputDataType(idx) != anchorDataType) {
            return ge::GRAPH_FAILED;
        }
    }
    for (const size_t idx : {kInputBiasIdx, kHiddenBiasIdx}) {
        const ge::DataType biasDataType = context->GetInputDataType(idx);
        if (biasDataType == ge::DT_UNDEFINED) {
            continue;
        }
        if (biasDataType != anchorDataType) {
            return ge::GRAPH_FAILED;
        }
    }

    // All outputs (hy, storage) inherit the anchor input dtype.
    context->SetOutputDataType(kHyIdx, anchorDataType);
    context->SetOutputDataType(kStorageIdx, anchorDataType);
    return ge::GRAPH_SUCCESS;
}

// [REF_SAMPLE] BEGIN — original sample dtype-inference logic (x/y→z equal-dtype
// propagation).  Preserved verbatim as comments; superseded by the
// anchor-dtype implementation above.  Do not delete.
//
// static ge::graphStatus InferDataTypeForThnnFusedGruCell(gert::InferDataTypeContext *context)
// {
//     // Retrieve both input dtypes (indices 0 = x, 1 = y).
//     const ge::DataType xDataType = context->GetInputDataType(0);
//     const ge::DataType yDataType = context->GetInputDataType(1);
//
//     if (xDataType != yDataType) {
//         return ge::GRAPH_FAILED;
//     }
//
//     // Set output 0 (z) only after all validation has succeeded.
//     context->SetOutputDataType(0, xDataType);
//     return ge::GRAPH_SUCCESS;
// }
//
// [REF_SAMPLE] END

/**
 * IMPL_OP(ThnnFusedGruCell).InferDataType(...): registers the dtype inference function
 *   for the operator named "ThnnFusedGruCell" at static init time.  When GE encounters an
 *   ThnnFusedGruCell node during graph compilation, it calls InferDataTypeForThnnFusedGruCell
 *   to determine the output type.
 */
IMPL_OP(ThnnFusedGruCell).InferDataType(InferDataTypeForThnnFusedGruCell);

} // namespace ops
