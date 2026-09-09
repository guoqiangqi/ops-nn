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
 * thnn_fused_gru_cell_package/op_host/thnn_fused_gru_cell_infershape.cpp
 * =============================================================================
 * Role: Shape inference function for the ThnnFusedGruCell operator.
 *        Registers a shape inference callback via IMPL_OP_INFERSHAPE(ThnnFusedGruCell).
 *        This tells the CANN framework how to deduce the output shapes from the
 *        input shapes BEFORE kernel execution (needed for memory allocation).
 *
 *        Signature consistency with docs/thnn_fused_gru_cell/develop/proto.md:
 *          - Registered operator name: ThnnFusedGruCell.
 *          - Input/output counts: 5 inputs (input_gates / hidden_gates / hx /
 *            input_bias / hidden_bias) and 2 outputs (hy / storage), per the
 *            proto OpDef (§1); the callback serves this prototype.
 *          - InferShape callback signature:
 *            static ge::graphStatus InferShapeForThnnFusedGruCell(gert::InferShapeContext* context)
 *
 * Contents:
 *   - InferShapeForThnnFusedGruCell(): GE V2 shape inference (gert::InferShapeContext):
 *     hx-anchored derivation — hy.shape = hx.shape = (B, H) and
 *     storage.shape = (hx.shape[0], 5 * hx.shape[1]) = (B, 5H), proto.md §4 —
 *     plus the front validation chain that mirrors the tiling ValidateChain
 *     (§9.7 #2–#7): gate rank/shape/batch/3H alignment and bias numel == 3H.
 *     Empty tensors (B == 0 or H == 0) are legal; a known unknown-dim (-1)
 *     propagates and only skips the checks it participates in.
 *   - [REF_SAMPLE] block: the original sample shape-inference logic (x/y→z
 *     equal-shape propagation) preserved verbatim in comments.
 *   - IMPL_OP_INFERSHAPE(ThnnFusedGruCell).InferShape(...): registers the callback.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

// op_impl_registry.h: provides IMPL_OP_INFERSHAPE macro, gert::InferShapeContext.
#include "register/op_impl_registry.h"

#include <cstdint>
#include <vector>

#include "graph/types.h"

using namespace ge;

namespace ops {

namespace {

// Input/output port indices (proto OpDef §1 order).
constexpr size_t kInputGatesIdx = 0U;  // input_gates  (B, 3H), dtype dispatch anchor
constexpr size_t kHiddenGatesIdx = 1U; // hidden_gates (B, 3H)
constexpr size_t kHxIdx = 2U;          // hx           (B, H), output allocation anchor
constexpr size_t kInputBiasIdx = 3U;   // input_bias   (3H,) optional
constexpr size_t kHiddenBiasIdx = 4U;  // hidden_bias  (3H,) optional
constexpr size_t kHyIdx = 0U;          // hy           (B, H)
constexpr size_t kStorageIdx = 1U;     // storage      (B, 5H)

bool IsUnknownRank(const gert::Shape* shape)
{
    return shape != nullptr && shape->GetDimNum() == 1 && shape->GetDim(0) == ge::UNKNOWN_DIM_NUM;
}

// A concrete (known) dimension value: >= 0.  -1 encodes an unknown dim.
bool IsKnownDim(int64_t dim) { return dim >= 0; }

// Dims match when equal or when either side is unknown (-1).
bool DimsCompatible(int64_t lhs, int64_t rhs) { return lhs == rhs || !IsKnownDim(lhs) || !IsKnownDim(rhs); }

void SetUnknownRank(gert::Shape* shape)
{
    shape->SetDimNum(1);
    shape->SetDim(0, ge::UNKNOWN_DIM_NUM);
}

} // namespace

/**
 * InferShapeForThnnFusedGruCell: GE shape inference callback.
 *
 * Parameters:
 *   context — [in/out] provides input shapes and accepts the output shapes.
 *
 * Returns:
 *   GRAPH_SUCCESS when the inputs satisfy the shape contract and both output
 *   shapes could be derived; GRAPH_FAILED for null descriptors, rank
 *   violations, or conflicting known dimensions.
 *
 * Derivation (hx-anchored, proto.md §4):
 *   hy.shape = hx.shape = (B, H);
 *   storage.shape = (hx.shape[0], 5 * hx.shape[1]) = (B, 5H).
 *
 * Validation chain (mirrors the tiling ValidateChain §9.7 #2–#7, applied only
 * to known values so dynamic shapes with -1 dims still compile):
 *   - input_gates / hidden_gates / hx are rank 2; a present bias is rank 1.
 *   - hidden_gates.shape == input_gates.shape.
 *   - input_gates.shape[1] == 3 * hx.shape[1] (gate thirds align with H).
 *   - input_gates.shape[0] == hx.shape[0] (batch consistent).
 *   - present bias numel == 3 * hx.shape[1].
 *   Empty tensors (B == 0 / H == 0) pass through as legal shapes.
 */
static ge::graphStatus InferShapeForThnnFusedGruCell(gert::InferShapeContext* context)
{
    const gert::Shape* inputGates = context->GetInputShape(kInputGatesIdx);
    const gert::Shape* hiddenGates = context->GetInputShape(kHiddenGatesIdx);
    const gert::Shape* hx = context->GetInputShape(kHxIdx);
    const gert::Shape* inputBias = context->GetInputShape(kInputBiasIdx);
    const gert::Shape* hiddenBias = context->GetInputShape(kHiddenBiasIdx);
    gert::Shape* hy = context->GetOutputShape(kHyIdx);
    gert::Shape* storage = context->GetOutputShape(kStorageIdx);
    if (inputGates == nullptr || hiddenGates == nullptr || hx == nullptr || inputBias == nullptr ||
        hiddenBias == nullptr || hy == nullptr || storage == nullptr) {
        return GRAPH_FAILED;
    }

    // Unknown-rank hx cannot be anchored: propagate UNKNOWN_RANK to both outputs.
    if (IsUnknownRank(hx)) {
        SetUnknownRank(hy);
        SetUnknownRank(storage);
        return GRAPH_SUCCESS;
    }

    // hx is the (B, H) output allocation anchor and must be rank 2 (#4).
    if (hx->GetDimNum() != 2U) {
        return GRAPH_FAILED;
    }
    const int64_t batch = hx->GetDim(0);
    const int64_t hidden = hx->GetDim(1);

    // Gate inputs must be rank 2 (B, 3H) when their rank is known (#2).
    for (const gert::Shape* gates : {inputGates, hiddenGates}) {
        if (IsUnknownRank(gates)) {
            continue;
        }
        if (gates->GetDimNum() != 2U) {
            return GRAPH_FAILED;
        }
    }

    // hidden_gates.shape == input_gates.shape (#3), unknown dims resolve freely.
    if (!IsUnknownRank(inputGates) && !IsUnknownRank(hiddenGates)) {
        for (size_t i = 0; i < 2U; ++i) {
            if (!DimsCompatible(inputGates->GetDim(i), hiddenGates->GetDim(i))) {
                return GRAPH_FAILED;
            }
        }
    }

    for (const gert::Shape* gates : {inputGates, hiddenGates}) {
        if (IsUnknownRank(gates)) {
            continue;
        }
        // input_gates.shape[0] == hx.shape[0]: batch consistent (#6).
        if (!DimsCompatible(gates->GetDim(0), batch)) {
            return GRAPH_FAILED;
        }
        // input_gates.shape[1] == 3 * hx.shape[1]: gate thirds align with H (#5).
        if (IsKnownDim(hidden)) {
            if (!DimsCompatible(gates->GetDim(1), 3 * hidden)) {
                return GRAPH_FAILED;
            }
        }
    }

    // Present biases are rank-1 with numel == 3H (#7); an unknown-rank or
    // unknown-numel bias only skips the numel check.
    for (const gert::Shape* bias : {inputBias, hiddenBias}) {
        if (IsUnknownRank(bias)) {
            continue;
        }
        if (bias->GetDimNum() != 1U) {
            return GRAPH_FAILED;
        }
        if (IsKnownDim(hidden) && !DimsCompatible(bias->GetDim(0), 3 * hidden)) {
            return GRAPH_FAILED;
        }
    }

    // hy = hx.shape = (B, H); the empty-tensor path (B == 0 / H == 0) is legal.
    hy->SetDimNum(2);
    hy->SetDim(0, batch);
    hy->SetDim(1, hidden);

    // storage = (B, 5H); an unknown H (-1) stays unknown instead of -5.
    int64_t storageHidden = hidden;
    if (IsKnownDim(storageHidden)) {
        storageHidden = 5 * storageHidden;
    }
    storage->SetDimNum(2);
    storage->SetDim(0, batch);
    storage->SetDim(1, storageHidden);
    return GRAPH_SUCCESS;
}

// [REF_SAMPLE] BEGIN — original sample shape-inference logic (x/y→z equal-shape
// propagation with UNKNOWN_RANK / UNKNOWN_DIM handling).  Preserved verbatim as
// comments; superseded by the hx-anchored implementation above.  Do not delete.
//
// static ge::graphStatus InferShapeForThnnFusedGruCell(gert::InferShapeContext* context)
// {
//     const gert::Shape* xShape = context->GetInputShape(0);
//     const gert::Shape* yShape = context->GetInputShape(1);
//     gert::Shape* zShape = context->GetOutputShape(0);
//     if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
//         return GRAPH_FAILED;
//     }
//
//     if (IsUnknownRank(xShape) || IsUnknownRank(yShape)) {
//         zShape->SetDimNum(1);
//         zShape->SetDim(0, ge::UNKNOWN_DIM_NUM);
//         return GRAPH_SUCCESS;
//     }
//
//     const size_t rank = xShape->GetDimNum();
//     if (rank != yShape->GetDimNum()) {
//         return GRAPH_FAILED;
//     }
//
//     std::vector<int64_t> outputDims(rank);
//     for (size_t i = 0; i < rank; ++i) {
//         const int64_t xDim = xShape->GetDim(i);
//         const int64_t yDim = yShape->GetDim(i);
//         if (xDim == yDim) {
//             outputDims[i] = xDim;
//         } else if (xDim == ge::UNKNOWN_DIM) {
//             outputDims[i] = yDim;
//         } else if (yDim == ge::UNKNOWN_DIM) {
//             outputDims[i] = xDim;
//         } else {
//             return GRAPH_FAILED;
//         }
//     }
//
//     zShape->SetDimNum(rank);
//     for (size_t i = 0; i < rank; ++i) {
//         zShape->SetDim(i, outputDims[i]);
//     }
//     return GRAPH_SUCCESS;
// }
//
// [REF_SAMPLE] END

/**
 * IMPL_OP_INFERSHAPE(ThnnFusedGruCell).InferShape(InferShapeForThnnFusedGruCell):
 *   Registers the shape inference function at static init time.  When the
 *   framework needs to determine the output shape of an ThnnFusedGruCell node, it
 *   calls InferShapeForThnnFusedGruCell.
 */
IMPL_OP_INFERSHAPE(ThnnFusedGruCell).InferShape(InferShapeForThnnFusedGruCell);

} // namespace ops
