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
 * op/op_graph/in_training_update_grad_gamma_beta_graph_infer.cpp
 * =============================================================================
 * Role: Graph-level inference function for the INTrainingUpdateGradGammaBeta operator.
 *        Registers a data-type inference callback via IMPL_OP(INTrainingUpdateGradGammaBeta).InferDataType.
 *        This tells the GE (Graph Engine) compiler how to deduce the output data
 *        type from the input data types during graph compilation.
 *
 * Contents:
 *   - InferDataTypeForINTrainingUpdateGradGammaBeta(): requires matching input
 *     dtypes, verifies any explicitly declared output dtype against the derived
 *     one, and sets both output dtypes from the inputs.
 *   - IMPL_OP(INTrainingUpdateGradGammaBeta).InferDataType(InferDataTypeForINTrainingUpdateGradGammaBeta): registers
 *     the inference function with the operator registry.
 *
 * Why this is needed:
 *   When GE builds an execution graph, it needs to propagate types through the
 *   graph nodes.  Without this inference function, GE cannot determine the
 *   output type of INTrainingUpdateGradGammaBeta nodes, causing compilation failures.
 *
 * Source of truth (design/InferShapeDtype.md「InferDataType」, canndev
 * authoritative semantics, REQUIREMENTS §5.7):
 *   - pd_gamma.dtype = res_gamma.dtype; pd_beta.dtype = res_beta.dtype
 *     (spec outputs.dtype_rule, promotion: same_as_first_input — no cast).
 *     The contract restricts all four ports to fp32 (REG_OP
 *     TensorType({DT_FLOAT}), OpDef DataType({DT_FLOAT})), so the derivation is
 *     a pure fp32 pass-through in practice.
 *   - Pre-check (not a derivation branch): both inputs must share one dtype;
 *     a mismatched pair is rejected here (spec error_codes dtype_not_supported
 *     family; L2 negative expects ACL_ERROR_DTYPES_NOT_MATCH).
 *   - Graph-mode parameter check: an output descriptor the graph builder has
 *     explicitly typed (GetOutputDataType != DT_UNDEFINED) must agree with the
 *     derived dtype.  A declared-but-wrong output dtype (e.g. DT_BF16 where
 *     DT_FLOAT is derived) fails the derivation, so GEIR graphs that declare
 *     illegal output dtypes are rejected at compile time instead of silently
 *     allocating wrongly-typed outputs.
 *
 * Operator name variants:
 *   - PascalCase:   INTrainingUpdateGradGammaBeta
 *   - snake_case:   in_training_update_grad_gamma_beta
 *   - UPPER_SNAKE:  IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
 *   - camelCase:    inTrainingUpdateGradGammaBeta
 *
 * To create a new operator (e.g. FooBar), replace:
 *   INTrainingUpdateGradGammaBeta → FooBar
 *   InferDataTypeForINTrainingUpdateGradGammaBeta → InferDataTypeForFooBar
 *   IMPL_OP(INTrainingUpdateGradGammaBeta) → IMPL_OP(FooBar)
 * =============================================================================
 */

// op_impl_registry.h: provides IMPL_OP macro, gert::InferDataTypeContext.
#include "register/op_impl_registry.h"

// Use GE namespace for graphStatus and GRAPH_SUCCESS.
using namespace ge;

namespace ops {

namespace {

// Number of operator outputs (pd_gamma, pd_beta).
constexpr size_t kOutputNum = 2U;

} // namespace

/**
 * InferDataTypeForINTrainingUpdateGradGammaBeta: GE data-type inference callback for INTrainingUpdateGradGammaBeta.
 *
 * Parameters:
 *   context — [in/out] inference context; provides input dtypes and accepts
 *             the computed output dtypes.
 *
 * Returns:
 *   ge::GRAPH_SUCCESS when both inputs share one dtype and every explicitly
 *   declared output dtype matches the derived dtype; ge::GRAPH_FAILED
 *   otherwise.
 *
 * Logic:
 *   INTrainingUpdateGradGammaBeta accepts only equal input dtypes (res_gamma, res_beta).  A
 *   mismatched pair is rejected without touching the output descriptors, so
 *   an output that starts as DT_UNDEFINED remains DT_UNDEFINED.  Each output
 *   descriptor the graph builder has already typed (value other than
 *   DT_UNDEFINED) must agree with the dtype derived for that output; a
 *   declared-but-wrong output dtype fails the derivation.  Only after all
 *   validation succeeds are the output dtypes set.
 */
static ge::graphStatus InferDataTypeForINTrainingUpdateGradGammaBeta(gert::InferDataTypeContext* context)
{
    // Retrieve both input dtypes (index 0 = res_gamma, 1 = res_beta).
    const ge::DataType resGammaDataType = context->GetInputDataType(0);
    const ge::DataType resBetaDataType = context->GetInputDataType(1);

    if (resGammaDataType != resBetaDataType) {
        return ge::GRAPH_FAILED;
    }

    // Derived dtypes: pd_gamma = res_gamma.dtype; pd_beta = res_beta.dtype.
    // Both inputs share one dtype at this point, so both outputs agree too.
    const ge::DataType derivedOutputDataTypes[kOutputNum] = {resGammaDataType, resBetaDataType};

    // Graph-mode parameter check: an explicitly declared output dtype (any
    // value other than DT_UNDEFINED) must match the derived dtype.  Outputs
    // left untyped (DT_UNDEFINED) simply receive the derived dtype below.
    for (size_t i = 0; i < kOutputNum; ++i) {
        const ge::DataType declaredDataType = context->GetOutputDataType(i);
        if (declaredDataType != ge::DT_UNDEFINED && declaredDataType != derivedOutputDataTypes[i]) {
            return ge::GRAPH_FAILED;
        }
    }

    // Set both outputs (pd_gamma, pd_beta) only after all validation has
    // succeeded.
    for (size_t i = 0; i < kOutputNum; ++i) {
        context->SetOutputDataType(i, derivedOutputDataTypes[i]);
    }
    return ge::GRAPH_SUCCESS;
}

/**
 * IMPL_OP(INTrainingUpdateGradGammaBeta).InferDataType(...): registers the dtype inference function
 *   for the operator named "INTrainingUpdateGradGammaBeta" at static init time.  When GE encounters
 *   an INTrainingUpdateGradGammaBeta node during graph compilation, it calls
 * InferDataTypeForINTrainingUpdateGradGammaBeta to determine the output type.
 */
IMPL_OP(INTrainingUpdateGradGammaBeta).InferDataType(InferDataTypeForINTrainingUpdateGradGammaBeta);

} // namespace ops
