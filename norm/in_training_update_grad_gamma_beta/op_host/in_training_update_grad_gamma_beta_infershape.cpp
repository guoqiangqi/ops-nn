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
 * op/op_host/in_training_update_grad_gamma_beta_infershape.cpp
 * =============================================================================
 * Role: Shape inference function for the INTrainingUpdateGradGammaBeta operator.
 *        Registers a shape inference callback via IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).
 *        This tells the CANN framework how to deduce the output shape from the
 *        input shapes BEFORE kernel execution (needed for memory allocation).
 *
 * Contents:
 *   - InferShapeForINTrainingUpdateGradGammaBeta(): single-source derivation
 *     pd_gamma = res_gamma.shape with dim0 set to 1; pd_beta = pd_gamma.
 *   - IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(...): registers the callback.
 *
 * Source of truth (design/InferShapeDtype.md, canndev authoritative semantics,
 * REQUIREMENTS §5.7 op_proto/runtime/intraining_ops.cc:36-56):
 *   - pd_gamma.shape = res_gamma.shape 且 dim0 置 1（axis=0 + keepdims 固定语义，
 *     spec reduction.axis_source: fixed / fixed_value: 0；known-rank 且 rank >= 1
 *     时仅 SetDim(0, 1)，其余维原样拷贝，含 -1 动态维与 0 维）。
 *   - pd_beta.shape = pd_gamma.shape（单源推导：只读 res_gamma；res_beta 的同形性
 *     是 tiling 前置校验（HostTiling.md §3.2 step 5，违约报 shape_mismatch），
 *     不在本推导内拒绝——与 canndev 权威实现一致）。
 *   - unknown-rank 输入原样透传（IsUnknownRank 为真时不执行 SetDim(0, 1)）。
 *
 * Graph-mode parameter checks (STATE Flow-B Task 34, GEIR L2 gate):
 *   GE graph compilation does not validate the caller-declared port
 *   descriptors against the operator contract by itself (NeedCheckSupportFlag
 *   is false and the deployed binary formatMode is static_nd_agnostic, so the
 *   format is normalised to ND before the tiling/binary-selection layer).
 *   The derivation callbacks are the earliest point that still observes the
 *   caller's original descriptors, so contract checks live here:
 *   - Format domain: the origin format of both inputs must be one of the four
 *     public formats (NCHW/NHWC/NCDHW/NDHWC) or the ND dense alias (the OpDef
 *     format columns); anything else (e.g. FRACTAL_NZ) fails the derivation.
 *   - Same origin format on both inputs; origin format must match the
 *     origin-shape rank (NCHW/NHWC 4-D, NCDHW/NDHWC 5-D, ND rank-agnostic).
 *   - Output origin format must mirror the (shared) input origin format.
 *   Declared-output-SHAPE contract is enforced opportunistically: a concretely
 *   pre-populated output-shape storage must equal the derived shape (input
 *   shape with dim0 -> 1).  The CANN 9.2.0 V2 TTK-GEIR path initialises the
 *   storage empty (declared shapes erased before any callback), so EX-S5/S6
 *   style violations are un-rejectable there — they sit on the GEIR NA ledger
 *   (see tests/geir/not_applicable.csv); the aclnn path rejects them at the
 *   tiling output-shape contract step (ValidateInputs step 7).
 *
 * Operator name variants:
 *   - PascalCase:   INTrainingUpdateGradGammaBeta
 *   - snake_case:   in_training_update_grad_gamma_beta
 *   - UPPER_SNAKE:  IN_TRAINING_UPDATE_GRAD_GAMMA_BETA
 *   - camelCase:    inTrainingUpdateGradGammaBeta
 *
 * To create a new operator (e.g. FooBar), replace:
 *   INTrainingUpdateGradGammaBeta → FooBar
 *   InferShapeForINTrainingUpdateGradGammaBeta → InferShapeForFooBar
 *   IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta) → IMPL_OP_INFERSHAPE(FooBar)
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

bool IsUnknownRank(const gert::Shape* shape)
{
    return shape != nullptr && shape->GetDimNum() == 1 && shape->GetDim(0) == ge::UNKNOWN_DIM_NUM;
}

// Origin formats accepted by the public contract: the four public formats plus
// the ND dense alias (mirrors the OpDef format columns; FRACTAL_* and other
// storage layouts are rejected).
bool IsSupportedOriginFormat(const ge::Format format)
{
    switch (format) {
        case ge::FORMAT_NCHW:
        case ge::FORMAT_NHWC:
        case ge::FORMAT_NCDHW:
        case ge::FORMAT_NDHWC:
        case ge::FORMAT_ND:
            return true;
        default:
            return false;
    }
}

// Rank each public format is defined on (ND is rank-agnostic).
// A caller-declared origin format must be paired with a matching-rank origin
// shape: NCHW/NHWC are 4-D formats, NCDHW/NDHWC are 5-D formats.  Mismatched
// pairs (e.g. a rank-5 shape declared NCHW) violate the public contract.
bool FormatMatchesRank(const ge::Format format, const gert::Shape* shape)
{
    if (shape == nullptr || IsUnknownRank(shape)) {
        return true; // rank unknown at this stage — cannot judge, defer
    }
    const size_t rank = shape->GetDimNum();
    switch (format) {
        case ge::FORMAT_NCHW:
        case ge::FORMAT_NHWC:
            return rank == 4U;
        case ge::FORMAT_NCDHW:
        case ge::FORMAT_NDHWC:
            return rank == 5U;
        case ge::FORMAT_ND:
            return true;
        default:
            return false;
    }
}

// Graph-mode format-domain check: reads the caller-declared origin format of
// one input.  A null desc (input not instantiated in this context) is not a
// format violation — the missing-input rejection happens at graph validation.
bool InputFormatAllowed(const gert::InferShapeContext* context, const size_t index)
{
    const gert::CompileTimeTensorDesc* desc = context->GetInputDesc(index);
    if (desc == nullptr) {
        return true;
    }
    return IsSupportedOriginFormat(desc->GetOriginFormat());
}

// [Graph-mode check helper] A caller-declared output port is "fully
// concretely declared" when it carries a non-empty shape with no unknown
// (-1) dims.  NOTE (Task 34, 2026-09-10): in the CANN 9.2.0 V2 callback the
// TTK-GEIR path initialises the output-shape storage EMPTY at callback time,
// so this check is a no-op there (EX-S5/S6 declared-shape violations are
// GEIR-inapplicable and sit on the NA ledger); it is contract defense for
// any graph builder that DOES pre-populate declared output shapes.
bool IsFullyConcretelyDeclared(const gert::Shape* shape)
{
    if (shape == nullptr || shape->GetDimNum() == 0) {
        return false;
    }
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        if ((*shape)[i] < 0) {
            return false;
        }
    }
    return true;
}

// Graph-mode output-format mirror check: the OpDef declares every output
// format column as a mirror of the input columns, so an output descriptor the
// graph builder has explicitly typed with a non-ND origin format must match
// the (shared) input origin format.  ND is skipped: it is the "untyped/any
// dense view" alias the aclnn executor normalises to, not a declaration.
bool OutputFormatMirrorsInput(const gert::InferShapeContext* context, const size_t index,
                              const ge::Format inputOriginFormat)
{
    const gert::CompileTimeTensorDesc* desc = context->GetOutputDesc(index);
    if (desc == nullptr) {
        return true;
    }
    const ge::Format outputOriginFormat = desc->GetOriginFormat();
    if (outputOriginFormat == ge::FORMAT_ND) {
        return true;
    }
    return outputOriginFormat == inputOriginFormat;
}

} // namespace

/**
 * InferShapeForINTrainingUpdateGradGammaBeta: GE shape inference callback.
 *
 * Parameters:
 *   context — [in/out] provides input shapes and accepts the output shape.
 *
 * Returns:
 *   GRAPH_SUCCESS for a well-formed context; GRAPH_FAILED on null shape
 *   pointers, an input origin format outside the public contract, or a
 *   concretely declared output shape that differs from the derived shape
 *   (shape-contract violations between inputs are still rejected by the
 *   tiling entry validation, not by this derivation — canndev authoritative
 *   behavior).
 *
 * Design:
 *   Input 0 = res_gamma, input 1 = res_beta, output 0 = pd_gamma, output 1 =
 *   pd_beta.  pd_gamma copies res_gamma's shape with dim0 set to 1 (axis=0 +
 *   keepdims fixed semantics); pd_beta copies pd_gamma exactly.  UNKNOWN_RANK
 *   on res_gamma propagates to both outputs untouched.  res_beta's same-shape
 *   constraint is enforced upstream (tiling §3.2), not here.
 */
static ge::graphStatus InferShapeForINTrainingUpdateGradGammaBeta(gert::InferShapeContext* context)
{
    const gert::Shape* inShape = context->GetInputShape(0); // res_gamma（单源）
    if (inShape == nullptr) {
        return GRAPH_FAILED;
    }
    gert::Shape* pdGammaShape = context->GetOutputShape(0);
    if (pdGammaShape == nullptr) {
        return GRAPH_FAILED;
    }
    gert::Shape* pdBetaShape = context->GetOutputShape(1);
    if (pdBetaShape == nullptr) {
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Format domain on both inputs (caller-declared origin
    // format must be one of NCHW/NHWC/NCDHW/NDHWC/ND).
    if (!InputFormatAllowed(context, 0U) || !InputFormatAllowed(context, 1U)) {
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Both inputs must share one origin format (TUPLE_REDUCE
    // same-format contract; HostTiling.md §3.2 checks the same on the storage
    // formats, which GE has already normalised to ND by tiling time — the
    // origin formats here are still the caller-declared values).
    const gert::CompileTimeTensorDesc* gammaDesc = context->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* betaDesc = context->GetInputDesc(1);
    const ge::Format gammaOriginFormat = (gammaDesc != nullptr) ? gammaDesc->GetOriginFormat() : ge::FORMAT_ND;
    const ge::Format betaOriginFormat = (betaDesc != nullptr) ? betaDesc->GetOriginFormat() : ge::FORMAT_ND;
    if (gammaDesc != nullptr && betaDesc != nullptr && gammaOriginFormat != betaOriginFormat) {
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Origin format must match the origin-shape rank
    // (NCHW/NHWC are 4-D formats, NCDHW/NDHWC are 5-D formats; ND is
    // rank-agnostic).  Unknown-rank inputs defer this judgement.
    if (!FormatMatchesRank(gammaOriginFormat, inShape)) {
        return GRAPH_FAILED;
    }
    const gert::Shape* betaShape = context->GetInputShape(1);
    if (betaShape != nullptr && !FormatMatchesRank(betaOriginFormat, betaShape)) {
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Every explicitly typed (non-ND) output descriptor must
    // mirror the input origin format (OpDef output format columns mirror the
    // input columns).
    if (!OutputFormatMirrorsInput(context, 0U, gammaOriginFormat) ||
        !OutputFormatMirrorsInput(context, 1U, gammaOriginFormat)) {
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Caller-declared output-shape contract (opportunistic
    // defense).  A concretely pre-populated output storage must equal the
    // derived shape (input with dim0 -> 1).  CANN 9.2.0 V2 TTK-GEIR leaves the
    // storage empty (check skips; EX-S5/S6 un-rejectable there → NA ledger);
    // graph builders that do pre-populate are validated here.
    if (!IsUnknownRank(inShape) && inShape->GetDimNum() >= 1) {
        gert::Shape expected = *inShape;
        expected.SetDim(0, 1);
        const gert::Shape* declaredGamma = context->GetOutputShape(0);
        if (IsFullyConcretelyDeclared(declaredGamma) && !(*declaredGamma == expected)) {
            return GRAPH_FAILED;
        }
        const gert::Shape* declaredBeta = context->GetOutputShape(1);
        if (IsFullyConcretelyDeclared(declaredBeta) && !(*declaredBeta == expected)) {
            return GRAPH_FAILED;
        }
    }

    // pd_gamma = res_gamma.shape 且 dim0 置 1（known-rank 且 rank >= 1；
    // unknown-rank 原样透传，全量拷贝含 -1 动态维与 0 维）。
    *pdGammaShape = *inShape;
    if (!IsUnknownRank(inShape) && inShape->GetDimNum() >= 1) {
        pdGammaShape->SetDim(0, 1);
    }
    // pd_beta = pd_gamma（与 pd_gamma 完全一致，不再独立读 res_beta）。
    *pdBetaShape = *pdGammaShape;
    return GRAPH_SUCCESS;
}

/**
 * IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(InferShapeForINTrainingUpdateGradGammaBeta):
 *   Registers the shape inference function at static init time.  When the
 *   framework needs to determine the output shape of an INTrainingUpdateGradGammaBeta node, it
 *   calls InferShapeForINTrainingUpdateGradGammaBeta.
 */
IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(InferShapeForINTrainingUpdateGradGammaBeta);

} // namespace ops
