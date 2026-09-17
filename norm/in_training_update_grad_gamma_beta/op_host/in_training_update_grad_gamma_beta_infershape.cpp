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
 * Role: Shape / dtype inference functions for the INTrainingUpdateGradGammaBeta
 *        operator.  Registers both callbacks via
 *        IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(...).InferDataType(...).
 *        This tells the CANN framework how to deduce the output shape and dtype
 *        from the inputs BEFORE kernel execution (needed for memory allocation).
 *
 * Contents:
 *   - InferShapeForINTrainingUpdateGradGammaBeta(): single-source derivation
 *     pd_gamma = res_gamma.shape with dim0 set to 1; pd_beta = pd_gamma.
 *   - InferDataTypeForINTrainingUpdateGradGammaBeta(): outputs pass through the
 *     (shared) input dtype; mismatched input dtypes and declared-but-wrong
 *     output dtypes are rejected.
 *   - IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(...): registers the callback.
 *
 * Derivation contract (self-contained declaration of this operator):
 *   - pd_gamma.shape = res_gamma.shape 且 dim0 置 1（axis=0 + keepdims 固定语义；
 *     known-rank 且 rank >= 1 时仅 SetDim(0, 1)，其余维原样拷贝，含 -1 动态维与 0 维）。
 *   - pd_beta.shape = pd_gamma.shape（单源推导：只读 res_gamma；res_beta 的同形性
 *     是 tiling 前置校验（host tiling 流程 3.2 step 5，违约报 shape_mismatch），
 *     不在本推导内拒绝）。
 *   - unknown-rank 输入原样透传（IsUnknownRank 为真时不执行 SetDim(0, 1)）。
 *
 * Graph-mode parameter checks (GEIR L2 gate):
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
 *   style violations are un-rejectable on that path (documented here as a
 *   known GEIR-path limitation); the tiling entry keeps an equivalent
 *   output-shape contract check (ValidateInputs step 7) as defense for any
 *   execution path whose output shapes survive to tiling time.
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
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

#include <cstdint>
#include <vector>

#include "graph/types.h"
#include "graph/utils/type_utils.h"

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
// (-1) dims.  NOTE (2026-09-10): in the CANN 9.2.0 V2 callback the
// TTK-GEIR path initialises the output-shape storage EMPTY at callback time,
// so this check is a no-op there (EX-S5/S6 declared-shape violations are
// GEIR-inapplicable); it is contract defense for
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
// graph builder has explicitly typed with a valid non-ND origin format must
// match the (shared) input origin format.  ND is skipped: it is the
// "untyped/any dense view" alias that static_nd_agnostic execution normalises to, not a
// declaration.  A descriptor whose origin format is outside the ge::Format
// value domain (e.g. the unset sentinel a context builder leaves when the
// port was never typed) is not an explicit declaration either — skip.
bool OutputFormatMirrorsInput(const gert::InferShapeContext* context, const size_t index,
                              const ge::Format inputOriginFormat)
{
    const gert::CompileTimeTensorDesc* desc = context->GetOutputDesc(index);
    if (desc == nullptr) {
        return true;
    }
    const ge::Format outputOriginFormat = desc->GetOriginFormat();
    if (outputOriginFormat < ge::FORMAT_NCHW || outputOriginFormat >= ge::FORMAT_END) {
        return true;
    }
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
 *   tiling entry validation, not by this derivation — 上游 authoritative
 *   behavior).
 *
 * Design:
 *   Input 0 = res_gamma, input 1 = res_beta, output 0 = pd_gamma, output 1 =
 *   pd_beta.  pd_gamma copies res_gamma's shape with dim0 set to 1 (axis=0 +
 *   keepdims fixed semantics); pd_beta copies pd_gamma exactly.  UNKNOWN_RANK
 *   on res_gamma propagates to both outputs untouched.  res_beta's same-shape
 *   constraint is enforced upstream (tiling 3.2), not here.
 */
static ge::graphStatus InferShapeForINTrainingUpdateGradGammaBeta(gert::InferShapeContext* context)
{
    const gert::Shape* inShape = context->GetInputShape(0); // res_gamma（单源）
    if (inShape == nullptr) {
        OP_LOGE(context, "res_gamma input shape is null");
        return GRAPH_FAILED;
    }
    gert::Shape* pdGammaShape = context->GetOutputShape(0);
    if (pdGammaShape == nullptr) {
        OP_LOGE(context, "pd_gamma output shape storage is null");
        return GRAPH_FAILED;
    }
    gert::Shape* pdBetaShape = context->GetOutputShape(1);
    if (pdBetaShape == nullptr) {
        OP_LOGE(context, "pd_beta output shape storage is null");
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Format domain on both inputs (caller-declared origin
    // format must be one of NCHW/NHWC/NCDHW/NDHWC/ND).
    if (!InputFormatAllowed(context, 0U) || !InputFormatAllowed(context, 1U)) {
        OP_LOGE(context, "input origin format outside the supported domain (NCHW/NHWC/NCDHW/NDHWC/ND)");
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Both inputs must share one origin format (TUPLE_REDUCE
    // same-format contract; host tiling 流程 3.2 checks the same on the storage
    // formats, which GE has already normalised to ND by tiling time — the
    // origin formats here are still the caller-declared values).
    const gert::CompileTimeTensorDesc* gammaDesc = context->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* betaDesc = context->GetInputDesc(1);
    const ge::Format gammaOriginFormat = (gammaDesc != nullptr) ? gammaDesc->GetOriginFormat() : ge::FORMAT_ND;
    const ge::Format betaOriginFormat = (betaDesc != nullptr) ? betaDesc->GetOriginFormat() : ge::FORMAT_ND;
    if (gammaDesc != nullptr && betaDesc != nullptr && gammaOriginFormat != betaOriginFormat) {
        OP_LOGE(context, "res_beta origin format %s != res_gamma origin format %s (same-format required)",
                ge::TypeUtils::FormatToSerialString(betaOriginFormat).c_str(),
                ge::TypeUtils::FormatToSerialString(gammaOriginFormat).c_str());
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Origin format must match the origin-shape rank
    // (NCHW/NHWC are 4-D formats, NCDHW/NDHWC are 5-D formats; ND is
    // rank-agnostic).  Unknown-rank inputs defer this judgement.
    if (!FormatMatchesRank(gammaOriginFormat, inShape)) {
        OP_LOGE(context, "res_gamma origin format %s does not match its shape rank (format-rank pairing)",
                ge::TypeUtils::FormatToSerialString(gammaOriginFormat).c_str());
        return GRAPH_FAILED;
    }
    const gert::Shape* betaShape = context->GetInputShape(1);
    if (betaShape != nullptr && !FormatMatchesRank(betaOriginFormat, betaShape)) {
        OP_LOGE(context, "res_beta origin format %s does not match its shape rank (format-rank pairing)",
                ge::TypeUtils::FormatToSerialString(betaOriginFormat).c_str());
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Every explicitly typed (non-ND) output descriptor must
    // mirror the input origin format (OpDef output format columns mirror the
    // input columns).
    if (!OutputFormatMirrorsInput(context, 0U, gammaOriginFormat) ||
        !OutputFormatMirrorsInput(context, 1U, gammaOriginFormat)) {
        OP_LOGE(context, "declared output origin format does not mirror the input origin format");
        return GRAPH_FAILED;
    }

    // [Graph-mode check] Caller-declared output-shape contract (opportunistic
    // defense).  A concretely pre-populated output storage must equal the
    // derived shape (input with dim0 -> 1).  CANN 9.2.0 V2 TTK-GEIR leaves the
    // storage empty (check skips; EX-S5/S6 un-rejectable on that path);
    // graph builders that do pre-populate are validated here.
    if (!IsUnknownRank(inShape) && inShape->GetDimNum() >= 1) {
        gert::Shape expected = *inShape;
        expected.SetDim(0, 1);
        const gert::Shape* declaredGamma = context->GetOutputShape(0);
        if (IsFullyConcretelyDeclared(declaredGamma) && !(*declaredGamma == expected)) {
            OP_LOGE(context, "declared pd_gamma shape mismatches the derived shape (input with dim0 -> 1)");
            return GRAPH_FAILED;
        }
        const gert::Shape* declaredBeta = context->GetOutputShape(1);
        if (IsFullyConcretelyDeclared(declaredBeta) && !(*declaredBeta == expected)) {
            OP_LOGE(context, "declared pd_beta shape mismatches the derived shape (input with dim0 -> 1)");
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
 * InferDataTypeForINTrainingUpdateGradGammaBeta: GE data-type inference callback.
 *
 * Derivation: pd_gamma.dtype = res_gamma.dtype; pd_beta.dtype = res_beta.dtype
 * (dtype promotion: same_as_first_input — no cast).  The contract restricts
 * all four ports to fp32, so in practice this is a pure fp32 pass-through.
 *
 * Pre-check (not a derivation branch): both inputs must share one dtype; a
 * mismatched pair is rejected without touching the output descriptors.  An
 * output descriptor the graph builder has explicitly typed (value other than
 * DT_UNDEFINED) must agree with the derived dtype; a declared-but-wrong
 * output dtype (e.g. DT_BF16 where DT_FLOAT is derived) fails the derivation,
 * so graphs that declare illegal output dtypes are rejected at compile time
 * instead of silently allocating wrongly-typed outputs.
 */
static ge::graphStatus InferDataTypeForINTrainingUpdateGradGammaBeta(gert::InferDataTypeContext* context)
{
    const ge::DataType resGammaDataType = context->GetInputDataType(0);
    const ge::DataType resBetaDataType = context->GetInputDataType(1);

    if (resGammaDataType != resBetaDataType) {
        OP_LOGE(context, "res_beta dtype %s != res_gamma dtype %s",
                ge::TypeUtils::DataTypeToSerialString(resBetaDataType).c_str(),
                ge::TypeUtils::DataTypeToSerialString(resGammaDataType).c_str());
        return ge::GRAPH_FAILED;
    }

    const ge::DataType derivedOutputDataTypes[2] = {resGammaDataType, resBetaDataType};

    for (size_t i = 0; i < 2; ++i) {
        const ge::DataType declaredDataType = context->GetOutputDataType(i);
        // Only a VALID explicitly-declared dtype (inside the ge::DataType domain,
        // not DT_UNDEFINED and not the DT_MAX "unset" sentinel some context
        // builders initialise storage with) is treated as a declaration.
        if (declaredDataType != ge::DT_UNDEFINED && declaredDataType < ge::DT_MAX &&
            declaredDataType != derivedOutputDataTypes[i]) {
            OP_LOGE(context, "declared output[%zu] dtype %s != derived dtype %s", i,
                    ge::TypeUtils::DataTypeToSerialString(declaredDataType).c_str(),
                    ge::TypeUtils::DataTypeToSerialString(derivedOutputDataTypes[i]).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    for (size_t i = 0; i < 2; ++i) {
        context->SetOutputDataType(i, derivedOutputDataTypes[i]);
    }
    return ge::GRAPH_SUCCESS;
}

/**
 * IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(...).InferDataType(...):
 *   Registers the shape and dtype inference callbacks at static init time.
 *   When the framework needs the output shape/dtype of an
 *   INTrainingUpdateGradGammaBeta node, it calls the registered callbacks.
 */
IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta)
    .InferShape(InferShapeForINTrainingUpdateGradGammaBeta)
    .InferDataType(InferDataTypeForINTrainingUpdateGradGammaBeta);

} // namespace ops
