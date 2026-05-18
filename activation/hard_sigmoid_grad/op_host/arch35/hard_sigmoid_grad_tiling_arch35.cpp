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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file hard_sigmoid_grad_tiling_arch35.cpp
 * \brief HardSigmoidGrad Tiling implementation (arch35)
 */

#include <cmath>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/hard_sigmoid_grad_tiling_data.h"
#include "../../op_kernel/arch35/hard_sigmoid_grad_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// ─── UB buffer plan (after P0/P1 fixes; counts measured in fp32-equivalent slots
//     because all CompareScalar / arithmetic work happens on fp32 buffers) ───
//
// fp32 path → HardSigmoidGrad<float> in hard_sigmoid_grad.h
//   gradOutputQueue (T=float, BUFFER_NUM=2)  =>  2 × ubFactor × 4B
//   selfQueue       (T=float, BUFFER_NUM=2)  =>  2 × ubFactor × 4B
//   gradInputQueue  (T=float, BUFFER_NUM=2)  =>  2 × ubFactor × 4B
//   tmpBuf          (fp32, single)           =>  1 × ubFactor × 4B
//   maskBuf         (uint8_t, very small)    =>  (≤ ubFactor/8) bytes, negligible
//   Total ≈ 7 fp32 slots × ubFactor; bufferNum=8 keeps a 1-slot safety margin
//   to absorb the mask buffer plus any future tail-pad and avoid OOM at edge sizes.
//
// fp16 / bf16 path → HardSigmoidGradCastFp32<T> in hard_sigmoid_grad_bf16.h
//   gradOutputQueue (T=half/bf16, BUFFER_NUM=2)  =>  2 × ubFactor × 2B ≡ 1 fp32 slot
//   selfQueue       (T=half/bf16, BUFFER_NUM=2)  =>  2 × ubFactor × 2B ≡ 1 fp32 slot
//   gradInputQueue  (T=half/bf16, BUFFER_NUM=2)  =>  2 × ubFactor × 2B ≡ 1 fp32 slot
//   gradFp32, selfFp32, tmpFp32   (fp32, single) =>  3 × ubFactor × 4B
//   maskBuf         (uint8_t, very small)    =>  negligible
//   Total ≈ 6 fp32 slots × ubFactor; bufferNum=7 keeps a 1-slot safety margin
//   for mask + tail-pad in the same spirit as the fp32 path.
//
// All paths align ubFactor on max(ubBlockSize, 256B) (alignElem = 64 fp32 elements)
// so CompareScalar's 256B-rounded tail read (alignedCount ≤ ubLength_) never crosses
// the InitBuffer boundary regardless of currentNum.
constexpr int64_t COMPARE_ALIGN_BYTES = 256; // CompareScalar requires 256B alignment
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalLength,
                                          ge::DataType& dataType, float& alpha, float& beta)
{
    auto inputGrad = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputGrad);
    auto gradShape = EnsureNotScalar(inputGrad->GetStorageShape());

    auto inputSelf = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputSelf);
    auto selfShape = EnsureNotScalar(inputSelf->GetStorageShape());

    OP_CHECK_IF(
        gradShape.GetShapeSize() != selfShape.GetShapeSize(),
        OP_LOGE(context, "HardSigmoidGrad: input shape mismatch: grad=%ld, self=%ld",
                gradShape.GetShapeSize(), selfShape.GetShapeSize()),
        return ge::GRAPH_FAILED);

    totalLength = gradShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    // Get alpha and beta from attrs (with defaults)
    const auto* alphaAttr = context->GetAttrs()->GetFloat(0);
    const auto* betaAttr = context->GetAttrs()->GetFloat(1);
    alpha = (alphaAttr != nullptr) ? static_cast<float>(*alphaAttr) : (1.0f / 6.0f);
    beta = (betaAttr != nullptr) ? static_cast<float>(*betaAttr) : 0.5f;

    // SEC-2: validate attribute numerics. alpha must be finite & non-zero (alpha=0
    // collapses HardSigmoid into a constant beta, output gradient is identically 0
    // which is degenerate); beta must be finite. NaN/Inf would propagate through
    // Muls/Adds/CompareScalar leading to undefined behavior.
    OP_CHECK_IF(
        !std::isfinite(alpha) || alpha == 0.0f,
        OP_LOGE(context, "HardSigmoidGrad: alpha must be finite and nonzero, got %f", alpha),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !std::isfinite(beta),
        OP_LOGE(context, "HardSigmoidGrad: beta must be finite, got %f", beta),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HardSigmoidGradTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    OP_LOGD(context->GetNodeName(), "Enter HardSigmoidGradTilingFunc");
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. Get shape and attr info
    int64_t totalLength;
    ge::DataType dataType;
    float alpha, beta;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalLength, dataType, alpha, beta) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3. Get workspace
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4. Handle empty tensor (0 elements)
    // TIL-3 fix: pick schMode that matches the real input dtype so that the dispatch
    // does not select an fp32-typed kernel for a fp16/bf16 empty tensor. The kernel
    // returns immediately when blockLength_==0 so no GM is ever touched, but keeping
    // dtype-consistent dispatch removes ambiguity for tooling that introspects the
    // selected TilingKey vs the OpDesc dtype.
    if (totalLength == 0) {
        HardSigmoidGradTilingData* tiling = context->GetTilingData<HardSigmoidGradTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(
            memset_s(tiling, sizeof(HardSigmoidGradTilingData), 0, sizeof(HardSigmoidGradTilingData)) != EOK,
            OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
        context->SetBlockDim(1);
        uint32_t schMode = (dataType == ge::DT_BF16)     ? HARD_SIGMOID_GRAD_MODE_BFLOAT16
                         : (dataType == ge::DT_FLOAT16)  ? HARD_SIGMOID_GRAD_MODE_FLOAT16
                                                         : HARD_SIGMOID_GRAD_MODE_FLOAT32;
        ASCENDC_TPL_SEL_PARAM(context, schMode);
        return ge::GRAPH_SUCCESS;
    }

    // 5. Compute tiling parameters
    HardSigmoidGradTilingData* tiling = context->GetTilingData<HardSigmoidGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(HardSigmoidGradTilingData), 0, sizeof(HardSigmoidGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // Multi-core split.
    // PERF-3 fix: collapse to single core for tiny workloads (totalLength <
    // MIN_SPLIT_THRESHOLD). For e.g. totalLength=10 there is no point in launching
    // 32 AI cores where the per-core launch overhead dominates the actual compute;
    // a single core handles the whole tensor in one tile more efficiently.
    int64_t actualCoreNum = (totalLength < MIN_SPLIT_THRESHOLD) ? 1 : coreNum;
    tiling->blockFactor = CeilDiv(totalLength, actualCoreNum);
    int64_t usedCoreNum = CeilDiv(totalLength, tiling->blockFactor);

    int64_t ubBlockSize = GetUbBlockSize(context);
    // SEC-1: divide-by-zero guard for ubBlockSize before it is used by FloorAlign.
    OP_CHECK_IF(ubBlockSize == 0, OP_LOGE(context, "ubBlockSize is 0"), return ge::GRAPH_FAILED);

    // UB split depends on dtype (full slot accounting is documented at the top of
    // this file alongside COMPARE_ALIGN_BYTES). typeSize is intentionally fixed at
    // 4 (= sizeof(fp32)) for every path because all CompareScalar / Muls / Adds
    // computation happens on fp32 buffers; aligning ubFactor in fp32 elements is
    // what guarantees the 256B CompareScalar requirement.
    int64_t bufferNum;
    int64_t typeSize;

    if (dataType == ge::DT_BF16 || dataType == ge::DT_FLOAT16) {
        // half / bf16: Cast to fp32 internally → 6 fp32-eq slots + 1 safety margin.
        bufferNum = 7;
        typeSize = 4;
    } else {
        // fp32 path: native fp32 compute → 7 fp32 slots + 1 safety margin.
        bufferNum = 8;
        typeSize = 4;
    }
    // SEC-1: divide-by-zero guard for bufferNum and typeSize.
    OP_CHECK_IF(bufferNum == 0, OP_LOGE(context, "bufferNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(typeSize == 0, OP_LOGE(context, "typeSize is 0"), return ge::GRAPH_FAILED);

    // API-2 fix: CompareScalar requires 256B alignment. Align ubFactor on
    // max(ubBlockSize, 256B) measured in fp32 elements so that for any
    // currentNum<=ubLength_, the rounded-up alignedCount stays inside ubLength_.
    // alignElem is in units of fp32 elements (typeSize=4). For half/bf16 the kernel
    // allocates a half input buffer of ubFactor*sizeof(half) bytes which is half of
    // fp32 buffer, but CompareScalar runs on fp32 tmpBuf (size ubFactor*sizeof(float)),
    // so 256B / sizeof(fp32)=64 is the correct alignment.
    int64_t alignBytes = (ubBlockSize > COMPARE_ALIGN_BYTES) ? ubBlockSize : COMPARE_ALIGN_BYTES;
    int64_t alignElem = alignBytes / typeSize; // 64 for fp32-eq buffers
    tiling->ubFactor = FloorAlign(
        FloorDiv(static_cast<int64_t>(ubSize) / typeSize, bufferNum),
        alignElem);
    OP_CHECK_IF(tiling->ubFactor <= 0,
                OP_LOGE(context, "ubFactor must be positive, got %ld", tiling->ubFactor),
                return ge::GRAPH_FAILED);

    tiling->totalLength = totalLength;
    tiling->alpha = alpha;
    tiling->beta = beta;

    context->SetBlockDim(usedCoreNum);

    // 6. Set TilingKey
    uint32_t schMode;
    if (dataType == ge::DT_BF16) {
        schMode = HARD_SIGMOID_GRAD_MODE_BFLOAT16;
    } else if (dataType == ge::DT_FLOAT16) {
        schMode = HARD_SIGMOID_GRAD_MODE_FLOAT16;
    } else {
        schMode = HARD_SIGMOID_GRAD_MODE_FLOAT32;
    }
    ASCENDC_TPL_SEL_PARAM(context, schMode);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForHardSigmoidGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct HardSigmoidGradCompileInfo {};

IMPL_OP_OPTILING(HardSigmoidGrad)
    .Tiling(HardSigmoidGradTilingFunc)
    .TilingParse<HardSigmoidGradCompileInfo>(TilingParseForHardSigmoidGrad);

} // namespace optiling
