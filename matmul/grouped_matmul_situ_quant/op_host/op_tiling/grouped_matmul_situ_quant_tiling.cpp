/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant_tiling.cpp
 * \brief GroupedMatmulSituQuant tiling entry (function-style, no strategy registry).
 *
 * Tiling policy follows ops/gmm grouped_matmul S8S4 (GroupedS8S4BasicApiTiling::DoLibApiTiling)
 * for the Blaze fixpipe-quant stage and the K3 dequant_situ_quant tiling for stage-2:
 *   baseM/baseN = min(shape, 256) aligned to 16, baseK = 128, kAL1 = kBL1 = min(256, CeilAlign(K,256)),
 *   quantGroupSize = K (per-channel, KGroupCount = 1), quantMode = PERCHANNEL_MODE (0x2),
 *   dbL0C = 1 (conservative), nBufferNum = 2.
 *
 * User workspace layout (all offsets 512B-aligned, in element order):
 *   packed INT4: [expandedWeight | tileWorkspace (per-AIC half slots) | gmmOut (BF16, totalM x N)]
 *   INT8 fast path: [tileWorkspace | gmmOut]
 * The reported workspace adds the 16MB system area on top (GetUserWorkspace skips it).
 */
#include "grouped_matmul_situ_quant_tiling.h"

#include <cstdint>
#include <cstring>
#include <string>

#include "error_util.h"
#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "matmul/grouped_matmul_situ_quant/op_kernel/arch35/grouped_matmul_situ_quant_tiling_data.h"

using GMSQ::GroupedMatmulSituQuantTilingData;
using optiling::GMSQ_HOST::GmsqCompileInfo;

namespace optiling {
namespace {
constexpr const char* OP_NAME = "GroupedMatmulSituQuant";

constexpr uint32_t X_INDEX = 0;
constexpr uint32_t WEIGHT_INDEX = 1;
constexpr uint32_t DEQ_SCALE_INDEX = 2;
constexpr uint32_t PER_TOKEN_SCALE_INDEX = 3;
constexpr uint32_t GROUP_LIST_INDEX = 4;

constexpr uint32_t BETA_ATTR_INDEX = 0;
constexpr uint32_t LINEAR_BETA_ATTR_INDEX = 1;
constexpr uint32_t ACTIVATE_LEFT_ATTR_INDEX = 2;
constexpr uint32_t GROUP_LIST_TYPE_ATTR_INDEX = 3;

// Blaze::Gemm::QuantMode::PERCHANNEL_MODE (blaze/gemm/utils/common_utils.h).
constexpr uint32_t GMSQ_QUANT_MODE_PERCHANNEL = 0x2U;

// Fixed tile policy (S8S4 defaults, validated for the business shape).
// dbL0C is pinned to 1 (see the tiling function comment); l0cSize is queried
// and logged only, for the perf attribution work in Anotes/lanqu/performance/.
constexpr uint32_t GMSQ_BASE_M = 256U;
constexpr uint32_t GMSQ_BASE_N = 256U;
constexpr uint32_t GMSQ_BASE_K = 128U;
constexpr uint32_t GMSQ_K_L1 = 256U;
constexpr uint32_t GMSQ_CUBE_BLOCK = 16U;
constexpr uint32_t GMSQ_N_BUFFER_NUM = 2U;
constexpr uint8_t GMSQ_DB_L0C = 1U;

constexpr uint64_t GMSQ_ALIGN_BYTES = 512UL;
constexpr uint64_t GMSQ_NZ_K_ALIGN = 16UL;
constexpr uint64_t GMSQ_NZ_N_ALIGN = 32UL;
constexpr uint64_t GMSQ_SYS_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL; // runtime-reserved 16MB
constexpr uint64_t GMSQ_UB_RESERVED = 1024UL;
constexpr uint64_t GMSQ_UB_OUT_GUARD = 32UL;

const char* GetValidOpName(gert::TilingContext* context)
{
    if (context == nullptr) {
        return OP_NAME;
    }
    const char* nodeName = context->GetNodeName();
    if (nodeName != nullptr && nodeName[0] != '\0') {
        return nodeName;
    }
    return OP_NAME;
}

uint64_t CeilAlign(uint64_t value, uint64_t align)
{
    return (value + align - 1UL) / align * align;
}

// Validated baseM/baseN grid of the Blaze fixpipe-quant stage (see the tile-shape
// guard comment at the call site). Values outside this grid are untested upstream.
// A grouped matmul's useful M is the per-expert token count, not totalM. Using
// totalM here makes decode batches select a 256-row tile even when each expert
// has only a few dozen rows.
uint32_t SnapBaseMToValidatedGrid(uint64_t m, uint64_t expertCount)
{
    if (m <= 16UL) {
        return 16U;
    }
    if (m <= 64UL) {
        return 64U;
    }
    const uint64_t avgExpertM = (m + expertCount - 1UL) / expertCount;
    if (avgExpertM <= 128UL) {
        return 64U;
    }
    return 256U; // covers 65..256 and everything above (min(m, 256) semantics)
}

uint32_t SnapBaseNToValidatedGrid(uint64_t n)
{
    return n <= 64UL ? 64U : 256U;
}

ge::graphStatus ParseInputShapes(gert::TilingContext* context, const char* opName, int64_t& totalM, int64_t& k,
                                 int64_t& expertNum, int64_t& n)
{
    // const gert::StorageShape* xShape = context->GetInputShape(X_INDEX);
    // const gert::StorageShape* wShape = context->GetInputShape(WEIGHT_INDEX);
    // OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    // OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    // const gert::Shape& xShapeOrig = xShape->GetOriginShape();
    // const gert::Shape& wShapeOrig = wShape->GetOriginShape();
    const gert::Tensor* xTensor = context->GetInputTensor(X_INDEX);
    const gert::Tensor* wTensor = context->GetInputTensor(WEIGHT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xTensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, wTensor);
    const gert::Shape& xShapeOrig = xTensor->GetOriginShape();
    const gert::Shape& wShapeOrig = wTensor->GetOriginShape();
    int64_t wK = 0;
    // OP_CHECK_IF(xShapeOrig.GetDimNum() != 2UL, OP_LOGE(opName, "x must be 2D (totalM, K)."),
    //             return ge::GRAPH_FAILED);
    // OP_CHECK_IF(wShapeOrig.GetDimNum() != 3UL, OP_LOGE(opName, "weight must be 3D (E, K, N)."),
    //             return ge::GRAPH_FAILED);
    // totalM = xShapeOrig.GetDim(0);
    // k = xShapeOrig.GetDim(1);
    // expertNum = wShapeOrig.GetDim(0);
    // const int64_t wK = wShapeOrig.GetDim(1);
    // n = wShapeOrig.GetDim(2);
    // OP_CHECK_IF(k != wK,
    //             OP_LOGE(opName, "x K (%lld) != weight K (%lld).", static_cast<long long>(k),
    //                     static_cast<long long>(wK)),
    //             return ge::GRAPH_FAILED);

    if (wShapeOrig.GetDimNum() == 3UL) {
        expertNum = wShapeOrig.GetDim(0);
        wK = wShapeOrig.GetDim(1);
        n = wShapeOrig.GetDim(2);
    } else if (wShapeOrig.GetDimNum() == 5UL) {
        const auto* weightDesc = context->GetInputDesc(WEIGHT_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, weightDesc);
        const int64_t nzInnerN = weightDesc->GetDataType() == ge::DT_INT8 ? 32L : 64L;
        expertNum = wShapeOrig.GetDim(0);
        n = wShapeOrig.GetDim(1) * nzInnerN;
        wK = wShapeOrig.GetDim(2) * 16L;
    } else {
            OP_LOGE(opName, "weight rank must be 3 (E, K, N) or 5(NZ), got %zu.",
                    wShapeOrig.GetDimNum());
            return ge::GRAPH_FAILED;
    }

    if (xShapeOrig.GetDimNum() == 2UL) {
        totalM = xShapeOrig.GetDim(0);
        k = xShapeOrig.GetDim(1);
    } else if (xShapeOrig.GetDimNum() == 1UL) {
        k = wK;
        totalM = (k > 0) ? (xShapeOrig.GetShapeSize() / k) : 0;
    } else {
        OP_LOGE(opName, "x rank must be 2 (totalM, K) or 1 (collapsed storage), got %zu.", 
                xShapeOrig.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(k != wK,
            OP_LOGE(opName, "x K (%lld) != weight K (%lld).", static_cast<long long>(k),
                    static_cast<long long>(wK)),
            return ge::GRAPH_FAILED);
    OP_CHECK_IF(n % 2 != 0, OP_LOGE(opName, "weight N (%lld) must be even.", static_cast<long long>(n)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalM < 0 || k <= 0 || n <= 0 || expertNum <= 0, OP_LOGE(opName, "invalid shape values."),
                return ge::GRAPH_FAILED);

    // const gert::StorageShape* scaleShape = context->GetInputShape(DEQ_SCALE_INDEX);
    // const gert::StorageShape* perTokenShape = context->GetInputShape(PER_TOKEN_SCALE_INDEX);
    // const gert::StorageShape* groupListShape = context->GetInputShape(GROUP_LIST_INDEX);
    // OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);
    // OP_CHECK_NULL_WITH_CONTEXT(context, perTokenShape);
    // OP_CHECK_NULL_WITH_CONTEXT(context, groupListShape);
    // const gert::Shape& scaleOrig = scaleShape->GetOriginShape();
    // const gert::Shape& perTokenOrig = perTokenShape->GetOriginShape();
    // const gert::Shape& groupListOrig = groupListShape->GetOriginShape();
    const gert::Tensor* scaleTensor = context->GetInputTensor(DEQ_SCALE_INDEX);
    const gert::Tensor* perTokenTensor = context->GetInputTensor(PER_TOKEN_SCALE_INDEX);
    const gert::Tensor* groupListTensor = context->GetInputTensor(GROUP_LIST_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleTensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, perTokenTensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, groupListTensor);
    const gert::Shape& scaleOrig = scaleTensor->GetOriginShape();
    const gert::Shape& perTokenOrig = perTokenTensor->GetOriginShape();
    const gert::Shape& groupListOrig = groupListTensor->GetOriginShape();
    const int64_t scaleNumel = scaleOrig.GetShapeSize();
    OP_CHECK_IF(scaleNumel != expertNum * n,
                OP_LOGE(opName, "deq_scale numel (%lld) must equal E*N (%lld).",
                        static_cast<long long>(scaleNumel), static_cast<long long>(expertNum * n)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(perTokenOrig.GetShapeSize() != totalM,
                OP_LOGE(opName, "per_token_scale numel must equal totalM (%lld).",
                        static_cast<long long>(totalM)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(groupListOrig.GetShapeSize() != expertNum,
                OP_LOGE(opName, "group_list numel must equal E (%lld).", static_cast<long long>(expertNum)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace

ge::graphStatus TilingPrepareForGroupedMatmulSituQuant(gert::TilingParseContext* context)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<GmsqCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfoPtr);
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfoPtr->ubSize = ubSize;
    // L0C size drives the production dbL0C double-buffer decision (see the
    // tile policy below); same query as the ops-transformer S8S4 tiling.
    uint64_t l0cSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
    compileInfoPtr->l0cSize = l0cSize;
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSituQuantTilingFunc(gert::TilingContext* context)
{
    const char* opName = GetValidOpName(context);
    OP_CHECK_IF(context == nullptr, OP_LOGE(opName, "TilingContext is null!"), return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompileInfo<GmsqCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    const uint32_t aicNum = compileInfoPtr->aicNum;
    const uint32_t aivNum = compileInfoPtr->aivNum;
    const uint64_t ubSize = compileInfoPtr->ubSize;
    const auto* weightDesc = context->GetInputDesc(WEIGHT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightDesc);
    const ge::DataType weightDtype = weightDesc->GetDataType();
    const bool weightPreExpanded = weightDtype == ge::DT_INT8;
    OP_CHECK_IF(weightDtype != ge::DT_INT4 && !weightPreExpanded,
                OP_LOGE(opName, "weight dtype must be INT4 or pre-expanded INT8."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aicNum == 0U || aivNum == 0U,
                OP_LOGE(opName, "Invalid core counts (aic=%u, aiv=%u).", aicNum, aivNum),
                return ge::GRAPH_FAILED);
    // Same guard as the swiglu_quant_v2 arch35 tiling: the mixed launch assumes a
    // 1:2 cube:vector ratio; anything else would silently break the stage-2 AIV
    // row coverage (usedCoreNum = min(totalM, aivNum)).
    OP_CHECK_IF(static_cast<uint64_t>(aicNum) * 2UL != static_cast<uint64_t>(aivNum),
                OP_LOGE(opName, "Unsupported cube:vector core ratio %u:%u (must be 1:2).", aicNum, aivNum),
                return ge::GRAPH_FAILED);

    int64_t totalM = 0;
    int64_t k = 0;
    int64_t expertNum = 0;
    int64_t n = 0;
    OP_CHECK_IF(ParseInputShapes(context, opName, totalM, k, expertNum, n) != ge::GRAPH_SUCCESS,
                OP_LOGE(opName, "ParseInputShapes failed."), return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* beta = attrs->GetAttrPointer<float>(BETA_ATTR_INDEX);
    const float* linearBeta = attrs->GetAttrPointer<float>(LINEAR_BETA_ATTR_INDEX);
    const bool* activateLeft = attrs->GetAttrPointer<bool>(ACTIVATE_LEFT_ATTR_INDEX);
    const int64_t* groupListType = attrs->GetAttrPointer<int64_t>(GROUP_LIST_TYPE_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, beta);
    OP_CHECK_NULL_WITH_CONTEXT(context, linearBeta);
    OP_CHECK_NULL_WITH_CONTEXT(context, activateLeft);
    OP_CHECK_NULL_WITH_CONTEXT(context, groupListType);
    OP_CHECK_IF(*beta == 0.0f, OP_LOGE(opName, "beta must not be 0."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*groupListType != 0LL && *groupListType != 1LL,
                OP_LOGE(opName, "group_list_type must be 0 (offset) or 1 (length)."), return ge::GRAPH_FAILED);

    // ---- stage-2 UB check (K3 whole-row model): 2H*2 + 2H*4 (dequant) + 4H*4 (tmp) + (H+32) ----
    const int64_t half = n / 2; // H
    const uint64_t dsqUbNeed = static_cast<uint64_t>(2 * half) * 2UL +      // BF16 row
                               static_cast<uint64_t>(2 * half) * 4UL +      // dequantBuf fp32
                               static_cast<uint64_t>(4 * half) * 4UL +      // tmpBuf fp32 (Tanh out-of-place)
                               static_cast<uint64_t>(half) + GMSQ_UB_OUT_GUARD + GMSQ_UB_RESERVED;
    OP_CHECK_IF(ubSize != 0UL && dsqUbNeed > ubSize,
                OP_LOGE(opName, "stage-2 UB need (%llu B) exceeds UB (%llu B); reduce N.",
                        static_cast<unsigned long long>(dsqUbNeed), static_cast<unsigned long long>(ubSize)),
                return ge::GRAPH_FAILED);

    // ---- tile policy (S8S4 defaults, snapped to the production-validated grid) ----
    const uint64_t uM = static_cast<uint64_t>(totalM);
    const uint64_t uN = static_cast<uint64_t>(n);
    const uint64_t uK = static_cast<uint64_t>(k);
    // Tile-shape guard (first board run, 2026-10): every precision failure clustered on
    // baseM in {32, 48} (i.e. totalM in (16, 48]) and baseN = 128 - tile geometries the
    // upstream S8S4 fixpipe-quant stack never exercises. All cases on the validated
    // grid {16, 64, 256} x {64, 256} passed. For grouped decode, use the average
    // per-expert token count to choose baseM; prefill-sized groups retain 256.
    const uint64_t expertCount = static_cast<uint64_t>(expertNum);
    const uint32_t baseM = SnapBaseMToValidatedGrid(uM, expertCount);
    const uint32_t baseN = SnapBaseNToValidatedGrid(uN);
    const uint32_t baseK = GMSQ_BASE_K;
    // kL1 follows the production S8S4 formula: min(K_L1, CeilAlign(K, baseK)); identical
    // to the previous min(K, 256) rounding for every K >= 256, and correct for small K.
    const uint32_t kL1 = static_cast<uint32_t>(GMSQ_K_L1 < CeilAlign(uK, GMSQ_BASE_K) ? GMSQ_K_L1 :
                                                                        CeilAlign(uK, GMSQ_BASE_K));
    // dbL0C stays 1: the only board-validated value for this operator. The
    // production formula (l0cTileBytes * 2 <= l0cSize ? 2 : 1) is a NO-OP for
    // the business tile on the 256KB-L0C 950 (256x256x4B = 256KB, double
    // buffering needs 512KB) and would only flip small tiles (baseM <= 64) onto
    // the never-validated L0C ping-pong path - exactly the shapes the example
    // and the small ST cases run. Re-enable per-shape only after a board A/B.
    // l0cSize is still queried and logged for the perf attribution work.
    const uint8_t dbL0C = GMSQ_DB_L0C;

    // ---- user workspace: expandedWeight | tileWorkspace | gmmOut ----
    const uint64_t expandedK = CeilAlign(uK, GMSQ_NZ_K_ALIGN);
    const uint64_t expandedN = CeilAlign(uN, GMSQ_NZ_N_ALIGN);
    const uint64_t expertStride = expandedK * expandedN; // int8 elements per expert
    const uint64_t expandedSize = weightPreExpanded ?
                                      0UL :
                                      CeilAlign(static_cast<uint64_t>(expertNum) * expertStride, GMSQ_ALIGN_BYTES);
    const uint64_t tileStride = CeilAlign(static_cast<uint64_t>(baseM) * baseN * 2UL, GMSQ_ALIGN_BYTES); // half
    const uint64_t tileSize = tileStride * aicNum;
    const uint64_t gmmOutSize = CeilAlign(uM * uN * 2UL, GMSQ_ALIGN_BYTES); // BF16
    const uint64_t userWorkspaceSize = expandedSize + tileSize + gmmOutSize;

    GroupedMatmulSituQuantTilingData tilingData{};
    tilingData.gmm.groupNum = static_cast<uint32_t>(expertNum);
    tilingData.gmm.m = totalM;
    tilingData.gmm.n = n;
    tilingData.gmm.k = k;
    tilingData.gmm.baseM = baseM;
    tilingData.gmm.baseN = baseN;
    tilingData.gmm.baseK = baseK;
    tilingData.gmm.quantGroupSize = static_cast<uint32_t>(uK); // KGroupCount = 1
    tilingData.gmm.quantMode = GMSQ_QUANT_MODE_PERCHANNEL;
    tilingData.gmm.kAL1 = kL1;
    tilingData.gmm.kBL1 = kL1;
    tilingData.gmm.nBufferNum = GMSQ_N_BUFFER_NUM;
    tilingData.gmm.dbL0C = dbL0C;
    tilingData.gmm.groupListType = static_cast<uint8_t>(*groupListType);

    tilingData.pre.coreNum = aicNum;
    tilingData.pre.aivNum = aivNum;
    tilingData.pre.usedCoreNum = static_cast<uint32_t>(uM < aivNum ? uM : aivNum);
    tilingData.pre.weightPreExpanded = weightPreExpanded ? 1U : 0U;
    tilingData.pre.expandedWeightOffsetBytes = 0UL;
    tilingData.pre.tileWorkspaceOffsetBytes = expandedSize;
    tilingData.pre.gmmOutOffsetBytes = expandedSize + tileSize;
    tilingData.pre.userWorkspaceSizeBytes = userWorkspaceSize;

    tilingData.dsq.rowLen = static_cast<uint32_t>(uM);
    tilingData.dsq.inputWidth = static_cast<uint32_t>(uN);   // 2H
    tilingData.dsq.outputWidth = static_cast<uint32_t>(half); // H
    tilingData.dsq.activateLeft = *activateLeft ? 1U : 0U;
    tilingData.dsq.usedCoreNum = tilingData.pre.usedCoreNum;
    tilingData.dsq.beta = *beta;
    tilingData.dsq.linearBeta = *linearBeta;

    // Mixed-core resident scheduling (weight preprocessing + stage-2 both SyncAll).
    context->SetBlockDim(aicNum);
    context->SetScheduleMode(1);

    auto* rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    const uint32_t tilingSize = static_cast<uint32_t>(sizeof(GroupedMatmulSituQuantTilingData));
    OP_CHECK_IF(static_cast<uint64_t>(tilingSize) > rawTilingData->GetCapacity(),
                OP_LOGE(opName, "tiling data size (%u) exceeds capacity.", tilingSize),
                return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(tilingSize);
    auto ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData, tilingSize);
    OP_CHECK_IF(ret != EOK, OP_LOGE(opName, "memcpy_s tiling data failed, ret=%d.", ret),
                return ge::GRAPH_FAILED);

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = GMSQ_SYS_WORKSPACE_SIZE + userWorkspaceSize;

    OP_LOGD(opName,
            "GMSQ tiling: m=%lld n=%lld k=%lld e=%lld base=%u/%u/%u kL1=%u dbL0C=%u(l0c=%lluB) "
            "preExpanded=%u ws=%llu B (exp %llu + tile %llu + out %llu)",
            static_cast<long long>(totalM), static_cast<long long>(n), static_cast<long long>(k),
            static_cast<long long>(expertNum), baseM, baseN, baseK, kL1, dbL0C,
            static_cast<unsigned long long>(compileInfoPtr->l0cSize), weightPreExpanded ? 1U : 0U,
            static_cast<unsigned long long>(workspaces[0]),
            static_cast<unsigned long long>(expandedSize), static_cast<unsigned long long>(tileSize),
            static_cast<unsigned long long>(gmmOutSize));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GroupedMatmulSituQuant)
    .Tiling(GroupedMatmulSituQuantTilingFunc)
    .TilingParse<GmsqCompileInfo>(TilingPrepareForGroupedMatmulSituQuant);
} // namespace optiling
