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
 * \file l2norm_gated_tiling.cpp
 * \brief Tiling implementation for l2norm_gated.
 */
#include "l2norm_gated_tiling.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
REGISTER_OPS_TILING_TEMPLATE(L2normGated, L2normGatedTiling, 0);

const size_t X_INDEX = 0;
const size_t WEIGHT_INDEX = 1;
const size_t BIAS_INDEX = 2;
const size_t Z_INDEX = 3;
const size_t OUTPUT_Y_IDX = 0;

// Attribute order (consistent with def.cpp declaration): eps, group_size, norm_before_gate, is_rms_norm
const size_t ATTR_EPS = 0;
const size_t ATTR_GROUP_SIZE = 1;
const size_t ATTR_NORM_BEFORE_GATE = 2;
const size_t ATTR_IS_RMS_NORM = 3;

constexpr int64_t ALIGN_16 = 16;
constexpr int64_t UB_RESERVE = 16 * 1024;        // UB reserved
constexpr int64_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;  // 16MB system workspace fallback
constexpr int64_t TILE_ROWS_MAX = 32768;

// Zone reuse padding (bytes) to avoid bank group conflicts on 2201
constexpr int64_t ZONE_REUSE_PADDING_BYTES = 256;

ge::graphStatus L2normGatedTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OPS_LOG_E(context_->GetNodeName(), "platformInfoPtr is null");
        return ge::GRAPH_FAILED;
    }
    const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    compileInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    if (compileInfo_.aivNum == 0 || compileInfo_.ubSize == 0) {
        OPS_LOG_E(context_->GetNodeName(), "invalid compileInfo aivNum=%lu ubSize=%lu",
                  compileInfo_.aivNum, compileInfo_.ubSize);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L2normGatedTiling::CheckContext()
{
    if (context_ == nullptr) {
        OPS_LOG_E("L2normGated", "context is null");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L2normGatedTiling::AnalyzeShapesAndAttrs()
{
    const auto *xShape = context_->GetInputShape(X_INDEX);
    if (xShape == nullptr) {
        OPS_LOG_E(inputParams_.opName, "x shape is null");
        return ge::GRAPH_FAILED;
    }
    const auto &xStorage = xShape->GetStorageShape();
    size_t dimNum = xStorage.GetDimNum();
    if (dimNum == 0) {
        OPS_LOG_E(inputParams_.opName, "x dim num is 0");
        return ge::GRAPH_FAILED;
    }
    int64_t N = xStorage.GetDim(dimNum - 1);
    int64_t M = 1;
    for (size_t i = 0; i + 1 < dimNum; ++i) {
        M *= xStorage.GetDim(i);
    }
    if (N <= 0 || M <= 0) {
        OPS_LOG_E(inputParams_.opName, "invalid M=%ld N=%ld", M, N);
        return ge::GRAPH_FAILED;
    }

    // dtype: derived from input x's actual dtype (0=bfloat16, 1=float16)
    int16_t dtypeFlag = 0;  // 0=bfloat16, 1=float16
    const auto *xDesc = context_->GetInputDesc(X_INDEX);
    if (xDesc == nullptr) {
        OPS_LOG_E(inputParams_.opName, "x input desc is null, cannot resolve dtype");
        return ge::GRAPH_FAILED;
    }
    auto inDtype = xDesc->GetDataType();
    if (inDtype == ge::DT_FLOAT16) {
        dtypeFlag = 1;
    } else if (inDtype == ge::DT_BF16) {
        dtypeFlag = 0;
    } else {
        OPS_LOG_E(inputParams_.opName, "unsupported input dtype=%d (only bf16/fp16)",
                  static_cast<int>(inDtype));
        return ge::GRAPH_FAILED;
    }

    // Attributes
    float eps = 1e-6f;
    int64_t groupSizeAttr = -1;
    bool normBeforeGate = false;
    bool isRmsNorm = true;
    const auto *attrs = context_->GetAttrs();
    if (attrs != nullptr) {
        const float *epsPtr = attrs->GetAttrPointer<float>(ATTR_EPS);
        if (epsPtr != nullptr) { eps = *epsPtr; }
        const int64_t *gsPtr = attrs->GetAttrPointer<int64_t>(ATTR_GROUP_SIZE);
        if (gsPtr != nullptr) { groupSizeAttr = *gsPtr; }
        const bool *nbgPtr = attrs->GetAttrPointer<bool>(ATTR_NORM_BEFORE_GATE);
        if (nbgPtr != nullptr) { normBeforeGate = *nbgPtr; }
        const bool *rmsPtr = attrs->GetAttrPointer<bool>(ATTR_IS_RMS_NORM);
        if (rmsPtr != nullptr) { isRmsNorm = *rmsPtr; }
    }
    int64_t groupSize = (groupSizeAttr <= 0) ? N : groupSizeAttr;
    if (groupSize <= 0 || N % groupSize != 0) {
        OPS_LOG_E(inputParams_.opName, "group_size=%ld must divide N=%ld", groupSize, N);
        return ge::GRAPH_FAILED;
    }
    if (groupSize % ALIGN_16 != 0) {
        OPS_LOG_E(inputParams_.opName,
                  "group_size=%ld must be multiple of 16 (see README D5)", groupSize);
        return ge::GRAPH_FAILED;
    }
    int64_t ngroups = N / groupSize;
    int64_t groupAligned = (groupSize + ALIGN_16 - 1) / ALIGN_16 * ALIGN_16;  // == groupSize

    // Optional inputs: bias / z (null check via GetOptionalInputTensor + element count)
    bool hasBias = false;
    bool hasZ = false;
    const auto *biasTensor = context_->GetOptionalInputTensor(BIAS_INDEX);
    if (biasTensor != nullptr && biasTensor->GetShapeSize() > 0) {
        hasBias = true;
    }
    const auto *zTensor = context_->GetOptionalInputTensor(Z_INDEX);
    if (zTensor != nullptr && zTensor->GetShapeSize() > 0) {
        hasZ = true;
    }

    tilingData_.M = M;
    tilingData_.N = N;
    tilingData_.groupSize = groupSize;
    tilingData_.ngroups = ngroups;
    tilingData_.groupAligned = groupAligned;
    tilingData_.eps = eps;
    tilingData_.hasBias = hasBias ? 1 : 0;
    tilingData_.hasZ = hasZ ? 1 : 0;
    tilingData_.normBeforeGate = normBeforeGate ? 1 : 0;
    tilingData_.isRmsNorm = isRmsNorm ? 1 : 0;
    tilingData_.dtype = dtypeFlag;
    // Plan 1: doubleBuffer is set by DoOpTiling based on M<=4096 branch (Branch B=1, Branch A=0).
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L2normGatedTiling::GetShapeAttrsInfo()
{
    OP_TILING_CHECK(CheckContext() != ge::GRAPH_SUCCESS,
              OPS_LOG_E(inputParams_.opName, "Invalid context."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(AnalyzeShapesAndAttrs() != ge::GRAPH_SUCCESS,
              OPS_LOG_E(inputParams_.opName, "Invalid shapes/attrs."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L2normGatedTiling::DoOpTiling()
{
    // Element size (bf16/fp16 are both 2B)
    constexpr int64_t elemBytes = 2;
    constexpr int64_t fpBytes = 4;
    int64_t gAligned = tilingData_.groupAligned;
    int64_t bytesPerLow = gAligned * elemBytes;
    int64_t bytesPerFp = gAligned * fpBytes;

    // Plan 1: Branch dispatch by M<=4096 (matches GetTilingKey in tiling.h)
    bool isSmallM = (tilingData_.M <= 4096);
    // Branch B (M>4096): single-buffer (bufferNum=1). Double-buffer (num=2) was tested but
    // causes 2x max_abs precision regression on 910B (3.125e-02 → 6.25e-02 > 5e-2 tol). Dropped.
    // Branch A (M<=4096): single-buffer (bufferNum=1), no zone reuse.
    int64_t bufferNum = 1;
    tilingData_.doubleBuffer = 0;

    // Branch B uses zone reuse when RMS+pre-gate+hasZ+nobias (same condition as kernel).
    // Branch A never uses zone reuse (independent floatB/floatC, removes small-M regression).
    bool zoneReuse = (!isSmallM) &&
                     (tilingData_.isRmsNorm != 0) && (tilingData_.hasZ != 0) &&
                     (tilingData_.normBeforeGate == 0) && (tilingData_.hasBias == 0);

    // UB cost per tile row (TBuf part, does not change with bufferNum)
    // Zone reuse: floatA + floatBC(shared) = 2*bytesPerFp; no zone reuse: floatA + floatB + floatC = 3*bytesPerFp
    int64_t tbufFpPerRow = zoneReuse ? (2 * bytesPerFp) : (3 * bytesPerFp);
    int64_t tbufPerRow = tbufFpPerRow + fpBytes;  // + rstd (one fp32 per row, approx)
    if (tilingData_.hasZ) {
        tbufPerRow += bytesPerFp;  // gateFp (TBuf, not doubled)
    }

    // Queued UB cost per tile row (inQueueX + outQueue + inQueueZ if hasZ)
    // Queued part doubles with double buffering
    int64_t queuedPerRow = bytesPerLow        // inQueueX
                         + bytesPerLow        // outQueue
                         + (tilingData_.hasZ ? bytesPerLow : 0);  // inQueueZ
    int64_t perRow = queuedPerRow * bufferNum + tbufPerRow;

    // Fixed cost (once per group, independent of tileRows)
    int64_t fixed = bytesPerLow + bytesPerFp;  // weightLow + weightFp
    if (tilingData_.hasBias) {
        fixed += bytesPerLow + bytesPerFp;     // biasLow + biasFp
    }
    // Zone reuse padding (one-time, not per-row)
    if (zoneReuse) {
        fixed += ZONE_REUSE_PADDING_BYTES;
    }

    int64_t ubAvail = static_cast<int64_t>(compileInfo_.ubSize) - UB_RESERVE;
    int64_t availForRows = ubAvail - fixed;
    int64_t tileRows = (perRow > 0) ? (availForRows / perRow) : 1;
    if (tileRows > TILE_ROWS_MAX) { tileRows = TILE_ROWS_MAX; }
    if (tileRows >= ALIGN_16) {
        tileRows = (tileRows / ALIGN_16) * ALIGN_16;  // round down to 16
    }
    if (tileRows < 1) { tileRows = 1; }
    tilingData_.tileRows = tileRows;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L2normGatedTiling::GetWorkspaceSize()
{
    // All computation for this operator is done within UB; no user workspace needed. 16MB system fallback retained.
    workspaceSize_ = SYS_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L2normGatedTiling::PostTiling()
{
    int64_t aivNum = static_cast<int64_t>(compileInfo_.aivNum);
    constexpr int64_t MIN_ROWS_PER_CORE = 32;   // Empirical crossover point, adjustable via sweep
    int64_t blkNum = (tilingData_.M + MIN_ROWS_PER_CORE - 1) / MIN_ROWS_PER_CORE;
    blkNum = std::min(blkNum, aivNum);
    blkNum = std::max(blkNum, int64_t(1));
    context_->SetBlockDim(static_cast<uint32_t>(blkNum));

    // Set tiling key for kernel binary dispatch (plan1: M<=4096 → key=1 Branch A, else key=0 Branch B)
    context_->SetTilingKey(GetTilingKey());

    auto *rawTilingData = context_->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr) {
        OPS_LOG_E(inputParams_.opName, "rawTilingData is null");
        return ge::GRAPH_FAILED;
    }
    size_t tilingDataSize = sizeof(L2normGated::L2normGatedTilingData);
    if (rawTilingData->GetCapacity() < tilingDataSize) {
        OPS_LOG_E(inputParams_.opName, "raw tiling capacity %zu < tiling size %zu",
                  rawTilingData->GetCapacity(), tilingDataSize);
        return ge::GRAPH_FAILED;
    }
    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
                           reinterpret_cast<void *>(&tilingData_), tilingDataSize);
    if (ret != EOK) {
        OPS_LOG_E(inputParams_.opName, "memcpy_s tilingData failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(tilingDataSize);

    size_t *workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        OPS_LOG_E(inputParams_.opName, "workspaces is null");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(workspaceSize_);
    return ge::GRAPH_SUCCESS;
}

// Tiling dispatch entry: delegates to TilingBaseClass (registered to TilingRegistry via REGISTER_OPS_TILING_TEMPLATE)
static ge::graphStatus L2normGatedTilingFunc(gert::TilingContext *context)
{
    OP_TILING_CHECK(context == nullptr, OPS_REPORT_CUBE_INNER_ERR("L2normGated", "context is null"),
              return ge::GRAPH_FAILED);
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

// Tiling parse phase: validate compile info
static ge::graphStatus TilingPrepareForL2normGated(gert::TilingParseContext *context)
{
    OP_TILING_CHECK(context == nullptr, OPS_REPORT_CUBE_INNER_ERR("L2normGated", "context is null"),
              return ge::GRAPH_FAILED);
    fe::PlatFormInfos *platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr,
              OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "platformInfoPtr is null"),
              return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<L2normGatedCompileInfo>();
    OP_TILING_CHECK(compileInfoPtr == nullptr,
              OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "compileInfoPtr is null"),
              return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

IMPL_OP_OPTILING(L2normGated)
    .Tiling(optiling::L2normGatedTilingFunc)
    .TilingParse<optiling::L2normGatedCompileInfo>(optiling::TilingPrepareForL2normGated);
