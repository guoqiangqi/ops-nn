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
 * The only supported matrix pair is MXFP8(E4M3) x MXFP4(E2M1). The ops-tensor
 * component performs tile-local weight prologue in L1, so user workspace is
 * only the BF16 (totalM,N) hand-off to SituMxQuant.
 * The reported workspace adds the 16MB system area on top (GetUserWorkspace skips it).
 */
#include "grouped_matmul_situ_quant_tiling.h"

#include <algorithm>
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

constexpr uint64_t GMSQ_ALIGN_BYTES = 512UL;
constexpr uint64_t GMSQ_SYS_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL; // runtime-reserved 16MB
constexpr uint64_t GMSQ_MX_K_ALIGN = 64UL;
constexpr uint64_t GMSQ_MX_N_ALIGN = 64UL;
constexpr uint32_t GMSQ_MX_MAIN_N = 256U;
constexpr uint32_t GMSQ_MX_MIN_N = 128U;
constexpr uint32_t GMSQ_MX_C0 = 32U;
constexpr uint16_t GMSQ_MX_BASE_M = 256U;

// Standalone SituMxQuant constants.  Keep these values in lock-step with
// quant/situ_mx_quant/op_host/arch35/situ_mx_quant_tiling_arch35.cpp.
constexpr int64_t SITU_BASIC_N = 256;
constexpr int64_t SITU_BLOCK_SIZE = 32;
constexpr int64_t SITU_RESERVED_UB = 32 + 128;
constexpr int64_t SITU_DOUBLE_BUFFER = 2;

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

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return (value + divisor - 1UL) / divisor;
}

struct MxNResplit {
    uint8_t cubeNumBlocksN = 0;
    uint32_t mainBlockSize = GMSQ_MX_MAIN_N;
    uint64_t mainBlockCount = 0;
    uint16_t firstTailBlockSize = 0;
    uint16_t firstTailBlockCount = 0;
    uint16_t secondTailBlockSize = 0;
    uint16_t secondTailBlockCount = 0;
};

// Port of A5 GroupedWeightQuantBatchMatmulTiling::CalcResplitTiling.  The
// ops-tensor component owns the device scheduler, but deliberately does not
// own operator/platform tiling, so the operator must provide these fields.
bool BuildA5MxNResplit(uint64_t n, uint64_t groupNum, uint32_t coreNum, MxNResplit& out)
{
    if (coreNum == 0U) {
        return false;
    }
    out.cubeNumBlocksN = static_cast<uint8_t>(coreNum);
    const uint64_t coreMainSpan = static_cast<uint64_t>(coreNum) * GMSQ_MX_MAIN_N;
    if (n % coreMainSpan == 0UL) {
        out.mainBlockCount = n / GMSQ_MX_MAIN_N;
        return true;
    }

    if (n > static_cast<uint64_t>(coreNum) * GMSQ_MX_MIN_N) {
        uint64_t mainPerCore = 0UL;
        if (n / coreMainSpan > 1UL) {
            mainPerCore = n / coreMainSpan - 1UL;
        }
        out.mainBlockCount = mainPerCore * coreNum;
        const uint64_t tail = n - out.mainBlockCount * GMSQ_MX_MAIN_N;
        const uint64_t tailBlockNum = tail > coreMainSpan ? static_cast<uint64_t>(coreNum) * 2UL : coreNum;
        const uint64_t tailInC0 = tail / GMSQ_MX_C0;
        out.firstTailBlockSize = static_cast<uint16_t>((tailInC0 / tailBlockNum) * GMSQ_MX_C0);
        out.secondTailBlockSize = static_cast<uint16_t>(out.firstTailBlockSize + GMSQ_MX_C0);
        out.secondTailBlockCount = static_cast<uint16_t>(tailInC0 % tailBlockNum);
        out.firstTailBlockCount = static_cast<uint16_t>(tailBlockNum - out.secondTailBlockCount);
        return true;
    }

    const uint64_t mainBlockCount = CeilDiv(n, GMSQ_MX_MAIN_N);
    if (groupNum * mainBlockCount >= coreNum) {
        out.firstTailBlockSize = static_cast<uint16_t>(CeilAlign(CeilDiv(n, mainBlockCount), GMSQ_MX_C0));
        out.firstTailBlockCount = static_cast<uint16_t>(mainBlockCount);
        out.cubeNumBlocksN = static_cast<uint8_t>(mainBlockCount);
        return true;
    }

    const uint64_t taskNum = n / GMSQ_MX_MIN_N > 0UL ? n / GMSQ_MX_MIN_N : 1UL;
    const uint64_t nInC0 = n / GMSQ_MX_C0;
    out.firstTailBlockSize = static_cast<uint16_t>((nInC0 / taskNum) * GMSQ_MX_C0);
    out.secondTailBlockSize = static_cast<uint16_t>(out.firstTailBlockSize + GMSQ_MX_C0);
    out.secondTailBlockCount = static_cast<uint16_t>(nInC0 % taskNum);
    out.firstTailBlockCount = static_cast<uint16_t>(taskNum - out.secondTailBlockCount);
    out.cubeNumBlocksN = static_cast<uint8_t>(taskNum);
    return true;
}

ge::graphStatus ParseInputShapes(gert::TilingContext* context, const char* opName, int64_t& totalM, int64_t& k,
                                 int64_t& expertNum, int64_t& n)
{
    const gert::Tensor* xTensor = context->GetInputTensor(X_INDEX);
    const gert::Tensor* wTensor = context->GetInputTensor(WEIGHT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xTensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, wTensor);
    const gert::Shape& xShapeOrig = xTensor->GetOriginShape();
    const gert::Shape& wShapeOrig = wTensor->GetOriginShape();
    int64_t wK = 0;
    if (wShapeOrig.GetDimNum() == 3UL) {
        expertNum = wShapeOrig.GetDim(0);
        wK = wShapeOrig.GetDim(1);
        n = wShapeOrig.GetDim(2);
    } else if (wShapeOrig.GetDimNum() == 5UL) {
        expertNum = wShapeOrig.GetDim(0);
        // MX component storage is (E, K/32, N/16, 16, 32).
        wK = wShapeOrig.GetDim(1) * 32L;
        n = wShapeOrig.GetDim(2) * 16L;
    } else {
        OP_LOGE(opName, "weight rank must be 3 (E, K, N) or 5(NZ), got %zu.", wShapeOrig.GetDimNum());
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
    OP_CHECK_IF(static_cast<uint64_t>(k) % GMSQ_MX_K_ALIGN != 0UL ||
                    static_cast<uint64_t>(n) % GMSQ_MX_N_ALIGN != 0UL,
                OP_LOGE(opName, "MXFP8xMXFP4 minimal path requires K and N multiples of 64, got K=%lld N=%lld.",
                        static_cast<long long>(k), static_cast<long long>(n)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(n % 2 != 0, OP_LOGE(opName, "weight N (%lld) must be even.", static_cast<long long>(n)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalM <= 0 || k <= 0 || n <= 0 || expertNum <= 0, OP_LOGE(opName, "invalid shape values."),
                return ge::GRAPH_FAILED);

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
    const int64_t scaleK = k / 32L;
    OP_CHECK_IF(scaleOrig.GetDimNum() != 4UL || scaleOrig.GetDim(0) != expertNum ||
                    scaleOrig.GetDim(1) != n || scaleOrig.GetDim(2) != k / 64L || scaleOrig.GetDim(3) != 2L,
                OP_LOGE(opName, "MX scaleB must be [E,N,K/64,2]."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleNumel != expertNum * n * scaleK,
                OP_LOGE(opName, "MX scaleB numel (%lld) must equal E*N*(K/32) (%lld).",
                        static_cast<long long>(scaleNumel), static_cast<long long>(expertNum * n * scaleK)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(perTokenOrig.GetDimNum() != 3UL || perTokenOrig.GetDim(0) != totalM ||
                    perTokenOrig.GetDim(1) != k / 64L || perTokenOrig.GetDim(2) != 2L,
                OP_LOGE(opName, "MX scaleA must be [M,K/64,2], but tiling received rank=%zu, numel=%lld "
                                "(expected M=%lld, K/64=%lld, tail=2). Check the ACL storage shape, not only "
                                "the framework view shape.",
                        perTokenOrig.GetDimNum(), static_cast<long long>(perTokenOrig.GetShapeSize()),
                        static_cast<long long>(totalM), static_cast<long long>(k / 64L)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(perTokenOrig.GetShapeSize() != totalM * scaleK,
                OP_LOGE(opName, "MX scaleA numel (%lld) must equal M*(K/32) (%lld).",
                        static_cast<long long>(perTokenOrig.GetShapeSize()),
                        static_cast<long long>(totalM * scaleK)),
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
    const auto* xDesc = context->GetInputDesc(X_INDEX);
    const auto* weightDesc = context->GetInputDesc(WEIGHT_INDEX);
    const auto* scaleBDesc = context->GetInputDesc(DEQ_SCALE_INDEX);
    const auto* scaleADesc = context->GetInputDesc(PER_TOKEN_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleBDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleADesc);
    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType weightDtype = weightDesc->GetDataType();
    OP_CHECK_IF(xDtype != ge::DT_FLOAT8_E4M3FN || weightDtype != ge::DT_FLOAT4_E2M1,
                OP_LOGE(opName, "only MXFP8(E4M3)xMXFP4(E2M1) is supported."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleBDesc->GetDataType() != ge::DT_FLOAT8_E8M0 ||
                    scaleADesc->GetDataType() != ge::DT_FLOAT8_E8M0,
                OP_LOGE(opName, "MX scaleA and scaleB must both be FLOAT8_E8M0."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aicNum == 0U || aivNum == 0U,
                OP_LOGE(opName, "Invalid core counts (aic=%u, aiv=%u).", aicNum, aivNum),
                return ge::GRAPH_FAILED);
    // Same guard as other arch35 mixed kernels: blockDim counts AICs while the
    // SituMxQuant MxN grid consumes all 2*aicNum vector task indices.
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
    OP_CHECK_IF(*beta <= 0.0f, OP_LOGE(opName, "beta must be greater than 0."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*groupListType != 0LL && *groupListType != 1LL,
                OP_LOGE(opName, "group_list_type must be 0 (offset) or 1 (length)."), return ge::GRAPH_FAILED);

    // ---- A5 MX GMM tile policy ----
    const uint64_t uM = static_cast<uint64_t>(totalM);
    const uint64_t uN = static_cast<uint64_t>(n);
    const uint64_t uK = static_cast<uint64_t>(k);
    const uint64_t expertCount = static_cast<uint64_t>(expertNum);
    MxNResplit nResplit{};
    OP_CHECK_IF(!BuildA5MxNResplit(uN, expertCount, aicNum, nResplit),
                OP_LOGE(opName, "failed to build A5 MX N-resplit tiling."), return ge::GRAPH_FAILED);
    const uint64_t nBlockCount = nResplit.mainBlockCount + nResplit.firstTailBlockCount +
                                 nResplit.secondTailBlockCount;
    OP_CHECK_IF(nBlockCount == 0UL || nBlockCount > 255UL,
                OP_LOGE(opName, "MX N scheduling needs 1..255 N blocks, got %llu.",
                        static_cast<unsigned long long>(nBlockCount)),
                return ge::GRAPH_FAILED);

    // ---- standalone SituMxQuant UB batching and M/N core grid ----
    const int64_t situN = n / 2;
    const int64_t dimNBlockNum = static_cast<int64_t>(CeilDiv(static_cast<uint64_t>(situN), SITU_BASIC_N));
    // One 1x256 unit: BF16 gate/up input + FP8 output + E8M0 scales, all
    // double-buffered, plus BF16 Situ and two uint16 scale scratch arrays.
    int64_t bytesPerIteration = SITU_BASIC_N * 2 * static_cast<int64_t>(sizeof(uint16_t));
    bytesPerIteration += SITU_BASIC_N; // FP8 output
    const int64_t scaleCount = SITU_BASIC_N / SITU_BLOCK_SIZE;
    bytesPerIteration += scaleCount; // E8M0 output
    bytesPerIteration *= SITU_DOUBLE_BUFFER;
    bytesPerIteration += SITU_BASIC_N * static_cast<int64_t>(sizeof(uint16_t));
    bytesPerIteration += scaleCount * static_cast<int64_t>(sizeof(uint16_t)) * 2;
    const int64_t availableUb = static_cast<int64_t>(ubSize) - SITU_RESERVED_UB;
    OP_CHECK_IF(availableUb <= 0 || bytesPerIteration <= 0,
                OP_LOGE(opName, "invalid UB capacity for SituMxQuant."), return ge::GRAPH_FAILED);
    const int64_t ubTotalBasicBlock = availableUb / bytesPerIteration;
    OP_CHECK_IF(ubTotalBasicBlock <= 0,
                OP_LOGE(opName, "UB cannot hold one SituMxQuant 1x256 unit."), return ge::GRAPH_FAILED);
    int64_t maxBasicNumUbDim2 = 1;
    int64_t maxBasicNumUbDim1 = 1;
    if (ubTotalBasicBlock >= dimNBlockNum) {
        maxBasicNumUbDim2 = dimNBlockNum;
        maxBasicNumUbDim1 = ubTotalBasicBlock / dimNBlockNum;
    } else {
        maxBasicNumUbDim2 = ubTotalBasicBlock;
    }
    const int64_t mCorePerB = std::min<int64_t>(totalM, static_cast<int64_t>(aivNum));
    int64_t nCoreNum = 1;
    if (mCorePerB < static_cast<int64_t>(aivNum)) {
        nCoreNum = std::min<int64_t>(static_cast<int64_t>(aivNum) / mCorePerB, dimNBlockNum);
    }
    const int64_t situUsedCoreNum = mCorePerB * nCoreNum;

    // ---- user workspace: BF16 GMM output only ----
    const uint64_t gmmOutSize = CeilAlign(uM * uN * 2UL, GMSQ_ALIGN_BYTES); // BF16
    const uint64_t userWorkspaceSize = gmmOutSize;

    GroupedMatmulSituQuantTilingData tilingData{};
    tilingData.mxGmm.groupNum = static_cast<uint32_t>(expertNum);
    tilingData.mxGmm.coreNum = aicNum;
    tilingData.mxGmm.kSize = uK;
    tilingData.mxGmm.nSize = uN;
    tilingData.mxGmm.cubeNumBlocksN = nResplit.cubeNumBlocksN;
    tilingData.mxGmm.mainBlockSize = nResplit.mainBlockSize;
    tilingData.mxGmm.mainBlockCount = nResplit.mainBlockCount;
    tilingData.mxGmm.firstTailBlockSize = nResplit.firstTailBlockSize;
    tilingData.mxGmm.firstTailBlockCount = nResplit.firstTailBlockCount;
    tilingData.mxGmm.secondTailBlockSize = nResplit.secondTailBlockSize;
    tilingData.mxGmm.secondTailBlockCount = nResplit.secondTailBlockCount;
    tilingData.mxGmm.baseM = GMSQ_MX_BASE_M;
    tilingData.mxGmm.groupListType = static_cast<uint32_t>(*groupListType);
    tilingData.mxGmm.hasBias = 0U;

    tilingData.workspace.coreNum = aicNum;
    tilingData.workspace.aivNum = aivNum;
    tilingData.workspace.gmmOutOffsetBytes = 0UL;
    tilingData.workspace.userWorkspaceSizeBytes = userWorkspaceSize;

    tilingData.situMx.usedCoreNum = situUsedCoreNum;
    tilingData.situMx.inputDim0 = 1;
    tilingData.situMx.inputDim1 = totalM;
    tilingData.situMx.inputDim2 = situN;
    tilingData.situMx.dimNBlockNum = dimNBlockNum;
    tilingData.situMx.maxBasicNumUbDim2 = maxBasicNumUbDim2;
    tilingData.situMx.maxBasicNumUbDim1 = maxBasicNumUbDim1;
    tilingData.situMx.nCoreNum = nCoreNum;
    tilingData.situMx.mCorePerB = mCorePerB;
    tilingData.situMx.frontCoreNum = 0;
    tilingData.situMx.tailCoreBasicNumDim1 = 0;
    tilingData.situMx.activateLeft = *activateLeft ? 1 : 0;
    tilingData.situMx.beta = *beta;
    tilingData.situMx.linearBeta = *linearBeta;
    tilingData.situMx.hasLinearBeta = *linearBeta > 0.0f ? 1 : 0;

    // Mixed-core resident scheduling: Stage-1 AIC/AIV pipeline, barrier, Stage-2 AIV.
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
            "GMSQ A5-aligned MX tiling: m=%lld n=%lld k=%lld e=%lld baseM=%u nBlocks=%llu "
            "situCores=%lld(%lldx%lld) ws=%llu B (BF16 out %llu)",
            static_cast<long long>(totalM), static_cast<long long>(n), static_cast<long long>(k),
            static_cast<long long>(expertNum), GMSQ_MX_BASE_M,
            static_cast<unsigned long long>(nBlockCount), static_cast<long long>(situUsedCoreNum),
            static_cast<long long>(mCorePerB), static_cast<long long>(nCoreNum),
            static_cast<unsigned long long>(workspaces[0]),
            static_cast<unsigned long long>(gmmOutSize));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GroupedMatmulSituQuant)
    .Tiling(GroupedMatmulSituQuantTilingFunc)
    .TilingParse<GmsqCompileInfo>(TilingPrepareForGroupedMatmulSituQuant);
} // namespace optiling
