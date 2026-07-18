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
 * \file fused_patch_mlp_tiling.cpp
 * \brief fused_patch_mlp tiling（两套 Cube 矩阵乘 TCubeTiling + 向量 GELU）
 */
#include "fused_patch_mlp_tiling.h"
#include <algorithm>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

// 与 op_kernel（fused_patch_mlp.h 的 SYS_WORKSPACE）保持一致
constexpr uint64_t SYS_WORKSPACE = 16UL * 1024 * 1024;
constexpr uint64_t INTER_BUF_NUM = 2UL;
constexpr uint64_t TILING_KEY_FP16 = 1UL;
constexpr uint64_t TILING_KEY_BF16 = 2UL;
constexpr uint64_t TILING_KEY_FP32 = 3UL;
constexpr size_t IDX_X = 0;
constexpr size_t IDX_BIASES = 2;
constexpr size_t ATTR_NUM_LAYERS = 0;

static ge::graphStatus GenCubeTiling(platform_ascendc::PlatformAscendC& ascendcPlatform, uint32_t coreNum, uint32_t m,
                                     uint32_t hidden, uint32_t k, matmul_tiling::DataType mmDtype,
                                     matmul_tiling::DataType biasDtype, TCubeTiling& out, const char* opName)
{
    matmul_tiling::MultiCoreMatmulTiling mmt(ascendcPlatform);
    mmt.SetDim(static_cast<int32_t>(coreNum));
    mmt.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype);
    mmt.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype);
    mmt.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype);
    mmt.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, biasDtype);
    mmt.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(hidden), static_cast<int32_t>(k));
    mmt.SetOrgShape(static_cast<int32_t>(m), static_cast<int32_t>(hidden), static_cast<int32_t>(k));
    mmt.SetBias(true);
    mmt.SetBufferSpace(-1, -1, -1);
    if (mmt.GetTiling(out) == -1) {
        OP_LOGE(opName, "GetTiling for FusedPatchMlp failed, m=%u hidden=%u k=%u.", m, hidden, k);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static bool ResolveDtype(ge::DataType xDtype, uint64_t& tilingKey, matmul_tiling::DataType& mmDtype,
                         matmul_tiling::DataType& biasDtype, uint64_t& dtypeSize)
{
    if (xDtype == ge::DT_FLOAT16) {
        tilingKey = TILING_KEY_FP16;
        mmDtype = matmul_tiling::DataType::DT_FLOAT16;
        biasDtype = matmul_tiling::DataType::DT_FLOAT16;
        dtypeSize = 2UL;
    } else if (xDtype == ge::DT_BF16) {
        tilingKey = TILING_KEY_BF16;
        mmDtype = matmul_tiling::DataType::DT_BF16;
        biasDtype = matmul_tiling::DataType::DT_FLOAT;
        dtypeSize = 2UL;
    } else if (xDtype == ge::DT_FLOAT) {
        tilingKey = TILING_KEY_FP32;
        mmDtype = matmul_tiling::DataType::DT_FLOAT;
        biasDtype = matmul_tiling::DataType::DT_FLOAT;
        dtypeSize = 4UL;
    } else {
        return false;
    }
    return true;
}

static ge::graphStatus ParseInputShapes(gert::TilingContext* context, int64_t& numLayers, int64_t& totalN,
                                        int64_t& patch, int64_t& hidden)
{
    auto xShape = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto biasesShape = context->GetInputShape(IDX_BIASES);
    OP_CHECK_NULL_WITH_CONTEXT(context, biasesShape);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const int64_t* numLayersPtr = attrs->GetInt(ATTR_NUM_LAYERS);
    OP_CHECK_NULL_WITH_CONTEXT(context, numLayersPtr);
    numLayers = *numLayersPtr;
    OP_CHECK_IF(numLayers <= 0, OP_LOGE(context->GetNodeName(), "num_layers must be > 0, got %ld.", numLayers),
                return ge::GRAPH_FAILED);

    const gert::Shape& x = xShape->GetStorageShape();
    const size_t xDimNum = x.GetDimNum();
    OP_CHECK_IF(xDimNum < 2, OP_LOGE(context->GetNodeName(), "x dim num must be >= 2, got %zu.", xDimNum),
                return ge::GRAPH_FAILED);

    patch = x.GetDim(xDimNum - 1);
    totalN = 1;
    for (size_t i = 0; i + 1 < xDimNum; i++) {
        totalN *= x.GetDim(i);
    }

    const int64_t biasesLen = biasesShape->GetStorageShape().GetShapeSize();
    // 校验 biasesLen 必须能被 numLayers 整除
    if (biasesLen % numLayers != 0) {
        OP_LOGE(context->GetNodeName(), "biases_len(%ld) must be divisible by num_layers(%ld), got remainder %ld.",
                biasesLen, numLayers, biasesLen % numLayers);
        return ge::GRAPH_FAILED;
    }
    hidden = biasesLen / numLayers;

    OP_CHECK_IF(
        patch <= 0 || totalN <= 0 || hidden <= 0,
        OP_LOGE(context->GetNodeName(), "invalid shape: totalN=%ld patch=%ld hidden=%ld.", totalN, patch, hidden),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GenerateMatmulTilings(gert::TilingContext* context,
                                             platform_ascendc::PlatformAscendC& ascendcPlatform, uint32_t aicNum,
                                             uint32_t m, uint32_t hiddenU, uint32_t patchU, uint32_t numLayers,
                                             matmul_tiling::DataType mmDtype, matmul_tiling::DataType biasDtype,
                                             FusedPatchMlpTilingData& tiling)
{
    tiling.set_totalN(m);
    tiling.set_inFeatures(patchU);
    tiling.set_hiddenSize(hiddenU);
    tiling.set_numLayers(numLayers);

    OP_CHECK_IF(GenCubeTiling(ascendcPlatform, aicNum, m, hiddenU, patchU, mmDtype, biasDtype, tiling.mm0Tiling,
                              context->GetNodeName()) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "gen mm0Tiling failed."), return ge::GRAPH_FAILED);

    const uint32_t kH = (numLayers >= 2) ? hiddenU : patchU;
    OP_CHECK_IF(GenCubeTiling(ascendcPlatform, aicNum, m, hiddenU, kH, mmDtype, biasDtype, tiling.mmHTiling,
                              context->GetNodeName()) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "gen mmHTiling failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ★★★ 修改点：tiling 参数改为非 const 引用 ★★★
static ge::graphStatus SetTilingResult(gert::TilingContext* context,
                                       FusedPatchMlpTilingData& tiling, // 改为非 const，允许调用 SaveToBuffer()
                                       uint64_t tilingKey, uint32_t aicNum, uint32_t m, uint32_t hiddenU,
                                       uint64_t dtypeSize)
{
    context->SetBlockDim(aicNum);
    context->SetScheduleMode(1);
    context->SetTilingKey(tilingKey);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(SYS_WORKSPACE +
                                              INTER_BUF_NUM * static_cast<uint64_t>(m) * hiddenU * dtypeSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FusedPatchMlpTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do FusedPatchMlpTilingFunc");

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(aicNum == 0, OP_LOGE(context->GetNodeName(), "aicNum is zero."), return ge::GRAPH_FAILED);

    int64_t numLayers = 0, totalN = 0, patch = 0, hidden = 0;
    // ★★★ 修改点：补全 OP_CHECK_IF 的 3 个参数 ★★★
    OP_CHECK_IF(ParseInputShapes(context, numLayers, totalN, patch, hidden) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "ParseInputShapes failed."), return ge::GRAPH_FAILED);

    const uint32_t m = static_cast<uint32_t>(totalN);
    const uint32_t patchU = static_cast<uint32_t>(patch);
    const uint32_t hiddenU = static_cast<uint32_t>(hidden);

    auto xDesc = context->GetInputDesc(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    uint64_t tilingKey = TILING_KEY_FP16;
    matmul_tiling::DataType mmDtype = matmul_tiling::DataType::DT_FLOAT16;
    matmul_tiling::DataType biasDtype = matmul_tiling::DataType::DT_FLOAT16;
    uint64_t dtypeSize = 2UL;
    OP_CHECK_IF(!ResolveDtype(xDesc->GetDataType(), tilingKey, mmDtype, biasDtype, dtypeSize),
                OP_LOGE(context->GetNodeName(), "unsupported x dtype."), return ge::GRAPH_FAILED);

    FusedPatchMlpTilingData tiling;
    // ★★★ 修改点：补全 OP_CHECK_IF 的 3 个参数 ★★★
    OP_CHECK_IF(
        GenerateMatmulTilings(context, ascendcPlatform, aicNum, m, hiddenU, patchU, static_cast<uint32_t>(numLayers),
                              mmDtype, biasDtype, tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "GenerateMatmulTilings failed."), return ge::GRAPH_FAILED);

    // ★★★ 修改点：补全 OP_CHECK_IF 的 3 个参数 ★★★
    OP_CHECK_IF(SetTilingResult(context, tiling, tilingKey, aicNum, m, hiddenU, dtypeSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "SetTilingResult failed."), return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "End FusedPatchMlpTilingFunc: M=%u patch=%u hidden=%u numLayers=%ld aicNum=%u", m,
            patchU, hiddenU, numLayers, aicNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4FusedPatchMlp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedPatchMlp)
    .Tiling(FusedPatchMlpTilingFunc)
    .TilingParse<FusedPatchMlpCompileInfo>(TilingPrepare4FusedPatchMlp);
} // namespace optiling
