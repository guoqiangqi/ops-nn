/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file average_pooling_grad_tiling.cpp
 * \brief AveragePoolingGrad算子的tiling策略 — 按 H_out 行切分
 *
 * totalRows = N * C * H_out
 * 每个核处理 rowsPerCore 行, 保证每核整数行不跨 C 边界
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/average_pooling_grad_tiling_data.h"
#include "../op_kernel/average_pooling_grad_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t DIM_NUM = 4;

static constexpr size_t KSIZE_ATTR_IDX = 0;
static constexpr size_t STRIDES_ATTR_IDX = 1;
static constexpr size_t PADS_ATTR_IDX = 2;

struct AveragePoolingGradCompileInfo {
};

static int64_t GetTypeSize(ge::DataType dtype) {
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        return 2;
    }
    return 4;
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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
    int64_t& N, int64_t& C, int64_t& H_out, int64_t& W_out,
    int64_t& H, int64_t& W,
    int64_t& kH, int64_t& kW, int64_t& sH, int64_t& sW, int64_t& pH, int64_t& pW,
    ge::DataType& dataType)
{
    // dy shape: [N, C, H_out, W_out]
    auto inputDy = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDy);
    auto dyShape = inputDy->GetStorageShape();
    OP_CHECK_IF(dyShape.GetDimNum() != DIM_NUM, OP_LOGE(context, "dy must be 4D"), return ge::GRAPH_FAILED);

    N = dyShape.GetDim(0);
    C = dyShape.GetDim(1);
    H_out = dyShape.GetDim(2);
    W_out = dyShape.GetDim(3);

    // dx shape: [N, C, H, W] (已由 infershape 推导)
    auto outDx = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDx);
    auto dxShape = outDx->GetStorageShape();
    H = dxShape.GetDim(2);
    W = dxShape.GetDim(3);

    // data type
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    // pool attrs
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* kernelSizeList = attrs->GetListInt(KSIZE_ATTR_IDX);
    const auto* stridesList = attrs->GetListInt(STRIDES_ATTR_IDX);
    const auto* padsList = attrs->GetListInt(PADS_ATTR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, kernelSizeList);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesList);
    OP_CHECK_NULL_WITH_CONTEXT(context, padsList);

    const int64_t* ksData = kernelSizeList->GetData();
    const int64_t* stData = stridesList->GetData();
    const int64_t* pdData = padsList->GetData();

    kH = (kernelSizeList->GetSize() >= 2) ? ksData[0] : 1;
    kW = (kernelSizeList->GetSize() >= 2) ? ksData[1] : kH;
    sH = (stridesList->GetSize() >= 2) ? stData[0] : 1;
    sW = (stridesList->GetSize() >= 2) ? stData[1] : sH;
    pH = (padsList->GetSize() >= 2) ? pdData[0] : 0;
    pW = (padsList->GetSize() >= 2) ? pdData[1] : pH;

    // 验证 infershape 一致性
    int64_t expectedH = (H_out - 1) * sH + kH - 2 * pH;
    int64_t expectedW = (W_out - 1) * sW + kW - 2 * pW;
    OP_CHECK_IF(H != expectedH || W != expectedW,
        OP_LOGE(context, "shape mismatch: dx[%ld,%ld] vs expected[%ld,%ld]", H, W, expectedH, expectedW),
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

static ge::graphStatus AveragePoolingGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t N, C, H_out, W_out, H, W, kH, kW, sH, sW, pH, pW;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, N, C, H_out, W_out, H, W, kH, kW, sH, sW, pH, pW, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    AveragePoolingGradTilingData* tiling = context->GetTilingData<AveragePoolingGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(memset_s(tiling, sizeof(AveragePoolingGradTilingData), 0, sizeof(AveragePoolingGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 按 H_out 行切分
    int64_t totalRows = N * C * H_out;
    int64_t rowsPerCore = Ops::Base::CeilDiv(totalRows, coreNum);
    int64_t usedCoreNum = Ops::Base::CeilDiv(totalRows, rowsPerCore);

    // UB 预算: 一行 dy (W_out elems) + 一行扩展 dx (W elems)
    // + castTmpBuf (W * sizeof(float) for bf16/half)
    int64_t typeSize = GetTypeSize(dataType);
    uint64_t ubNeed = static_cast<uint64_t>(W_out) * static_cast<uint64_t>(typeSize) * 2   // TQue double-buffer
                    + static_cast<uint64_t>(W) * static_cast<uint64_t>(typeSize) * 2;       // TQue double-buffer
    if (dataType == ge::DT_BF16 || dataType == ge::DT_FLOAT16) {
        ubNeed += static_cast<uint64_t>(W) * sizeof(float);  // castTmpBuf
    }
    OP_CHECK_IF(ubNeed > ubSize,
        OP_LOGE(context, "UB overflow: need %lu, have %lu", ubNeed, ubSize),
        return ge::GRAPH_FAILED);

    // 填充 TilingData
    tiling->totalRows = static_cast<uint64_t>(totalRows);
    tiling->H_out = static_cast<uint64_t>(H_out);
    tiling->W_out = static_cast<uint64_t>(W_out);
    tiling->H = static_cast<uint64_t>(H);
    tiling->W = static_cast<uint64_t>(W);
    tiling->C = static_cast<uint64_t>(C);
    tiling->kH = static_cast<uint64_t>(kH);
    tiling->kW = static_cast<uint64_t>(kW);
    tiling->invKernelArea = 1.0f / static_cast<float>(kH * kW);

    context->SetBlockDim(static_cast<int32_t>(usedCoreNum));

    // 按 dtype 选择 tiling key
    uint64_t tilingKey;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(AVGPOOL_GRAD_TPL_SCH_MODE_FP16);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(AVGPOOL_GRAD_TPL_SCH_MODE_BF16);
    } else {
        tilingKey = GET_TPL_TILING_KEY(AVGPOOL_GRAD_TPL_SCH_MODE_FP32);
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAveragePoolingGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AveragePoolingGrad).Tiling(AveragePoolingGradTilingFunc).TilingParse<AveragePoolingGradCompileInfo>(TilingParseForAveragePoolingGrad);
} // namespace optiling
