/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file convrot_quant_tiling.cpp
 * \brief ConvRotQuant算子Tiling计算实现
 */

#include "convrot_quant_tiling.h"

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"

namespace optiling {

constexpr uint8_t INDEX_ZERO = 0;
constexpr uint8_t INDEX_ONE = 1;
constexpr int64_t ALIGN_SIZE = 16;
constexpr int64_t UB_LIMIT = 128 * 1024;
constexpr int64_t SAFETY_FACTOR = 3;
constexpr uint64_t SYS_WORKSPACE_SIZE = 16777216;

class ConvRotQuantTilingClass {
public:
    explicit ConvRotQuantTilingClass(gert::TilingContext* context) : tilingContext(context) {}

    ge::graphStatus RunTiling();

private:
    ge::graphStatus ParseInputAndAttr();
    void FillTilingData();
    ge::graphStatus DoMatmulTiling();
    void PrintTilingData();

    gert::TilingContext* tilingContext = nullptr;
    ConvRotQuantTilingData tilingData;

    uint32_t aicCoreNum_ = 0;
    uint32_t aivCoreNum_ = 0;

    int64_t M_ = 0;
    int64_t N_ = 0;
    int64_t K_ = 0;
    int64_t numBlocks_ = 0;
    int64_t virtualM_ = 0;
    int32_t yDtype_ = 0;

    size_t workspaceSize_ = 0;
};

ge::graphStatus ConvRotQuantTilingClass::ParseInputAndAttr()
{
    auto compileInfoPtr = tilingContext->GetCompileInfo<ConvRotQuantCompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetCompileInfo failed.");
        return ge::GRAPH_FAILED;
    }

    aicCoreNum_ = static_cast<uint32_t>(compileInfoPtr->aicNum);
    aivCoreNum_ = static_cast<uint32_t>(compileInfoPtr->aivNum);

    if (aicCoreNum_ <= 0 || aivCoreNum_ <= 0) {
        OP_LOGE(tilingContext->GetNodeName(), "Invalid core num: aicNum=%u, aivNum=%u.", aicCoreNum_, aivCoreNum_);
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* xShape = tilingContext->GetInputShape(INDEX_ZERO);
    const gert::StorageShape* rotShape = tilingContext->GetInputShape(INDEX_ONE);
    if (xShape == nullptr || rotShape == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetInputShape failed.");
        return ge::GRAPH_FAILED;
    }

    M_ = xShape->GetStorageShape().GetDim(INDEX_ZERO);
    N_ = xShape->GetStorageShape().GetDim(INDEX_ONE);
    K_ = rotShape->GetStorageShape().GetDim(INDEX_ZERO);

    if (N_ % K_ != 0) {
        OP_LOGE(tilingContext->GetNodeName(), "N(%ld) must be divisible by K(%ld).", N_, K_);
        return ge::GRAPH_FAILED;
    }

    numBlocks_ = N_ / K_;
    virtualM_ = M_ * numBlocks_;
    return ge::GRAPH_SUCCESS;
}

void ConvRotQuantTilingClass::FillTilingData()
{
    int64_t coreNum = static_cast<int64_t>(aicCoreNum_);

    int64_t BASE_M = 64;
    int64_t rowsPerCore_ = (BASE_M + coreNum - 1) / coreNum;

    tilingData.set_rowsPerCore(rowsPerCore_);
    tilingData.set_M(M_);
    tilingData.set_N(N_);
    tilingData.set_K(K_);
    tilingData.set_numBlocks(numBlocks_);
    tilingData.set_virtualM(virtualM_);
    tilingData.set_coreNum(coreNum);



    int8_t dstType = (yDtype_ == ge::DataType::DT_INT4) ? 1 : 0;
    tilingData.set_dstType(dstType);

    workspaceSize_ = static_cast<size_t>(M_) * static_cast<size_t>(N_) * sizeof(float);
}

ge::graphStatus ConvRotQuantTilingClass::DoMatmulTiling()
{
    int64_t virtualM = tilingData.get_virtualM();
    int64_t rowsPerCore = tilingData.get_rowsPerCore();
    int64_t numBlocks = tilingData.get_numBlocks();
    int64_t K = tilingData.get_K();
    int64_t M = tilingData.get_M();
    int64_t N = tilingData.get_N();

    matmul_tiling::MatmulApiTiling mmTiling;
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);

    // 设置为最大的单次matmul shape：BASE_M行，N列
    mmTiling.SetOrgShape(rowsPerCore * numBlocks, K, K);
    mmTiling.SetShape(rowsPerCore * numBlocks, K, K);

    if (mmTiling.GetTiling(tilingData.matmulTiling) == -1) {
        OP_LOGE(tilingContext->GetNodeName(), "Matmul GetTiling failed.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

void ConvRotQuantTilingClass::PrintTilingData()
{
    OP_LOGD(tilingContext->GetNodeName(), "=== ConvRotQuant Tiling Data ===");
    OP_LOGD(tilingContext->GetNodeName(), "totalH:      [%ld]", tilingData.get_M());
    OP_LOGD(tilingContext->GetNodeName(), "N:      [%ld]", tilingData.get_N());
    OP_LOGD(tilingContext->GetNodeName(), "K:      [%ld]", tilingData.get_K());
    OP_LOGD(tilingContext->GetNodeName(), "numBlocks:   [%ld]", tilingData.get_numBlocks());
    OP_LOGD(tilingContext->GetNodeName(), "virtualM:    [%ld]", tilingData.get_virtualM());
    OP_LOGD(tilingContext->GetNodeName(), "coreNum:     [%ld]", tilingData.get_coreNum());
    OP_LOGD(tilingContext->GetNodeName(), "dstType:     [%d]", tilingData.get_dstType());
    OP_LOGD(tilingContext->GetNodeName(), "workspace:   [%zu]", workspaceSize_);
    OP_LOGD(tilingContext->GetNodeName(), "=== End Tiling Data ===");
}

ge::graphStatus ConvRotQuantTilingClass::RunTiling()
{
    if (ParseInputAndAttr() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    FillTilingData();

    if (DoMatmulTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    PrintTilingData();

    tilingData.SaveToBuffer(
        tilingContext->GetRawTilingData()->GetData(),
        tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    // 只使用AIC core进行matmul计算
    uint32_t blockDim = aicCoreNum_;
    tilingContext->SetBlockDim(blockDim);
    tilingContext->SetScheduleMode(1);
    tilingContext->SetTilingKey(0);

    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetWorkspaceSizes failed.");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = SYS_WORKSPACE_SIZE + workspaceSize_;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFuncConvRotQuant(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    ConvRotQuantTilingClass tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingPrepareConvRotQuant(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetPlatformInfo failed.");
        return ge::GRAPH_FAILED;
    }

    auto compileInfoPtr = context->GetCompiledInfo<ConvRotQuantCompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetCompiledInfo failed.");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);

    compileInfoPtr->aicNum = 24;
    compileInfoPtr->aivNum = 48;

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);

    OP_LOGI(context->GetNodeName(),
            "ConvRotQuant TilingPrepare: aicNum=%lu, aivNum=%lu, ubSize=%lu",
            compileInfoPtr->aicNum, compileInfoPtr->aivNum, compileInfoPtr->ubSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ConvRotQuant)
    .Tiling(TilingFuncConvRotQuant)
    .TilingParse<ConvRotQuantCompileInfo>(TilingPrepareConvRotQuant);

} // namespace optiling