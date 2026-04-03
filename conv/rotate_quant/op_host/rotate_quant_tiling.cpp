/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file rotate_quant_tiling.cpp
 * \brief Unified tiling implementation for RotateQuant operator (AIC + AIV 1C2V mode)
 */
#include "rotate_quant_tiling.h"

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"

namespace optiling {

constexpr uint8_t INDEX_ZERO = 0;
constexpr uint8_t INDEX_ONE = 1;
constexpr uint64_t SYS_WORKSPACE_SIZE = 16777216;
constexpr uint32_t RESERVED_LENGTH = 1024;
constexpr uint32_t NUM_TWO_FIVE_SIX = 256;
constexpr uint32_t ONE_REPEAT_ELE = 64;
constexpr uint32_t MEMORY_ALLOC_COEFFICIENT = 12;
constexpr uint32_t MULTI_ROW_NO_SMOOTH_SPLIT = 11;
constexpr uint32_t COMPARE_INT = 255;


class RotateQuantTilingClass {
public:
    explicit RotateQuantTilingClass(gert::TilingContext* context) : tilingContext(context) {}

    ge::graphStatus RunTiling();

private:
    ge::graphStatus ParseInputAndAttr();
    void FillTilingData();
    ge::graphStatus DoMatmulTiling();
    void PrintTilingData();

    gert::TilingContext* tilingContext = nullptr;
    RotateQuantTilingData tilingData;

    int32_t M_ = 0;
    int32_t N_ = 0;
    int32_t K_ = 0;
    int32_t yDtype_ = ge::DataType::DT_INT8;
    int32_t xDtype_ = ge::DataType::DT_BF16;
    int32_t numBlocks_ = 0;
    int32_t virtualM_ = 0;
    int32_t kSplitSize = 0;
    int32_t kSplitCount = 0;

    size_t workspaceSize_ = 0;
};

template <typename T>
auto CeilDiv(T dividend, T divisor) -> T
{
    return (divisor == 0) ? 0 : ((dividend + divisor - 1) / divisor);
}

ge::graphStatus RotateQuantTilingClass::ParseInputAndAttr()
{
    auto compileInfoPtr = tilingContext->GetCompileInfo<RotateQuantCompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetCompileInfo failed.");
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* xShape = tilingContext->GetInputShape(INDEX_ZERO);
    const gert::StorageShape* rotShape = tilingContext->GetInputShape(INDEX_ONE);
    if (xShape == nullptr || rotShape == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetInputShape failed.");
        return ge::GRAPH_FAILED;
    }

    M_ = static_cast<int32_t>(xShape->GetStorageShape().GetDim(INDEX_ZERO));
    N_ = static_cast<int32_t>(xShape->GetStorageShape().GetDim(INDEX_ONE));
    K_ = static_cast<int32_t>(rotShape->GetStorageShape().GetDim(INDEX_ZERO));

    if (N_ % K_ != 0) {
        OP_LOGE(tilingContext->GetNodeName(), "N(%d) must be divisible by K(%d).", N_, K_);
        return ge::GRAPH_FAILED;
    }

    numBlocks_ = N_ / K_;
    virtualM_ = M_ * numBlocks_;

    // 获取输出y的数据类型
    auto yDesc = tilingContext->GetOutputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, yDesc);
    yDtype_ = yDesc->GetDataType();
    auto xDesc = tilingContext->GetInputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xDesc);
    xDtype_ = xDesc->GetDataType();

    return ge::GRAPH_SUCCESS;
}

void RotateQuantTilingClass::FillTilingData()
{
    // AIV核数量是AIC核的2倍（1C2V模式）
    auto compileInfoPtr = tilingContext->GetCompileInfo<RotateQuantCompileInfo>();
    // uint32_t aivCoreNum = compileInfoPtr->aivNum;
    uint32_t aivCoreNum = compileInfoPtr->aivNum;
    uint32_t ub_size = static_cast<uint32_t>(compileInfoPtr->ubSize);
    uint32_t maxUbLen = ub_size - RESERVED_LENGTH - (NUM_TWO_FIVE_SIX + ONE_REPEAT_ELE + MEMORY_ALLOC_COEFFICIENT * ONE_REPEAT_ELE * sizeof(float));
    maxUbLen = maxUbLen / MULTI_ROW_NO_SMOOTH_SPLIT / ONE_REPEAT_ELE * ONE_REPEAT_ELE;
    maxUbLen = std::min(maxUbLen, static_cast<uint32_t>(COMPARE_INT * ONE_REPEAT_ELE)); // 限制单个指令repeat的次数
    uint32_t maxHandleRowsPerUb = maxUbLen / N_; // 单个核单次处理的行数
    maxHandleRowsPerUb = std::min(maxHandleRowsPerUb, static_cast<uint32_t>(M_));

    // vecbaseM = BASE_M / 2 = 64
    uint32_t vecbaseM = BASE_M / 2;
    uint32_t vecloopM = 1;

    // 按M轴切分，每个AIV核处理vecbaseM行
    uint32_t loopM = (maxHandleRowsPerUb == 0) ? 0 :CeilDiv<uint32_t>(static_cast<uint32_t>(M_), maxHandleRowsPerUb);

    // 计算每个AIV核处理的循环次数和行数
    uint32_t loopPerHeadCore = CeilDiv<uint32_t>(loopM, aivCoreNum);
    uint32_t rowPerHeadCore = loopPerHeadCore * maxHandleRowsPerUb;

    // 计算实际使用的AIV核数
    uint32_t usedCoreNum = CeilDiv<uint32_t>(loopM, loopPerHeadCore);
    uint32_t headCoreNum = usedCoreNum - 1;

    // 尾核处理的循环次数和行数
    uint32_t usedAicCoreNum = CeilDiv<uint32_t>(usedCoreNum, 2);
    uint32_t usedAivCoreNum = usedAicCoreNum * 2;
    uint32_t rowPerCubeheadCore = rowPerHeadCore * 2;
    uint32_t rowPerCubeTailCore = M_ - (usedAicCoreNum - 1) * rowPerCubeheadCore;
    uint32_t rowPerVectorTailCore = CeilDiv<uint32_t>(rowPerCubeTailCore, 2);
    uint32_t rowPerVectorLastCore = rowPerCubeTailCore - rowPerVectorTailCore;
    uint32_t offsetEle = (rowPerVectorLastCore == rowPerVectorTailCore) ? 0 : 1;



    // 设置AIV核参数
    tilingData.set_vecbaseM(vecbaseM);
    tilingData.set_vecloopM(vecloopM);
    tilingData.set_headCoreNum(headCoreNum);
    tilingData.set_rowPerHeadCore(rowPerHeadCore);
    tilingData.set_rowPerVectorTailCore(rowPerVectorTailCore);
    tilingData.set_rowPerVectorLastCore(rowPerVectorLastCore);
    tilingData.set_rowPerCubeTailCore(rowPerCubeTailCore);
    tilingData.set_rowPerCubeheadCore(rowPerCubeheadCore);
    tilingData.set_multiRowNumHeadCore(maxHandleRowsPerUb);

    if (compileInfoPtr != nullptr) {
        tilingData.set_ubSize(ub_size);
    }
    // 公共参数
    tilingData.set_M(M_);
    tilingData.set_N(N_);
    tilingData.set_K(K_);
    tilingData.set_totalBaseMBlocks(loopM);
    tilingData.set_loopM(loopM);
    tilingData.set_dstType((yDtype_ == ge::DataType::DT_INT4) ? 1 : 0);
    tilingData.set_BASE_M(BASE_M);

    // AIC核参数
    tilingData.set_aicCoreNum(usedAicCoreNum);
    tilingData.set_aivCoreNum(usedAivCoreNum);
    tilingData.set_rowsPerCore(BASE_M);
    tilingData.set_numBlocks(numBlocks_);
    tilingData.set_virtualM(virtualM_);
    tilingData.set_stepLoop(STEP_LOOP);
    // printf("---------------zzrdebug: %ld, %ld----------------------", AIC_CORE_NUM, AIV_CORE_NUM);

    // K维度切分
    if (K_ <= MAX_K_NO_SPLIT) {
        kSplitSize = K_;
        kSplitCount = 1;
    } else {
        kSplitSize = BASE_K;
        kSplitCount = CeilDiv<int32_t>(K_, kSplitSize);
    }
    tilingData.set_kSplitSize(kSplitSize);
    tilingData.set_kSplitCount(kSplitCount);

    // workspace大小：用于存储matmul的中间结果
    workspaceSize_ = static_cast<size_t>(M_) * static_cast<size_t>(N_) * sizeof(float);
}


ge::graphStatus RotateQuantTilingClass::DoMatmulTiling()
{
    matmul_tiling::MatmulApiTiling mmTiling;
    if (xDtype_ == ge::DataType::DT_BF16) {
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);        
    } else {
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    }

    // 每个AIC核处理一个完整的BASE_M块
    int32_t rowsPerCore = tilingData.get_stepLoop() * 2 * tilingData.get_multiRowNumHeadCore();
    int32_t numBlocks = tilingData.get_numBlocks();
    int32_t K = tilingData.get_K();

    mmTiling.SetOrgShape(rowsPerCore * numBlocks, K, K);
    mmTiling.SetShape(rowsPerCore * numBlocks, K, K);

    if (mmTiling.GetTiling(tilingData.matmulTiling) == -1) {
        OP_LOGE(tilingContext->GetNodeName(), "Matmul GetTiling failed.");
        return ge::GRAPH_FAILED;
    }
    tilingData.matmulTiling.set_iterateOrder(1);
    // tilingData.matmulTiling.set_dbL0C(2);
    tilingData.matmulTiling.set_dbL0A(2);
    tilingData.matmulTiling.set_dbL0B(2);
    tilingData.matmulTiling.set_stepKa(8);  // 4: L1中左矩阵单次搬运基于baseK的4倍数据
    tilingData.matmulTiling.set_stepKb(4);  // 4: L1中右矩阵单次搬运基于baseK的4倍数据
    tilingData.matmulTiling.set_depthA1(16);  // 8: stepKa的两倍，开启double buffer
    tilingData.matmulTiling.set_depthB1(8);  // 8: stepKb的两倍，开启double buffer
    // tilingData.matmulTiling.set_stepM(1);
    // tilingData.matmulTiling.set_stepN(1);

    return ge::GRAPH_SUCCESS;
}

void RotateQuantTilingClass::PrintTilingData()
{
    OP_LOGD(tilingContext->GetNodeName(), "=== RotateQuant Tiling Data (1C2V Mode) ===");
    OP_LOGD(tilingContext->GetNodeName(), "M:              [%d]", tilingData.get_M());
    OP_LOGD(tilingContext->GetNodeName(), "N:              [%d]", tilingData.get_N());
    OP_LOGD(tilingContext->GetNodeName(), "K:              [%d]", tilingData.get_K());
    OP_LOGD(tilingContext->GetNodeName(), "totalBaseMBlocks:[%d]", tilingData.get_totalBaseMBlocks());
    OP_LOGD(tilingContext->GetNodeName(), "dstType:        [%d]", tilingData.get_dstType());
    OP_LOGD(tilingContext->GetNodeName(), "--- AIC Core Parameters ---");
    OP_LOGD(tilingContext->GetNodeName(), "aicCoreNum:     [%d]", tilingData.get_aicCoreNum());
    OP_LOGD(tilingContext->GetNodeName(), "rowsPerCore:    [%d]", tilingData.get_rowsPerCore());
    OP_LOGD(tilingContext->GetNodeName(), "numBlocks:      [%d]", tilingData.get_numBlocks());
    OP_LOGD(tilingContext->GetNodeName(), "virtualM:       [%d]", tilingData.get_virtualM());
    OP_LOGD(tilingContext->GetNodeName(), "kSplitSize:     [%d]", tilingData.get_kSplitSize());
    OP_LOGD(tilingContext->GetNodeName(), "kSplitCount:    [%d]", tilingData.get_kSplitCount());
    OP_LOGD(tilingContext->GetNodeName(), "--- AIV Core Parameters ---");
    OP_LOGD(tilingContext->GetNodeName(), "aivCoreNum:     [%d]", tilingData.get_aivCoreNum());
    OP_LOGD(tilingContext->GetNodeName(), "vecbaseM:       [%d]", tilingData.get_vecbaseM());
    OP_LOGD(tilingContext->GetNodeName(), "vecloopM:       [%d]", tilingData.get_vecloopM());
    OP_LOGD(tilingContext->GetNodeName(), "headCoreNum:    [%d]", tilingData.get_headCoreNum());
    OP_LOGD(tilingContext->GetNodeName(), "rowPerHeadCore: [%d]", tilingData.get_rowPerHeadCore());
    OP_LOGD(tilingContext->GetNodeName(), "ubSize:         [%d]", tilingData.get_ubSize());
    OP_LOGD(tilingContext->GetNodeName(), "workspace:      [%zu]", workspaceSize_);
    OP_LOGD(tilingContext->GetNodeName(), "=== End Tiling Data ===");
}

ge::graphStatus RotateQuantTilingClass::RunTiling()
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

    // 使用AIC核数量作为blockDim，AIV核与AIC核共享tiling空间
    // 在1C2V模式下，AIC核和AIV核的coreIdx都是0-23
    auto compileInfoPtr = tilingContext->GetCompileInfo<RotateQuantCompileInfo>();
    uint32_t blockDim = compileInfoPtr->aicNum;
    tilingContext->SetBlockDim(blockDim);
    tilingContext->SetScheduleMode(1);  // 使用1C2V混合调度模式

    if (xDtype_ == ge::DataType::DT_BF16) {
        tilingContext->SetTilingKey(0);
    } else {
        tilingContext->SetTilingKey(1);
    }
    

    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetWorkspaceSizes failed.");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = SYS_WORKSPACE_SIZE + workspaceSize_;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFuncRotateQuant(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    RotateQuantTilingClass tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingPrepareRotateQuant(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto compileInfoPtr = context->GetCompiledInfo<RotateQuantCompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetCompiledInfo failed.");
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetPlatformInfo failed.");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);

    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);

    OP_LOGI(context->GetNodeName(),
            "RotateQuant TilingPrepare: aicNum=%lu, aivNum=%lu, ubSize=%lu",
            compileInfoPtr->aicNum, compileInfoPtr->aivNum, compileInfoPtr->ubSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RotateQuant)
    .Tiling(TilingFuncRotateQuant)
    .TilingParse<RotateQuantCompileInfo>(TilingPrepareRotateQuant);

} // namespace optiling