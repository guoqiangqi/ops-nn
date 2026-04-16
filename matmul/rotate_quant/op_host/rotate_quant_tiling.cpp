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
constexpr uint64_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr uint32_t RESERVED_LENGTH = 1024;
constexpr uint32_t NUM_TWO_FIVE_SIX = 256;
constexpr uint32_t ONE_REPEAT_ELE = 64;
constexpr uint32_t MEMORY_ALLOC_COEFFICIENT = 12;
constexpr uint32_t MULTI_ROW_NO_SMOOTH_SPLIT = 11;
constexpr uint32_t MAX_UB_REPEAT_COUNT = 255; // 最大UB处理行数
constexpr uint32_t BASE_M = 128;
constexpr uint32_t BASE_N = 256;
constexpr uint32_t BASE_K = 64;
constexpr uint32_t VEC_NUM_PER_CUBE = 2;
constexpr int32_t N_MAX = 16000;
constexpr int32_t N_MIN = 128;
constexpr int32_t K_MAX = 1024;
constexpr int32_t K_MIN = 16;
// stepLoop 计算相关常量
constexpr uint32_t STEP_LOOP_SMALL_K_THRESHOLD = 384;
constexpr uint32_t STEP_LOOP_SMALL_GROUP_SIZE = 15;
constexpr uint32_t STEP_LOOP_LARGE_GROUP_SIZE = 60;
constexpr uint32_t STEP_LOOP_CUBE_CORE_THRESHOLD = 54;
constexpr uint32_t STEP_LOOP_UB_COEFF = 2;
constexpr uint32_t STEP_LOOP_MIN_ITERS_PER_CORE = 15;

class RotateQuantTilingClass {
public:
    explicit RotateQuantTilingClass(gert::TilingContext* context) : tilingContext(context)
    {}

    ge::graphStatus RunTiling();

private:
    ge::graphStatus ParseInputAndAttr();
    ge::graphStatus CheckOpParams();
    ge::graphStatus CheckInputDtype();
    ge::graphStatus CheckOutputDtype();
    ge::graphStatus CheckOpShape();
    ge::graphStatus CheckInputShape();
    ge::graphStatus CheckOutputShape();
    ge::graphStatus CaclVecTilingData();
    void FillVecTilingData();
    ge::graphStatus DoMatmulTiling();
    void PrintTilingData();

    gert::TilingContext* tilingContext = nullptr;
    RotateQuantOpt::RotateQuantTilingData tilingData_;

    int32_t M_ = 0;
    int32_t N_ = 0;
    int32_t K_ = 0;

    uint32_t headCoreNum_ = 0;
    uint32_t rowPerHeadCore_ = 0;
    uint32_t rowPerVectorTailCore_ = 0;
    uint32_t rowPerVectorLastCore_ = 0;
    uint32_t rowPerCubeTailCore_ = 0;
    uint32_t rowPerCubeHeadCore_ = 0;
    uint32_t maxHandleRowsPerUb_ = 0;
    uint32_t ub_size_ = 0;
    uint32_t loopM_ = 0;
    uint32_t usedAicCoreNum_ = 0;
    uint32_t usedAivCoreNum_ = 0;
    uint32_t lastUbRows_ = 0;

    int64_t yDtype_ = ge::DataType::DT_INT8;
    int64_t xDtype_ = ge::DataType::DT_BF16;
    int32_t numBlocks_ = 0;
    int32_t stepLoop_ = 0;

    size_t workspaceSize_ = 0;
};

ge::graphStatus RotateQuantTilingClass::CheckInputDtype()
{
    auto xDesc = tilingContext->GetInputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xDesc);
    xDtype_ = xDesc->GetDataType();
    if (xDtype_ != ge::DataType::DT_FLOAT16 && xDtype_ != ge::DataType::DT_BF16) {
        OP_LOGE(tilingContext, "x dtype is only support fp16 or bf16.");
        return ge::GRAPH_FAILED;
    }
    auto rotDesc = tilingContext->GetInputDesc(INDEX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, rotDesc);
    int64_t rotDtype = rotDesc->GetDataType();
    if (rotDtype != ge::DataType::DT_FLOAT16 && rotDtype != ge::DataType::DT_BF16) {
        OP_LOGE(tilingContext, "rotation dtype is only support fp16 or bf16.");
        return ge::GRAPH_FAILED;
    }
    if (xDtype_ != rotDtype) {
        OP_LOGE(tilingContext, "rotation dtype must be the same as x dtype.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateQuantTilingClass::CheckOutputDtype()
{
    auto yDesc = tilingContext->GetOutputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, yDesc);
    yDtype_ = yDesc->GetDataType();
    if (yDtype_ != ge::DataType::DT_INT8 && yDtype_ != ge::DataType::DT_INT4) {
        OP_LOGE(tilingContext, "y dtype is only support int8 or int4.");
        return ge::GRAPH_FAILED;
    }
    auto scaleDesc = tilingContext->GetOutputDesc(INDEX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, scaleDesc);
    int64_t scaleDtype = scaleDesc->GetDataType();
    if (scaleDtype != ge::DataType::DT_FLOAT) {
        OP_LOGE(tilingContext, "scale dtype is only support float32.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateQuantTilingClass::CheckInputShape()
{
    const gert::StorageShape* xShape = tilingContext->GetInputShape(INDEX_ZERO);
    const gert::StorageShape* rotShape = tilingContext->GetInputShape(INDEX_ONE);
    if (xShape == nullptr || rotShape == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetInputShape failed.");
        return ge::GRAPH_FAILED;
    }

    M_ = static_cast<int32_t>(xShape->GetStorageShape().GetDim(INDEX_ZERO));
    N_ = static_cast<int32_t>(xShape->GetStorageShape().GetDim(INDEX_ONE));
    K_ = static_cast<int32_t>(rotShape->GetStorageShape().GetDim(INDEX_ZERO));
    int32_t RotK = static_cast<int32_t>(rotShape->GetStorageShape().GetDim(INDEX_ONE));

    if (N_ % K_ != 0) {
        OP_LOGE(tilingContext->GetNodeName(), "N(%d) must be divisible by K(%d).", N_, K_);
        return ge::GRAPH_FAILED;
    }

    if (K_ != RotK) {
        OP_LOGE(tilingContext->GetNodeName(), "Rot dim1(%d) must be the same as dim2(%d).", K_, RotK);
        return ge::GRAPH_FAILED;
    }

    if (N_ > N_MAX || N_ < N_MIN) {
        OP_LOGE(tilingContext->GetNodeName(), "x dim1(%d) must <= 16000 and >= 128  .", N_);
    }

    if (K_ > K_MAX || K_ < K_MIN) {
        OP_LOGE(tilingContext->GetNodeName(), "rotation dim0(%d) must <= 1024 and >= 16.", N_);
    }

    numBlocks_ = N_ / K_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateQuantTilingClass::CheckOutputShape()
{
    const gert::StorageShape* yShape = tilingContext->GetOutputShape(INDEX_ZERO);
    const gert::StorageShape* scaleShape = tilingContext->GetOutputShape(INDEX_ONE);
    if (yShape == nullptr || scaleShape == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetOutput shape failed.");
        return ge::GRAPH_FAILED;
    }
    int32_t outyM = static_cast<int32_t>(yShape->GetStorageShape().GetDim(INDEX_ZERO));
    int32_t outyN = static_cast<int32_t>(yShape->GetStorageShape().GetDim(INDEX_ONE));
    int32_t outscaleM = static_cast<int32_t>(scaleShape->GetStorageShape().GetDim(INDEX_ZERO));

    if (M_ != outyM) {
        OP_LOGE(tilingContext->GetNodeName(), "x dim0(%d) must be the same as y dim0(%d).", M_, outyM);
        return ge::GRAPH_FAILED;
    }

    if (N_ != outyN) {
        OP_LOGE(tilingContext->GetNodeName(), "x dim1(%d) must be the same as y dim1(%d).", N_, outyN);
        return ge::GRAPH_FAILED;
    }

    if (M_ != outscaleM) {
        OP_LOGE(tilingContext->GetNodeName(), "x dim0(%d) must be the same as scale dim0(%d).", M_, outscaleM);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateQuantTilingClass::CheckOpShape()
{
    if (CheckInputShape() != ge::GRAPH_SUCCESS) {
        OP_LOGE(tilingContext->GetNodeName(), "InputShape check failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckOutputShape() != ge::GRAPH_SUCCESS) {
        OP_LOGE(tilingContext->GetNodeName(), "OutputShape check failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateQuantTilingClass::CheckOpParams()
{
    if (CheckInputDtype() != ge::GRAPH_SUCCESS) {
        OP_LOGE(tilingContext->GetNodeName(), "InputDtype check failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckOutputDtype() != ge::GRAPH_SUCCESS) {
        OP_LOGE(tilingContext->GetNodeName(), "OutputDtype check failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckOpShape() != ge::GRAPH_SUCCESS) {
        OP_LOGE(tilingContext->GetNodeName(), "Op shape check failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateQuantTilingClass::ParseInputAndAttr()
{
    auto compileInfoPtr = tilingContext->GetCompileInfo<RotateQuantCompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "GetCompileInfo failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckOpParams() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateQuantTilingClass::CaclVecTilingData()
{
    auto compileInfoPtr = tilingContext->GetCompileInfo<RotateQuantCompileInfo>();
    uint32_t aivCoreNum = compileInfoPtr->aivNum;
    uint32_t aicCoreNum = compileInfoPtr->aicNum;
    ub_size_ = static_cast<uint32_t>(compileInfoPtr->ubSize);
    // 根据UB的限制，计算出最小计算的行数maxHandleRowsPerUb_
    uint32_t maxUbLen = ub_size_ - RESERVED_LENGTH -
                        (NUM_TWO_FIVE_SIX + ONE_REPEAT_ELE + MEMORY_ALLOC_COEFFICIENT * ONE_REPEAT_ELE * sizeof(float));
    maxUbLen = maxUbLen / MULTI_ROW_NO_SMOOTH_SPLIT / ONE_REPEAT_ELE * ONE_REPEAT_ELE;
    maxUbLen = std::min(maxUbLen, static_cast<uint32_t>(MAX_UB_REPEAT_COUNT * ONE_REPEAT_ELE));
    maxHandleRowsPerUb_ = maxUbLen / N_;
    maxHandleRowsPerUb_ = std::min(maxHandleRowsPerUb_, static_cast<uint32_t>(M_));

    // 根据Vector一次计算的最小行数，算出Cube和Vector每次执行的行数，以及每个核执行次数
    loopM_ = (maxHandleRowsPerUb_ == 0) ? 0 : CeilDiv<uint32_t>(static_cast<uint32_t>(M_), maxHandleRowsPerUb_);
    uint32_t loopPerHeadCore = CeilDiv<uint32_t>(loopM_, aivCoreNum);
    uint32_t loopPerHeadCubeCore = CeilDiv<uint32_t>(loopM_, aicCoreNum);
    rowPerHeadCore_ = loopPerHeadCore * maxHandleRowsPerUb_;
    uint32_t usedCoreNum = CeilDiv<uint32_t>(loopM_, loopPerHeadCore);
    headCoreNum_ = usedCoreNum - 1;
    usedAicCoreNum_ = CeilDiv<uint32_t>(usedCoreNum, VEC_NUM_PER_CUBE);
    usedAivCoreNum_ = usedAicCoreNum_ * VEC_NUM_PER_CUBE;
    rowPerCubeHeadCore_ = rowPerHeadCore_ * VEC_NUM_PER_CUBE;
    rowPerCubeTailCore_ = M_ - (usedAicCoreNum_ - 1) * rowPerCubeHeadCore_;
    rowPerVectorTailCore_ = CeilDiv<uint32_t>(rowPerCubeTailCore_, VEC_NUM_PER_CUBE);
    rowPerVectorLastCore_ = rowPerCubeTailCore_ - rowPerVectorTailCore_;
    // 计算尾核尾块的行数，由于两个vector可能不一致，需要算出前一个vector核的实际偏移
    uint32_t tailMod = rowPerVectorTailCore_ % maxHandleRowsPerUb_;
    uint32_t lastMod = rowPerVectorLastCore_ % maxHandleRowsPerUb_;
    if (tailMod == 0 || lastMod == 0) {
        lastUbRows_ = maxHandleRowsPerUb_;
    } else {
        lastUbRows_ = tailMod;
    }
    // 计算steploop，当K比较小时，steploop主要受循环次数影响，K比较大，BASE_M和循环次数共同影响
    if (K_ <= STEP_LOOP_SMALL_K_THRESHOLD) {
        uint32_t groupSize = (loopPerHeadCubeCore <= STEP_LOOP_CUBE_CORE_THRESHOLD)
            ? STEP_LOOP_SMALL_GROUP_SIZE
            : STEP_LOOP_LARGE_GROUP_SIZE;
        stepLoop_ = std::max(CeilDiv<uint32_t>(loopPerHeadCubeCore, groupSize), 1U);
    } else {
        stepLoop_ = std::max(BASE_M / (numBlocks_ * maxHandleRowsPerUb_ * STEP_LOOP_UB_COEFF), 1U);
        if (stepLoop_ == 0) {
            OP_LOGE(tilingContext->GetNodeName(), "stepLoop_ cannot be zero.");
            return ge::GRAPH_FAILED;
        }
        if (loopPerHeadCore / stepLoop_ >= STEP_LOOP_MIN_ITERS_PER_CORE) {
            stepLoop_ = BASE_M / (numBlocks_ * maxHandleRowsPerUb_);
        }
    }

    return ge::GRAPH_SUCCESS;
}

void RotateQuantTilingClass::FillVecTilingData()
{
    tilingData_.headCoreNum = headCoreNum_;
    tilingData_.rowPerHeadCore = rowPerHeadCore_;
    tilingData_.rowPerVectorTailCore = rowPerVectorTailCore_;
    tilingData_.rowPerVectorLastCore = rowPerVectorLastCore_;
    tilingData_.rowPerCubeTailCore = rowPerCubeTailCore_;
    tilingData_.rowPerCubeHeadCore = rowPerCubeHeadCore_;
    tilingData_.multiRowNumHeadCore = maxHandleRowsPerUb_;
    tilingData_.ubSize = ub_size_;
    tilingData_.M = M_;
    tilingData_.N = N_;
    tilingData_.K = K_;
    tilingData_.loopM = loopM_;
    tilingData_.dstType = yDtype_;
    tilingData_.aicCoreNum = usedAicCoreNum_;
    tilingData_.aivCoreNum = usedAivCoreNum_;
    tilingData_.numBlocks = numBlocks_;
    tilingData_.stepLoop = stepLoop_;
    tilingData_.lastUbRows = lastUbRows_;
    // workspace大小：用于存储matmul的中间结果
    workspaceSize_ = static_cast<size_t>(M_) * static_cast<size_t>(N_) * sizeof(float);
}

ge::graphStatus RotateQuantTilingClass::DoMatmulTiling()
{
    matmul_tiling::MatmulApiTiling mmTiling;
    if (xDtype_ == ge::DataType::DT_BF16) {
        mmTiling.SetAType(
            matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        mmTiling.SetBType(
            matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        mmTiling.SetCType(
            matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    } else {
        mmTiling.SetAType(
            matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
        mmTiling.SetBType(
            matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
        mmTiling.SetCType(
            matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    }

    int32_t rowsPerCore = tilingData_.stepLoop * 2 * tilingData_.multiRowNumHeadCore;
    int32_t numBlocks = tilingData_.numBlocks;
    int32_t K = tilingData_.K;

    mmTiling.SetOrgShape(rowsPerCore * numBlocks, K, K);
    mmTiling.SetShape(rowsPerCore * numBlocks, K, K);

    if (mmTiling.GetTiling(tilingData_.matmulTiling) == -1) {
        OP_LOGE(tilingContext->GetNodeName(), "Matmul GetTiling failed.");
        return ge::GRAPH_FAILED;
    }

    auto compileInfoPtr = tilingContext->GetCompileInfo<RotateQuantCompileInfo>();
    tilingData_.matmulTiling.iterateOrder = 1;
    tilingData_.matmulTiling.usedCoreNum = compileInfoPtr->aicNum;
    tilingData_.matmulTiling.shareMode = 0;
    tilingData_.matmulTiling.dbL0C = 1;
    tilingData_.matmulTiling.dbL0A = 2;   // 2: 开启double buffer
    tilingData_.matmulTiling.dbL0B = 2;   // 2: 开启double buffer
    tilingData_.matmulTiling.baseM = BASE_M;
    tilingData_.matmulTiling.baseN = BASE_N;
    tilingData_.matmulTiling.baseK = BASE_K;
    tilingData_.matmulTiling.stepKa = 8;   // 8: L1中左矩阵单次搬运基于baseK的8倍数据
    tilingData_.matmulTiling.stepKb = 4;   // 4: L1中右矩阵单次搬运基于baseK的4倍数据
    tilingData_.matmulTiling.depthA1 = 16; // 16: stepKa的两倍，开启double buffer
    tilingData_.matmulTiling.depthB1 = 8;  // 8: stepKb的两倍，开启double buffer
    tilingData_.matmulTiling.stepM = 1;
    tilingData_.matmulTiling.stepN = 1;

    return ge::GRAPH_SUCCESS;
}

void RotateQuantTilingClass::PrintTilingData()
{
    OP_LOGD(tilingContext->GetNodeName(), "=== RotateQuant Tiling Data (1C2V Mode) ===");
    OP_LOGD(tilingContext->GetNodeName(), "M:                    [%d]", tilingData_.M);
    OP_LOGD(tilingContext->GetNodeName(), "N:                    [%d]", tilingData_.N);
    OP_LOGD(tilingContext->GetNodeName(), "K:                    [%d]", tilingData_.K);
    OP_LOGD(tilingContext->GetNodeName(), "loopM:                [%d]", tilingData_.loopM);
    OP_LOGD(tilingContext->GetNodeName(), "dstType:              [%ld]", tilingData_.dstType);
    OP_LOGD(tilingContext->GetNodeName(), "stepLoop:             [%ld]", tilingData_.stepLoop);
    OP_LOGD(tilingContext->GetNodeName(), "--- AIC Core Parameters ---");
    OP_LOGD(tilingContext->GetNodeName(), "aicCoreNum:           [%d]", tilingData_.aicCoreNum);
    OP_LOGD(tilingContext->GetNodeName(), "numBlocks:            [%d]", tilingData_.numBlocks);
    OP_LOGD(tilingContext->GetNodeName(), "rowPerCubeHeadCore:   [%u]", tilingData_.rowPerCubeHeadCore);
    OP_LOGD(tilingContext->GetNodeName(), "rowPerCubeTailCore:   [%u]", tilingData_.rowPerCubeTailCore);
    OP_LOGD(tilingContext->GetNodeName(), "--- AIV Core Parameters ---");
    OP_LOGD(tilingContext->GetNodeName(), "aivCoreNum:           [%d]", tilingData_.aivCoreNum);
    OP_LOGD(tilingContext->GetNodeName(), "headCoreNum:          [%u]", tilingData_.headCoreNum);
    OP_LOGD(tilingContext->GetNodeName(), "multiRowNumHeadCore:  [%u]", tilingData_.multiRowNumHeadCore);
    OP_LOGD(tilingContext->GetNodeName(), "rowPerHeadCore:       [%u]", tilingData_.rowPerHeadCore);
    OP_LOGD(tilingContext->GetNodeName(), "rowPerVectorTailCore: [%u]", tilingData_.rowPerVectorTailCore);
    OP_LOGD(tilingContext->GetNodeName(), "rowPerVectorLastCore: [%u]", tilingData_.rowPerVectorLastCore);
    OP_LOGD(tilingContext->GetNodeName(), "lastUbRows:           [%u]", tilingData_.lastUbRows);
    OP_LOGD(tilingContext->GetNodeName(), "ubSize:               [%u]", tilingData_.ubSize);
    OP_LOGD(tilingContext->GetNodeName(), "workspace:            [%zu]", workspaceSize_);
    OP_LOGD(tilingContext->GetNodeName(), "=== End Tiling Data ===");
}

ge::graphStatus RotateQuantTilingClass::RunTiling()
{
    if (ParseInputAndAttr() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CaclVecTilingData() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    FillVecTilingData();

    if (DoMatmulTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    PrintTilingData();

    auto rawTilingData = tilingContext->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, rawTilingData);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, rawTilingData->GetData());
    auto tilingDataSize = sizeof(RotateQuantOpt::RotateQuantTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < tilingDataSize,
                OP_LOGE(tilingContext->GetNodeName(), "raw tiling data capacity %zu is smaller than tiling data size %zu",
                        rawTilingData->GetCapacity(), tilingDataSize),
                return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
                           reinterpret_cast<void *>(&tilingData_), tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(tilingContext->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(tilingDataSize);

    // 使用AIC核数量作为blockDim，AIV核与AIC核共享tiling空间
    // 在1C2V模式下，AIC核和AIV核的coreIdx都是0-23
    auto compileInfoPtr = tilingContext->GetCompileInfo<RotateQuantCompileInfo>();
    uint32_t blockDim = compileInfoPtr->aicNum;
    tilingContext->SetBlockDim(blockDim);
    tilingContext->SetScheduleMode(1); // 使用1C2V混合调度模式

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

    OP_LOGI(
        context->GetNodeName(), "RotateQuant TilingPrepare: aicNum=%lu, aivNum=%lu, ubSize=%lu", compileInfoPtr->aicNum,
        compileInfoPtr->aivNum, compileInfoPtr->ubSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RotateQuant)
    .Tiling(TilingFuncRotateQuant)
    .TilingParse<RotateQuantCompileInfo>(TilingPrepareRotateQuant);

} // namespace optiling
