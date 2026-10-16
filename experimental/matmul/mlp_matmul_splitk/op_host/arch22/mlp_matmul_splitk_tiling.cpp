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
 * \file mlp_matmul_splitk_tiling.cpp
 * \brief MlpMatmulSplitk tiling 实现：fp32 按 K 轴切分累加矩阵乘（kernel 逻辑与源仓保持一致）
 */
#include "mlp_matmul_splitk_tiling.h"

#include "log/log.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace matmul_tiling;

namespace optiling {

// fp32 byte nums
constexpr uint32_t FP32_BYTE_NUMS = 4;
constexpr uint32_t FP32_ALIGN_SIZE = 8;

// tiling keys
constexpr uint64_t TILING_KEY_FP32_NN = 0;
constexpr uint64_t TILING_KEY_FP32_NT = 1;
constexpr uint64_t TILING_KEY_FP32_TN = 2;
constexpr uint64_t TILING_KEY_FP32_TT = 3;

// mm tiling setting
constexpr uint32_t BASE_BLOCK_M = 64;
constexpr uint32_t BASE_BLOCK_N = 64;
constexpr uint32_t BASE_BLOCK_K = 128;
constexpr uint32_t DEPTH_A1 = 8;
constexpr uint32_t DEPTH_B1 = 8;
constexpr uint32_t MIN_DEPTH = 2;
constexpr uint32_t DB_ON = 2;
constexpr int32_t SINGLE_M = 256;
constexpr int32_t SINGLE_N = 256;

static void PrintTilingData(optiling::TCubeTiling& cubeTiling)
{
    OP_LOGD("MatmulSplitK", " tiling.usedCoreNum %d", cubeTiling.get_usedCoreNum());
    OP_LOGD("MatmulSplitK", " tiling.M %d", cubeTiling.get_M());
    OP_LOGD("MatmulSplitK", " tiling.N %d", cubeTiling.get_N());
    OP_LOGD("MatmulSplitK", " tiling.Ka %d", cubeTiling.get_Ka());
    OP_LOGD("MatmulSplitK", " tiling.Kb %d", cubeTiling.get_Kb());
    OP_LOGD("MatmulSplitK", " tiling.singleCoreM %d", cubeTiling.get_singleCoreM());
    OP_LOGD("MatmulSplitK", " tiling.singleCoreN %d", cubeTiling.get_singleCoreN());
    OP_LOGD("MatmulSplitK", " tiling.singleCoreK %d", cubeTiling.get_singleCoreK());
    OP_LOGD("MatmulSplitK", " tiling.baseM %d", cubeTiling.get_baseM());
    OP_LOGD("MatmulSplitK", " tiling.baseN %d", cubeTiling.get_baseN());
    OP_LOGD("MatmulSplitK", " tiling.baseK %d", cubeTiling.get_baseK());
    OP_LOGD("MatmulSplitK", " tiling.depthA1 %d", cubeTiling.get_depthA1());
    OP_LOGD("MatmulSplitK", " tiling.depthB1 %d", cubeTiling.get_depthB1());
    OP_LOGD("MatmulSplitK", " tiling.stepM %d", cubeTiling.get_stepM());
    OP_LOGD("MatmulSplitK", " tiling.stepN %d", cubeTiling.get_stepN());
    OP_LOGD("MatmulSplitK", " tiling.stepka %d", cubeTiling.get_stepKa());
    OP_LOGD("MatmulSplitK", " tiling.stepkb %d", cubeTiling.get_stepKb());
    OP_LOGD("MatmulSplitK", " tiling.isBias %d", cubeTiling.get_isBias());
    OP_LOGD("MatmulSplitK", " tiling.transLength %d", cubeTiling.get_transLength());
    OP_LOGD("MatmulSplitK", " tiling.iterateOrder %s", ((cubeTiling.get_iterateOrder() == 1) ? "orderM" : "orderN"));
    OP_LOGD("MatmulSplitK", " tiling.usedL1Size %d", cubeTiling.get_shareL1Size());
    OP_LOGD("MatmulSplitK", " tiling.usedL0CSize %d", cubeTiling.get_shareL0CSize());
    OP_LOGD("MatmulSplitK", " tiling.get_dbL0C %d", cubeTiling.get_dbL0C()); // set_dbL0C(1)
    OP_LOGD("MatmulSplitK", " tiling.usedUBSize %d", cubeTiling.get_shareUbSize());
    OP_LOGD("MatmulSplitK", " tiling.batchM %d", cubeTiling.get_batchM());
    OP_LOGD("MatmulSplitK", " tiling.batchN %d", cubeTiling.get_batchN());
    OP_LOGD("MatmulSplitK", " tiling.singleBatchM %d", cubeTiling.get_singleBatchM());
    OP_LOGD("MatmulSplitK", " tiling.singleBatchN %d", cubeTiling.get_singleBatchN());
}

ge::graphStatus MatmulSplitkTilingFunc(gert::TilingContext* context)
{
    MlpMatmulSplitkTilingData tilingData;
    // tensor check
    auto inputTensor = context->GetInputDesc(0);
    auto weightTensor = context->GetInputDesc(1);
    OP_TILING_CHECK(inputTensor == nullptr || weightTensor == nullptr,
                    OP_LOGE(context->GetNodeName(), "the tensor is invalid"), return ge::GRAPH_FAILED);
    // get shape & check
    auto inputShape = context->GetInputShape(0);
    auto weightShape = context->GetInputShape(1);
    OP_TILING_CHECK(inputShape == nullptr || weightShape == nullptr,
                    OP_LOGE(context->GetNodeName(), "the input shape is invalid"), return ge::GRAPH_FAILED);
    uint64_t inputShapeDimNum = inputShape->GetStorageShape().GetDimNum();
    uint64_t weightShapeDimNum = weightShape->GetStorageShape().GetDimNum();
    OP_TILING_CHECK(inputShapeDimNum != 2, OP_LOGE(context->GetNodeName(), "dim of input is not 2"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(weightShapeDimNum != 2, OP_LOGE(context->GetNodeName(), "dim of weight is not 2"),
                    return ge::GRAPH_FAILED);
    // get attrs
    size_t index = 0;
    auto isTransA = *context->GetAttrs()->GetAttrPointer<bool>(index++);
    auto isTransB = *context->GetAttrs()->GetAttrPointer<bool>(index++);
    int inputAicoreNum = *context->GetAttrs()->GetAttrPointer<int>(index++);
    uint32_t M = isTransA ? inputShape->GetStorageShape().GetDim(1) : inputShape->GetStorageShape().GetDim(0);
    uint32_t K = isTransA ? inputShape->GetStorageShape().GetDim(0) : inputShape->GetStorageShape().GetDim(1);
    uint32_t N = isTransB ? weightShape->GetStorageShape().GetDim(0) : weightShape->GetStorageShape().GetDim(1);
    if (K % 1024) {
        OP_LOGE(context->GetNodeName(), "K size not satisfy times of 1024, which is %lu", K);
        return ge::GRAPH_FAILED;
    }

    // set core nums
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfoPtr == nullptr, OP_LOGE(context->GetNodeName(), "platformInfoPtr is null"),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAic();
    // handle aicore number
    int validAicNum = coreNum;
    if (inputAicoreNum > 0 && inputAicoreNum < coreNum) {
        validAicNum = inputAicoreNum;
    }
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0CSize;
    uint64_t l0ASize;
    uint64_t l0BSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0BSize);

    if (coreNum == 0 || ubSize == 0 || l1Size == 0 || l0CSize == 0 || l0ASize == 0 || l0BSize == 0) {
        OP_LOGE(context->GetNodeName(),
                "platform info is invalid, coreNum=%u, ubSize=%lu, l1Size=%lu, l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
                coreNum, ubSize, l1Size, l0CSize, l0ASize, l0BSize);
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(validAicNum); // 用满core，实际用对少提前退出

    // matmul tiling
    uint32_t blockM = MathCeil(M, static_cast<uint32_t>(validAicNum));
    blockM = AlignUp(blockM, FP32_ALIGN_SIZE);
    ge::DataType mmDType = inputTensor->GetDataType();
    matmul_tiling::MatmulApiTiling mm;
    matmul_tiling::DataType matmulDtype = static_cast<matmul_tiling::DataType>(mmDType);
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, isTransA);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, isTransB);
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype);
    mm.SetBias(false);
    mm.SetOrgShape(M, N, K);
    uint32_t baseM = BASE_BLOCK_M;
    uint32_t baseN = BASE_BLOCK_N;
    uint32_t baseK = BASE_BLOCK_K;
    mm.SetShape(baseM, baseN, baseK);

    // mm.SetFixSplit(baseM, baseN, baseK);
    mm.SetBufferSpace(l1Size, l0CSize, -1);
    if (mm.GetTiling(tilingData.cubeTilingData) == -1) {
        OP_LOGE(context->GetNodeName(), "matmul getTiling failed.");
        return ge::GRAPH_FAILED;
    }
    // set matmul tiling args
    uint32_t depthA1 = DEPTH_A1;
    uint32_t depthB1 = DEPTH_B1;
    while (depthA1 > MIN_DEPTH && depthB1 > MIN_DEPTH) {
        uint64_t depthASize = depthA1 * baseM * baseK * FP32_BYTE_NUMS;
        uint64_t depthBSize = depthB1 * baseN * baseK * FP32_BYTE_NUMS;
        if ((depthASize + depthBSize) <= l1Size) {
            break;
        }
        depthA1 -= MIN_DEPTH;
        depthB1 -= MIN_DEPTH;
    }
    uint32_t stepKa = depthA1 / DB_ON;
    uint32_t stepKb = depthB1 / DB_ON;
    tilingData.cubeTilingData.set_baseM(baseM);
    tilingData.cubeTilingData.set_baseN(baseN);
    tilingData.cubeTilingData.set_baseK(baseK);
    tilingData.cubeTilingData.set_depthA1(depthA1);
    tilingData.cubeTilingData.set_depthB1(depthB1);
    tilingData.cubeTilingData.set_stepKa(stepKa);
    tilingData.cubeTilingData.set_stepKb(stepKb);
    tilingData.cubeTilingData.set_dbL0C(1);

    // only tile M to blocks, do blcokM * N * 1024 once
    uint32_t usedCoreNums = std::min(MathCeil(M, blockM), static_cast<uint32_t>(validAicNum));
    tilingData.cubeTilingData.set_usedCoreNum(usedCoreNums);
    // 固定按照1024 切分K
    tilingData.set_blockM(blockM);
    tilingData.set_blockN(N);
    tilingData.set_blockK(1024);

    // set tiling key & workspace
    // only support transB now
    if (isTransA == false && isTransB == false) {
        context->SetTilingKey(TILING_KEY_FP32_NN);
    } else if (isTransA == false && isTransB == true) {
        context->SetTilingKey(TILING_KEY_FP32_NT);
    } else if (isTransA == true && isTransB == false) {
        context->SetTilingKey(TILING_KEY_FP32_TN);
    } else if (isTransA == true && isTransB == true) {
        context->SetTilingKey(TILING_KEY_FP32_TT);
    } else {
        OP_LOGE(context->GetNodeName(), "Transpose attrs not correct.");
    }
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    size_t userWorkspaceSize = 0;
    size_t systemWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;

    // PrintTilingData(tilingData.cubeTilingData);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlpMatmulSplitk).Tiling(MatmulSplitkTilingFunc);

} // namespace optiling
