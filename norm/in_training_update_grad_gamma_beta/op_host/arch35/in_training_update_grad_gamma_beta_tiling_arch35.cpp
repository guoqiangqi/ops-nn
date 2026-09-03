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
 * \file in_training_update_grad_gamma_beta_tiling_arch35.cpp
 * \brief Deterministic axis-zero reduction tiling for Ascend950.
 */

#include <algorithm>
#include <limits>
#include <string>
#include <graph/utils/type_utils.h>
#include "in_training_update_grad_gamma_beta_tiling_arch35.h"
#include "norm/in_training_update_grad_gamma_beta/op_kernel/arch35/in_training_update_grad_gamma_beta_tiling_data.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;
using namespace Ops::Base;

namespace {
constexpr size_t INPUT_RES_GAMMA_INDEX = 0;
constexpr size_t INPUT_RES_BETA_INDEX = 1;
constexpr size_t OUTPUT_PD_GAMMA_INDEX = 0;
constexpr size_t OUTPUT_PD_BETA_INDEX = 1;
constexpr size_t PUBLIC_DIM_NUM = 4;
constexpr size_t INTERNAL_DIM_NUM = 6;
constexpr size_t REDUCE_AXIS = 0;
constexpr uint64_t FP32_BYTES = sizeof(float);
constexpr uint64_t ACCUMULATOR_BUFFER_COUNT = 4; // two accumulators and two Neumaier compensations
constexpr uint64_t RESERVED_UB_BYTES = 4096;
constexpr uint64_t TILING_KEY_DETERMINISTIC_REDUCE = 0UL;
constexpr uint64_t DATA_COPY_MAX_BYTES = 2097151UL;
constexpr uint64_t DATA_COPY_MAX_BLOCK_COUNT = 4095UL;
constexpr uint64_t DATA_COPY_MAX_SRC_STRIDE_BYTES = (1UL << 40U) - 1UL;
constexpr uint64_t MAX_VECTOR_LOOPS = std::numeric_limits<uint16_t>::max();

bool SafeMultiply(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (rhs != 0 && lhs > std::numeric_limits<uint64_t>::max() / rhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

uint64_t CeilDiv(uint64_t value, uint64_t factor)
{
    return value / factor + static_cast<uint64_t>(value % factor != 0);
}

ge::Format GetPrimaryStorageFormat(const gert::CompileTimeTensorDesc* desc)
{
    return static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetFormat().GetStorageFormat()));
}

bool IsSupportedFormat(ge::Format format)
{
    return format == ge::FORMAT_NCHW || format == ge::FORMAT_NHWC || format == ge::FORMAT_NDC1HWC0;
}

size_t GetExpectedRank(ge::Format format) { return format == ge::FORMAT_NDC1HWC0 ? INTERNAL_DIM_NUM : PUBLIC_DIM_NUM; }

ge::graphStatus CheckTensorDesc(const gert::TilingContext* context, const gert::CompileTimeTensorDesc* desc,
                                const char* tensorName)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_IF(
        desc->GetDataType() != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), tensorName, ToString(desc->GetDataType()).c_str(), "FLOAT"),
        return ge::GRAPH_FAILED);
    const ge::Format format = GetPrimaryStorageFormat(desc);
    OP_CHECK_IF(!IsSupportedFormat(format),
                OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), tensorName, ToString(format).c_str(),
                                           "NCHW, NHWC or NDC1HWC0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckShape(const gert::TilingContext* context, const gert::Shape& shape, size_t expectedRank,
                           const char* tensorName)
{
    OP_CHECK_IF(shape.GetDimNum() != expectedRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), tensorName,
                                                         std::to_string(shape.GetDimNum()).c_str(),
                                                         "The storage rank does not match the tensor format"),
                return ge::GRAPH_FAILED);
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        OP_CHECK_IF(shape.GetDim(index) <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), tensorName, ToString(shape).c_str(),
                                                          "Every runtime dimension must be greater than zero"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling4INTrainingUpdateGradGammaBeta(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::CompileTimeTensorDesc* resGammaDesc = context->GetInputDesc(INPUT_RES_GAMMA_INDEX);
    const gert::CompileTimeTensorDesc* resBetaDesc = context->GetInputDesc(INPUT_RES_BETA_INDEX);
    const gert::CompileTimeTensorDesc* pdGammaDesc = context->GetOutputDesc(OUTPUT_PD_GAMMA_INDEX);
    const gert::CompileTimeTensorDesc* pdBetaDesc = context->GetOutputDesc(OUTPUT_PD_BETA_INDEX);
    if (CheckTensorDesc(context, resGammaDesc, "res_gamma") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckTensorDesc(context, resBetaDesc, "res_beta") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckTensorDesc(context, pdGammaDesc, "pd_gamma") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckTensorDesc(context, pdBetaDesc, "pd_beta") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const ge::Format format = GetPrimaryStorageFormat(resGammaDesc);
    OP_CHECK_IF(GetPrimaryStorageFormat(resBetaDesc) != format || GetPrimaryStorageFormat(pdGammaDesc) != format ||
                    GetPrimaryStorageFormat(pdBetaDesc) != format,
                OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "all inputs and outputs", "different formats",
                                           "The four tensor formats must be identical"),
                return ge::GRAPH_FAILED);
    const size_t expectedRank = GetExpectedRank(format);

    const gert::StorageShape* resGammaStorageShape = context->GetInputShape(INPUT_RES_GAMMA_INDEX);
    const gert::StorageShape* resBetaStorageShape = context->GetInputShape(INPUT_RES_BETA_INDEX);
    const gert::StorageShape* pdGammaStorageShape = context->GetOutputShape(OUTPUT_PD_GAMMA_INDEX);
    const gert::StorageShape* pdBetaStorageShape = context->GetOutputShape(OUTPUT_PD_BETA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, resGammaStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, resBetaStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdGammaStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdBetaStorageShape);

    const gert::Shape& resGammaShape = resGammaStorageShape->GetStorageShape();
    const gert::Shape& resBetaShape = resBetaStorageShape->GetStorageShape();
    const gert::Shape& pdGammaShape = pdGammaStorageShape->GetStorageShape();
    const gert::Shape& pdBetaShape = pdBetaStorageShape->GetStorageShape();
    if (CheckShape(context, resGammaShape, expectedRank, "res_gamma") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckShape(context, resBetaShape, expectedRank, "res_beta") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckShape(context, pdGammaShape, expectedRank, "pd_gamma") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckShape(context, pdBetaShape, expectedRank, "pd_beta") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(
        resGammaShape != resBetaShape,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "res_gamma and res_beta",
                                               (ToString(resGammaShape) + " and " + ToString(resBetaShape)).c_str(),
                                               "The two input storage shapes must be identical"),
        return ge::GRAPH_FAILED);

    gert::Shape expectedOutputShape = resGammaShape;
    expectedOutputShape.SetDim(REDUCE_AXIS, 1);
    OP_CHECK_IF(pdGammaShape != expectedOutputShape || pdBetaShape != expectedOutputShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "pd_gamma and pd_beta",
                    (ToString(pdGammaShape) + " and " + ToString(pdBetaShape)).c_str(),
                    ("Both output storage shapes must be " + ToString(expectedOutputShape)).c_str()),
                return ge::GRAPH_FAILED);

    uint64_t outputElements = 1;
    for (size_t index = REDUCE_AXIS + 1; index < resGammaShape.GetDimNum(); ++index) {
        uint64_t multiplied = 0;
        OP_CHECK_IF(
            !SafeMultiply(outputElements, static_cast<uint64_t>(resGammaShape.GetDim(index)), multiplied),
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "res_gamma", ToString(resGammaShape).c_str(),
                                                  "The output element count overflows uint64"),
            return ge::GRAPH_FAILED);
        outputElements = multiplied;
    }
    const uint64_t reduceCount = static_cast<uint64_t>(resGammaShape.GetDim(REDUCE_AXIS));
    uint64_t inputElements = 0;
    OP_CHECK_IF(
        !SafeMultiply(reduceCount, outputElements, inputElements),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "res_gamma", ToString(resGammaShape).c_str(),
                                              "The input element count overflows uint64"),
        return ge::GRAPH_FAILED);
    uint64_t inputBytes = 0;
    uint64_t outputBytes = 0;
    OP_CHECK_IF(
        !SafeMultiply(inputElements, FP32_BYTES, inputBytes) ||
            !SafeMultiply(outputElements, FP32_BYTES, outputBytes) ||
            inputBytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
            outputBytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "res_gamma", ToString(resGammaShape).c_str(),
                                              "The input or output byte size exceeds int64 range"),
        return ge::GRAPH_FAILED);

    const auto* compileInfo = context->GetCompileInfo<INTrainingUpdateGradGammaBetaCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    const std::string platformValues = std::to_string(compileInfo->coreNum) + ", " +
                                       std::to_string(compileInfo->ubSize) + ", " +
                                       std::to_string(compileInfo->vectorLength) + ", " +
                                       std::to_string(compileInfo->ubBlockSize);
    OP_CHECK_IF(
        compileInfo->coreNum == 0 || compileInfo->ubSize <= RESERVED_UB_BYTES ||
            compileInfo->coreNum > std::numeric_limits<uint32_t>::max() || compileInfo->vectorLength < FP32_BYTES ||
            compileInfo->ubBlockSize < FP32_BYTES || compileInfo->vectorLength % FP32_BYTES != 0 ||
            compileInfo->ubBlockSize % FP32_BYTES != 0 || compileInfo->vectorLength % compileInfo->ubBlockSize != 0 ||
            compileInfo->vectorLength > DATA_COPY_MAX_BYTES,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "coreNum, ubSize, vectorLength, ubBlockSize",
                                              platformValues.c_str(),
                                              "Platform resources must be valid and aligned for an FP32 UB reduction"),
        return ge::GRAPH_FAILED);

    const uint64_t vectorElements = compileInfo->vectorLength / FP32_BYTES;
    const uint64_t blockElements = compileInfo->ubBlockSize / FP32_BYTES;
    const uint64_t outputBlocks = CeilDiv(outputElements, blockElements);
    const uint64_t usedCoreNum = std::min(outputBlocks, compileInfo->coreNum);
    const uint64_t baseBlocksPerCore = outputBlocks / usedCoreNum;
    const uint64_t extraBlockCoreCount = outputBlocks % usedCoreNum;
    const uint64_t maxBlocksPerCore = baseBlocksPerCore + static_cast<uint64_t>(extraBlockCoreCount != 0);
    uint64_t maxCoreElements = 0;
    OP_CHECK_IF(!SafeMultiply(maxBlocksPerCore, blockElements, maxCoreElements),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "maxCoreElements", "overflow",
                                                      "The aligned per-core ownership must fit uint64"),
                return ge::GRAPH_FAILED);

    const uint64_t usableUbElements = (compileInfo->ubSize - RESERVED_UB_BYTES) / FP32_BYTES;
    // LoadAlign reads one complete vector even when the arithmetic mask selects only tail lanes. Reserve the
    // worst-case vector alignment slack for every accumulator and one final input-row load before sizing the tile.
    const uint64_t maxAlignmentSlackElements = vectorElements - blockElements;
    const uint64_t alignmentSlackBufferCount = ACCUMULATOR_BUFFER_COUNT + 1UL;
    uint64_t totalAlignmentSlackElements = 0;
    OP_CHECK_IF(
        !SafeMultiply(alignmentSlackBufferCount, maxAlignmentSlackElements, totalAlignmentSlackElements) ||
            usableUbElements <= totalAlignmentSlackElements,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "UB vector alignment slack",
                                              std::to_string(totalAlignmentSlackElements).c_str(),
                                              "The UB must hold vector-safe accumulator and input-tail padding"),
        return ge::GRAPH_FAILED);
    uint64_t maxTileElements = (usableUbElements - totalAlignmentSlackElements) / (ACCUMULATOR_BUFFER_COUNT + 1UL);
    maxTileElements = std::min(maxTileElements, DATA_COPY_MAX_BYTES / FP32_BYTES);
    maxTileElements = std::min(maxTileElements, vectorElements * MAX_VECTOR_LOOPS);
    maxTileElements = maxTileElements / blockElements * blockElements;
    OP_CHECK_IF(maxTileElements == 0 || maxTileElements > std::numeric_limits<uint32_t>::max(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "maxTileElements",
                                                      std::to_string(maxTileElements).c_str(),
                                                      "The UB tile size must fit uint32 and contain one data block"),
                return ge::GRAPH_FAILED);
    const uint64_t tileElements = std::min(maxCoreElements, maxTileElements);
    const uint64_t accumulatorStrideElements = CeilDiv(tileElements, vectorElements) * vectorElements;
    const uint64_t accumulatorElements = ACCUMULATOR_BUFFER_COUNT * accumulatorStrideElements;
    const uint64_t inputTailSlackElements = vectorElements - blockElements;
    OP_CHECK_IF(accumulatorElements + inputTailSlackElements >= usableUbElements,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "UB vector-safe buffers", "insufficient",
                                                      "The aligned accumulators and input tail slack must fit in UB"),
                return ge::GRAPH_FAILED);
    const uint64_t inputCapacityElements = usableUbElements - accumulatorElements - inputTailSlackElements;
    const uint64_t tileBytes = tileElements * FP32_BYTES;
    const uint64_t inputTailSlackBytes = inputTailSlackElements * FP32_BYTES;
    uint64_t reduceRowsPerTile = std::min(reduceCount, DATA_COPY_MAX_BLOCK_COUNT);
    reduceRowsPerTile = std::min(reduceRowsPerTile, inputCapacityElements / tileElements);
    reduceRowsPerTile = std::min(
        reduceRowsPerTile,
        (static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - inputTailSlackBytes) / tileBytes);
    if (outputBytes > DATA_COPY_MAX_SRC_STRIDE_BYTES) {
        reduceRowsPerTile = 1;
    }
    OP_CHECK_IF(reduceRowsPerTile == 0 || blockElements > std::numeric_limits<uint32_t>::max() ||
                    extraBlockCoreCount > std::numeric_limits<uint32_t>::max(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "tiling resource values", "overflow",
                                                      "The kernel tiling fields and UB input batch must be valid"),
                return ge::GRAPH_FAILED);

    INTrainingUpdateGradGammaBetaTilingData tilingData{};
    tilingData.reduceCount = reduceCount;
    tilingData.outputElements = outputElements;
    tilingData.baseBlocksPerCore = baseBlocksPerCore;
    tilingData.tileElements = static_cast<uint32_t>(tileElements);
    tilingData.reduceRowsPerTile = static_cast<uint32_t>(reduceRowsPerTile);
    tilingData.extraBlockCoreCount = static_cast<uint32_t>(extraBlockCoreCount);
    tilingData.blockElements = static_cast<uint32_t>(blockElements);
    tilingData.usedCoreNum = static_cast<uint32_t>(usedCoreNum);

    OP_CHECK_IF(context->SetBlockDim(static_cast<uint32_t>(usedCoreNum)) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Failed to set block dimension"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetTilingKey(TILING_KEY_DETERMINISTIC_REDUCE) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Failed to set tiling key"), return ge::GRAPH_FAILED);
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = compileInfo->systemWorkspaceSize;

    auto* rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(sizeof(tilingData) > rawTilingData->GetCapacity(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "rawTilingData capacity",
                                                      std::to_string(rawTilingData->GetCapacity()).c_str(),
                                                      "The capacity must hold the complete tiling data structure"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData, sizeof(tilingData)) != 0,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Failed to serialize tiling data"),
                return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tilingData));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4INTrainingUpdateGradGammaBeta(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* compileInfo = context->GetCompiledInfo<INTrainingUpdateGradGammaBetaCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    const platform_ascendc::PlatformAscendC platform(platformInfo);

    compileInfo->coreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    compileInfo->vectorLength = Ops::Base::GetVRegSize(context);
    compileInfo->ubBlockSize = Ops::Base::GetUbBlockSize(context);
    compileInfo->systemWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    OP_CHECK_IF(compileInfo->coreNum == 0 || compileInfo->ubSize == 0 || compileInfo->vectorLength == 0 ||
                    compileInfo->ubBlockSize == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "Ascend950 platform information",
                                                      "zero-valued resource", "All queried resources must be nonzero"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(INTrainingUpdateGradGammaBeta)
    .Tiling(Tiling4INTrainingUpdateGradGammaBeta)
    .TilingParse<INTrainingUpdateGradGammaBetaCompileInfo>(TilingPrepare4INTrainingUpdateGradGammaBeta);
} // namespace optiling
