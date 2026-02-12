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
 * \file softmax_grad_tiling.cpp
 * \brief SoftmaxGrad Tiling Strategy Implementation
 *
 * This file implements the tiling strategy for SoftmaxGrad operator,
 * which partitions the computation across multiple AI Cores and within each core.
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

// Constants
#define BLOCK_SIZE_32 32U
// Buffer counts for UB space calculation
// float32: 3 queues (double buffered) + 2 TBuf = 3*2 + 2 = 8 buffer units
// float16/bfloat16: 3 queues (double buffered, half size) + 4 TBuf (float32 size)
//                 = 3*2*0.5 + 4 = 3 + 4 = 7 effective buffer units at float32 size
constexpr uint64_t BUFFER_NUM_FLOAT32 = 8;   // float32: 2 inputs + 1 output + 2 tmp
constexpr uint64_t BUFFER_NUM_FLOAT16 = 10;  // float16/bfloat16: extra buffers for float32 conversion

struct SoftmaxGradCompileInfo {};

/**
 * @brief Tiling parse function (placeholder for future extensions)
 */
static ge::graphStatus TilingParseForSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Get platform information (UB size, core number)
 */
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetPlatformInfo() == nullptr,
                OP_LOGE(context, "context->GetPlatformInfo() is nullptr"),
                return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();

    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum <= 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize <= 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Calculate workspace size
 */
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    size_t usrSize = 0;  // User workspace size (currently not used)
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Get shape and compute tile parameters
 */
static ge::graphStatus GetShapeAndTileInfo(
    gert::TilingContext* context,
    uint64_t ubSize,
    uint64_t& totalElements,
    uint64_t& axisSize,
    uint64_t& typeLength,
    uint64_t& tileDataNum)
{
    OP_CHECK_IF(context == nullptr || context->GetInputShape(0) == nullptr,
                OP_LOGE(context, "context is nullptr"),
                return ge::GRAPH_FAILED);

    // Get total elements
    totalElements = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalElements == 0, OP_LOGE(context, "totalElements is 0"), return ge::GRAPH_FAILED);

    // Get axis size (Phase 1: axis=-1, so it's the last dimension)
    const auto* inputShape = context->GetInputShape(0);
    size_t ndim = inputShape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(ndim == 0, OP_LOGE(context, "ndim is 0"), return ge::GRAPH_FAILED);

    axisSize = inputShape->GetStorageShape().GetDim(ndim - 1);  // Last dimension
    OP_CHECK_IF(axisSize == 0, OP_LOGE(context, "axisSize is 0"), return ge::GRAPH_FAILED);

    // Get data type length
    uint32_t typeLengthU32 = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLengthU32);
    typeLength = static_cast<uint64_t>(typeLengthU32);
    OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return ge::GRAPH_FAILED);

    // Determine buffer number based on data type
    // For float16/bfloat16, computation is done in float32, so we need more buffer space
    uint64_t numBuffers;
    uint64_t effectiveTypeLength;  // For buffer calculation

    if (context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT) {
        numBuffers = BUFFER_NUM_FLOAT32;
        effectiveTypeLength = typeLength;  // 4 bytes
    } else {
        // float16 or bfloat16: temp buffers are in float32
        // Input/output queues are in fp16 (2 bytes) but temp buffers are in fp32 (4 bytes)
        // We use float32 size for conservative tileDataNum calculation
        numBuffers = BUFFER_NUM_FLOAT16;
        effectiveTypeLength = 4;  // Use float32 size for temp buffer calculation
    }

    // Calculate tile size based on effective type length
    // tileBlockNum = (ubSize / 32) / numBuffers
    // tileDataNum = (tileBlockNum * 32) / effectiveTypeLength
    uint64_t tileBlockNum = (ubSize / BLOCK_SIZE_32) / numBuffers;
    OP_CHECK_IF(tileBlockNum == 0, OP_LOGE(context, "tileBlockNum is 0"), return ge::GRAPH_FAILED);

    tileDataNum = (tileBlockNum * BLOCK_SIZE_32) / effectiveTypeLength;
    OP_CHECK_IF(tileDataNum == 0, OP_LOGE(context, "tileDataNum is 0"), return ge::GRAPH_FAILED);

    // CRITICAL FIX: Adjust tileDataNum to be a multiple of axisSize
    // This ensures each tile contains only complete rows, which is essential
    // for correct reduction along axis=-1
    if (tileDataNum >= axisSize) {
        tileDataNum = (tileDataNum / axisSize) * axisSize;
    } else {
        // If tileDataNum < axisSize, use axisSize as the minimum tile size
        tileDataNum = axisSize;
    }

    OP_CHECK_IF(tileDataNum == 0, OP_LOGE(context, "adjusted tileDataNum is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Calculate core distribution parameters
 */
static ge::graphStatus CalculateCoreDistribution(
    gert::TilingContext* context,
    uint64_t totalElements,
    uint64_t axisSize,
    int64_t coreNum,
    uint64_t tileDataNum,
    uint64_t& bigCoreNum,
    uint64_t& smallCoreDataNum,
    uint64_t& bigCoreDataNum,
    uint64_t& smallTileNum,
    uint64_t& bigTileNum,
    uint64_t& smallTailDataNum,
    uint64_t& bigTailDataNum)
{
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum <= 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(tileDataNum == 0, OP_LOGE(context, "tileDataNum is 0"), return ge::GRAPH_FAILED);

    // Calculate number of complete rows
    uint64_t totalRows = totalElements / axisSize;
    OP_CHECK_IF(totalRows == 0, OP_LOGE(context, "totalRows is 0"), return ge::GRAPH_FAILED);

    // Distribute rows across cores (each core gets complete rows)
    uint64_t rowsPerCore = totalRows / static_cast<uint64_t>(coreNum);
    uint64_t remainderRows = totalRows % static_cast<uint64_t>(coreNum);

    // Big cores (first remainderRows cores) get one extra row
    // Small cores get rowsPerCore rows
    bigCoreNum = remainderRows;  // Number of big cores
    uint64_t bigCoreRows = rowsPerCore + (remainderRows > 0 ? 1 : 0);
    uint64_t smallCoreRows = rowsPerCore;

    // Convert rows to elements
    bigCoreDataNum = bigCoreRows * axisSize;
    smallCoreDataNum = smallCoreRows * axisSize;

    // Calculate tile numbers for big cores
    if (bigCoreDataNum > 0) {
        bigTileNum = bigCoreDataNum / tileDataNum;
        bigTailDataNum = bigCoreDataNum % tileDataNum;
        // If tailDataNum is 0, it means data is evenly divided into tiles
        // No need to process an additional tail tile
    } else {
        bigTileNum = 0;
        bigTailDataNum = 0;
    }

    // Calculate tile numbers for small cores
    if (smallCoreDataNum > 0) {
        smallTileNum = smallCoreDataNum / tileDataNum;
        smallTailDataNum = smallCoreDataNum % tileDataNum;
        // If tailDataNum is 0, it means data is evenly divided into tiles
        // No need to process an additional tail tile
    } else {
        smallTileNum = 0;
        smallTailDataNum = 0;
    }

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Main tiling function
 */
static ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext* context)
{
    // Step 1: Get platform information
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);

    // Step 2: Get shape and tile parameters
    uint64_t totalElements, axisSize, typeLength, tileDataNum;
    ret = GetShapeAndTileInfo(context, ubSize, totalElements, axisSize, typeLength, tileDataNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAndTileInfo error"),
                return ge::GRAPH_FAILED);

    // Step 3: Get workspace size
    ret = GetWorkspaceSize(context);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // Step 4: Adjust core number and tile size if data is too small
    if (tileDataNum >= totalElements) {
        coreNum = 1;  // Single core is enough
        tileDataNum = totalElements;  // Process all data in one tile
        // Ensure tileDataNum is a multiple of axisSize (already guaranteed by GetShapeAndTileInfo)
        OP_LOGD(context->GetNodeName(),
                "Small data: totalElements=%lu, tileDataNum=%lu, coreNum=1",
                totalElements, tileDataNum);
    } else {
        // CRITICAL FIX: Limit core number to total rows
        // When totalRows < coreNum, some cores would have no data, causing ACL errors
        uint64_t totalRows = totalElements / axisSize;
        if (totalRows < static_cast<uint64_t>(coreNum)) {
            coreNum = static_cast<int64_t>(totalRows);
            OP_LOGD(context->GetNodeName(),
                    "Limited coreNum to totalRows: totalRows=%lu, coreNum=%ld",
                    totalRows, coreNum);
        }

        // CRITICAL FIX: Ensure each core's data is 32-byte aligned for DataCopy
        // Calculate bytes per row
        uint64_t rowBytes = axisSize * typeLength;

        // If rowBytes < 32, we need multiple rows to satisfy alignment
        if (rowBytes < BLOCK_SIZE_32) {
            // Calculate minimum rows needed for 32-byte alignment
            // minRowsForAlignment = 32 / gcd(32, rowBytes)
            uint64_t gcdVal = rowBytes;
            uint64_t tmp = BLOCK_SIZE_32;
            while (gcdVal != 0) {
                uint64_t r = tmp % gcdVal;
                tmp = gcdVal;
                gcdVal = r;
            }
            gcdVal = tmp;  // gcd(32, rowBytes)
            uint64_t minRowsForAlignment = BLOCK_SIZE_32 / gcdVal;

            // Adjust coreNum so that each core gets rows that are multiples of minRowsForAlignment
            // Find largest coreNum' <= coreNum such that:
            // 1. totalRows % coreNum' == 0 (no remainder, all cores get same rows)
            // 2. (totalRows / coreNum') % minRowsForAlignment == 0 (each core's rows satisfy alignment)
            // OR: coreNum' such that both big and small cores satisfy alignment

            // Simpler approach: find largest divisor of totalRows that is <= coreNum
            // and ensures rowsPerCore is a multiple of minRowsForAlignment
            int64_t newCoreNum = coreNum;
            bool found = false;

            for (int64_t k = coreNum; k >= 1; k--) {
                uint64_t rowsPerCore = totalRows / static_cast<uint64_t>(k);
                uint64_t remainderRows = totalRows % static_cast<uint64_t>(k);

                if (remainderRows == 0) {
                    // All cores get same number of rows
                    if (rowsPerCore % minRowsForAlignment == 0) {
                        newCoreNum = k;
                        found = true;
                        break;
                    }
                } else {
                    // Big cores get rowsPerCore+1, small cores get rowsPerCore
                    uint64_t bigRows = rowsPerCore + 1;
                    uint64_t smallRows = rowsPerCore;
                    if (bigRows % minRowsForAlignment == 0 && smallRows % minRowsForAlignment == 0) {
                        newCoreNum = k;
                        found = true;
                        break;
                    }
                }
            }

            if (found && newCoreNum != coreNum) {
                OP_LOGD(context->GetNodeName(),
                        "Adjusted coreNum for 32-byte alignment: %ld -> %ld (minRowsForAlignment=%lu)",
                        coreNum, newCoreNum, minRowsForAlignment);
                coreNum = newCoreNum;
            }
        }
    }

    // Step 5: Calculate core distribution
    uint64_t bigCoreNum;
    uint64_t smallCoreDataNum, bigCoreDataNum;
    uint64_t smallTileNum, bigTileNum;
    uint64_t smallTailDataNum, bigTailDataNum;

    ret = CalculateCoreDistribution(
        context, totalElements, axisSize, coreNum, tileDataNum,
        bigCoreNum, smallCoreDataNum, bigCoreDataNum,
        smallTileNum, bigTileNum,
        smallTailDataNum, bigTailDataNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CalculateCoreDistribution error"),
                return ge::GRAPH_FAILED);

    // Step 6: Fill tiling data structure
    SoftmaxGradTilingData* tiling = context->GetTilingData<SoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(memset_s(tiling, sizeof(SoftmaxGradTilingData), 0, sizeof(SoftmaxGradTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"),
                return ge::GRAPH_FAILED);

    tiling->totalElements = totalElements;
    tiling->tileDataNum = tileDataNum;
    tiling->bigCoreNum = bigCoreNum;
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->smallTileNum = smallTileNum;
    tiling->bigTileNum = bigTileNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->tailBlockNum = (smallTailDataNum > 0 || bigTailDataNum > 0) ? 1 : 0;
    tiling->axis = -1;  // Phase 1: only support axis=-1
    tiling->axisSize = axisSize;
    tiling->sumTmpBufferSize = 0;  // Not used anymore

    // Step 7: Set block dimension and tiling key
    context->SetBlockDim(coreNum);

    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(SOFTMAX_GRAD_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    OP_LOGD(context->GetNodeName(),
            "Tiling: totalElements=%lu, axisSize=%lu, coreNum=%ld, tileDataNum=%lu, "
            "bigCoreDataNum=%lu, smallCoreDataNum=%lu",
            totalElements, axisSize, coreNum, tileDataNum, bigCoreDataNum, smallCoreDataNum);

    return ge::GRAPH_SUCCESS;
}

// Register tiling function
IMPL_OP_OPTILING(SoftmaxGrad)
    .Tiling(SoftmaxGradTilingFunc)
    .TilingParse<SoftmaxGradCompileInfo>(TilingParseForSoftmaxGrad);

} // namespace optiling
