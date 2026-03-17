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
 * \file transpose_v2_tiling.cpp
 * \brief
 */

#include "chunk_cat_tiling.h"
// #include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <iostream>

namespace optiling {
const uint32_t UB_BLOCK_SIZE = 32;
const uint32_t ROW_LIMIT = 256;
const uint32_t COL_LIMIT = 160;
const uint32_t COL_LIMIT_CAST = 96;

static ge::graphStatus Tiling4ChunkCat(gert::TilingContext* context)
{
    // 获取硬件信息
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    // 获取属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    int64_t dim = static_cast<int64_t>(*dimPtr);
    const int64_t* numChunkPtr = attrs->GetAttrPointer<int64_t>(1);
    int64_t numChunk = static_cast<int64_t>(*numChunkPtr);

    // 获取数据类型
    auto inputDesc = context->GetDynamicInputDesc(0, 0);
    auto inputDataType = inputDesc->GetDataType();
    uint32_t srcDtypeSize = ge::GetSizeByDataType(inputDataType);
    auto outputDesc = context->GetOutputDesc(0);
    auto outputDataType = outputDesc->GetDataType();
    uint32_t dstDtypeSize = ge::GetSizeByDataType(outputDataType);
    uint32_t srcEleUbBlock = UB_BLOCK_SIZE / srcDtypeSize;
    // uint32_t dstEleUbBlock = UB_BLOCK_SIZE / dstDtypeSize;
    int64_t inUbSize = 0;
    int64_t outUbSize = 0;
    if (srcDtypeSize != dstDtypeSize) {
        inUbSize = 256 * 128 * 2;
        outUbSize = ubSize + 256 - inUbSize;
    } else {
        inUbSize = 256 * 192 * 2;
        outUbSize = ubSize + 256 - inUbSize;
    }

    // chunk pad
    auto computeNodeInfo = context->GetComputeNodeInfo();
    auto anchorInstanceInfo = computeNodeInfo->GetInputInstanceInfo(0);
    uint32_t inputNum = anchorInstanceInfo->GetInstanceNum();

    int64_t outputRow = 0;
    int64_t outputCol = 0;
    bool isAllAlign = true;
    for (uint32_t i = 0; i < inputNum; i++) {
        auto inputTensorShapePtr = context->GetDynamicInputShape(0, i);
        gert::Shape inputTensorShape = inputTensorShapePtr->GetStorageShape();

        int64_t chunkDimSize = inputTensorShape.GetDim(dim);
        int64_t chunkCol = (chunkDimSize + numChunk - 1) / numChunk;

        int64_t dim0Size = numChunk;
        int64_t dim1Size = chunkCol;
        int64_t inputTensorDimNum = inputTensorShape.GetDimNum();
        if (i == 2) {
            std::cout << "inputTensorDimNum: " << inputTensorDimNum << std::endl;
        }
        for (int64_t j = 0; j < dim; j++) {
            dim0Size *= inputTensorShape.GetDim(j);
        }
        for (int64_t j = dim + 1; j < inputTensorDimNum; j++) {
            dim1Size *= inputTensorShape.GetDim(j);
        }
        if (i == 0) {
            outputRow = dim0Size;
        } else if (outputRow != dim0Size) {
            std::cout << "op expects same sizes of 0,...,dim-1 dimensions for all tensors" << std::endl;
        }
        if (dim1Size % srcEleUbBlock != 0) {
            isAllAlign = false;
        }
        outputCol += dim1Size;
    }

    int64_t blockRowNum = 0;
    int64_t blockColNum = 0;
    int64_t blockRowFactor = 0;
    int64_t blockColFactor = 0;
    int64_t tailBlockRowFactor = 0;
    int64_t tailBlockColFactor = 0;
    int64_t ubColFactor = 0;
    int64_t ubRowFactor = 0;
    std::cout << "coreNum: " << coreNum << std::endl;

    if (isAllAlign) {
        // 分块
        int colLimit = (inUbSize / srcDtypeSize);
        
        int64_t ubColLoop = (outputCol + colLimit - 1) / colLimit ;
        ubColFactor = (outputCol + ubColLoop - 1) / ubColLoop;
        ubColFactor = (ubColFactor + srcEleUbBlock - 1) / srcEleUbBlock * srcEleUbBlock;
        // ubRowFactor = ubColLoop == 1 ? (inUbSize / srcDtypeSize) / ubColFactor : 1;
        int64_t rowLimit = ubColLoop == 1 ? colLimit / ubColFactor : 1;
        // rowLimit *= numChunk;
        int64_t ubRowLoop = (outputRow + rowLimit - 1) / rowLimit ;
        ubRowFactor = (outputRow + ubRowLoop - 1) / ubRowLoop;
    } else {
        // 分块
        int64_t ubRowLoop = (outputRow + ROW_LIMIT - 1) / ROW_LIMIT;
        ubRowFactor = (outputRow + ubRowLoop - 1) / ubRowLoop;
        int64_t colLimit = srcDtypeSize == dstDtypeSize ? COL_LIMIT : COL_LIMIT_CAST;
        int64_t ubColLoop = (outputCol + colLimit - 1) / colLimit;
        ubColFactor = (outputCol + ubColLoop - 1) / ubColLoop;
        ubColFactor = (ubColFactor + srcEleUbBlock - 1) / srcEleUbBlock * srcEleUbBlock;
    }

    // 分核
    // 行切
    blockRowFactor = (outputRow + coreNum - 1) / coreNum;
    blockRowFactor = (blockRowFactor + ubRowFactor - 1) / ubRowFactor * ubRowFactor;
    blockRowNum = (outputRow + blockRowFactor - 1) / blockRowFactor;
    tailBlockRowFactor = outputRow - blockRowFactor * (blockRowNum - 1);
    tailBlockRowFactor = tailBlockRowFactor == 0 ? blockRowFactor : tailBlockRowFactor;
    int64_t leftCoreNum = coreNum / blockRowNum;
    // 列切
    blockColFactor = (outputCol + leftCoreNum - 1) / leftCoreNum;
    blockColFactor = (blockColFactor + ubColFactor - 1) / ubColFactor * ubColFactor;
    blockColNum = (outputCol + blockColFactor - 1) / blockColFactor;
    tailBlockColFactor = outputCol - blockColFactor * (blockColNum - 1);
    tailBlockColFactor = tailBlockColFactor == 0 ? blockColFactor : tailBlockColFactor;
    coreNum = blockRowNum * blockColNum;

    std::cout << "blockRowNum: " << blockRowNum << std::endl;
    std::cout << "blockColNum: " << blockColNum << std::endl;

    

    std::cout << "dim: " << dim << std::endl;
    std::cout << "numChunk: " << numChunk << std::endl;
    std::cout << "outputRow: " << outputRow << std::endl;
    std::cout << "outputCol: " << outputCol << std::endl;
    std::cout << "blockRowFactor: " << blockRowFactor << std::endl;
    std::cout << "blockColFactor: " << blockColFactor << std::endl;
    std::cout << "tailBlockRowFactor: " << tailBlockRowFactor << std::endl;
    std::cout << "tailBlockColFactor: " << tailBlockColFactor << std::endl;
    std::cout << "ubRowFactor: " << ubRowFactor << std::endl;
    std::cout << "ubColFactor: " << ubColFactor << std::endl;
    std::cout << "inputNum: " << inputNum << std::endl;
    std::cout << "inUbSize: " << inUbSize << std::endl;
    std::cout << "outUbSize: " << outUbSize << std::endl;
    std::cout << "isAllAlign: " << isAllAlign << std::endl;

    ChunkCatTilingData tiling;
    tiling.set_dim(dim);
    tiling.set_numChunk(numChunk);
    tiling.set_outputRow(outputRow);
    tiling.set_outputCol(outputCol);
    tiling.set_blockRowFactor(blockRowFactor);
    tiling.set_blockColFactor(blockColFactor);
    tiling.set_tailBlockRowFactor(tailBlockRowFactor);
    tiling.set_tailBlockColFactor(tailBlockColFactor);
    tiling.set_ubRowFactor(ubRowFactor);
    tiling.set_ubColFactor(ubColFactor);
    tiling.set_inputNum(inputNum);
    tiling.set_inUbSize(inUbSize);
    tiling.set_outUbSize(outUbSize);
    tiling.set_blockRowNum(blockRowNum);
    tiling.set_blockColNum(blockColNum);
    tiling.set_isAllAlign(isAllAlign);

    size_t* workspaceSize = context->GetWorkspaceSizes(1);
    *workspaceSize = sysWorkspaceSize;
    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ChunkCat(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4ChunkCat tiling end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkCat)
    .Tiling(Tiling4ChunkCat)
    .TilingParse<Tiling4ChunkCatCompileInfo>(TilingPrepare4ChunkCat);
} // namespace optiling
