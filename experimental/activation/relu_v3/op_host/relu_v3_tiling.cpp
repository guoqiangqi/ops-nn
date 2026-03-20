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
 * \file relu_v3_tiling.cpp
 * \brief
 */

#include <algorithm>
#include <set>
#include "securec.h"
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "relu_v3/op_kernel/relu_v3_tiling_data.h"
#include "relu_v3/op_kernel/relu_v3_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MASK_ALIGN_ELEM = 256;
constexpr uint32_t BITS_PER_BYTE = 8;
constexpr uint32_t TMPBUF_FLOAT_BYTES = 4;
constexpr uint32_t TMPBUF_HALF_BYTES = 2;
constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

struct ReluV3CompileInfo {};

enum TmpBufMode : int64_t {
    TMPBUF_NONE = 0,
    TMPBUF_FLOAT_ONLY = 1,
    TMPBUF_FLOAT_AND_HALF = 2,
};

/**
 * @brief get coreNum and ubSize from platform
 * @param[in] context
 * @param[out] ubSize
 * @param[out] coreNum
 * @return ge::GRAPH_SUCCESS if successful, otherwise ge::GRAPH_FAILED
 */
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

/**
 * @brief get input info(totalLength and typeLength) from context
 * @param[in] context
 * @param[out] totalLength
 * @param[out] typeLength
 * @return ge::GRAPH_SUCCESS if successful, otherwise ge::GRAPH_FAILED
 */
static ge::graphStatus GetInputInfo(gert::TilingContext* context, int64_t& totalLength, uint32_t& typeLength, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    int64_t storageShapeSize = inputX->GetStorageShape().GetShapeSize();
    int64_t originShapeSize = inputX->GetOriginShape().GetShapeSize();
    int64_t tensorStorageShapeSize = -1;
    totalLength = storageShapeSize;

    // if totalLength is 0, try to get input tensor from context
    if (totalLength <= 0) {
        auto inputTensor = context->GetInputTensor(0);
        if (inputTensor != nullptr) {
            tensorStorageShapeSize = inputTensor->GetStorageShape().GetShapeSize();
            totalLength = tensorStorageShapeSize;
        }
    }

    // if still unresolved, use positive size from storage/origin shape
    if (totalLength <= 0) {
        totalLength = storageShapeSize > 0 ? storageShapeSize : originShapeSize;
    }

    // fail to get totalLength, return failed
    OP_CHECK_IF(totalLength < 0,
        OP_LOGE(context,
            "Failed to resolve input element count for dynamic shape. "
            "storageShapeSize=%ld, originShapeSize=%ld, tensorStorageShapeSize=%ld",
            storageShapeSize, originShapeSize, tensorStorageShapeSize),
        return ge::GRAPH_FAILED);

    // get input dtype 
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {
        ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT32, ge::DT_UINT8, ge::DT_BF16
    };
    // check if input dtype is supported
    OP_CHECK_IF(supportedDtype.count(dataType) == 0, OP_LOGE(context, "invalid dtype"), return ge::GRAPH_FAILED);

    // get input dtype length
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspace(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief tiling entry for ReluV3
 * @param[in] context
 * @return ge::GRAPH_SUCCESS if successful, otherwise ge::GRAPH_FAILED
 */
static ge::graphStatus ReluV3TilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    ReluV3TilingData* tiling = context->GetTilingData<ReluV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ReluV3TilingData), 0, sizeof(ReluV3TilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalLength = 0;
    uint32_t typeLength = 0;
    ge::DataType dataType = ge::DT_UNDEFINED;
    OP_CHECK_IF(GetInputInfo(context, totalLength, typeLength, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetInputInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(SetWorkspace(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SetWorkspace error"), return ge::GRAPH_FAILED);

    // Fast path: empty input
    if (totalLength == 0) {
        tiling->totalLength = 0;
        tiling->blockLen = MASK_ALIGN_ELEM;
        tiling->blockNum = 1;
        if (dataType == ge::DT_BF16 || dataType == ge::DT_INT32) {
            tiling->tmpBufMode = TMPBUF_FLOAT_ONLY;
        } else if (dataType == ge::DT_INT8 || dataType == ge::DT_UINT8) {
            tiling->tmpBufMode = TMPBUF_FLOAT_AND_HALF;
        } else {
            tiling->tmpBufMode = TMPBUF_NONE;
        }
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // UB usage per elements(double buffer):
    // x + y: BUFFER_NUM * 2 * typeLength bytes/elem
    // mask(bit-packed): BUFFER_NUM * (1/8) bytes/elem
    // tmpBuf(float): bf16/int8/uint8 path, 4 bytes/elem
    // tmpBuf(half): extra buffer for int8/uint8 bridge cast path, 2 bytes/elem
    uint64_t perElemBits = static_cast<uint64_t>(BUFFER_NUM) * 2U * static_cast<uint64_t>(typeLength) * static_cast<uint64_t>(BITS_PER_BYTE) +
                           static_cast<uint64_t>(BUFFER_NUM); // BUFFER_NUM * (1 bit/elem) from mask

    int64_t tmpBufMode = TMPBUF_NONE;
    if (dataType == ge::DT_BF16 || dataType == ge::DT_INT32) {
        tmpBufMode = TMPBUF_FLOAT_ONLY;
    } else if (dataType == ge::DT_INT8 || dataType == ge::DT_UINT8) {
        tmpBufMode = TMPBUF_FLOAT_AND_HALF;
    }
    if (tmpBufMode >= TMPBUF_FLOAT_ONLY) {
        perElemBits += static_cast<uint64_t>(TMPBUF_FLOAT_BYTES) * static_cast<uint64_t>(BITS_PER_BYTE);
    }
    if (tmpBufMode == TMPBUF_FLOAT_AND_HALF) {
        perElemBits += static_cast<uint64_t>(TMPBUF_HALF_BYTES) * static_cast<uint64_t>(BITS_PER_BYTE);
    }
    OP_CHECK_IF(perElemBits == 0, OP_LOGE(context, "invalid perElemBits"), return ge::GRAPH_FAILED);

    // blockLen : elements per block
    uint64_t blockLen = (ubSize * static_cast<uint64_t>(BITS_PER_BYTE)) / perElemBits;

    // Enforce mask DMA alignment requirement: blockLen must be a multiple of 256.
    blockLen = (blockLen / MASK_ALIGN_ELEM) * MASK_ALIGN_ELEM;
    if (blockLen == 0) {
        blockLen = MASK_ALIGN_ELEM;
    }
    // totalBlocks : the number of blocks
    uint64_t totalBlocks = (static_cast<uint64_t>(totalLength) + blockLen - 1U) / blockLen;
    uint64_t usedCores = std::min(static_cast<uint64_t>(coreNum), totalBlocks);
    if (usedCores == 0) {
        usedCores = 1;
    }

    uint64_t loopCount = totalBlocks / usedCores;
    uint64_t bigCoreCount = totalBlocks % usedCores;
    uint64_t tailElementCount = static_cast<uint64_t>(totalLength) % blockLen;
    if (tailElementCount == 0) {
        tailElementCount = blockLen;
    }

    tiling->totalLength = totalLength;
    tiling->blockLen = static_cast<int64_t>(blockLen);
    tiling->totalBlocks = static_cast<int64_t>(totalBlocks);
    tiling->blockNum = static_cast<int64_t>(usedCores);
    tiling->loopCount = static_cast<int64_t>(loopCount);
    tiling->bigCoreCount = static_cast<int64_t>(bigCoreCount);
    tiling->tailElementCount = static_cast<int64_t>(tailElementCount);
    tiling->tmpBufMode = tmpBufMode;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForReluV3([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(ReluV3).Tiling(ReluV3TilingFunc).TilingParse<ReluV3CompileInfo>(TilingParseForReluV3);

} // namespace optiling
