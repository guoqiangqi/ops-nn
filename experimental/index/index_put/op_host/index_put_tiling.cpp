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
 * \file index_put_tiling.cpp
 * \brief IndexPut tiling (single operator, 910b / AIV)
 *
 * 说明：使用 op_kernel/index_put_tiling_data.h 中与 kernel 共享的手写 struct。
 * 
 */
#include <cstddef>
#include <cstdint>
#include "../op_kernel/index_put_tiling_data.h"
#include "../op_kernel/index_put_tiling_key.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
constexpr uint32_t HALF_ALIGNED = 16; // slice size align unit
constexpr uint32_t BLOCK_SIZE = 32;   // min indices per core (bottom limit)
constexpr uint32_t MAX_DIM = 8;
constexpr uint64_t MAX_INDEX_ELEMS = 60'000'000; // 单个 index Tensor 元素数上限(设计约束)
constexpr uint32_t TILE_LENGTH_LIMIT = 2048;     // UB per-tile 索引数上限

struct IndexPutCompileInfo {
    uint32_t coreNum = 0;
    int64_t ubSize = 0;
    size_t workspaceSize = 0;
};

static ge::graphStatus Tiling4IndexPut(gert::TilingContext *context) {
    OP_LOGD(context->GetNodeName(), "IndexPut tiling start.");
    auto compileInfo = reinterpret_cast<const IndexPutCompileInfo *>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    uint32_t coreNum = compileInfo->coreNum;
    OP_CHECK_IF((coreNum <= 0),
                OP_LOGE(context->GetNodeName(), "Invalid core num."),
                return ge::GRAPH_FAILED);

    // Parse inputs: x(0) shape, value(1) shape, indexed_sizes(2), indexed_strides(3),
    // indices(DYNAMIC, from index 4)
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto valueShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    auto valueShape = valueShapePtr->GetStorageShape();
    uint32_t inputDimNum = static_cast<uint32_t>(xShape.GetDimNum());
    OP_CHECK_IF((inputDimNum > MAX_DIM),
                OP_LOGE(context->GetNodeName(), "Input dim num exceeds MAX_DIM."),
                return ge::GRAPH_FAILED);
    uint64_t inputLength = 1;
    uint64_t outputLength = 1;
    for (uint32_t i = 0; i < inputDimNum; ++i) {
        inputLength *= xShape.GetDim(i);
    }
    for (size_t i = 0; i < valueShape.GetDimNum(); ++i) {
        outputLength *= valueShape.GetDim(i);
    }

    // 解析 DYNAMIC indices（输入序号从 4 开始）：统计索引张量个数 indexedDimNum
    const int64_t paramIndicesIdx = 4;
    uint32_t indexedDimNum = 0;
    for (size_t i = 0; i < MAX_DIM; ++i) {
        if (context->GetDynamicInputTensor(paramIndicesIdx, i) == nullptr) {
            break;
        }
        indexedDimNum++;
    }
    // indexSize = 第一个索引张量的元素数（索引点数 K）
    uint64_t indexSize = 1;
    if (indexedDimNum > 0) {
        auto curIndexShape = context->GetDynamicInputShape(paramIndicesIdx, 0);
        OP_CHECK_NULL_WITH_CONTEXT(context, curIndexShape);
        indexSize = curIndexShape->GetStorageShape().GetShapeSize();
        OP_CHECK_IF((indexSize > MAX_INDEX_ELEMS),
                    OP_LOGE(context->GetNodeName(), "Index tensor element count exceeds limit."),
                    return ge::GRAPH_FAILED);
    }
    // indexedSizesNum = indexed_sizes(输入 2) 的长度（host 构造的每维索引标记数组）
    auto indexedSizesShapePtr = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexedSizesShapePtr);
    auto indexedSizesShape = indexedSizesShapePtr->GetStorageShape();
    uint32_t indexedSizesNum = static_cast<uint32_t>(indexedSizesShape.GetDim(0));
    // sliceSize = value 布局 [K, sliceSize] 的尾轴长度
    uint64_t sliceSize = (indexSize > 0) ? (outputLength / indexSize) : 1;
    if (sliceSize == 0) {
        sliceSize = 1;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto accumulatePtr = attrs->GetAttrPointer<bool>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, accumulatePtr);
    bool accumulate = *accumulatePtr;

    IndexPutTilingData *tiling = context->GetTilingData<IndexPutTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    memset_s(tiling, sizeof(IndexPutTilingData), 0, sizeof(IndexPutTilingData));

    tiling->inputLength = inputLength;
    tiling->outputLength = outputLength;
    tiling->indexSize = indexSize;
    tiling->inputDimNum = inputDimNum;
    tiling->indexedDimNum = indexedDimNum;
    tiling->indexedSizesNum = indexedSizesNum;
    tiling->accumulateMode = accumulate ? 1 : 0;
    for (uint32_t i = 0; i < inputDimNum && i < MAX_DIM; ++i) {
        tiling->inputShape[i] = xShape.GetDim(i);
    }
    tiling->sliceSize = sliceSize;
    tiling->sliceSizeAligned = ((sliceSize + HALF_ALIGNED - 1) / HALF_ALIGNED) * HALF_ALIGNED;
    // 运行时 UB 容量下传 kernel
    tiling->ubSize = (compileInfo->ubSize > 0) ? static_cast<uint64_t>(compileInfo->ubSize) : 0;

    // Block-level tiling: 按索引点 K 均衡切分到多核（frontCore/tailCore），
    // kernel 侧为 DataCopyPad 向量写 + SetAtomicAdd 原子加，多核安全
    if (indexSize == 0) {
        tiling->coreNums = 1;
        tiling->frontCoreNums = 1;
        tiling->frontCoreIndicesNums = 0;
        tiling->tailCoreIndicesNums = 0;
    } else {
        uint32_t cores = (indexSize + BLOCK_SIZE - 1) / BLOCK_SIZE;
        cores = std::min(cores, coreNum);
        cores = std::max(cores, 1u);
        tiling->coreNums = cores;
        // 下取整 perCore: 保证 (cores-1)*perCore <= indexSize, tailCoreIndicesNums 恒 >= 0,
        // 避免 cores 被 coreNum 封顶时 (cores-1)*ceil(K/cores) > K 造成的 uint64 无符号下溢
        uint64_t perCore = indexSize / cores;
        tiling->frontCoreIndicesNums = perCore;
        tiling->tailCoreIndicesNums = indexSize - (cores - 1) * perCore;
        tiling->frontCoreNums = cores - 1;
    }

    // UB-level tiling
    uint64_t tileLength = std::min<uint64_t>(indexSize == 0 ? 1 : indexSize, TILE_LENGTH_LIMIT);
    tiling->tileLength = static_cast<uint32_t>(tileLength);
    tiling->tilingKey = 0; // dtype dispatch placeholder

    // workspace：系统 workspace（kernel 需 SetSysWorkspace/GetUserWorkspace）
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = compileInfo->workspaceSize;

    context->SetBlockDim(tiling->coreNums);
    OP_LOGD(context->GetNodeName(), "IndexPut tiling end.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4IndexPut(gert::TilingParseContext *context) {
    OP_LOGD(context->GetNodeName(), "IndexPut tiling prepare start.");
    auto compileInfo = context->GetCompiledInfo<IndexPutCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNum <= 0),
                OP_LOGE(context->GetNodeName(), "Failed to get core num."),
                return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF((ubSize == 0),
                OP_LOGE(context->GetNodeName(), "Failed to get UB size."),
                return ge::GRAPH_FAILED);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    compileInfo->workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGD(context->GetNodeName(), "IndexPut tiling prepare end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(IndexPut)
    .Tiling(Tiling4IndexPut)
    .TilingParse<IndexPutCompileInfo>(TilingPrepare4IndexPut);
} // namespace optiling
