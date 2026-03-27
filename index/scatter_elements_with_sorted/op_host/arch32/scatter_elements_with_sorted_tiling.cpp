/**
 * \file scatter_elements_with_sorted_tiling.cpp
 * \brief ScatterElementsWithSorted tiling implementation (arch32)
 *
 * Core algorithm:
 * 1. Decompose multi-dim scatter into (outerSize x innerSize) independent 1D scatters
 * 2. Multi-core split along outerSize dimension
 * 3. UB split determines how many inner elements can be processed at once
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch32/scatter_elements_with_sorted_tiling_data.h"
#include "../../op_kernel/arch32/scatter_elements_with_sorted_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;

// Get platform information: UB size and core count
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

// Get byte size for a given data type
static int64_t GetTypeSizeFromDtype(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:   return 4;
        case ge::DT_FLOAT16: return 2;
        case ge::DT_BF16:    return 2;
        case ge::DT_INT64:   return 8;
        case ge::DT_INT32:   return 4;
        case ge::DT_INT16:   return 2;
        case ge::DT_INT8:    return 1;
        case ge::DT_UINT8:   return 1;
        default:             return 4;
    }
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ScatterElementsWithSortedTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Get workspace size
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 3. Get input shape info
    auto dataShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataShapePtr);
    auto dataShape = dataShapePtr->GetStorageShape();

    auto indicesShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShapePtr);
    auto indicesShape = indicesShapePtr->GetStorageShape();

    int64_t rank = dataShape.GetDimNum();

    // 4. Get axis attribute (first attr)
    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);
    auto axisPtr = attrsPtr->GetInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, axisPtr);
    int64_t axis = *axisPtr;
    if (axis < 0) {
        axis += rank;
    }

    // 5. Get reduction attribute (second attr)
    auto reductionPtr = attrsPtr->GetInt(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, reductionPtr);
    int64_t reduction = *reductionPtr;

    // 6. Compute dimension decomposition
    int64_t outerSize = 1;
    int64_t innerSize = 1;
    for (int64_t i = 0; i < axis; i++) {
        outerSize *= dataShape.GetDim(i);
    }
    int64_t axisDataSize = dataShape.GetDim(axis);
    int64_t axisIdxSize = indicesShape.GetDim(axis);
    for (int64_t i = axis + 1; i < rank; i++) {
        innerSize *= dataShape.GetDim(i);
    }

    // 6.1 Get data type info (needed by empty tensor guard and later)
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    int64_t dataTypeSize = GetTypeSizeFromDtype(dataType);

    auto indicesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    ge::DataType indicesType = indicesDesc->GetDataType();
    int64_t indicesTypeSize = GetTypeSizeFromDtype(indicesType);

    // 6.2 Empty tensor guard: if any dimension is 0, output = empty, no work needed
    if (outerSize == 0 || axisDataSize == 0 || innerSize == 0) {
        auto tiling = context->GetTilingData<ScatterElementsWithSortedTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(
            memset_s(tiling, sizeof(ScatterElementsWithSortedTilingData), 0,
                     sizeof(ScatterElementsWithSortedTilingData)) != EOK,
            OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
        context->SetBlockDim(1);
        if (dataType == ge::DT_FLOAT) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_FLOAT));
        } else if (dataType == ge::DT_FLOAT16) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_HALF));
        } else if (dataType == ge::DT_INT32) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT32));
        } else if (dataType == ge::DT_INT64) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT64));
        } else if (dataType == ge::DT_BF16) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_BFLOAT16));
        } else if (dataType == ge::DT_INT16) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT16));
        } else if (dataType == ge::DT_INT8) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT8));
        } else if (dataType == ge::DT_UINT8) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_UINT8));
        } else {
            OP_LOGE(context, "unsupported data type");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // 7. (dataType/indicesType already obtained above)

    // 8. UB split: determine inner tile size and check for UB overflow
    // For simple path (innerSize==1), UB needs:
    //   dataIn:    align32(axisDataSize * dataTypeSize) x 2 (double buffer)
    //   dataOut:   align32(axisDataSize * dataTypeSize) x 2 (double buffer)
    //   indices:   align32(axisIdxSize * indicesTypeSize)
    //   updates:   align32(axisIdxSize * dataTypeSize)
    //   + 32 (temp buffer)
    // For strided path (innerSize>1), multiply axis sizes by innerSize.
    //
    // When total UB exceeds capacity, we batch indices/updates:
    //   - data must stay fully in UB (scatter writes to random positions)
    //   - indices and updates are processed in batches of idxBatchSize

    auto Align32 = [](int64_t bytes) -> int64_t {
        return (bytes + 31) / 32 * 32;
    };

    int64_t effectiveInner = (innerSize == 1) ? 1 : innerSize;
    int64_t dataBytes = Align32(axisDataSize * effectiveInner * dataTypeSize);
    int64_t idxBytes = Align32(axisIdxSize * effectiveInner * indicesTypeSize);
    int64_t updBytes = Align32(axisIdxSize * effectiveInner * dataTypeSize);
    // TPipe reserves internal management overhead per queue (headers, alignment, etc.).
    // With 4 queues (2 depth-2 + 2 depth-1), empirically ~1.5KB overhead is needed.
    // Use 2KB headroom for safety.
    constexpr int64_t PIPE_HEADROOM = 2048;
    // dataIn(depth=2) + dataOut(depth=2) + idx + upd + temp + pipe overhead
    int64_t totalUB = 4 * dataBytes + idxBytes + updBytes + 32 + PIPE_HEADROOM;

    int64_t idxBatchSize = 0;  // 0 means no batching
    int64_t dataSegSize = 0;   // 0 means no data segmentation
    int64_t ubSizeInt = static_cast<int64_t>(ubSize);

    if (totalUB > ubSizeInt) {
        // UB overflow detected. Check if data alone fits (with double buffering).
        int64_t reservedForData = 4 * dataBytes + 32;  // dataIn(x2) + dataOut(x2) + temp

        if (reservedForData <= ubSizeInt - PIPE_HEADROOM) {
            // Mode 1: Data fits, batch indices/updates
            int64_t availableForIdx = ubSizeInt - PIPE_HEADROOM - reservedForData;
            int64_t perIdxBytes = effectiveInner * (indicesTypeSize + dataTypeSize);
            idxBatchSize = (availableForIdx - 64) / perIdxBytes;
            if (idxBatchSize < 1) idxBatchSize = 1;
            if (idxBatchSize >= axisIdxSize) idxBatchSize = 0;
        } else {
            // Mode 2: Data doesn't fit even with double buffering.
            // Kernel always allocates depth=2 for both dataInQueue_ and dataOutQueue_,
            // so total data UB = 4 * Align32(dataSegSize * effectiveInner * dataTypeSize).
            // UB layout:
            //   dataInQueue_(depth=2):  2 * align32(dataSegSize * effectiveInner * dataTypeSize)
            //   dataOutQueue_(depth=2): 2 * align32(dataSegSize * effectiveInner * dataTypeSize)
            //   indicesInQueue_(depth=1): align32(idxBatch * effectiveInner * indicesTypeSize)
            //   updatesInQueue_(depth=1): align32(idxBatch * effectiveInner * dataTypeSize)
            //   + 32 (temp)
            //
            // Compute dataSegSize first, then verify total fits in UB.
            // Start with a conservative estimate, then binary search for max dataSegSize.
            int64_t elemBytes = effectiveInner * dataTypeSize;
            // Each data element costs 4 * ceil((dataSegSize * elemBytes)/32)*32 in UB
            // Need at least 1 idxBatch element: align32(1*effectiveInner*indicesTypeSize)
            //                                 + align32(1*effectiveInner*dataTypeSize) + 32
            int64_t minIdxUB = Align32(effectiveInner * indicesTypeSize)
                             + Align32(effectiveInner * dataTypeSize) + 32;
            int64_t safeUbSize = ubSizeInt - PIPE_HEADROOM;
            int64_t availForData = safeUbSize - minIdxUB;
            if (availForData < 4 * Align32(elemBytes)) {
                // Even 1 element of data won't fit with minimum idx; force minimum
                dataSegSize = 1;
            } else {
                // Binary search for the largest dataSegSize where total fits
                dataSegSize = availForData / (4 * elemBytes);  // upper bound estimate
                if (dataSegSize > axisDataSize) dataSegSize = axisDataSize;
                // Verify with actual aligned sizes
                while (dataSegSize > 1) {
                    int64_t dataUB = 4 * Align32(dataSegSize * elemBytes);
                    if (dataUB + minIdxUB <= safeUbSize) break;
                    dataSegSize--;
                }
            }
            if (dataSegSize < 1) dataSegSize = 1;
            if (dataSegSize > axisDataSize) dataSegSize = axisDataSize;

            // Compute how much UB is left for idx/upd batching
            int64_t actualDataUB = 4 * Align32(dataSegSize * elemBytes);
            int64_t ubForIdx = safeUbSize - actualDataUB - 32;

            // idxBatchSize: how many index elements fit in ubForIdx
            int64_t perIdxBytes = effectiveInner * (indicesTypeSize + dataTypeSize);
            idxBatchSize = ubForIdx / perIdxBytes;
            if (idxBatchSize < 1) idxBatchSize = 1;
            if (idxBatchSize >= axisIdxSize) idxBatchSize = axisIdxSize;
        }
    }

    // Inner tile size (for strided path)
    int64_t perInnerBytes = axisDataSize * dataTypeSize
                          + axisIdxSize * indicesTypeSize
                          + axisIdxSize * dataTypeSize
                          + 32;
    int64_t innerTileSize = ubSizeInt / perInnerBytes;
    if (innerTileSize > innerSize) {
        innerTileSize = innerSize;
    }
    if (innerTileSize < 1) {
        innerTileSize = 1;
    }

    // 9. Multi-core split along outerSize
    int64_t outerPerCore = CeilDiv(outerSize, coreNum);
    int64_t usedCoreNum = CeilDiv(outerSize, outerPerCore);

    // 10. Fill TilingData
    auto tiling = context->GetTilingData<ScatterElementsWithSortedTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ScatterElementsWithSortedTilingData), 0,
                 sizeof(ScatterElementsWithSortedTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->outerSize = outerSize;
    tiling->axisDataSize = axisDataSize;
    tiling->axisIdxSize = axisIdxSize;
    tiling->innerSize = innerSize;
    tiling->coreOuterStart = 0;  // Actual value computed in Kernel via GetBlockIdx()
    tiling->coreOuterLen = outerPerCore;
    tiling->innerTileSize = innerTileSize;
    tiling->idxBatchSize = idxBatchSize;
    tiling->dataSegSize = dataSegSize;
    tiling->reductionMode = static_cast<int32_t>(reduction);
    tiling->dataTypeSize = static_cast<int32_t>(dataTypeSize);
    tiling->indicesTypeSize = static_cast<int32_t>(indicesTypeSize);

    // 11. Set BlockDim and TilingKey
    context->SetBlockDim(usedCoreNum);

    if (dataType == ge::DT_FLOAT) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_FLOAT));
    } else if (dataType == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_HALF));
    } else if (dataType == ge::DT_INT32) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT32));
    } else if (dataType == ge::DT_INT64) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT64));
    } else if (dataType == ge::DT_BF16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_BFLOAT16));
    } else if (dataType == ge::DT_INT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT16));
    } else if (dataType == ge::DT_INT8) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_INT8));
    } else if (dataType == ge::DT_UINT8) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SCATTER_TPL_SCH_MODE_UINT8));
    } else {
        OP_LOGE(context, "unsupported data type");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForScatterElementsWithSorted(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ScatterElementsWithSortedCompileInfo {};

IMPL_OP_OPTILING(ScatterElementsWithSorted)
    .Tiling(ScatterElementsWithSortedTilingFunc)
    .TilingParse<ScatterElementsWithSortedCompileInfo>(TilingParseForScatterElementsWithSorted);

} // namespace optiling
