/**
 * MaskedScatter operator tiling implementation
 * Follows ops-nn framework naming: <optype>_tiling.cpp
 *
 * Generates tiling data for AscendC kernel execution.
 * Two modes:
 *   - Scalar mode (tilingKey=0): updates has 1 element, used as fill value
 *   - Tensor mode (tilingKey=1): updates has N elements, scattered sequentially
 */
#include "register/op_impl_registry.h"
#include "tiling/tiling_util.h"
#include "util/math_util.h"
#include "../op_kernel/masked_scatter_tiling_data.h"
#include "../op_kernel/masked_scatter_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0;

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MaskedScatterTilingFunc(gert::TilingContext* context)
{
    MaskedScatterTilingData* tiling =
        static_cast<MaskedScatterTilingData*>(context->GetUserContext<MaskedScatterTilingData>());
    if (tiling == nullptr) {
        OP_LOGE("MaskedScatter", "tiling data is null");
        return ge::GRAPH_FAILED;
    }

    if (optiling::Memset_s(tiling, sizeof(MaskedScatterTilingData), 0,
                 sizeof(MaskedScatterTilingData)) != 0) {
        OP_LOGE("MaskedScatter", "memset_s tiling data failed");
        return ge::GRAPH_FAILED;
    }

    // Get input shapes
    const ge::TensorDesc* xDesc = context->GetInputDesc(0);
    const ge::TensorDesc* updatesDesc = context->GetInputDesc(2);

    uint32_t totalElements = 1;
    if (xDesc != nullptr) {
        auto& shape = xDesc->shape;
        for (size_t i = 0; i < shape.size(); ++i) {
            totalElements *= static_cast<uint32_t>(shape[i]);
        }
    }

    uint32_t updatesElements = 1;
    if (updatesDesc != nullptr) {
        auto& shape = updatesDesc->shape;
        for (size_t i = 0; i < shape.size(); ++i) {
            updatesElements *= static_cast<uint32_t>(shape[i]);
        }
    }

    // tilingKey: 0 = scalar (1-element updates), 1 = tensor (N-element updates)
    uint32_t tilingKey = (updatesElements == 1) ?
        MASKED_SCATTER_TPL_SCH_MODE_SCALAR :
        MASKED_SCATTER_TPL_SCH_MODE_TENSOR;

    // Ascend 910B has 32 AI cores
    uint32_t coreNum = 32;
    uint32_t usedCores = coreNum;
    if (totalElements < coreNum && totalElements > 0) {
        usedCores = totalElements;
    }
    if (usedCores == 0) {
        OP_LOGE("MaskedScatter", "usedCores is 0");
        return ge::GRAPH_FAILED;
    }

    uint32_t coreDataNum = (totalElements + usedCores - 1) / usedCores;
    uint32_t tailDataNum = coreDataNum % 16;
    if (tailDataNum == 0) tailDataNum = coreDataNum;

    // Tile size based on UB budget (256KB)
    uint32_t typeLength = 4;  // float32 default
    if (xDesc != nullptr) {
        switch (xDesc->GetDataType()) {
            case 1:  typeLength = 2; break;   // float16
            case 6:  typeLength = 4; break;   // int32
            default: typeLength = 4; break;   // float32
        }
    }

    constexpr uint64_t UB_SIZE = 256 * 1024;
    constexpr uint64_t RESERVED_UB = 2048;
    constexpr uint32_t BUFFER_NUM = 2;

    uint64_t availUb = (UB_SIZE > RESERVED_UB) ? (UB_SIZE - RESERVED_UB) : (UB_SIZE / 2);
    uint64_t bytesPerElem = (static_cast<uint64_t>(typeLength) * 2 + 1) * BUFFER_NUM;
    uint32_t alignNum = (typeLength > 0 && 32 / typeLength > 1) ? (32 / typeLength) : 1;
    uint64_t maxTileElements = (bytesPerElem > 0) ? (availUb / bytesPerElem) : 0;
    if (alignNum > 1) {
        maxTileElements = (maxTileElements / alignNum) * alignNum;
    }
    if (maxTileElements == 0) maxTileElements = alignNum;

    uint32_t tileSize = static_cast<uint32_t>(maxTileElements);
    if (tileSize > coreDataNum) tileSize = coreDataNum;
    if (tileSize == 0) tileSize = 1;

    uint32_t tileNum = (coreDataNum + tileSize - 1) / tileSize;
    uint32_t actualTailDataNum = coreDataNum % tileSize;
    if (actualTailDataNum == 0 && tileNum > 0) {
        actualTailDataNum = tileSize;
    }

    tiling->totalElements   = totalElements;
    tiling->updatesElements = updatesElements;
    tiling->coreDataNum     = coreDataNum;
    tiling->tileSize        = tileSize;
    tiling->tileNum         = tileNum;
    tiling->tailDataNum     = actualTailDataNum;
    tiling->coreNum         = usedCores;
    tiling->tilingKey       = tilingKey;

    context->SetBlockDim(tiling->coreNum);

    OP_LOGD("MaskedScatter",
            "tiling: total=%u, cores=%u, coreData=%u, tileSize=%u, tileNum=%u, key=%u",
            totalElements, usedCores, coreDataNum, tileSize, tileNum, tilingKey);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaskedScatter)
    .Tiling(MaskedScatterTilingFunc);
}  // namespace optiling
