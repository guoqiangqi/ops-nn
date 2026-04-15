/**
 * MaskedScatter operator tiling implementation
 * CANN 8.5.0 standalone build
 *
 * Generates tiling data for AscendC kernel execution.
 * Uses hardcoded platform parameters (stub environment).
 */
#include "log/log.h"
#include "util/math_util.h"
#include "tiling/tiling_util.h"
#include "../op_kernel/masked_scatter_tiling_data.h"
#include "../op_kernel/masked_scatter_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0;

// ============================================================================
// Workspace size calculation
// ============================================================================
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Main tiling function (stub-compatible)
// ============================================================================
static ge::graphStatus MaskedScatterTilingFunc(gert::TilingContext* context)
{
    // Get tiling data from context
    MaskedScatterTilingData* tiling =
        static_cast<MaskedScatterTilingData*>(context->GetUserContext<MaskedScatterTilingData>());
    if (tiling == nullptr) {
        OP_LOGE("MaskedScatter", "tiling data is null");
        return ge::GRAPH_FAILED;
    }

    // Zero-initialize tiling data
    if (optiling::Memset_s(tiling, sizeof(MaskedScatterTilingData), 0,
                 sizeof(MaskedScatterTilingData)) != 0) {
        OP_LOGE("MaskedScatter", "memset_s tiling data failed");
        return ge::GRAPH_FAILED;
    }

    // ---------- 1. Get input shapes from context ----------
    const ge::TensorDesc* xDesc = context->GetInputDesc(0);
    const ge::TensorDesc* updatesDesc = context->GetInputDesc(2);
    (void)context;  // suppress unused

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

    // ---------- 2. Determine tiling mode ----------
    // 0 = scalar mode: updates has 1 element (use as fill value)
    // 1 = tensor mode: updates has N elements (scatter sequentially)
    uint32_t tilingKey = (updatesElements == 1) ?
        MASKED_SCATTER_TPL_SCH_MODE_SCALAR :
        MASKED_SCATTER_TPL_SCH_MODE_TENSOR;

    // ---------- 3. Core allocation ----------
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

    // ---------- 4. Per-core data allocation ----------
    uint32_t coreDataNum = (totalElements + usedCores - 1) / usedCores;
    uint32_t tailDataNum = totalElements % coreDataNum;
    if (tailDataNum == 0 && coreDataNum > 0) {
        tailDataNum = coreDataNum;
    }

    // ---------- 5. Calculate tile size ----------
    // Each element needs: sizeof(T) for x + sizeof(T) for y + 1 byte mask
    // With double buffering: * 2
    // UB layout: [x_buf][y_buf][mask_buf] = sizeof(T)*2 + 1 bytes per element
    uint32_t typeLength = 4;  // default to float32 (4 bytes)
    if (xDesc != nullptr) {
        switch (xDesc->GetDataType()) {
            case 1:  typeLength = 2; break;   // float16
            case 3:  typeLength = 1; break;   // int8
            case 4:  typeLength = 1; break;   // uint8
            case 6:  typeLength = 4; break;   // int32
            case 7:  typeLength = 4; break;   // uint32
            case 9:  typeLength = 8; break;   // int64
            case 10: typeLength = 8; break;   // uint64
            case 26: typeLength = 2; break;   // bf16
            default: typeLength = 4; break;   // float32
        }
    }

    // Ascend 910B UB: 256KB = 262144 bytes
    constexpr uint64_t UB_SIZE = 256 * 1024;
    constexpr uint64_t RESERVED_UB = 2048;
    constexpr uint32_t BUFFER_NUM = 2;

    uint64_t availUb = (UB_SIZE > RESERVED_UB) ? (UB_SIZE - RESERVED_UB) : (UB_SIZE / 2);
    uint64_t bytesPerElem =
        (static_cast<uint64_t>(typeLength) * 2 + 1) * BUFFER_NUM;

    // 32-byte alignment for vector operations
    uint32_t alignNum = (typeLength > 0 && 32 / typeLength > 1) ? (32 / typeLength) : 1;
    uint64_t maxTileElements = (bytesPerElem == 0) ? 0 : (availUb / bytesPerElem);
    if (alignNum > 1) {
        maxTileElements = (maxTileElements / alignNum) * alignNum;
    }
    if (maxTileElements == 0) maxTileElements = alignNum;

    uint32_t tileSize = static_cast<uint32_t>(maxTileElements);
    if (tileSize > coreDataNum) tileSize = coreDataNum;
    if (tileSize == 0) tileSize = 1;

    // ---------- 6. Calculate tile count ----------
    uint32_t tileNum = (coreDataNum + tileSize - 1) / tileSize;
    uint32_t actualTailDataNum = coreDataNum % tileSize;
    if (actualTailDataNum == 0 && tileNum > 0) {
        actualTailDataNum = tileSize;
    }

    // ---------- 7. Write tiling data ----------
    tiling->totalElements   = totalElements;
    tiling->updatesElements = updatesElements;
    tiling->coreDataNum     = coreDataNum;
    tiling->tileSize        = tileSize;
    tiling->tileNum         = tileNum;
    tiling->tailDataNum     = actualTailDataNum;
    tiling->coreNum         = usedCores;
    tiling->tilingKey       = tilingKey;

    // ---------- 8. Set framework params ----------
    context->SetBlockDim(tiling->coreNum);

    OP_LOGD("MaskedScatter",
            "tiling: total=%u, cores=%u, coreData=%u, tileSize=%u, tileNum=%u, key=%u",
            totalElements, usedCores, coreDataNum, tileSize, tileNum, tilingKey);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Tiling parse (minimal stub)
// ============================================================================
static ge::graphStatus TilingParseForMaskedScatter(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Register tiling with CANN framework
// ============================================================================
IMPL_OP_OPTILING(MaskedScatter)
    .Tiling(MaskedScatterTilingFunc)
    .TilingParse(TilingParseForMaskedScatter);

}  // namespace optiling
