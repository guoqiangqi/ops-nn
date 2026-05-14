/**
 * MaskedScatter operator tiling implementation
 * ops-nn framework compatible (CANN 8.5.0)
 *
 * Generates tiling data for AscendC kernel execution.
 * Two modes:
 * - Scalar mode (tilingKey=0): updates has 1 element, used as fill value
 * - Tensor mode (tilingKey=1): updates has N elements, scattered sequentially
 */
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/masked_scatter_tiling_data.h"
#include "../op_kernel/masked_scatter_tiling_key.h"

namespace optiling {
constexpr uint32_t WS_SYS_SIZE = 0;

struct MaskedScatterCompileInfo {};

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MaskedScatterTilingFunc(gert::TilingContext* context)
{
    MaskedScatterTilingData* tiling = context->GetTilingData<MaskedScatterTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(MaskedScatterTilingData), 0, sizeof(MaskedScatterTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // ---------- 1. Platform info ----------
    uint64_t ubSize;
    uint32_t coreNum;
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = plat.GetCoreNum();

    // ---------- 2. Get input shapes ----------
    auto xShape = context->GetInputShape(0)->GetStorageShape();
    auto updatesShape = context->GetInputShape(2)->GetStorageShape();

    // ---------- 3. Get total element counts ----------
    uint32_t totalElements = 1;
    for (int32_t i = 0; i < xShape.GetDimNum(); ++i) {
        totalElements *= xShape.GetDim(i);
    }

    uint32_t updatesElements = 1;
    for (int32_t i = 0; i < updatesShape.GetDimNum(); ++i) {
        updatesElements *= updatesShape.GetDim(i);
    }

    // ---------- 4. tilingKey: 0=scalar, 1=tensor ----------
    uint32_t tilingKey = (updatesElements == 1) ?
        MASKED_SCATTER_TPL_SCH_MODE_SCALAR :
        MASKED_SCATTER_TPL_SCH_MODE_TENSOR;

    // ---------- 5. Core allocation ----------
    uint32_t usedCores = coreNum;
    if (totalElements < coreNum && totalElements > 0) {
        usedCores = totalElements;
    }
    if (usedCores == 0) {
        OP_LOGE(context, "usedCores is 0");
        return ge::GRAPH_FAILED;
    }

    // ---------- 6. Per-core data ----------
    uint32_t coreDataNum = (totalElements + usedCores - 1) / usedCores;
    uint32_t tailDataNum = totalElements % coreDataNum;
    if (tailDataNum == 0 && coreDataNum > 0) {
        tailDataNum = coreDataNum;
    }

    // ---------- 7. Get dtype length ----------
    uint32_t typeLength = 0;
    auto dt = context->GetInputDesc(0)->GetDataType();
    ge::TypeUtils::GetDataTypeLength(dt, typeLength);

    // ---------- 8. Tile size from UB budget ----------
    constexpr uint64_t RESERVED_UB = 2048;
    uint64_t availUbPerBuffer = (ubSize > RESERVED_UB ? ubSize - RESERVED_UB : ubSize / 2) / 2;
    uint64_t bytesPerElement = static_cast<uint64_t>(typeLength) * 2 + 1;

    uint32_t alignNum = (typeLength > 0 && 32 / typeLength > 1) ? (32 / typeLength) : 1;
    if (alignNum == 0) alignNum = 1;

    uint64_t maxTileElements = (bytesPerElement == 0) ? 0 : (availUbPerBuffer / bytesPerElement);
    if (alignNum > 1) {
        maxTileElements &= ~(uint64_t)(alignNum - 1);
    }
    if (maxTileElements == 0) maxTileElements = alignNum;

    uint32_t tileSize = static_cast<uint32_t>(maxTileElements);
    if (tileSize > coreDataNum) tileSize = coreDataNum;
    if (tileSize == 0) tileSize = 1;

    // ---------- 9. Tile count ----------
    uint32_t tileNum = (coreDataNum + tileSize - 1) / tileSize;
    uint32_t actualTailDataNum = coreDataNum % tileSize;
    if (actualTailDataNum == 0 && tileNum > 0) {
        actualTailDataNum = tileSize;
    }

    // ---------- 10. Write tiling data ----------
    tiling->totalElements = totalElements;
    tiling->updatesElements = updatesElements;
    tiling->coreDataNum = coreDataNum;
    tiling->tileSize = tileSize;
    tiling->tileNum = tileNum;
    tiling->tailDataNum = actualTailDataNum;
    tiling->coreNum = usedCores;
    tiling->tilingKey = tilingKey;
    tiling->coreUpdateStride = (usedCores > 0) ? (updatesElements / usedCores) : 0;

    // ---------- 11. Workspace / blockDim ----------
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    context->SetBlockDim(tiling->coreNum);

    OP_LOGD(context->GetNodeName(),
        "tiling: total=%u, cores=%u, coreData=%u, tileSize=%u, tileNum=%u, key=%u",
        totalElements, usedCores, coreDataNum, tileSize, tileNum, tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMaskedScatter([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaskedScatter)
    .Tiling(MaskedScatterTilingFunc)
    .TilingParse<MaskedScatterCompileInfo>(TilingParseForMaskedScatter);
} // namespace optiling
