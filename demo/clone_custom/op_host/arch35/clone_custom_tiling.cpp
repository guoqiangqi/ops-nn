#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/clone_custom_tiling_data.h"
#include "../../op_kernel/arch35/clone_custom_tiling_key.h"

namespace optiling {

struct CloneCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;
const uint32_t TILE_SIZE = 2048;

// tiling 分发入口
static ge::graphStatus CloneCustomTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    
    // 计算总元素数量（所有维度的乘积）
    uint32_t totalElements = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        totalElements *= xShape->GetStorageShape().GetDim(i);
    }

    // 计算每个核处理的元素数量
    uint32_t elementsPerCore = totalElements / BLOCK_DIM;

    // 计算内部循环次数（向上取整）
    uint32_t innerLoops = (elementsPerCore + TILE_SIZE - 1) / TILE_SIZE;
    
    // 计算最后一个tile的大小
    uint32_t lastTileSize = elementsPerCore % TILE_SIZE;
    if (lastTileSize == 0) {
        lastTileSize = TILE_SIZE;
    }

    context->SetBlockDim(BLOCK_DIM);

    CloneCustomTilingData* tiling = context->GetTilingData<CloneCustomTilingData>();
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = TILE_SIZE;
    tiling->innerLoops = innerLoops;
    tiling->lastTileSize = lastTileSize;

    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCloneCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(CloneCustom).Tiling(CloneCustomTilingFunc).TilingParse<CloneCustomCompileInfo>(TilingParseForCloneCustom);

} // namespace optiling
