#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/average_pooling2d_custom_tiling_data.h"
#include "../../op_kernel/arch35/average_pooling2d_custom_tiling_key.h"

namespace optiling {

struct AveragePooling2dCustomCompileInfo {};
const uint32_t BLOCK_DIM = 40;

static ge::graphStatus AveragePooling2dCustomTilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *x_shape = context->GetInputShape(0);

    uint32_t batchSize = x_shape->GetStorageShape().GetDim(0);
    uint32_t height = x_shape->GetStorageShape().GetDim(1);
    uint32_t width = x_shape->GetStorageShape().GetDim(2);
    uint32_t channels = x_shape->GetStorageShape().GetDim(3);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const int64_t *kernelSizePtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t *stridePtr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t *paddingPtr = attrs->GetAttrPointer<int64_t>(2);

    uint32_t kernelSize = static_cast<uint32_t>(*kernelSizePtr);
    uint32_t stride = static_cast<uint32_t>(*stridePtr);
    uint32_t padding = static_cast<uint32_t>(*paddingPtr);

    uint32_t kernelH = kernelSize;
    uint32_t kernelW = kernelSize;
    uint32_t strideH = stride;
    uint32_t strideW = stride;
    uint32_t paddingH = padding;
    uint32_t paddingW = padding;

    uint32_t outH = (height + 2 * paddingH - kernelH) / strideH + 1;
    uint32_t outW = (width + 2 * paddingW - kernelW) / strideW + 1;

    uint32_t tileW;
    if (strideW == 1) {
        tileW = 18;
    } else {
        tileW = (strideW * 6 > kernelW) ? strideW * 6 : kernelW;
    }

    uint32_t windowsPerLoad = (tileW / strideW > 1) ? tileW / strideW : 1;
    uint32_t groupsPerRow = (outW + windowsPerLoad - 1) / windowsPerLoad;
    uint32_t totalTasks = batchSize * outH * groupsPerRow;
    uint32_t tasksPerCore = (totalTasks + BLOCK_DIM - 1) / BLOCK_DIM;

    context->SetBlockDim(BLOCK_DIM);

    AveragePooling2dCustomTilingData *tiling = context->GetTilingData<AveragePooling2dCustomTilingData>();
    tiling->batchSize = batchSize;
    tiling->height = height;
    tiling->width = width;
    tiling->channels = channels;
    tiling->outH = outH;
    tiling->outW = outW;
    tiling->kernelH = kernelH;
    tiling->kernelW = kernelW;
    tiling->strideH = strideH;
    tiling->strideW = strideW;
    tiling->paddingH = paddingH;
    tiling->paddingW = paddingW;
    tiling->tileW = tileW;
    tiling->totalTasks = totalTasks;
    tiling->tasksPerCore = tasksPerCore;

    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAveragePooling2dCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AveragePooling2dCustom).Tiling(AveragePooling2dCustomTilingFunc).TilingParse<AveragePooling2dCustomCompileInfo>(TilingParseForAveragePooling2dCustom);
} // namespace optiling
