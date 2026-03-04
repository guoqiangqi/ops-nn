#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "softmax_v3/op_kernel/softmax_v3_tiling_data.h"
#include "softmax_v3/op_kernel/softmax_v3_tiling_key.h"

namespace optiling {
const uint32_t BLOCK_DIM = 32;
struct SoftmaxV3CompileInfo {};

static ge::graphStatus SoftmaxV3TilingFunc(gert::TilingContext* context)
{
    SoftmaxV3TilingData tiling;
    const gert::StorageShape* input_shape = context->GetInputShape(0);

    // Extract shape dimensions for 2D tensor
    uint32_t nRows = input_shape->GetStorageShape().GetDim(0);
    uint32_t nCols = input_shape->GetStorageShape().GetDim(1);

    context->SetBlockDim(BLOCK_DIM);

    // Calculate rows per core
    uint32_t rowsPerCore = nRows / BLOCK_DIM;

    tiling.tileLength = nCols;
    tiling.rowsPerCore = rowsPerCore;

    auto rawTilingData = context->GetRawTilingData();

    // 检查tiling数据大小是否超过容量
    OP_CHECK_IF(
        sizeof(tiling) > rawTilingData->GetCapacity(),
        OP_LOGE(
            context->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu", sizeof(tiling),
            rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);

    // 将tiling数据复制到上下文
    auto capSize = rawTilingData->GetCapacity();
    void* ptrData = rawTilingData->GetData();
    OP_CHECK_IF(
        memcpy_s(ptrData, capSize, static_cast<void*>(&tiling), sizeof(tiling)) != 0,
        OP_LOGE(context->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tiling));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_SCH_MODE_0);
    context->SetTilingKey = tilingKey;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmaxV3([[maybe_unused]] gert::TilingParseContext* context)
{
    // 当前不需要特殊解析逻辑
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口
IMPL_OP_OPTILING(SoftmaxV3).Tiling(SoftmaxV3TilingFunc).TilingParse<SoftmaxV3CompileInfo>(TilingParseForSoftmaxV3);
} // namespace optiling
