#include "register/op_def_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/softmax_v3_tiling_data.h"

namespace optiling {
const uint32_t BLOCK_DIM = 32;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    SoftmaxV3TilingData* tiling;
    tiling = context->GetTilingData<SoftmaxV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SoftmaxV3TilingData), 0, sizeof(SoftmaxV3TilingData)) != EOK,
        OP_LOGE(context->GetNodeName(), "set tiling data error"), return ge::GRAPH_FAILED);

    const gert::StorageShape* input_shape = context->GetInputShape(0);

    // Extract shape dimensions for 2D tensor
    uint32_t nRows = input_shape->GetStorageShape().GetDim(0);
    uint32_t nCols = input_shape->GetStorageShape().GetDim(1);

    context->SetBlockDim(BLOCK_DIM);

    // Calculate rows per core
    uint32_t rowsPerCore = nRows / BLOCK_DIM;

    tiling->tileLength = nCols;
    tiling->rowsPerCore = rowsPerCore;

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge
