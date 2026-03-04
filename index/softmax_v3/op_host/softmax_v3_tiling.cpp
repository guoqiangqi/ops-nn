#include "softmax_v3_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 32;
static ge::graphStatus TilingFuncSoftmaxV3(gert::TilingContext* context)
{
    SoftmaxV3TilingData tiling;
    const gert::StorageShape* input_shape = context->GetInputShape(0);

    // Extract shape dimensions for 2D tensor
    uint32_t nRows = input_shape->GetStorageShape().GetDim(0);
    uint32_t nCols = input_shape->GetStorageShape().GetDim(1);

    context->SetBlockDim(BLOCK_DIM);

    // Calculate rows per core
    uint32_t rowsPerCore = nRows / BLOCK_DIM;

    tiling.set_tileLength(nCols);
    tiling.set_rowsPerCore(rowsPerCore);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftmaxV3).Tiling(TilingFuncSoftmaxV3);
} // namespace optiling
