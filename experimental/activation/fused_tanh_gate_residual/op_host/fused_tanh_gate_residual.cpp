/*
 * host Tiling/InferShape：行级 grid-stride；rowTotal/d 从 x 形状推导。
 */
#include "fused_tanh_gate_residual.h"
#include "exe_graph/runtime/tiling_data.h"

namespace optiling {
ge::graphStatus Tiling4FusedTanhGateResidual(gert::TilingContext *context) {
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::Shape &shape = xShape->GetStorageShape();
    const size_t dimNum = shape.GetDimNum();
    uint32_t d = static_cast<uint32_t>(shape.GetDim(dimNum - 1));
    uint64_t numel = 1;
    for (size_t i = 0; i < dimNum; i++) {
        numel *= static_cast<uint64_t>(shape.GetDim(i));
    }
    uint32_t rowTotal = static_cast<uint32_t>(numel / d);
    if (d == 0 || d % 16 != 0 || d > 8192 || rowTotal == 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t blockDim = rowTotal < 40 ? rowTotal : 40;
    uint32_t rowsPerCore = (rowTotal + blockDim - 1) / blockDim;

    auto *rawTiling = context->GetRawTilingData();
    rawTiling->SetDataSize(sizeof(FusedTanhGateResidualTilingData));  // 框架按 data_size 拷贝
    FusedTanhGateResidualTilingData tiling;
    tiling.set_rowTotal(rowTotal);
    tiling.set_d(d);
    tiling.set_rowsPerCore(rowsPerCore);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    context->SetTilingKey(0);
    context->SetBlockDim(static_cast<int64_t>(blockDim));
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace optiling {
ge::graphStatus InferShape4FusedTanhGateResidual(gert::InferShapeContext *context) {
    const gert::Shape *xShape = context->GetInputShape(0);
    *context->GetOutputShape(0) = *xShape;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
