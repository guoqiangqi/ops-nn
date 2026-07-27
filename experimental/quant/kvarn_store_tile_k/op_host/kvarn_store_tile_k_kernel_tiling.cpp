#include <cstdint>
#include <limits>

#include "../op_kernel/kvarn_store_tile_k_kernel_tiling_data.h"
#include "../op_kernel/kvarn_store_tile_k_kernel_tiling_key.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& input = input_shape->GetStorageShape();
    if (input.GetDimNum() != 3 || (input.GetDim(1) != 128 && input.GetDim(1) != 256) ||
        input.GetDim(2) != 128 ||
        input.GetDim(0) <= 0 || input.GetDim(0) > std::numeric_limits<int32_t>::max()) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* bits_ptr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* sinkhorn_iters_ptr = attrs->GetAttrPointer<int64_t>(1);
    if (bits_ptr == nullptr || sinkhorn_iters_ptr == nullptr ||
        (*bits_ptr != 2 && *bits_ptr != 4) || *sinkhorn_iters_ptr < 0) {
        return ge::GRAPH_FAILED;
    }

    KvarnStoreTileKKernelTilingData* tiling = context->GetTilingData<KvarnStoreTileKKernelTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (*sinkhorn_iters_ptr > std::numeric_limits<int32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    tiling->bits = static_cast<int32_t>(*bits_ptr);
    tiling->sinkhorn_iters = static_cast<int32_t>(*sinkhorn_iters_ptr);
    tiling->tile_count = static_cast<int32_t>(input.GetDim(0));
    tiling->packed_group = *bits_ptr == 2 ? 32 : 64;

    const uint32_t width_key = input.GetDim(1) == 128 ? KVARN_STORE_TILE_K_D128 : KVARN_STORE_TILE_K_D256;
    ASCENDC_TPL_SEL_PARAM(context, width_key);

    context->SetBlockDim(64);
    context->SetDynUBufSize(221184);
    auto ascendc_platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* current_workspace = context->GetWorkspaceSizes(1);
    if (current_workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    current_workspace[0] = static_cast<size_t>(ascendc_platform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(KvarnStoreTileKKernel).Tiling(TilingFunc);

}  // namespace optiling
