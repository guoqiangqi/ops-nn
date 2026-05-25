/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */
#include "intern_vl_add_rms_norm_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <iostream>

namespace optiling {

ge::graphStatus InternVlAddRmsNormTiling(gert::TilingContext* context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aiv_core_num = platform.GetCoreNumAiv();

    auto x_shape = context->GetInputShape(0);
    auto dim_num = x_shape->GetOriginShape().GetDimNum();

    if (dim_num < 2) {
        std::cerr << "[InternVlAddRmsNorm] Input must have at least 2 dims" << std::endl;
        return ge::GRAPH_FAILED;
    }

    uint32_t batch = 1;
    for (size_t i = 0; i < dim_num - 1; ++i) {
        batch *= static_cast<uint32_t>(x_shape->GetOriginShape().GetDim(i));
    }

    uint32_t hidden_size = static_cast<uint32_t>(x_shape->GetOriginShape().GetDim(dim_num - 1));

    auto dtype = context->GetInputDesc(0)->GetDataType();
    uint32_t dtype_size = 2;
    uint64_t tiling_key = 10;
    switch (dtype) {
        case ge::DT_FLOAT16:
            dtype_size = 2;
            tiling_key = 10;
            break;
        case ge::DT_FLOAT:
            dtype_size = 4;
            tiling_key = 20;
            break;
        case ge::DT_BF16:
            dtype_size = 2;
            tiling_key = 30;
            break;
        default:
            dtype_size = 2;
            tiling_key = 10;
    }

    float eps = 1e-6f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        auto eps_attr = attrs->GetFloat(0);
        if (eps_attr != nullptr) eps = *eps_attr;
    }

    constexpr uint32_t UB_SIZE_LIMIT = 128 * 1024;
    constexpr uint32_t MIN_TILE_SIZE = 128;

    // Kernel UB usage per tile:
    //   inQueueX/outQueueResOut/outQueueY: 3 * BUFFER_NUM * dtype_size
    //   calcBuf: 2 * dtype_size
    //   tmpBuf: 3 * sizeof(float)
    // Keep a safety margin for queue metadata and alignment.
    uint32_t ub_bytes_per_elem = 10 * dtype_size + 3 * sizeof(float);
    uint32_t max_tile_size = (UB_SIZE_LIMIT / ub_bytes_per_elem / MIN_TILE_SIZE) * MIN_TILE_SIZE;
    if (max_tile_size < MIN_TILE_SIZE) {
        max_tile_size = MIN_TILE_SIZE;
    }

    uint32_t tile_size = hidden_size <= max_tile_size ? hidden_size : max_tile_size;
    uint32_t tile_num = (hidden_size + tile_size - 1) / tile_size;

    uint32_t total_tokens = batch;
    uint32_t tokens_per_core = (total_tokens + aiv_core_num - 1) / aiv_core_num;

    InternVlAddRmsNormTilingData tiling;
    tiling.set_batch(batch);
    tiling.set_seq_len(1);
    tiling.set_hidden_size(hidden_size);
    tiling.set_tile_size(tile_size);
    tiling.set_tile_num(tile_num);
    tiling.set_dtype_size(dtype_size);
    tiling.set_total_size(static_cast<uint64_t>(batch) * hidden_size * dtype_size);
    tiling.set_eps(eps);
    tiling.set_block_num(static_cast<uint32_t>(aiv_core_num));
    tiling.set_tokens_per_core(tokens_per_core);

    auto raw_tiling_data = context->GetRawTilingData();
    tiling.SaveToBuffer(raw_tiling_data->GetData(), raw_tiling_data->GetCapacity());
    raw_tiling_data->SetDataSize(tiling.GetDataSize());

    context->SetTilingKey(tiling_key);
    context->SetBlockDim(static_cast<uint32_t>(aiv_core_num));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InternVlAddRmsNorm).Tiling(InternVlAddRmsNormTiling);

} // namespace optiling
