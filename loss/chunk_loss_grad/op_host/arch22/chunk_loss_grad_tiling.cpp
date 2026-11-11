/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "chunk_loss_grad_tiling.h"
#include "../chunk_loss_grad_tiling_common.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* c)
{
    // Complete Cube tiles use the one-window route. Keep tails on key0 until
    // the MDL tail-path L1 initialization diagnostics are resolved.
    if (c && c->GetInputShape(0) && c->GetInputShape(1)) {
        const auto& h = c->GetInputShape(0)->GetStorageShape();
        const auto& w = c->GetInputShape(1)->GetStorageShape();
        if (h.GetDimNum() == 2 && w.GetDimNum() == 2 && h[0] >= 128 && h[0] <= 512 && h[1] >= 128 && h[1] <= 8192 &&
            h[0] % 128 == 0 && h[1] % 128 == 0 && w[0] >= 1024 && w[0] % 128 == 0) {
            const auto result = BuildChunkLossGradTiling<ChunkLossGradArch22TilingData, 512, 128>(c);
            if (result == ge::GRAPH_SUCCESS) {
                c->SetTilingKey(1);
                return result;
            }
            // Retain the existing resource-compatible route if a platform
            // cannot construct the larger Cube tile.
        }
    }
    return BuildChunkLossGradTiling<ChunkLossGradArch22TilingData, 32, 128>(c);
}
IMPL_OP_OPTILING(ChunkLossGrad).Tiling(Tiling).TilingParse<ChunkLossGradCompileInfo>(ParseChunkLossGrad);
} // namespace optiling
