/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_1d_w_tile_tiling.h
 * \brief 1D grouped convolution W-axis L1 tiling template.
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_1D_W_TILE_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_1D_W_TILE_TILING_H

#include "conv3d_backprop_input_v2_inner_product_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

struct OneDimWTileDenseFullKPlan {
    uint64_t baseM = 0;
    uint64_t baseN = 0;
    uint64_t wL1Tile = 0;
    uint64_t workItems = 0;
    uint64_t usedCoreNum = 0;
    uint64_t a1Bytes = 0;
    uint64_t b1Bytes = 0;
    uint64_t l0aBytes = 0;
    uint64_t l0bBytes = 0;
    uint64_t l0cBankBytes = 0;
    uint64_t biasL1Bytes = 0;
    uint8_t a1Pbuffer = 1;
};

class Conv3DDXV2OneDimWTileTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit Conv3DDXV2OneDimWTileTiling(gert::TilingContext* context) : Conv3DDXV2InnerProductTiling(context)
    {
        Reset();
    }
    ~Conv3DDXV2OneDimWTileTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;

private:
    bool HasSupportedContract() const;
    bool HasLegacyContract() const;
    bool HasDenseFullKBiasContract() const;
    bool SolveDenseFullKPlan(OneDimWTileDenseFullKPlan& plan) const;
    ge::graphStatus SetLegacyTiling();
    ge::graphStatus SetDenseFullKTiling(const OneDimWTileDenseFullKPlan& plan);
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_1D_W_TILE_TILING_H
