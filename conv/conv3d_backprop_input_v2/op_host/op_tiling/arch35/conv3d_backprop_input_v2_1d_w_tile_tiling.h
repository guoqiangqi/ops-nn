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
 * \brief 一维卷积反向输入 W 轴 L1 切分模板。
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_1D_W_TILE_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_1D_W_TILE_TILING_H

#include "conv3d_backprop_input_v2_inner_product_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

// dense+bias FullK 子分支的搜索结果；所有容量字段均以字节为单位。
struct OneDimWTileDenseFullKPlan {
    uint64_t baseM = 0;        // 单次 MMAD 计算的 W 长度
    uint64_t baseN = 0;        // 单次 MMAD 计算的输出通道数
    uint64_t wL1Tile = 0;      // 单个 work item 负责的连续输出 W 区间
    uint64_t workItems = 0;    // (batch, N tile, W tile) 任务总数
    uint64_t usedCoreNum = 0;  // 实际启用的 AIC 核数
    uint64_t a1Bytes = 0;
    uint64_t b1Bytes = 0;
    uint64_t l0aBytes = 0;
    uint64_t l0bBytes = 0;
    uint64_t l0cBankBytes = 0;
    uint64_t biasL1Bytes = 0;
    uint8_t a1Pbuffer = 1;     // L1 允许时使用双 A1，否则使用单 A1
};

// Conv3DBackpropInputV2 共享实现；Conv3DTransposeV2 与其他模板一致，通过派生类注册使用。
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
