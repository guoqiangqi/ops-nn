/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_inner_product_split_k_tiling.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_SPLIT_K_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_SPLIT_K_TILING_H

#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>
#include "op_host/tiling_base.h"
#include "conv3d_backprop_input_v2_inner_product_tiling.h"
#include "conv3d_backprop_input_v2_common.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DDXV2InnerProductSplitKTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit Conv3DDXV2InnerProductSplitKTiling(gert::TilingContext* context) 
        : Conv3DDXV2InnerProductTiling(context)
    {
        Reset();
    }
    ~Conv3DDXV2InnerProductSplitKTiling() override = default;

protected:
    // IsCapable: 判断是否启用SplitK策略
    // 启用条件: K轴大小(Cout*H*W*k0) > 65536
    bool IsCapable() override;
    
    // GetShapeAttrsInfo: 获取Shape属性并计算KSegment
    ge::graphStatus GetShapeAttrsInfo() override;
    
    // AdjustBaseMNK: 调整baseM/baseN/baseK
    // 核心约束: baseK不能超过kSegment（每次循环计算的K大小）
    void AdjustBaseMNK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo) override;
    
    // GetTilingKey: 计算TilingKey
    // 新增splitKCoutMode_参数用于区分分段/不分段策略
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    // CalcKSegment: 计算K轴分段参数
    // 1. hkWkK0 = H * W * k0
    // 2. CoutThreshold = 65536 / hkWkK0
    // 3. CoutSegmentCount = ceil(Cout / CoutThreshold)
    // 4. kSegment = CoutThreshold * hkWkK0
    void CalcKSegment();

    // splitKMode_: K轴Cout方向的分段模式
    // 0 - 不分段（CoutSegmentCount <= 1）
    // 1 - 分段（CoutSegmentCount > 1）
    bool splitKMode_ = false;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_SPLIT_K_TILING_H
