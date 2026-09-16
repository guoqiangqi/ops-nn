/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel_tiling.h
 * \brief NDHWC big-kernel tiling template for MaxPool3DGrad (SE design phase-1: overlap-only).
 *
 * Splits by INPUT with the whole HW plane per core in overlap scenarios (windows never cross
 * cores), so the recomputed argmax covers a full NC plane and stays resident in UB for the
 * backward scatter. Non-overlap scenarios and small-kernel shapes are rejected here and fall
 * back to the SIMT path until the phase-2 implementation.
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_

#include "max_pool3d_grad_tiling.h"

namespace optiling {

class MaxPool3DGradNDHWCBigKernelTiling : public MaxPool3DGradTilingBase {
public:
    explicit MaxPool3DGradNDHWCBigKernelTiling(gert::TilingContext* context)
        : MaxPool3DGradTilingBase(context), ndhwcBase(new MaxPool3DGradNDHWCTilingImpl(&inputData))
    {}

    ~MaxPool3DGradNDHWCBigKernelTiling() override { delete ndhwcBase; }

private:
    MaxPool3DGradNDHWCTilingImpl* ndhwcBase;
    Pool3DGradNDHWCTilingData* ndhwcTilingData_ = context_->GetTilingData<Pool3DGradNDHWCTilingData>();

    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    int64_t splitData2HwPlaneBytes(const Pool3DGradNDHWCSplitInfo& split) const;
    // P0-39 M2: 切分决策纯函数（命题5——IsCapable/DoOpTiling 同源调用，
    // 消除双算漂移）。pTargetForce>0 时跳过默认启发式用给定值（升级循环用）。
    // 返回 false = 给定切分下 RF 预算仍超 UB（升级循环到顶，SIMT 回退）。
    bool TryPlaneSplit(int64_t totalTarget);
    // 命题5 补丁：IsCapable 升级循环批准的 totalTarget。DoOpTiling 必须按同值
    // 重放 —— 若重放默认启发式，升级过的场景（默认切分超预算）会把超预算配置
    // 写进 tilingData → kernel 按超预算分配 → VEC_ERROR（00072 同族根因）。
    // 0 = 尚未经过 IsCapable（回退默认启发式）。
    int64_t approvedTarget_ = 0;
};
} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_
