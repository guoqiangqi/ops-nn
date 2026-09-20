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
 * \brief NDHWC big-kernel tiling template for MaxPool3DGrad (overlap scenarios).
 *
 * Splits the input space (avg_pool3_d_grad 同款) along D/H/W so each core owns a tile whose
 * recomputed argmax stays in UB for the backward scatter; tiles beyond budget
 * escalate to finer splits, and shapes that never fit fall back to the SIMT
 * path. Small-kernel shapes (kv < 128) are rejected here.
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_

#include "max_pool3d_grad_tiling.h"

namespace optiling {

// 大 kernel tiling 模板(priority=1, 先于小 kernel 尝试)。
// 继承 MaxPool3DGradTilingBase: 框架注册表协议要求实现
// IsCapable/DoOpTiling/PostTiling/GetWorkspaceSize 四个钩子, 按序回调。
// 组合 ndhwcBase(MaxPool3DGradNDHWCTilingImpl): 与小 kernel tiling 共用的
// 公共实现(InitializationVars/DoBufferCalculate/SetTilingData/PostTiling),
// inputData 指针共享——基类解析 attrs 填充, 两个视角看同一份数据
class MaxPool3DGradNDHWCBigKernelTiling : public MaxPool3DGradTilingBase {
public:
    explicit MaxPool3DGradNDHWCBigKernelTiling(gert::TilingContext* context)
        : MaxPool3DGradTilingBase(context), ndhwcBase(new MaxPool3DGradNDHWCTilingImpl(&inputData))
    {}

    ~MaxPool3DGradNDHWCBigKernelTiling() override { delete ndhwcBase; }

private:
    MaxPool3DGradNDHWCTilingImpl* ndhwcBase;

    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    // 切分决策纯函数（IsCapable/DoOpTiling 同源调用，消除双算漂移）。
    // pTargetForce>0 时跳过默认启发式用给定值（升级循环用）。
    // 返回 false = 给定切分下 RF 预算仍超 UB（升级循环到顶，SIMT 回退）。
    bool TryPlaneSplit(int64_t totalTarget);
    // IsCapable 升级循环批准的 totalTarget。DoOpTiling 必须按同值重放 ——
    // 若重放默认启发式，升级过的场景（默认切分超预算）会把超预算配置写进
    // tilingData → kernel 按超预算分配 → 真机越界。
    // 0 = 尚未经过 IsCapable（回退默认启发式）。
    int64_t approvedTarget_ = 0;
};
} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_TILING_H_
