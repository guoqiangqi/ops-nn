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
 * \file conv3d_backprop_filter_v2_dload_tiling.h
 * \brief
 */

#ifndef CONV3D_BACKPROP_FILTER_V2_DLOAD_TILING_H
#define CONV3D_BACKPROP_FILTER_V2_DLOAD_TILING_H

#include "conv3d_backprop_filter_v2_basic_block_tiling_arch35.h"

namespace Ops {
namespace NN {
namespace Conv {
class Conv3DBackpropFilterV2DLoadTiling : public Conv3DDWV2BasicBlockTilingArch35 {
public:
    // 固定档 tiling：baseK=16（kl0HoWo howo 窗宽，16 倍数）、
    // baseM=128（cout 块宽）、baseN=144（=16 cin × 3×3 hkwk，mmad N 轴）
    static constexpr uint32_t DLOAD_BASE_K = 16;
    static constexpr uint32_t DLOAD_BASE_M = 128;
    // 960（A6，64 核）专用 cout 块宽：块数 144/288/576 对 64 核均摊 2.25/4.5/9，
    // 尾轮膨胀（+33%/+11%/0）优于 baseM=128 的 +78%/+33%/+11%；且 dhwk=27 时
    // L0C 单块 64×16×27×4=110KB ≤ L0C 半区 128KB，kernel 侧 l0cPingpong 门
    // （conv_bp_dload_compute.h Init）打开，块尾 fixpipe 与下一块 Mmad 重叠。
    // 950（32 核）维持 128 不变：m=64 均摊 4.5 与 96 档打平但 Mmad 粒度减半
    static constexpr uint32_t DLOAD_BASE_M_960 = 64;
    static constexpr uint32_t DLOAD_BASE_N_PER_HKWK = 16; // baseN/hkwk = cin 块宽 16
    static constexpr uint32_t DLOAD_KERNEL_SIZE_3 = 3;

    explicit Conv3DBackpropFilterV2DLoadTiling(gert::TilingContext* context) : Conv3DDWV2BasicBlockTilingArch35(context)
    {
        Reset();
    }

    ~Conv3DBackpropFilterV2DLoadTiling() override = default;

protected:
    bool IsCapable() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus DoOpTiling() override;

    ge::graphStatus GetWorkspaceSize() override;

private:
    bool CheckFormat();
    bool CheckDLoadDtype();
    bool CheckDLoadAttrs();
    bool CheckShape();
};
} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_FILTER_V2_DLOAD_TILING_H
