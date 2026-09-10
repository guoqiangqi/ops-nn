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
 * \file conv3d_backprop_input_v2_small_kernel_split_tiling.h
 * \brief cls2 small-kernel split tiling template
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_SMALL_KERNEL_SPLIT_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_SMALL_KERNEL_SPLIT_TILING_H

#include "conv3d_backprop_input_v2_small_kernel_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DDXV2SmallKernelSplitTiling : public Conv3DDXV2SmallKernelTiling {
public:
    explicit Conv3DDXV2SmallKernelSplitTiling(gert::TilingContext* context) : Conv3DDXV2SmallKernelTiling(context) {}
    ~Conv3DDXV2SmallKernelSplitTiling() override = default;

protected:
    bool EnableNormalPerfGate() const override { return false; }
    ge::graphStatus GetShapeAttrsInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    struct Cls2TilingCandidate {
        uint64_t rows = 0;
        uint64_t singleCoreM = 0;
        uint64_t coreNum = 0;
        uint64_t workspaceBytes = 0;
        uint32_t baseM = 0;
        uint32_t baseN = 0;
        uint32_t singleCoreCin = 0;
        uint32_t vecRows = 0;
        uint32_t al1Pbuffer = 1;
        uint32_t bl1Pbuffer = 1;
        uint32_t cl0Pbuffer = 1;
    };

    void SetSmallKernelClassSplit2Flag(bool enabled);
    bool CheckSmallKernelClassSplit2Enable() const;
    bool CheckCls2OutputPadding() const;
    bool BuildCls2TilingCandidate(Cls2TilingCandidate& candidate, const char*& reason);
    bool CheckCls2PostTilingContract(const Cls2TilingCandidate& candidate, const char*& reason);
    static bool CalcCls2L0cSlotLayout(uint64_t baseM, uint64_t baseN, uint64_t l0cBytes, uint32_t& slotElems,
                                      uint32_t& slotBytes);
    static bool CalcCls2WorkspaceBytesForShape(uint64_t batch, uint64_t cin, uint64_t ho, uint64_t wo, uint64_t c0,
                                               size_t& workspaceBytes);
    bool CalcCls2WorkspaceBytes(size_t& workspaceBytes);
    void ApplyCls2TilingCandidate(const Cls2TilingCandidate& candidate);
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_SMALL_KERNEL_SPLIT_TILING_H
