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
 * \file conv3d_backprop_input_v2_kernel_split_special_tiling.h
 * \brief Special kernel split tiling for D=1, group=1, NCDHW I/O, NDHWC filter, B matrix L1 full load scenario.
 *        This is a simplified and optimized tiling path that eliminates unnecessary branches and fallback
 *        logic present in the general kernel split tiling, targeting a specific high-performance use case.
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_KERNEL_SPLIT_SPECIAL_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_KERNEL_SPLIT_SPECIAL_TILING_H

#include <tiling/tiling_api.h>
#include <register/tilingdata_base.h>
#include "op_host/tiling_base.h"
#include "conv3d_backprop_input_v2_base_tiling_arch35.h"
#include "conv3d_backprop_input_v2_kernel_split_tiling.h"
#include "conv3d_backprop_input_v2_common.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DDXV2KernelSplitSpecialTiling : public Conv3DDXV2KernelSplitTiling {
public:
    explicit Conv3DDXV2KernelSplitSpecialTiling(gert::TilingContext* context)
        : Conv3DDXV2KernelSplitTiling(context)
    {
        Reset();
    }
    ~Conv3DDXV2KernelSplitSpecialTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    void InitBaseMNK(L0TilingParams& l0Params) override;
    void CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params) override;
    void SetTilingCondition(
        const CoreTilingParams& coreParams, const L1TilingParams& l1Params, const L0TilingParams& l0Params) override;

private:
    bool CheckSpecialKernelConstraints() const;
    bool TryInitKernelSplitParam();
    bool CheckBMatrixL1FullLoad() const;
    bool CheckSpecialL1Size() const;
    void SetSpecialKernelScalarTiling();
    void PrintSpecialTilingSummary();
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_KERNEL_SPLIT_SPECIAL_TILING_H
