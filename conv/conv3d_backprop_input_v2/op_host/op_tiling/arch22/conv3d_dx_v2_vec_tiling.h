/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_dx_v2_vec_tiling.h
 * \brief Conv3D backprop input Vector mode tiling, independent template registered at priority 2.
 *        Applicable when: FP16 data type + ND format filter.
 *        Does not call GetTbeTiling; uses element-wise scalar operations instead of Cube L1 tiling.
 */
#ifndef CONV3D_DX_V2_VEC_TILING_H
#define CONV3D_DX_V2_VEC_TILING_H

#include "conv3d_backprop_input_v2_base_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DDXV2VecTiling : public Conv3DBackpropInputV2Tiling {
public:
    explicit Conv3DDXV2VecTiling(gert::TilingContext* context) : Conv3DBackpropInputV2Tiling(context)
    {
        Reset();
    }
    ~Conv3DDXV2VecTiling() override = default;

protected:
    bool IsCapable() override;
    // 2、获取INPUT/OUTPUT/ATTR信息（含 SetRunInfoToV2，不调用 GetTbeTiling）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData（Vec 模式直接置标志，无需 Cube tiling）
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData（调用 ComputeVecTiling）
    ge::graphStatus DoLibApiTiling() override;
    // 6、计算Workspace 大小（Vec 专用 workspace）
    ge::graphStatus GetWorkspaceSize() override;

private:
    ge::graphStatus ComputeVecTiling();
    // 原始输入 dtype，用于区分 FP16/BF16/FP32。注意 SetRunInfoToV2 会把 BF16
    // 归一到 FP16，因此不能依赖 runInfo_.a_dtype_bytes 区分这两种 2 字节类型。
    ge::DataType vecDtype_ = ge::DT_FLOAT16;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_DX_V2_VEC_TILING_H
