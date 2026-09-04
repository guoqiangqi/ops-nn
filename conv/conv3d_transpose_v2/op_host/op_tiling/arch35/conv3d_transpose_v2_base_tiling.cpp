/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_transpose_v2_base_tiling.cpp
 * \brief
 */

#include <log/log.h>
#include "op_host/tiling_templates_registry.h"
#include "conv3d_transpose_v2_base_tiling_arch35.h"

namespace Ops {
namespace NN {
namespace Conv {

// The shared InnerProduct planner owns P9-first/1-D-fallback selection and
// ABI serialization; Transpose contributes only its existing priority-101
// adapter and operation-specific selector encoding.
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2SmallKernelTiling, 96);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2KernelSplitFullLoadTiling, 97);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2KernelSplitTiling, 98);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2SmallShapeTiling, 99);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2FullLoadTiling, 100);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2InnerProductTiling, 101);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2TilingArch35, 102);

uint64_t Conv3DTransposeV2InnerProductTiling::GetTilingKey() const
{
    switch (GetSelectedInnerProductPath()) {
        case InnerProductPath::POLYPHASE:
            return GET_TPL_TILING_KEY(4, 0, 0, true, 5);
        case InnerProductPath::ONE_DIM_W:
            return GET_TPL_TILING_KEY(2, 0, 0, true, 5);
        case InnerProductPath::NORMAL:
        default:
            return Conv3DDXV2InnerProductTiling::GetTilingKey();
    }
}

} // namespace Conv
} // namespace NN
} // namespace Ops
