/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_transpose_v2_tiling.cpp
 * \brief
 */
#include "conv3d_transpose_v2_tiling_arch35.h"

#include <log/log.h>
#include "conv/common/op_host/op_tiling/tiling_templates_registry.h"

namespace Ops {
namespace NN {
namespace Conv {

REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2KernelSplitFullLoadTiling, 97);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2KernelSplitTiling, 98);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2SmallShapeTiling, 99);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2FullLoadTiling, 100);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2InnerProductTiling, 101);
REGISTER_TILING_TEMPLATE("Conv3DTransposeV2", Conv3DTransposeV2TilingArch35, 102);

} // namespace Conv
} // namespace NN
} // namespace Ops
