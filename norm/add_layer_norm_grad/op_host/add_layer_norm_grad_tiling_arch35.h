/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_LAYER_NORM_GRAD_TILING_ARCH35_H_
#define ADD_LAYER_NORM_GRAD_TILING_ARCH35_H_

#include "add_layer_norm_grad_tiling.h"

namespace optiling {
namespace add_layer_norm_grad_arch35 {

ge::graphStatus Tiling4AddLayerNormGrad(gert::TilingContext* context);
ge::graphStatus TilingPrepare4AddLayerNormGrad(gert::TilingParseContext* context);

} // namespace add_layer_norm_grad_arch35
} // namespace optiling

#endif // ADD_LAYER_NORM_GRAD_TILING_ARCH35_H_
