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
 * \file gelu_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "gelu_grad/op_kernel/gelu_grad_tiling_data.h"
#include "gelu_grad/op_kernel/gelu_grad_tiling_key.h"

namespace optiling {

struct GeluGradCompileInfo {};

// tiling 分发入口
static ge::graphStatus GeluGradTilingFunc(gert::TilingContext* context)
{
}

static ge::graphStatus TilingParseForGeluGrad([[maybe_unused]] gert::TilingParseContext* context)
{   
}

// tiling注册入口.
IMPL_OP_OPTILING(GeluGrad).Tiling(GeluGradTilingFunc).TilingParse<GeluGradCompileInfo>(TilingParseForGeluGrad);
} // namespace optiling
