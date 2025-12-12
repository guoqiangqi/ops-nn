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
 * \file optimized_transducer_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "optimized_transducer/op_kernel/optimized_transducer_tiling_data.h"
#include "optimized_transducer/op_kernel/optimized_transducer_tiling_key.h"

namespace optiling {

struct OptimizedTransducerCompileInfo {};

// tiling 分发入口
static ge::graphStatus OptimizedTransducerTilingFunc(gert::TilingContext* context)
{
}

static ge::graphStatus TilingParseForOptimizedTransducer([[maybe_unused]] gert::TilingParseContext* context)
{   
}

// tiling注册入口.
IMPL_OP_OPTILING(OptimizedTransducer).Tiling(OptimizedTransducerTilingFunc).TilingParse<OptimizedTransducerCompileInfo>(TilingParseForOptimizedTransducer);
} // namespace optiling
