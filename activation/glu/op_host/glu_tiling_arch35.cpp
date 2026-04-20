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
 * \file glu_tiling_arch35.cpp
 * \brief Tiling implementation for Ascend950 (arch35)
 */

#include "glu_tiling_arch35.h"
#include "glu_tiling_common.h"
#include "register/op_impl_registry.h"

namespace optiling {

using namespace glu_utils;

static const int64_t COMMON_BUFFER_SIZE_ARCH35 = 10 * 1024;
static const int64_t SINGLE_BUFFER_SIZE_ARCH35 = 10 * 1024;

ge::graphStatus GluRegbaseTiling::RunFusionKernelTiling(gert::TilingContext* context)
{
    return RunCommonTiling(context, COMMON_BUFFER_SIZE_ARCH35, SINGLE_BUFFER_SIZE_ARCH35, 0);
}

} // namespace optiling