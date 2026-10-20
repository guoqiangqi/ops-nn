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
 * \file conv2d_demo_api_tiling.cpp
 * \brief Conv2DDemo API tiling implementation.
 */

#include "conv2d_demo_api_tiling.h"

namespace conv_tiling {
int64_t Conv2dDemoTiling::GetTiling(TConv2DDemoTiling &tiling)
{
    return 0; // API tiling算法，当前为空，用于展示算子tiling + API tiling的调用关系
}
} // namespace conv_tiling
