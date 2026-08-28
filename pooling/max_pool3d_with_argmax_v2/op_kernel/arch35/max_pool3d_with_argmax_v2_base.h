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
 * \file max_pool3d_with_argmax_v2_base.h
 * \brief 复用 2D max_pool_with_argmax 的公共工具函数（索引生成 + 负无穷初始化）
 */

#ifndef MAX_POOL3D_WITH_ARGMAX_V2_BASE_H_
#define MAX_POOL3D_WITH_ARGMAX_V2_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../../../max_pool_with_argmax/arch35/max_pool_with_argmax_base.h"

using namespace AscendC;

#endif // MAX_POOL3D_WITH_ARGMAX_V2_BASE_H_
