/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_bias_leaky_relu_tiling.h
 * \brief fused_bias_leaky_relu tiling helper header for UT
 */

#ifndef _I_FUSED_BIAS_LEAKY_RELU_TILING_H_
#define _I_FUSED_BIAS_LEAKY_RELU_TILING_H_

#include "../../../op_kernel/arch35/fused_bias_leaky_relu_tiling_data.h"

// 定义GET_TILING_DATA宏，用于从tiling数据中获取结构体
#ifndef GET_TILING_DATA
#define GET_TILING_DATA(type, tilingData, tilingAddr) \
    type tilingData = *(reinterpret_cast<const type*>(tilingAddr))
#endif

// 使用FusedBiasLeakyReluTilingData作为默认类型
using FusedBiasLeakyReluTilingData_t = FusedBiasLeakyReluTilingData;

#endif // _I_FUSED_BIAS_LEAKY_RELU_TILING_H_