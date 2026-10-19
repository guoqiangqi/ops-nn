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
 * \file mlp_matmul_splitk_tiling_def.h
 * \brief MlpMatmulSplitk kernel UT 的 tiling 镜像定义（字段顺序与 op_host/arch22 一致）
 */
#ifndef MLP_MATMUL_SPLITK_TILING_DEF_H
#define MLP_MATMUL_SPLITK_TILING_DEF_H

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"

struct MlpMatmulSplitkTilingData {
    uint32_t blockM;
    uint32_t blockN;
    uint32_t blockK;
    TCubeTiling cubeTilingData;
};

inline void InitMlpMatmulSplitkTilingData(uint8_t* tiling, MlpMatmulSplitkTilingData* constData)
{
    memcpy(constData, tiling, sizeof(MlpMatmulSplitkTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    MlpMatmulSplitkTilingData tiling_data;       \
    InitMlpMatmulSplitkTilingData(tiling_arg, &tiling_data)

#endif // MLP_MATMUL_SPLITK_TILING_DEF_H
