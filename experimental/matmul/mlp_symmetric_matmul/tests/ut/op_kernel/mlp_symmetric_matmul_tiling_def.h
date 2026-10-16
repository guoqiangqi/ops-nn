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
 * \file mlp_symmetric_matmul_tiling_def.h
 * \brief kernel UT 使用的 SymmetricMatmulTilingData 镜像定义（字段顺序与 op_host/arch22 一致）
 */
#ifndef _MLP_SYMMETRIC_MATMUL_TILING_DEF_H_
#define _MLP_SYMMETRIC_MATMUL_TILING_DEF_H_

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"

struct SymmetricMatmulBaseParams {
    uint32_t B;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t transB;
    uint32_t usedCoreNum;
    uint32_t singleM;
    uint32_t singleN;
    uint32_t transMSize;
    uint32_t transNSize;
    uint32_t validTileNum;
};

struct SymmetricMatmulTilingData {
    SymmetricMatmulBaseParams matmulBaseParams;
    TCubeTiling mmTilingData;
    ConfusionTransposeTiling transTilingData;
};

inline void InitSymmetricMatmulTilingData(uint8_t* tiling, SymmetricMatmulTilingData* constData)
{
    memcpy(constData, tiling, sizeof(SymmetricMatmulTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    SymmetricMatmulTilingData tiling_data;       \
    InitSymmetricMatmulTilingData(tiling_arg, &tiling_data)

#endif // _MLP_SYMMETRIC_MATMUL_TILING_DEF_H_
