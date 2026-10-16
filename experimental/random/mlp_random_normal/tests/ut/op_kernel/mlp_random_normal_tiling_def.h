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
 * \file mlp_random_normal_tiling_def.h
 * \brief kernel UT 使用的 MlpRandomNormalTilingData 镜像定义（字段顺序与 op_host/arch22 下定义一致）
 */
#ifndef _TEST_MLP_RANDOM_NORMAL_TILING_DEF_H_
#define _TEST_MLP_RANDOM_NORMAL_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <securec.h>
#include <kernel_tiling/kernel_tiling.h>

#pragma pack(1)
struct MlpRandomNormalTilingData {
    uint32_t key0 = 0;
    uint32_t key1 = 0;
    uint32_t useCoreNum = 0;
    uint32_t batchNumPerCore = 0;
    uint32_t batchNumTailCore = 0;
    uint32_t batchNumTotal = 0;
    int64_t numel = 0;
    uint32_t stepBlock = 0;
    uint32_t roundedSizeBlock = 0;
    uint32_t handleNumLoop = 0;
    uint32_t handleNumTail = 0;
    uint64_t global_offset = 0;
    uint32_t tensorDims = 0;
    uint64_t single_thread_n = 0;
    uint64_t offset_gen = 0;
    float mean = 0;
    float std_val = 1;
    uint64_t global_shape[64] = {0};
    uint64_t local_shape[64] = {0};
    uint64_t local_offset[64] = {0};
    uint64_t global_strides[64] = {0};
};
#pragma pack()

inline void InitMlpRandomNormalTilingData(uint8_t* tiling, MlpRandomNormalTilingData* constData)
{
    memcpy(constData, tiling, sizeof(MlpRandomNormalTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    MlpRandomNormalTilingData tiling_data;       \
    InitMlpRandomNormalTilingData(tiling_arg, &tiling_data)
#endif // _TEST_MLP_RANDOM_NORMAL_TILING_DEF_H_
