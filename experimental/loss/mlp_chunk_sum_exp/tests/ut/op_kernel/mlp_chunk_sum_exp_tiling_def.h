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
 * \file mlp_chunk_sum_exp_tiling_def.h
 * \brief kernel UT 使用的 MlpChunkSumExpTilingData 镜像定义（布局与 op_host/arch22 下一致）
 */
#ifndef _TEST_MLP_CHUNK_SUM_EXP_TILING_DEF_H_
#define _TEST_MLP_CHUNK_SUM_EXP_TILING_DEF_H_

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct MlpChunkSumExpTilingData {
    uint32_t batchSeqLen = 0;
    uint32_t chunkNum = 0;
    uint32_t vocabSplitNum = 0;
    uint32_t redCountPerLoop = 0;
    uint32_t redCountTailLoop = 0;
    uint32_t redTmpSize = 0;
    uint32_t innerLoop = 0;
    uint32_t outerLoop = 0;
    uint32_t vocabSize = 0;
};
#pragma pack()

inline void InitMlpChunkSumExpTilingData(uint8_t* tiling, MlpChunkSumExpTilingData* constData)
{
    memcpy(constData, tiling, sizeof(MlpChunkSumExpTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    MlpChunkSumExpTilingData tiling_data;        \
    InitMlpChunkSumExpTilingData(tiling_arg, &tiling_data)
#endif // _TEST_MLP_CHUNK_SUM_EXP_TILING_DEF_H_
