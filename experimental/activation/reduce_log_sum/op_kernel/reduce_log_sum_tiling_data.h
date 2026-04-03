/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file reduce_log_sum_tiling_data.h
 * \brief
 */

#ifndef REDUCE_LOG_SUM_TILING_DATA_H_
#define REDUCE_LOG_SUM_TILING_DATA_H_

constexpr size_t MAX_DIM_NUM = 20;
struct ReduceLogSumTilingData{
    uint32_t cycleDataNum;
    uint32_t cycleNum;  
    uint32_t coreDataNum;
    uint32_t tailCoreNum;  
    uint32_t tileDataNum;
    uint32_t tileNum;
    uint32_t tailDataNum;
    uint32_t inputNum;
    uint32_t axesNum;
    uint32_t shapeDimNum;
    int32_t axes[MAX_DIM_NUM];
    int32_t shapeNum[MAX_DIM_NUM];
    int32_t reduceMask[MAX_DIM_NUM];
    int32_t strides[MAX_DIM_NUM];
};
#endif
