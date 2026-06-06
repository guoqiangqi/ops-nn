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
 * \file threshold_grad_v2_d_tiling_data.h
 * \brief tiling data struct
 */

#ifndef THRESHOLD_GRAD_V2_D_TILING_DATA_H_
#define THRESHOLD_GRAD_V2_D_TILING_DATA_H_

struct ThresholdGradV2DTilingData {
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    uint64_t featureBroadcast;  // 0: 形状一致; 1: input_feature 单元素广播; 2: 多轴广播(按 stride 逐元素 gather)
    uint64_t gradBroadcast;     // 0: grad 与输出同形; 1: grad 单元素广播到输出
    float threshold;
    // 多轴广播信息: 输出(=grad)形状各维大小与 self 在该维的步长(0 表示该维广播)。固定 8 维, 高位补 1/0。
    uint64_t outDim[8];
    uint64_t selfStride[8];
};
#endif
