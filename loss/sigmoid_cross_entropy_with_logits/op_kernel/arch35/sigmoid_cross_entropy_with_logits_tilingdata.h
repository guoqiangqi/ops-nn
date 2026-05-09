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
 * \file sigmoid_cross_entropy_with_logits_tilingdata.h
 * \brief Kernel-side TilingData plain struct for SigmoidCrossEntropyWithLogits
 */

#ifndef OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILINGDATA_H
#define OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILINGDATA_H

struct SigmoidCrossEntropyWithLogitsTilingData {
    int64_t totalElements;  // 总元素数（reshape为1维）
    int64_t usedCoreNum;    // 使用核数
    int64_t blockFormer;    // 每个核处理的元素数
    int64_t ubFormer;       // UB 每轮元素数
    int64_t ubLoopNum;      // 每个核的 UB 循环次数
    int64_t ubTail;         // 尾块元素数

    int64_t ubLoopNumT;      // 尾核的 UB 循环次数
    int64_t ubTailT;         // 尾核尾块元素数
};

#endif // OPS_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILINGDATA_H