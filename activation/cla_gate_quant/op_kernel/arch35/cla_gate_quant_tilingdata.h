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
 * \file cla_gate_quant_tilingdata.h
 * \brief Kernel-side TilingData plain struct for ClaGateQuant
 */

#ifndef OPS_NN_CLA_GATE_QUANT_TILINGDATA_H
#define OPS_NN_CLA_GATE_QUANT_TILINGDATA_H

struct ClaGateQuantTilingData {
    int64_t usedCoreNum;  // 实际使用核数（kernel 侧视为 totalCoreNum）
    int64_t dimM;         // 总行数 T
    int64_t dimN;         // 量化列数 K = N * D
    int64_t dimNBlockNum; // K 方向切分基本块数 = ceil(K/blockW)
    int64_t dimNTail;     // K 方向尾块列数
    int64_t headNum;      // head 数量 N
    int64_t headDim;      // 每个 head 的 D（128 或 256）
    int64_t colTailSize;  // tail-axis single: 扁平流最后一个 segment 的有效元素数
    int64_t batchSize;    // tail-axis single: 每个 UB batch 包含的 segment 数
    int64_t taskNumPerCore;  // 每核基础任务数，由 host 预计算
    int64_t extraTaskCoreNum; // 前若干核各多处理一个任务
};

#endif // OPS_NN_CLA_GATE_QUANT_TILINGDATA_H
