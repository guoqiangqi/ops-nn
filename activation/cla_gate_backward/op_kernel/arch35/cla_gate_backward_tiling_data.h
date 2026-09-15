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
 * \file cla_gate_backward_tiling_data.h
 * \brief Tiling ABI shared by the ClaGateBackward host and arch35 kernel.
 *
 * 字段严格对齐《详设》第一节 / 第二节：
 *   - 核间按 TN（= T*N 个 (t,n) 行）切分；
 *   - 核内：batch 同时是搬运粒度和计算粒度（无搬运比 x，每次搬多少就处理多少）；
 *   - batch 由 UB 预算模型动态求解（含 A(·) 对齐与 GetReduceSumMaxMinTmpSize）；
 *   - 每核循环次数与每轮 TN 数由 tiling 侧算好下发：头核（多 1 个 TN）与尾核各一套；
 *   - reduceTmpSize 为沿 head_dim D 做 ReduceSum(AR) 所需的临时空间字节数。
 */

#ifndef CLA_GATE_BACKWARD_TILING_DATA_H_
#define CLA_GATE_BACKWARD_TILING_DATA_H_

#include <cstdint>

struct ClaGateBackwardTilingData {
    int64_t headNum;              // N：attention head 数（保留，用于校验/调试）
    int64_t headDim;              // D：value head dim，归约轴（仅 128 / 256）
    int64_t totalHeads;           // TN = T * N：待分核的行数（每行是一个 (t,n)）
    int64_t usedCoreNum;          // 实际启用核数
    int64_t baseCoreHeads;        // 每核基础处理的 TN 数（尾核 TN）
    int64_t extraCoreCount;       // 前 extraCoreCount 个核（头核）各多处理 1 个 TN
    int64_t batch;                // 一次搬运/计算的最大 TN 数（队列按此配）
    int64_t headCoreLoopCount;    // 头核（TN = baseCoreHeads + 1）核内循环次数
    int64_t headCoreHeadsPerLoop; // 头核每轮处理的 TN 数
    int64_t tailCoreLoopCount;    // 尾核（TN = baseCoreHeads）核内循环次数
    int64_t tailCoreHeadsPerLoop; // 尾核每轮处理的 TN 数
    int64_t reduceTmpSize;        // ReduceSum(AR) 沿 D 归约所需 tmp 字节数
};

#endif // CLA_GATE_BACKWARD_TILING_DATA_H_
