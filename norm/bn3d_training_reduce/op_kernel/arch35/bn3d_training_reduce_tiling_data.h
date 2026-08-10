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
 * \file bn3d_training_reduce_tiling_data.h
 * \brief
 */
#ifndef _BN3D_TRAINING_REDUCE_TILING_DATA_H_
#define _BN3D_TRAINING_REDUCE_TILING_DATA_H_

// DENSE_CHANNEL 路线 TilingData。
//
// channel-first 密集布局归一化为 R1-A-R0：
//   R1 = N = dim0，A = C = dim1，R0 = product(dim2:)（rank 2 时 R0 = 1）。
// GM 线性下标 idx(n, c, r0) = n * (numC * numR0) + c * numR0 + r0。
// 同一通道的数据跨 N 不连续，步长为 numC * numR0；单个 (n, c) 的 R0 元素连续。
//
// 与 INTrainingReduceV2 的关键差异：本算子跨 N 归约、只保留 C，因此每个通道只在
// 全部 N × R0 元素累加完毕后做一次水平归约，而不是每行一次。
struct BN3DTrainingReduceDenseChannelTilingData {
    uint64_t numN;        // R1：N 轴长度
    uint64_t numC;        // A ：C 轴长度（有效逻辑通道数）
    uint64_t numR0;       // R0：单个 (n, c) 的连续归约元素数
    uint64_t r0Align;     // R0 向上对齐到 VL_FP32 的元素数（UB 内行步长，单位为输入元素）
    uint64_t usedCoreNum; // 实际参与计算的核数
    uint64_t cPerCore;    // 每核负责的通道数（前 usedCoreNum-1 个核；尾核可能更少）
    uint64_t cRound;      // 每轮在 UB 暂存并一次性写回的通道数上限
    uint64_t nTile;       // 单次 DataCopyPad 载入的 n 行数（跨 N 用 srcStride 跳过其他通道）
    uint64_t isSubR;      // 0：R0 全载；1：R0 需分块（此时 nTile 恒为 1）
    uint64_t r0Factor;    // sub-R 分块的块大小（元素数，VL_FP32 整数倍）
    uint64_t numChunks;   // ceil(numR0 / r0Factor)
    uint64_t tailLen;     // numR0 - (numChunks - 1) * r0Factor，尾块有效长度
};

#endif // _BN3D_TRAINING_REDUCE_TILING_DATA_H_
