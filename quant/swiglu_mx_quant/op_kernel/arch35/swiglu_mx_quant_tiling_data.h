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
 * \file swiglu_mx_quant_tiling_data.h
 * \brief SwiGLU+MX量化算子的tiling数据结构
 *
 * Tiling数据是编译时计算、运行时传递给kernel的参数。
 * 包含数据shape、UB内存分配方案、核间划分策略等信息。
 *
 * Tiling计算流程：
 * 1. 获取输入shape和NPU信息（核数、UB大小）
 * 2. 解析属性参数（activate_dim, axis, dst_type等）
 * 3. 计算合轴后的三维shape（[1, dim1, dim2]）
 * 4. 计算UB能容纳的基本块数量
 * 5. 在dim1维度上对多核进行任务分割
 */

#ifndef SWIGLU_MX_QUANT_TILING_DATA_H
#define SWIGLU_MX_QUANT_TILING_DATA_H

struct SwigluMxQuantTilingData {
    // 核调度参数
    int64_t usedCoreNum;          // 实际使用的核数（由数据量和可用核数共同决定）

    // 数据shape信息（合轴后为3维[1, dim1, dim2]）
    int64_t inputDim1;            // 输入x的dim1维度大小（activate_dim之前的维度合并后）
    int64_t inputDim2;            // 输入x的dim2维度大小（即activate_dim维度的原始大小）
    int64_t outputDim2;           // 输出y的dim2维度大小（activate_dim维/2）

    // UB内存分配参数
    int64_t basicDim2;            // 基本块dim2大小，axis=-1时为256
    int64_t basicDim1;            // 基本块dim1大小，axis=-1时为1
    int64_t maxBasicNumUbDim2;    // UB一次能容纳的基本块数量（dim2方向）
    int64_t maxBasicNumUbDim1;    // UB一次能容纳的基本块数量（dim1方向）
    int64_t ubLoopPerRow;         // 非全量加载场景下，每行的UB循环次数
    int64_t ubTailPerRow;         // 每行最后一次循环的尾块剩余元素数

    // 核间任务分割参数
    // 分为"前核(front cores)"和"后核(tail cores)"两组，
    // 前核多处理一行，后核少处理一行，实现负载均衡
    int64_t frontCoreNum;               // 前核的数量
    int64_t frontCoreBasicNumDim1;      // 前核在dim1方向的基本块数
    int64_t frontCoreLoopTimes;         // 前核的循环次数
    int64_t frontCoreLastLoopBasicNum;  // 前核最后一次循环的尾块基本块数
    int64_t tailCoreBasicNumDim1;       // 后核在dim1方向
    int64_t tailCoreLoopTimes;          // 后核的循环次数
    int64_t tailCoreLastLoopBasicNum;   // 后核最后一次循环的尾块基本块数

    // SwiGLU参数（部分为预留）
    int64_t activateLeft;         // SwiGLU激活侧：0=右半, 1=左半（预留）
    int64_t swigluMode;           // SwiGLU模式：0=标准, 1=变体（预留）
    float clampLimit;              // SwiGLU变体钳位上限（预留）
    float gluAlpha;                // SwiGLU变体alpha参数（预留）
    float gluBias;                 // SwiGLU变体bias参数（预留）

    // 量化参数
    int64_t roundMode;            // 舍入模式：1=rint, 2=floor, 4=round
    int64_t scaleAlg;             // scale算法：0=OCP, 1=cuBLAS, 2=RNE
    int64_t groupMode;            // group_index模式：0=count, 1=cumsum
    int64_t groupIndexNum;        // group_index的大小，不存在时为0
    float maxDtypeValue;           // 最大dtype值（预留）
};
#endif // SWIGLU_MX_QUANT_TILING_DATA_H