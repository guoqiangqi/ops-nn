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
 * \file in_training_update_v2_tiling_data.h
 * \brief INTrainingUpdateV2 标准 POD TilingData（Host 填写、Kernel 只读）。
 *        字段布局承接 DESIGN §3.3；Kernel 不依赖任何隐式推断即可唯一执行
 *        （DC-07：三类调度与逐输入 copyMode 均可由本结构唯一恢复）。
 */
#ifndef _IN_TRAINING_UPDATE_V2_TILING_DATA_H_
#define _IN_TRAINING_UPDATE_V2_TILING_DATA_H_

#include <cstdint>

// ---- 输入槽位（与 GE IR 声明序一致）----
constexpr uint32_t ITUV2_INPUT_X = 0;
constexpr uint32_t ITUV2_INPUT_SUM = 1;
constexpr uint32_t ITUV2_INPUT_SQUARE_SUM = 2;
constexpr uint32_t ITUV2_INPUT_GAMMA = 3;
constexpr uint32_t ITUV2_INPUT_BETA = 4;
constexpr uint32_t ITUV2_INPUT_MEAN = 5;
constexpr uint32_t ITUV2_INPUT_VARIANCE = 6;
constexpr uint32_t ITUV2_INPUT_NUM = 7;

// y 侧辅助输入下标（copyMode / tile shape 数组下标）：0=sum 1=square_sum 2=gamma 3=beta
constexpr uint32_t ITUV2_AUX_SUM = 0;
constexpr uint32_t ITUV2_AUX_SQUARE_SUM = 1;
constexpr uint32_t ITUV2_AUX_GAMMA = 2;
constexpr uint32_t ITUV2_AUX_BETA = 3;
constexpr uint32_t ITUV2_AUX_NUM = 4;

// ---- 运行时调度（schMode，不进入 TilingKey）----
constexpr uint32_t ITUV2_SCH_ONE_DIM = 0;
constexpr uint32_t ITUV2_SCH_MULTI_NDDMA = 1;
constexpr uint32_t ITUV2_SCH_MULTI_DYNAMIC = 2;

// ---- 逐输入 copyMode（不进入 TilingKey）----
constexpr uint32_t ITUV2_COPY_UNUSED = 0;
constexpr uint32_t ITUV2_COPY_LINEAR = 1;
constexpr uint32_t ITUV2_COPY_SCALAR = 2;
constexpr uint32_t ITUV2_COPY_NDDMA = 3;
constexpr uint32_t ITUV2_COPY_DYNAMIC_UB = 4;

// ---- 公共 layout 标识（formatId）----
constexpr uint32_t ITUV2_FORMAT_NCHW = 0;
constexpr uint32_t ITUV2_FORMAT_NHWC = 1;
constexpr uint32_t ITUV2_FORMAT_NCDHW = 2;
constexpr uint32_t ITUV2_FORMAT_NDHWC = 3;

// 原始/合轴维度上限（rank 4/5，左补维后统一 5）
constexpr uint32_t ITUV2_MAX_RANK = 5;

struct INTrainingUpdateV2TilingData {
    // ---- 模板与场景 ----
    uint32_t optionalMode; // 0..3：仅编码两组成对 optional（编译期模板）
    uint32_t schMode;      // SCH_ONE_DIM / SCH_MULTI_NDDMA / SCH_MULTI_DYNAMIC
    uint32_t rank;         // 原始 rank（4 或 5）
    uint32_t shapeLen;     // 合轴后有效轴数
    uint32_t formatId;     // NCHW/NHWC/NCDHW/NDHWC
    // ---- 输入有效性 / 合轴依据 ----
    uint32_t activeInputMask; // bit0..bit6：x/sum/square_sum/gamma/beta/mean/variance
    uint32_t scalarFlag;      // OneDim：退化为单元素的输入（同一 bit 编码）
    uint32_t axisFlags[5];    // 左补维后逐轴 flag（合轴前，供 trace 复核）
    // ---- 逐输入路由（下标 0..3 = sum/square_sum/gamma/beta）----
    uint32_t copyMode[4];
    uint32_t copyRank[4]; // 动态 UB Broadcast 的 rank（= shapeLen）
    // ---- 逻辑规模 ----
    uint64_t n;               // N
    uint64_t c;               // C
    uint64_t spatialElements; // R = H*W（5D: D*H*W）
    uint64_t statsElements;   // N*C
    uint64_t totalYElements;  // x/y 元素数
    // ---- FP32 标量（与公式顺序一致）----
    float rF32;         // float32(R)
    float rMinusOneF32; // float32(R-1)
    float epsilonF32;
    float momentumF32;
    float historyWeightF32; // float32(1) - momentumF32
    uint32_t isROne;        // R==1 时无偏方差显式为 0
    // ---- 五维原始 shape（4D 左补 1；仅作复核，不直接作循环索引）----
    uint64_t rawOutputDims[5];
    uint64_t rawInputDims[7][5];
    // ---- 合轴结果（有效轴按外→内紧凑存 [0,shapeLen)，尾部槽位 dim=1/stride=0）----
    uint64_t outputDims[5];
    uint64_t outputStrides[5];
    uint64_t inputDims[7][5];
    uint64_t inputStrides[7][5]; // 广播轴源 stride 为 0
    // ---- 每输入 tile shape（逻辑外→内；动态 UB 直接使用，NDDMA 用其目标 shape 生成 loop）----
    uint32_t dstShapeFormer[4][5];
    uint32_t dstShapeTail[4][5];
    uint32_t srcShapeFormer[4][5];
    uint32_t srcShapeTail[4][5];
    // ---- 每输入源规模（当前 tile 广播前实际从 GM 读取的 FP32 元素数）----
    uint64_t sourceElementsFormer[4];
    uint64_t sourceElementsTail[4];
    // ---- UB 切分 ----
    uint64_t maxElemNum; // 所选 schMode 的对齐容量 E
    uint64_t ubSplitAxis;
    uint64_t curProduct;
    uint64_t ubFormer;
    uint64_t ubOuter;
    uint64_t ubTail;
    // ---- y 任务多核切分（streamFormer/activeBlocks/streamTail）----
    uint64_t yTaskCount;
    uint64_t yStreamFormer;
    uint64_t yActiveBlocks;
    uint64_t yStreamTail;
    // ---- stats 任务切分 ----
    uint64_t statsTile;
    uint64_t statsTaskCount;
    uint64_t statsStreamFormer;
    uint64_t statsActiveBlocks;
    uint64_t statsStreamTail;
    // ---- Host 资源（平台查询结果）----
    uint64_t ubSizeBytes;
    uint64_t vregBytes;
    uint64_t cacheLineBytes;
    uint64_t nddmaDcacheBytes;
    uint64_t tileAlignBytes; // OneDim 128B / 多维 256B
    // ---- 启动与 workspace ----
    uint64_t launchBlockNum; // 设备侧仍以 GetBlockNum() 取实际值
    uint64_t workspaceBytes; // 恒 0
};

#endif // _IN_TRAINING_UPDATE_V2_TILING_DATA_H_
