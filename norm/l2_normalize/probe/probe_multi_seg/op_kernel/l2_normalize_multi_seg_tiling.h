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
 * \file l2_normalize_multi_seg_tiling.h
 * \brief probe_multi_seg（MULTI_SEG / 参考编码 7030）Tiling 常量与结构体。
 *
 * 穿刺范围：l2_normalize 迭代一穿刺 4 —— 非连续多轴归约（合轴后 R 段数 >= 2），
 * dtype = float16，内存策略 = double_buffer + 段间 partial 累加器
 * （最内 A0 列向量口径，复用 AR/ARA 局部 buffer）。
 *
 * 本文件只含纯 C/C++ 语法，不含 __aicore__ / __gm__ 等 ASC 关键字，host 与 kernel 共用。
 * 字段口径对齐 DESIGN.md §3.3 L2NormalizeReductionTilingData 的 MULTI_SEG 相关子集
 * （probe 简化：直调工程 host 侧现算，不经 PlatformAscendC / ASCENDC_TPL 编码）。
 */
#ifndef L2_NORMALIZE_MULTI_SEG_TILING_H
#define L2_NORMALIZE_MULTI_SEG_TILING_H

#include <cstdint>

// 合轴 + 前置 A[1] 后的维度容量上限：spec rank <= 8，R 开头序列前置 A[1] 后最多 9 维
// （DESIGN.md §3.3 shape[9]/strides[9] 容量口径；Pattern::Reduce 枚举支持到 9 维）。
constexpr uint32_t MS_MAX_DIMS = 9;

// 探针 host 侧 UB 预算（字节）。真实算子 Host 侧按 DESIGN §3.4 经
// PlatformAscendC::GetCoreMemSize(CoreMemType::UB) 运行时获取（禁止硬编码 248KB）；
// 直调 host 无该接口（ACL 设备属性不暴露 UB 容量），此处取保守静态预算并预留余量。
constexpr uint64_t MS_PROBE_UB_BUDGET = 192ULL * 1024ULL; // 保守预算 < DAV_3510 典型 248KB
constexpr uint64_t MS_PROBE_UB_RESERVED = 8ULL * 1024ULL; // TQue/TBuf 对齐与调度余量（同族参照量级）

struct MultiSegTilingData {
    float eps = 0.0f;                    // spec 属性原样下发（Host 不做任何值域校验）
    uint32_t usedCoreNum = 0;            // 实际使用核数（SetBlockDim；kernel GetBlockIdx() 裁剪）
    uint32_t dimCount = 0;               // 合轴后维度数（dim0 恒为 A，A/R 交替）
    uint64_t shape[MS_MAX_DIMS] = {0};   // 合轴后各维长度（前置 A[1] 已并入）
    uint64_t strides[MS_MAX_DIMS] = {0}; // 合轴后各维元素步进（最内维 stride = 1）
    uint32_t segCount = 0;               // R 段数（MULTI_SEG 要求 >= 2）
    uint32_t endsWithA = 0;              // 1: 末维为 A（最内段走 ARA 局部策略 [R, A0] tile）
                                         // 0: 末维为 R（最内段走 AR 局部策略 [A0, R] block）
    uint64_t blockFactor = 0;            // 每核分组数（按外层保留维 dim0 切分多核）
    uint64_t accTotal = 0;   // 段间 partial 累加器逻辑元素数（首个 R 段右侧全部 A 维乘积）
    uint64_t alignedAcc = 0; // 累加器物理槽位数（32B 粒度填充后；accBuf/denBuf 宽度口径）
                             // —— 最内 A0 列向量口径；VL 装载 32B 对齐约束的物理布局
    uint64_t accStrides[MS_MAX_DIMS] = {0}; // 偶数维(>=2)在累加器物理布局中的步进（8 元素对齐填充；
                                            // 最内 extent 维不循环，为 0）
    // 最内段 AR block 形态（endsWithR）：
    uint64_t ubFactorN = 0; // 单批处理行数（A0 行方向分批，跨批 Add 合并）
    uint64_t chunkCols = 0; // 列方向 chunk（R 超长分段，跨 chunk partial 累加）
    // 最内段 ARA tile 形态（endsWithA）：
    uint64_t rChunkMax = 0; // 单批搬入行数上限（min(R_ub, 255)，ara-rowsplit 批间 Add 合并）
    uint64_t tileA0Len = 0; // A0 列方向 tile（32B 对齐到 alignedCols，ara 列切分）
};

#endif // L2_NORMALIZE_MULTI_SEG_TILING_H
