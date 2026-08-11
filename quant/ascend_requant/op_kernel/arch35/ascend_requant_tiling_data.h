/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// ascend_requant_package/op_kernel/arch35/ascend_requant_tiling_data.h
// =============================================================================
//
// ROLE: TilingData 汇总结构体（DESIGN §7）—— Host 侧 TilingFunc 写入、Kernel 侧
//   `GET_TILING_DATA_WITH_STRUCT` 消费的跨 host→device 共享 POD 模板。
//
//   按 `RANK` 模板化（RANK=4 / RANK=8 两档体积），由 Host 侧 `PadAndSqueeze`
//   归一化后映射 RANK（`mapped = (rank_ <= 4) ? 4 : 8`），调
//   `GetTilingData<AscendRequantTilingData<R>>()` 写入；Kernel 侧
//   `GET_TILING_DATA_WITH_STRUCT(TilingDataN, td, tiling)` 反序列化消费。
//
//   POD 约束：跨 host→device 共享内存传递，禁虚表 / 指针。
//
// CONTENTS:
//   - Constants: MAX_INPUT_SLOTS=2 (x, req_scale) / MAX_OUTPUT_SLOTS=1 (y) /
//     PHYS_NODES=3 (B0:x + B1:req_scale + B2:y 三个 TBuf 槽位, DESIGN §9 P 结论表)
//   - SplitResult     — UB 切分结果子结构 (FindSplitAxis 输出)
//   - MultiCoreResult — 多核切分结果子结构 (MultiCoreSplit 输出)
//   - AscendRequantTilingData<RANK> — 主 TilingData 模板 (全字段表)
//
// 字段单位：除 `multicore.numCores` / `multicore.totalTiles` / `multicore.tilesMain` /
//   `multicore.coresTail` / `numInputs` / `numOutputs` / `rank` / `reluFlag` 为
//   无量纲计数/标志外，`split.*` / `maxBroShape[]` / `inputShapes[][]` /
//   `outputShapes[][]` / `inputStrides[][]` / `outputStrides[][]` 单位均为元素数；
//   `perBufBytes` 单位为字节。
//
// =============================================================================

#pragma once

#include <cstdint>

// ---------------------------------------------------------------------------
// MAX_INPUT_SLOTS — 输入张量数上限
//   AscendRequant 输入 2 个：x (int32) + req_scale (uint64)。
//   用于定长数组 inputShapes / inputStrides 第一维。
//   来源：DESIGN §2.1 算子原型 + §7 TilingData 字段表。
// ---------------------------------------------------------------------------
constexpr int64_t MAX_INPUT_SLOTS  = 2;

// ---------------------------------------------------------------------------
// MAX_OUTPUT_SLOTS — 输出张量数上限
//   AscendRequant 输出 1 个：y (int8)。
//   用于定长数组 outputShapes / outputStrides 第一维。
//   来源：DESIGN §2.1 算子原型 + §7 TilingData 字段表。
// ---------------------------------------------------------------------------
constexpr int64_t MAX_OUTPUT_SLOTS = 1;

// ---------------------------------------------------------------------------
// PHYS_NODES — 物理存活节点 P（= TBuf 槽位数）
//   Broadcast 范式持有法则推导（DESIGN §9「逻辑存活节点」）：
//     S3 RequantVF 执行中同时持有 [x, req_scale, y] → 峰值 3。
//   故 P=3 个 TBuf 槽位（B0:x int32 / B1:req_scale uint64 / B2:y int8），
//   每个 TBuf 分配统一 `perBufBytes = (ubAvailable / P) & ~31` 字节。
//   ⛔ Broadcast 范式禁止 TQue / 裸指针，UB 内存一律用 TBuf<VECCALC> 分配。
//   来源：DESIGN §9 P 结论表（L=3 峰值出现于 S3）。
// ---------------------------------------------------------------------------
constexpr int64_t PHYS_NODES       = 3;

// ---------------------------------------------------------------------------
// SplitResult — UB 切分结果（来源：Host `FindSplitAxis`，DESIGN §9 / §2 分支公式）
//
//   从内轴向外找最大不超 `perBufElems` 的轴，在轴 `axis` 上切分：
//     `aI × inner ≤ perBufElems`（inner = ∏_{j>axis} maxBroShape[j]）
//
// Fields (单位：元素数，除 axis 为维度下标):
//   axis   — UB 切分轴（维度下标，从内轴向外扫描选出）
//   aI     — 内轴 tile 大小（元素数，每段 CopyIn 粒度）
//   aO     — 外轴 tile 数（切分轴分段数）
//   aITail — 末块大小（元素数，非对齐尾块；整除时 = aI）
// ---------------------------------------------------------------------------
struct SplitResult {
    int64_t axis;       // UB 切分轴（维度下标）
    int64_t aI;         // 内轴 tile 大小（元素数）
    int64_t aO;         // 外轴 tile 数
    int64_t aITail;     // 末块大小（元素数）
};

// ---------------------------------------------------------------------------
// MultiCoreResult — 多核切分结果（来源：Host `MultiCoreSplit`，DESIGN §9 / §2 分支公式）
//
//   `totalTiles = outerProd × aO`，按 `min(totalTiles, maxCores)` 大小核均衡：
//     前 `coresTail` 核处理 `tilesMain+1` 个 tile，其余核处理 `tilesMain` 个。
//
// Fields (单位：无量纲计数):
//   numCores   — 参与计算的核数（动态，`min(totalTiles, maxCores)`，= block_dim）
//   totalTiles — tile 总数（=0 时 Kernel Process 循环不执行，空 tensor 短路）
//   tilesMain  — 每核主 tile 数
//   coresTail  — 多处理一个 tile 的核数（大小核均衡，< numCores 始终成立）
// ---------------------------------------------------------------------------
struct MultiCoreResult {
    int64_t numCores;   // 参与计算的核数
    int64_t totalTiles; // tile 总数（=0 → 空 tensor 短路）
    int64_t tilesMain;  // 每核主 tile 数
    int64_t coresTail;  // 多处理一个 tile 的核数
};

// ---------------------------------------------------------------------------
// AscendRequantTilingData<RANK> — 主 TilingData POD 模板（DESIGN §7 全字段表）
//
//   RANK=4 / RANK=8 两档体积，定长数组维度由 RANK 决定。
//   Host 侧 `DoTilingAndSet<R>()` 填充，Kernel 侧 `td_->field` 消费。
//
// 字段表（与 DESIGN §7 字段表逐行一致）：
//   split            — UB 切分结果 (FindSplitAxis)
//   multicore        — 多核切分结果 (MultiCoreSplit)
//   rank             — 实际有效 rank (PadAndSqueeze 后，1~8)
//   perBufBytes      — 单 buffer 字节数 = (ubAvailable / PHYS_NODES) & ~31
//   maxBroShape[]    — 广播后各维大小 (broadcastMax(x, req_scale))
//   numInputs        — 输入张量数 (= 2)
//   numOutputs       — 输出张量数 (= 1)
//   reluFlag         — relu_flag 属性 (Task 23 回补缺口，见下方注释)
//   inputShapes[][]  — 各输入补 1 后 shape (x=[0], req_scale=[1])
//   inputStrides[][] — 各输入 GM stride (broadcast 轴 = 0，NDDMA loopSrcStride)
//   outputShapes[][] — 各输出补 1 后 shape (y=[0]，= maxBroShape)
//   outputStrides[][]— 各输出 GM stride (NDDMA loopDstStride 侧)
//
// reluFlag 字段（Task 23 跨节回补缺口）：
//   DESIGN §10「Kernel 入口」与 DESIGN-BRANCH-0/1.md §1 标注的 `{{DESIGN 缺口：
//   relu_flag 属性需传入 Kernel}}`——apt.cpp 入口签名不含标量属性参数，按 CANN
//   custom op 标准流程，`relu_flag` 由 Host TilingFunc 从
//   `ctx->GetAttrs()->GetAttrPointer("relu_flag")` 读取 bool 写入本字段，
//   Kernel 经 `td_->reluFlag` 传 VF `doRelu` 参数
//   （`asc_vf_call<RequantVF<...>>(..., (td_->reluFlag != 0), count, VL, rep)`）。
//   字段类型 int64_t（POD 跨设备传递，bool 非 POD 友好），Host 写入时
//   `td->reluFlag = (relu_flag_bool ? 1 : 0)`，Kernel 读取时 `(td_->reluFlag != 0)` 转 bool。
// ---------------------------------------------------------------------------
template<int64_t RANK>
struct AscendRequantTilingData {
    SplitResult     split;                                              // UB 切分结果（来源：FindSplitAxis）
    MultiCoreResult multicore;                                          // 多核切分结果（来源：MultiCoreSplit）
    int64_t         rank;                                               // 实际有效 rank（PadAndSqueeze 后，1~8）
    int64_t         perBufBytes;                                        // 单 buffer 字节数 = (ubAvailable / PHYS_NODES) & ~31
    int64_t         maxBroShape[RANK];                                  // 广播后各维大小（坐标系 = broadcastMax(x, req_scale)）
    int64_t         numInputs;                                          // 输入张量数（= 2）
    int64_t         numOutputs;                                         // 输出张量数（= 1）
    int64_t         reluFlag;                                           // relu_flag 属性（Task 23 回补：Host 写 bool→int64, Kernel 读 td_->reluFlag 传 VF doRelu）
    int64_t         inputShapes[MAX_INPUT_SLOTS][RANK];                 // 各输入补 1 后 shape（x=[0], req_scale=[1]）
    int64_t         inputStrides[MAX_INPUT_SLOTS][RANK];                // 各输入 GM stride（broadcast 轴 = 0，NDDMA loopSrcStride）
    int64_t         outputShapes[MAX_OUTPUT_SLOTS][RANK];               // 各输出补 1 后 shape（y=[0]，= maxBroShape）
    int64_t         outputStrides[MAX_OUTPUT_SLOTS][RANK];              // 各输出 GM stride（NDDMA loopDstStride 侧）
};
