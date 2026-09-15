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
// in_training_update_v2_package/op_kernel/arch35/in_training_update_v2_tiling_struct.h
// =============================================================================
//
// ROLE: Tiling data structures shared between host-side tiling and device-side
//   kernel for the INTrainingUpdateV2 operator on arch35 (Ascend 950).
//   This header is the single source of truth for the TilingData layout used by
//   both the host TilingFunc (op_host/arch35/in_training_update_v2_tiling_arch35.cpp)
//   and the device kernel (op_kernel/...).
//
//   Layout transcribed field-for-field from design/TilingData.md §1:
//   - Constants: MAX_INPUT_SLOTS = 7, MAX_OUTPUT_SLOTS = 3, PHYS_NODES = 8
//   - Tiling result structs: SplitResult, MultiCoreResult
//   - INTrainingUpdateV2TilingData<RANK>: the main per-RANK tiling container
//     (RANK_4 → array dim 4, RANK_8 → array dim 8)
//
//   Field order/types/array dims follow TilingData.md §1 exactly; the gtest UT
//   reinterprets the raw tiling buffer as this same layout by hand.
//
// =============================================================================

#pragma once

#include <cstdint>

// ---------------------------------------------------------------------------
// 公共常量（design/TilingData.md §1）
// ---------------------------------------------------------------------------
constexpr int64_t MAX_INPUT_SLOTS = 7;  // 输入槽位数: x, sum, square_sum, gamma, beta, mean, variance
constexpr int64_t MAX_OUTPUT_SLOTS = 3; // 输出槽位数: y, batch_mean, batch_variance
constexpr int64_t PHYS_NODES = 8;       // 物理存活节点 P（= TBuf 槽位数）

// ---------------------------------------------------------------------------
// UB 单切分结果（design/TilingData.md §1）
//   axis   — UB 切分轴（rank_ 坐标系内，0-based）
//   aI     — 内轴 tile 大小（元素数）
//   aO     — 外轴 tile 数
//   aITail — 末块大小（元素数）
// ---------------------------------------------------------------------------
struct SplitResult {
    int64_t axis;
    int64_t aI;
    int64_t aO;
    int64_t aITail;
};

// ---------------------------------------------------------------------------
// 多核切分结果（design/TilingData.md §1）
//   numCores   — 参与计算的核数（空 tensor 时为 0）
//   totalTiles — tile 总数
//   tilesMain  — 每核主 tile 数
//   coresTail  — 多处理一个 tile 的核数
// ---------------------------------------------------------------------------
struct MultiCoreResult {
    int64_t numCores;
    int64_t totalTiles;
    int64_t tilesMain;
    int64_t coresTail;
};

// ---------------------------------------------------------------------------
// INTrainingUpdateV2TilingData<RANK> — 完整 TilingData（host 写 / kernel 读）
//   RANK 决定 maxBroShape / inputShapes / inputStrides / outputShapes /
//   outputStrides 的第二维大小（4 或 8）。字段单位见 TilingData.md §2：
//   除 coreNum 类字段外均为「元素数」，perBufBytes 为「字节数」。
// ---------------------------------------------------------------------------
template <int64_t RANK>
struct INTrainingUpdateV2TilingData {
    // —— 公共字段（Broadcast 范式模板）——
    SplitResult split;                             // UB 切分结果
    MultiCoreResult multicore;                     // 多核切分结果
    int64_t rank;                                  // 有效 rank（补 1/去 1/归一后坐标系维度）
    int64_t perBufBytes;                           // 单 buffer 字节数 = (UB/P) & ~31
    int64_t maxBroShape[RANK];                     // 坐标系广播后各维大小（前补 1 至 RANK）
    int64_t numInputs;                             // 实际输入数（3..7）
    int64_t numOutputs;                            // 实际输出数（恒 3）
    int64_t inputShapes[MAX_INPUT_SLOTS][RANK];    // 各输入补 1 后的 shape
    int64_t inputStrides[MAX_INPUT_SLOTS][RANK];   // 各输入 GM stride（broadcast 轴 = 0）
    int64_t outputShapes[MAX_OUTPUT_SLOTS][RANK];  // 各输出补 1 后的 shape
    int64_t outputStrides[MAX_OUTPUT_SLOTS][RANK]; // 各输出 GM stride（broadcast 轴 = 0）

    // —— 算子特有字段 ——
    int64_t num;         // 空间规约元素数 num = prod(x.shape[2:])，恒 ≥ 1
    float numRec;        // 1/num（Host 预算）
    float besselScale;   // num/(num-1)；num==1 时为 0（分母保护）
    float momentum;      // attr momentum（默认 0.1）
    float epsilon;       // attr epsilon（默认 1e-5）
    int64_t hasGamma;    // gamma 是否提供（0/1）
    int64_t hasBeta;     // beta 是否提供（0/1）
    int64_t hasMean;     // mean 是否提供（0/1）
    int64_t hasVariance; // variance 是否提供（0/1）
    int64_t usedCoreNum; // 实际使用核数；空 tensor 为 0

    // —— precision extension (appended; does not shift any field above) ——
    // The public aclnn API passes `epsilon` as a double while the OpDef Float
    // attr stores it narrowed to fp32.  The host recovers the attribute's
    // decimal value (see RecoverDecimalAttr) and exposes it as a double-float
    // pair so the kernel can evaluate sqrt(var + epsilon) with the same epsilon
    // the reference oracle uses.  epsilon == fp32(double), epsilonLo == residual.
    float epsilonLo; // low part of the epsilon double-float
};

// ---------------------------------------------------------------------------
// Backward-compatible alias for the read-only kernel entry source
// (op_kernel/in_training_update_v2_apt.cpp uses the sample-era spelling).
// This alias does not add any field to the TilingData layout.
// ---------------------------------------------------------------------------
template <int64_t RANK>
using INTrainingUpdateV2TilingDataAlias = INTrainingUpdateV2TilingData<RANK>;
